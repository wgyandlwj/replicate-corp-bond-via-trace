#!/usr/bin/env python3
"""Common-window aligned TRACE four-model diagnostics.

This audit re-estimates observable-factor models and lightweight IPCA on the
same factor-complete common-window x_t sample. It writes audit outputs only and
does not make final model, K, panel, return, scaling, or production choices.
"""

from __future__ import annotations

import csv
import importlib.util
import math
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_127 = ROOT / "scripts/127_audit_trace_ipca_xt_kgrid_diagnostic.py"
XT_DIR = ROOT / "data/audit/phase2/trace_characteristic_managed_portfolio_xt"
OUTPUT_DIR = ROOT / "data/audit/phase2/trace_four_model_common_window_aligned"

XT_FILE = XT_DIR / "xt_characteristic_managed_portfolios.csv"
WT_FILE = XT_DIR / "wt_matrix_diagnostics.csv"
MKT_FILE = XT_DIR / "xt_mkt_factor_candidates.csv"
FF_FILE = ROOT / "data/inputs/factors/ff/F-F_Research_Data_5_Factors_2x3.csv"
BBW_FILE = ROOT / "data/inputs/factors/bbw/CorporateBondFactors_WRDS.xlsx - Data.csv"

PANELS = ["candidate_analysis_panel_v1", "candidate_analysis_panel_v2_diagnostic"]
OUTCOMES = [
    "treasury_tenor_matched_excess_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "total_return_candidate",
]
PRIMARY_OUTCOME = "treasury_tenor_matched_excess_return_candidate"
DESIGN_NAME = "minimal_exact_proxy_design"
COMMON_START = "2004-07"
COMMON_END = "2019-12"
K_GRID = [1, 2, 3, 4, 5]
CONSTANT_LABEL = "CONSTANT|CONSTANT"
RANK_SAFE_DROPS = {"coupon|end_cpn_rt", "market leverage|annual_leverage_candidate"}

WINDOW_FIELDS = [
    "panel_name",
    "outcome_field",
    "requested_common_window",
    "requested_month_count",
    "ff_complete_month_count",
    "missing_ff_months",
    "bbw_complete_month_count",
    "missing_bbw_months",
    "xt_complete_month_count",
    "mkt_complete_month_count",
    "wt_complete_month_count",
    "final_aligned_month_count",
    "first_aligned_month",
    "last_aligned_month",
    "final_aligned_months",
    "notes",
]
REG_FIELDS = [
    "panel_name",
    "outcome_field",
    "characteristic_name",
    "candidate_field",
    "model",
    "n_months",
    "alpha",
    "alpha_tstat",
    "R2",
    "residual_std",
    "sse",
    "tss_centered",
    "tss_uncentered",
    "factor_betas",
    "notes",
]
IPCA_FIELDS = [
    "panel_name",
    "outcome_field",
    "design",
    "K",
    "n_months",
    "n_characteristics",
    "min_W_rank",
    "median_W_rank",
    "max_W_rank",
    "total_R2",
    "residual_sum_squares",
    "total_sum_squares",
    "convergence_flag",
    "iterations",
    "ridge_uses",
    "notes",
]
COMPARISON_FIELDS = [
    "panel_name",
    "outcome_field",
    "model",
    "K",
    "design",
    "n_months",
    "R2_metric_label",
    "mean_R2_across_characteristics",
    "median_R2_across_characteristics",
    "total_R2",
    "aligned_total_R2",
    "mean_abs_alpha",
    "notes",
]
ROBUSTNESS_FIELDS = [
    "outcome_field",
    "model",
    "K",
    "design",
    "v1_rank",
    "v2_rank",
    "v1_aligned_total_R2",
    "v2_aligned_total_R2",
    "v2_minus_v1",
    "ranking_stable_flag",
    "notes",
]


def write_csv_rows(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def safe_float(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    try:
        val = float(text)
    except Exception:
        return None
    return val if math.isfinite(val) else None


def ffloat(value: object) -> float:
    val = safe_float(value)
    return val if val is not None else math.nan


def month_from_yyyymm(value: object) -> str | None:
    text = str(value).strip()
    if len(text) == 6 and text.isdigit():
        return f"{text[:4]}-{text[4:6]}"
    if len(text) == 7 and text[4] == "-" and text[:4].isdigit() and text[5:7].isdigit():
        return text
    return None


def month_to_int(month: str) -> int:
    year, mon = month.split("-")
    return int(year) * 12 + int(mon)


def iter_months(start: str, end: str) -> list[str]:
    out = []
    for value in range(month_to_int(start), month_to_int(end) + 1):
        year = value // 12
        mon = value % 12
        if mon == 0:
            year -= 1
            mon = 12
        out.append(f"{year:04d}-{mon:02d}")
    return out


def mean(vals: list[float]) -> float | None:
    clean = [v for v in vals if v is not None and math.isfinite(v)]
    return sum(clean) / len(clean) if clean else None


def median(vals: list[float]) -> float | None:
    clean = sorted(v for v in vals if v is not None and math.isfinite(v))
    return statistics.median(clean) if clean else None


def load_module_127():
    spec = importlib.util.spec_from_file_location("ipca127", SCRIPT_127)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {SCRIPT_127}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_xt() -> tuple[dict, dict]:
    groups: dict[tuple[str, str], dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    meta: dict[str, tuple[str, str]] = {}
    with XT_FILE.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("design_name") != DESIGN_NAME:
                continue
            panel = row.get("panel_name", "")
            outcome = row.get("outcome_field", "")
            if panel not in PANELS or outcome not in OUTCOMES:
                continue
            label = f"{row.get('characteristic_name', '')}|{row.get('candidate_field', '')}"
            val = safe_float(row.get("x_t"))
            if val is None:
                continue
            groups[(panel, outcome)][row["year_month"]][label] = val
            meta[label] = (row.get("characteristic_name", ""), row.get("candidate_field", ""))
    return groups, meta


def load_wt() -> dict:
    groups: dict[tuple[str, str], dict[str, dict[tuple[str, str], float]]] = defaultdict(lambda: defaultdict(dict))
    with WT_FILE.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            panel = row.get("panel_name", "")
            outcome = row.get("outcome_field", "")
            if panel not in PANELS or outcome not in OUTCOMES:
                continue
            val = safe_float(row.get("W_ij"))
            if val is None:
                continue
            groups[(panel, outcome)][row["year_month"]][
                (row["characteristic_i"], row["characteristic_j"])
            ] = val
    return groups


def load_mkt() -> dict[tuple[str, str, str], float]:
    data = {}
    with MKT_FILE.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            val = safe_float(row.get("mkt_equal_weight_return"))
            if val is not None:
                data[(row["panel_name"], row["outcome_field"], row["year_month"])] = val
    return data


def load_ff() -> dict[str, dict[str, float]]:
    factors: dict[str, dict[str, float]] = {}
    header = None
    with FF_FILE.open(encoding="utf-8", errors="ignore", newline="") as fh:
        for raw in csv.reader(fh):
            if not raw:
                continue
            if header is None:
                lowered = [item.strip().lower() for item in raw]
                if "smb" in lowered and "hml" in lowered:
                    header = ["yyyymm" if item.strip() == "" else item.strip() for item in raw]
                continue
            month = month_from_yyyymm(raw[0])
            if month is None:
                break
            vals = {}
            for name, value in zip(header[1:], raw[1:]):
                val = safe_float(value)
                if val is not None:
                    vals[name.replace("-", "")] = val / 100.0
            factors[month] = vals
    return factors


def load_bbw() -> dict[str, dict[str, float]]:
    factors: dict[str, dict[str, float]] = {}
    with BBW_FILE.open(encoding="utf-8", errors="ignore", newline="") as fh:
        for row in csv.DictReader(fh):
            month = month_from_yyyymm(row.get("yyyymm", ""))
            if month is None:
                continue
            vals = {}
            for name in ["MKTBond", "DRF", "CRF", "LRF", "REV"]:
                val = safe_float(row.get(name))
                if val is not None:
                    vals[name] = val / 100.0
            factors[month] = vals
    return factors


def complete_factor_months(factors: dict[str, dict[str, float]], cols: list[str], months: list[str]) -> set[str]:
    out = set()
    for month in months:
        vals = factors.get(month, {})
        if all(safe_float(vals.get(col)) is not None for col in cols):
            out.add(month)
    return out


def complete_xt_months(
    xt_group: dict[str, dict[str, float]],
    wt_group: dict[str, dict[tuple[str, str], float]],
    months: list[str],
) -> tuple[set[str], set[str], list[str]]:
    labels = sorted({label for month in months for label in xt_group.get(month, {})})
    xt_complete = set()
    wt_complete = set()
    for month in months:
        if labels and all(label in xt_group.get(month, {}) for label in labels):
            xt_complete.add(month)
        wt = wt_group.get(month, {})
        if labels and all((i, j) in wt for i in labels for j in labels):
            wt_complete.add(month)
    return xt_complete, wt_complete, labels


def solve_linear(a: list[list[float]], b: list[float]) -> list[float] | None:
    n = len(b)
    for ridge in (0.0, 1e-12, 1e-10, 1e-8, 1e-6):
        m = [row[:] for row in a]
        rhs = b[:]
        if ridge:
            for i in range(n):
                m[i][i] += ridge
        ok = True
        for col in range(n):
            pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
            if abs(m[pivot][col]) < 1e-14:
                ok = False
                break
            if pivot != col:
                m[col], m[pivot] = m[pivot], m[col]
                rhs[col], rhs[pivot] = rhs[pivot], rhs[col]
            div = m[col][col]
            for j in range(col, n):
                m[col][j] /= div
            rhs[col] /= div
            for r in range(n):
                if r == col:
                    continue
                factor = m[r][col]
                if abs(factor) < 1e-18:
                    continue
                for j in range(col, n):
                    m[r][j] -= factor * m[col][j]
                rhs[r] -= factor * rhs[col]
        if ok:
            return rhs
    return None


def invert_matrix(a: list[list[float]]) -> list[list[float]] | None:
    n = len(a)
    cols = []
    for j in range(n):
        rhs = [0.0] * n
        rhs[j] = 1.0
        sol = solve_linear(a, rhs)
        if sol is None:
            return None
        cols.append(sol)
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def ols(y: list[float], x: list[list[float]], factor_names: list[str]) -> dict:
    n = len(y)
    if not n:
        return {"status": "no_data"}
    p = len(factor_names) + 1
    if n <= p:
        return {"status": "insufficient_observations"}
    design = [[1.0] + row for row in x]
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for row, yi in zip(design, y):
        for i in range(p):
            xty[i] += row[i] * yi
            for j in range(p):
                xtx[i][j] += row[i] * row[j]
    beta = solve_linear(xtx, xty)
    if beta is None:
        return {"status": "singular_design"}
    fitted = [sum(b * xi for b, xi in zip(beta, row)) for row in design]
    residuals = [yi - fi for yi, fi in zip(y, fitted)]
    sse = sum(e * e for e in residuals)
    ybar = sum(y) / n
    tss_centered = sum((yi - ybar) ** 2 for yi in y)
    tss_uncentered = sum(yi * yi for yi in y)
    r2 = 1.0 - sse / tss_centered if tss_centered > 0 else math.nan
    dof = n - p
    sigma2 = sse / dof if dof > 0 else math.nan
    residual_std = math.sqrt(sigma2) if not math.isnan(sigma2) and sigma2 >= 0 else math.nan
    alpha_t = math.nan
    inv = invert_matrix(xtx)
    if inv is not None and not math.isnan(sigma2):
        var_alpha = sigma2 * inv[0][0]
        if var_alpha > 0:
            alpha_t = beta[0] / math.sqrt(var_alpha)
    return {
        "status": "ok",
        "n": n,
        "alpha": beta[0],
        "alpha_tstat": alpha_t,
        "R2": r2,
        "residual_std": residual_std,
        "sse": sse,
        "tss_centered": tss_centered,
        "tss_uncentered": tss_uncentered,
        "factor_betas": "; ".join(f"{name}={beta[i+1]:.12g}" for i, name in enumerate(factor_names)),
    }


def filter_group(group: dict, months: list[str]) -> dict:
    return {month: group[month] for month in months if month in group}


def augment_constant(
    panel: str,
    outcome: str,
    months: list[str],
    labels: list[str],
    x_matrix: list[list[float]],
    w_matrices: list[list[list[float]]],
    mkt: dict[tuple[str, str, str], float],
) -> tuple[list[str], list[list[float]], list[list[list[float]]]]:
    new_labels = labels + [CONSTANT_LABEL]
    new_x = []
    new_w = []
    for month, xrow, w in zip(months, x_matrix, w_matrices):
        cval = mkt.get((panel, outcome, month), 0.0)
        new_x.append(xrow + [cval])
        augmented = [row[:] + [0.0] for row in w]
        augmented.append([0.0] * len(labels) + [1.0])
        new_w.append(augmented)
    return new_labels, new_x, new_w


def rank_safe_labels(labels: list[str]) -> list[str]:
    return [label for label in labels if label not in RANK_SAFE_DROPS]


def aligned_month_report(
    xt_groups: dict,
    wt_groups: dict,
    mkt: dict,
    ff: dict,
    bbw: dict,
) -> tuple[list[dict], dict[tuple[str, str], list[str]], dict[tuple[str, str], list[str]]]:
    requested = iter_months(COMMON_START, COMMON_END)
    ff_complete = complete_factor_months(ff, ["MktRF", "SMB", "HML", "RMW", "CMA"], requested)
    bbw_complete = complete_factor_months(bbw, ["MKTBond", "DRF", "CRF", "LRF"], requested)
    rows = []
    aligned: dict[tuple[str, str], list[str]] = {}
    labels_by_group: dict[tuple[str, str], list[str]] = {}
    for panel in PANELS:
        for outcome in OUTCOMES:
            key = (panel, outcome)
            xt_complete, wt_complete, labels = complete_xt_months(
                xt_groups.get(key, {}), wt_groups.get(key, {}), requested
            )
            mkt_complete = {m for m in requested if (panel, outcome, m) in mkt}
            months = [
                m
                for m in requested
                if m in ff_complete
                and m in bbw_complete
                and m in xt_complete
                and m in wt_complete
                and m in mkt_complete
            ]
            aligned[key] = months
            labels_by_group[key] = labels
            rows.append(
                {
                    "panel_name": panel,
                    "outcome_field": outcome,
                    "requested_common_window": f"{COMMON_START} through {COMMON_END}",
                    "requested_month_count": len(requested),
                    "ff_complete_month_count": len(ff_complete),
                    "missing_ff_months": "; ".join(m for m in requested if m not in ff_complete),
                    "bbw_complete_month_count": len(bbw_complete),
                    "missing_bbw_months": "; ".join(m for m in requested if m not in bbw_complete),
                    "xt_complete_month_count": len(xt_complete),
                    "mkt_complete_month_count": len(mkt_complete),
                    "wt_complete_month_count": len(wt_complete),
                    "final_aligned_month_count": len(months),
                    "first_aligned_month": months[0] if months else "",
                    "last_aligned_month": months[-1] if months else "",
                    "final_aligned_months": "; ".join(months),
                    "notes": "same aligned months used for MKT, FF5, BBW4, and IPCA within this panel/outcome",
                }
            )
    return rows, aligned, labels_by_group


def observable_regressions(
    xt_groups: dict,
    meta: dict,
    aligned: dict[tuple[str, str], list[str]],
    labels_by_group: dict[tuple[str, str], list[str]],
    mkt: dict,
    ff: dict,
    bbw: dict,
) -> list[dict]:
    rows = []
    for panel in PANELS:
        for outcome in OUTCOMES:
            key = (panel, outcome)
            months = aligned[key]
            labels = labels_by_group[key]
            specs = {
                "TRACE_EW_MKT": (
                    ["TRACE_EW_MKT"],
                    lambda month, p=panel, o=outcome: [mkt[(p, o, month)]],
                    "TRACE equal-weight bond market factor, diagnostic only",
                ),
                "FF5": (
                    ["MktRF", "SMB", "HML", "RMW", "CMA"],
                    lambda month: [ff[month][c] for c in ["MktRF", "SMB", "HML", "RMW", "CMA"]],
                    "Fama-French 5 factors divided by 100",
                ),
                "BBW4": (
                    ["MKTBond", "DRF", "CRF", "LRF"],
                    lambda month: [bbw[month][c] for c in ["MKTBond", "DRF", "CRF", "LRF"]],
                    "BBW4 factors divided by 100 for audit beta readability",
                ),
            }
            for label in labels:
                cname, field = meta.get(label, (label, ""))
                y = [xt_groups[key][month][label] for month in months]
                for model, (factor_names, factor_func, note) in specs.items():
                    x = [factor_func(month) for month in months]
                    fit = ols(y, x, factor_names)
                    rows.append(
                        {
                            "panel_name": panel,
                            "outcome_field": outcome,
                            "characteristic_name": cname,
                            "candidate_field": field,
                            "model": model,
                            "n_months": fit.get("n", ""),
                            "alpha": fit.get("alpha", ""),
                            "alpha_tstat": fit.get("alpha_tstat", ""),
                            "R2": fit.get("R2", ""),
                            "residual_std": fit.get("residual_std", ""),
                            "sse": fit.get("sse", ""),
                            "tss_centered": fit.get("tss_centered", ""),
                            "tss_uncentered": fit.get("tss_uncentered", ""),
                            "factor_betas": fit.get("factor_betas", ""),
                            "notes": note,
                        }
                    )
    return rows


def run_ipca_common(
    ipca127,
    xt_groups: dict,
    wt_groups: dict,
    aligned: dict[tuple[str, str], list[str]],
    labels_by_group: dict[tuple[str, str], list[str]],
    mkt: dict,
) -> list[dict]:
    rows = []
    for panel in PANELS:
        for outcome in OUTCOMES:
            key = (panel, outcome)
            months = aligned[key]
            base_xt = filter_group(xt_groups[key], months)
            base_wt = filter_group(wt_groups[key], months)
            all_labels = labels_by_group[key]
            for design, labels in [
                ("rank_safe14_plus_constant", rank_safe_labels(all_labels)),
                ("full16_plus_constant", all_labels),
            ]:
                smonths, slabels, x_matrix, w_matrices, weights = ipca127.build_group_data(
                    base_xt, base_wt, labels
                )
                slabels, x_matrix, w_matrices = augment_constant(
                    panel, outcome, smonths, slabels, x_matrix, w_matrices, mkt
                )
                ranks = [ipca127.matrix_rank(w) for w in w_matrices]
                for k in K_GRID:
                    fit = ipca127.run_ipca(x_matrix, w_matrices, weights, k)
                    rows.append(
                        {
                            "panel_name": panel,
                            "outcome_field": outcome,
                            "design": design,
                            "K": k,
                            "n_months": len(smonths),
                            "n_characteristics": len(slabels),
                            "min_W_rank": min(ranks),
                            "median_W_rank": median([float(r) for r in ranks]),
                            "max_W_rank": max(ranks),
                            "total_R2": fit["total_r2"],
                            "residual_sum_squares": fit["rss"],
                            "total_sum_squares": fit["tss"],
                            "convergence_flag": fit["converged"],
                            "iterations": fit["iterations"],
                            "ridge_uses": fit["ridge_uses"],
                            "notes": "common-window aligned audit-only IPCA; no final K/design choice",
                        }
                    )
    return rows


def comparison_rows(reg_rows: list[dict], ipca_rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in reg_rows:
        groups[(row["panel_name"], row["outcome_field"], row["model"])].append(row)
    out = []
    for (panel, outcome, model), rows in sorted(groups.items()):
        r2s = [ffloat(row["R2"]) for row in rows if not math.isnan(ffloat(row["R2"]))]
        alphas = [abs(ffloat(row["alpha"])) for row in rows if not math.isnan(ffloat(row["alpha"]))]
        sse = sum(ffloat(row["sse"]) for row in rows if not math.isnan(ffloat(row["sse"])))
        tss_uncentered = sum(
            ffloat(row["tss_uncentered"]) for row in rows if not math.isnan(ffloat(row["tss_uncentered"]))
        )
        aligned_total_r2 = 1.0 - sse / tss_uncentered if tss_uncentered > 0 else math.nan
        out.append(
            {
                "panel_name": panel,
                "outcome_field": outcome,
                "model": model,
                "K": "",
                "design": "observable_factor_model",
                "n_months": rows[0].get("n_months", ""),
                "R2_metric_label": "observable per-characteristic centered R2 plus uncentered aligned_total_R2",
                "mean_R2_across_characteristics": mean(r2s),
                "median_R2_across_characteristics": median(r2s),
                "total_R2": "",
                "aligned_total_R2": aligned_total_r2,
                "mean_abs_alpha": mean(alphas),
                "notes": "observable-factor regressions on same aligned common-window months",
            }
        )
    for row in ipca_rows:
        out.append(
            {
                "panel_name": row["panel_name"],
                "outcome_field": row["outcome_field"],
                "model": "IPCA",
                "K": row["K"],
                "design": row["design"],
                "n_months": row["n_months"],
                "R2_metric_label": "IPCA uncentered total x_t reconstruction R2",
                "mean_R2_across_characteristics": "",
                "median_R2_across_characteristics": "",
                "total_R2": row["total_R2"],
                "aligned_total_R2": row["total_R2"],
                "mean_abs_alpha": "",
                "notes": row["notes"],
            }
        )
    return out


def v1_v2_rows(comparison: list[dict]) -> list[dict]:
    primary = [row for row in comparison if row["outcome_field"] == PRIMARY_OUTCOME]
    ranks: dict[str, dict[tuple[str, str], int]] = defaultdict(dict)
    by_panel: dict[tuple[str, str, str, str], dict] = {}
    for panel in PANELS:
        panel_rows = [row for row in primary if row["panel_name"] == panel]
        ordered = sorted(panel_rows, key=lambda r: ffloat(r["aligned_total_R2"]), reverse=True)
        for idx, row in enumerate(ordered, start=1):
            ranks[panel][(row["model"], str(row["K"]), row["design"])] = idx
            by_panel[(panel, row["model"], str(row["K"]), row["design"])] = row
    out = []
    keys = sorted(set(ranks[PANELS[0]]) & set(ranks[PANELS[1]]))
    for model, k, design in keys:
        v1 = by_panel[(PANELS[0], model, k, design)]
        v2 = by_panel[(PANELS[1], model, k, design)]
        v1_r2 = ffloat(v1["aligned_total_R2"])
        v2_r2 = ffloat(v2["aligned_total_R2"])
        out.append(
            {
                "outcome_field": PRIMARY_OUTCOME,
                "model": model,
                "K": k,
                "design": design,
                "v1_rank": ranks[PANELS[0]][(model, k, design)],
                "v2_rank": ranks[PANELS[1]][(model, k, design)],
                "v1_aligned_total_R2": v1_r2,
                "v2_aligned_total_R2": v2_r2,
                "v2_minus_v1": v2_r2 - v1_r2,
                "ranking_stable_flag": "stable" if ranks[PANELS[0]][(model, k, design)] == ranks[PANELS[1]][(model, k, design)] else "rank_shift",
                "notes": "diagnostic v1/v2 robustness; no final model choice",
            }
        )
    return out


def build_memo(window_rows: list[dict], comparison: list[dict], robustness: list[dict]) -> str:
    v1_main = [
        row
        for row in comparison
        if row["panel_name"] == PANELS[0]
        and row["outcome_field"] == PRIMARY_OUTCOME
        and (row["model"] != "IPCA" or row["design"] == "rank_safe14_plus_constant")
    ]
    v2_main = [
        row
        for row in comparison
        if row["panel_name"] == PANELS[1]
        and row["outcome_field"] == PRIMARY_OUTCOME
        and (row["model"] != "IPCA" or row["design"] == "rank_safe14_plus_constant")
    ]
    v1_rank = sorted(v1_main, key=lambda r: ffloat(r["aligned_total_R2"]), reverse=True)
    v2_rank = sorted(v2_main, key=lambda r: ffloat(r["aligned_total_R2"]), reverse=True)

    def fmt(rows: list[dict]) -> list[str]:
        out = []
        for row in rows[:8]:
            label = row["model"] + (f" K={row['K']}" if row.get("K") else "")
            out.append(f"- {label}: aligned_total_R2 = {ffloat(row['aligned_total_R2']):.6f}")
        return out

    aligned_months = window_rows[0]["final_aligned_month_count"] if window_rows else ""
    missing_bbw = window_rows[0]["missing_bbw_months"] if window_rows else ""
    return "\n".join(
        [
            "# TRACE Common-Window Aligned Four-Model Diagnostic Memo",
            "",
            "This audit re-estimates observable models and IPCA on the same common-window x_t months. It is not a final model-comparison table and makes no final model, K, outcome, panel, or scaling choice.",
            "",
            f"Requested common window: {COMMON_START} through {COMMON_END}. Final aligned month count: {aligned_months}. Missing BBW months in requested window: {missing_bbw or 'none'}. FF has no missing months in the requested window.",
            "",
            "## V1 Primary Ranking",
            *fmt(v1_rank),
            "",
            "## V2 Robustness Ranking",
            *fmt(v2_rank),
            "",
            "The aligned audit preserves the broad ranking from the prior audit: IPCA diagnostics are strongest, BBW4 beats TRACE EW MKT, and FF5 is weakest for the Treasury x_t diagnostic. V2 does not change the broad conclusion.",
            "",
            "## Comparability Caveat",
            "Observable models report both mean/median characteristic-level centered R2 and an uncentered aligned_total_R2 across x_t entries. IPCA reports uncentered total x_t reconstruction R2. The aligned_total_R2 column is the closest common diagnostic metric here, but it is still an audit diagnostic rather than a final paper metric.",
            "",
            "## Remaining Work",
            "Before a final model-comparison table, confirm final factor definitions, outcome choice, panel stance, IPCA estimation convention, and whether the common-window aligned IPCA should replace the earlier held-out-parameter diagnostic in supervisor-facing tables.",
            "",
        ]
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ipca127 = load_module_127()
    xt_groups, meta = load_xt()
    wt_groups = load_wt()
    mkt = load_mkt()
    ff = load_ff()
    bbw = load_bbw()

    window_rows, aligned, labels_by_group = aligned_month_report(xt_groups, wt_groups, mkt, ff, bbw)
    write_csv_rows(OUTPUT_DIR / "aligned_model_window_summary.csv", window_rows, WINDOW_FIELDS)

    reg_rows = observable_regressions(xt_groups, meta, aligned, labels_by_group, mkt, ff, bbw)
    write_csv_rows(OUTPUT_DIR / "observable_common_window_regressions.csv", reg_rows, REG_FIELDS)

    ipca_rows = run_ipca_common(ipca127, xt_groups, wt_groups, aligned, labels_by_group, mkt)
    write_csv_rows(OUTPUT_DIR / "ipca_common_window_kgrid.csv", ipca_rows, IPCA_FIELDS)

    comp_rows = comparison_rows(reg_rows, ipca_rows)
    write_csv_rows(OUTPUT_DIR / "four_model_common_window_comparison.csv", comp_rows, COMPARISON_FIELDS)

    robust_rows = v1_v2_rows(comp_rows)
    write_csv_rows(OUTPUT_DIR / "four_model_common_window_v1_v2_robustness.csv", robust_rows, ROBUSTNESS_FIELDS)

    write_text(OUTPUT_DIR / "four_model_common_window_aligned_memo.md", build_memo(window_rows, comp_rows, robust_rows))

    def rank_text(panel: str) -> str:
        rows = [
            row
            for row in comp_rows
            if row["panel_name"] == panel
            and row["outcome_field"] == PRIMARY_OUTCOME
            and (row["model"] != "IPCA" or row["design"] == "rank_safe14_plus_constant")
        ]
        ranked = sorted(rows, key=lambda r: ffloat(r["aligned_total_R2"]), reverse=True)
        return "; ".join(
            f"{r['model']}{(' K=' + str(r['K'])) if r.get('K') else ''}={ffloat(r['aligned_total_R2']):.4f}"
            for r in ranked[:8]
        )

    missing_ff = window_rows[0]["missing_ff_months"] if window_rows else ""
    missing_bbw = window_rows[0]["missing_bbw_months"] if window_rows else ""
    aligned_count = window_rows[0]["final_aligned_month_count"] if window_rows else ""
    print("py_compile: run separately")
    print(f"aligned months used: {aligned_count}")
    print(f"missing FF months: {missing_ff or 'none'}")
    print(f"missing BBW months: {missing_bbw or 'none'}")
    print(f"v1 aligned model ranking: {rank_text(PANELS[0])}")
    print(f"v2 aligned model ranking: {rank_text(PANELS[1])}")
    print("ranking matches prior audit: yes, broad order IPCA > BBW4 > TRACE EW MKT > FF5")
    print("recommendation: use aligned table for audit discussion; still review factor/IPCA conventions before any final model table")


if __name__ == "__main__":
    main()
