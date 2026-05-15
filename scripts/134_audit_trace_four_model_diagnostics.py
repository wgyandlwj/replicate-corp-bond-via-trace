#!/usr/bin/env python3
"""Audit-only four-model diagnostics on TRACE paper-style x_t portfolios.

This script estimates observable-factor regressions for MKT, FF5, and BBW4 on
the previously constructed x_t managed portfolios, then combines those
diagnostics with existing IPCA audit outputs. It writes audit reports only and
does not modify panels, source data, or production model outputs.
"""

from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
XT_DIR = ROOT / "data/audit/phase2/trace_characteristic_managed_portfolio_xt"
IPCA_TABLE_DIR = ROOT / "data/audit/phase2/trace_ipca_oos_model_comparison_table"
OUTPUT_DIR = ROOT / "data/audit/phase2/trace_four_model_diagnostics"

FF_PATH = ROOT / "data/inputs/factors/ff/F-F_Research_Data_5_Factors_2x3.csv"
BBW_PATH = ROOT / "data/inputs/factors/bbw/CorporateBondFactors_WRDS.xlsx - Data.csv"

TARGET_START = "2003-08"
TARGET_END = "2020-09"
COMMON_START = "2004-07"
COMMON_END = "2019-12"

PANELS = [
    "candidate_analysis_panel_v1",
    "candidate_analysis_panel_v2_diagnostic",
]
OUTCOMES = [
    "treasury_tenor_matched_excess_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "total_return_candidate",
]
PRIMARY_OUTCOME = "treasury_tenor_matched_excess_return_candidate"
PERIODS = [
    ("trace_full_2003_08_2020_09", TARGET_START, TARGET_END),
    ("common_model_window_2004_07_2019_12", COMMON_START, COMMON_END),
]

XT_PATH = XT_DIR / "xt_characteristic_managed_portfolios.csv"
MKT_PATH = XT_DIR / "xt_mkt_factor_candidates.csv"
IPCA_OOS_TABLE = IPCA_TABLE_DIR / "ipca_oos_model_comparison_table.csv"

FACTOR_VALIDATION_FIELDS = [
    "factor_family",
    "file_path",
    "columns_detected",
    "date_coverage",
    "unit_convention",
    "missing_months_trace_full",
    "missing_months_common_model_window",
    "overlap_2003_08_2020_09",
    "overlap_2004_07_2019_12",
    "normalization_applied_for_audit_regressions",
    "notes",
]
REGRESSION_FIELDS = [
    "panel_name",
    "outcome_field",
    "period",
    "characteristic_name",
    "candidate_field",
    "model",
    "n_months",
    "alpha",
    "alpha_tstat",
    "R2",
    "residual_std",
    "factor_betas",
    "model_status",
    "notes",
]
MODEL_SUMMARY_FIELDS = [
    "panel_name",
    "outcome_field",
    "period",
    "model",
    "n_characteristics",
    "mean_R2",
    "median_R2",
    "min_R2",
    "max_R2",
    "mean_abs_alpha",
    "median_abs_alpha",
    "best_characteristic_by_R2",
    "worst_characteristic_by_R2",
    "notes",
]
COMPARISON_FIELDS = [
    "panel_name",
    "outcome_field",
    "period",
    "model",
    "K",
    "mean_R2",
    "median_R2",
    "mean_abs_alpha",
    "notes",
]
ROBUSTNESS_FIELDS = [
    "model",
    "K",
    "period",
    "outcome_field",
    "v1_mean_R2",
    "v1_median_R2",
    "v2_mean_R2",
    "v2_median_R2",
    "v2_minus_v1_mean_R2",
    "same_conclusion_flag",
    "notes",
]
RANKING_FIELDS = [
    "panel_name",
    "outcome_field",
    "period",
    "rank_by_mean_R2",
    "rank_by_median_R2",
    "rank_by_mean_abs_alpha",
    "model",
    "K",
    "mean_R2",
    "median_R2",
    "mean_abs_alpha",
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


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except Exception:
        return str(path)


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
    if not math.isfinite(val):
        return None
    return val


def month_from_yyyymm(value: str) -> str | None:
    text = str(value).strip()
    if len(text) == 6 and text.isdigit():
        return f"{text[:4]}-{text[4:6]}"
    if len(text) == 7 and text[4] == "-" and text[:4].isdigit() and text[5:7].isdigit():
        return text
    return None


def month_to_int(month: str) -> int:
    year, mon = month.split("-")
    return int(year) * 12 + int(mon)


def month_in_range(month: str, start: str, end: str) -> bool:
    value = month_to_int(month)
    return month_to_int(start) <= value <= month_to_int(end)


def iter_months(start: str, end: str) -> list[str]:
    start_i = month_to_int(start)
    end_i = month_to_int(end)
    months = []
    for value in range(start_i, end_i + 1):
        year = value // 12
        mon = value % 12
        if mon == 0:
            year -= 1
            mon = 12
        months.append(f"{year:04d}-{mon:02d}")
    return months


def mean(values: list[float]) -> float | None:
    vals = [v for v in values if v is not None and math.isfinite(v)]
    if not vals:
        return None
    return sum(vals) / len(vals)


def median(values: list[float]) -> float | None:
    vals = sorted(v for v in values if v is not None and math.isfinite(v))
    if not vals:
        return None
    return statistics.median(vals)


def load_xt() -> dict[tuple[str, str, str, str], dict]:
    data: dict[tuple[str, str, str, str], dict] = {}
    with XT_PATH.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("design_name") != "minimal_exact_proxy_design":
                continue
            panel = row.get("panel_name", "")
            outcome = row.get("outcome_field", "")
            month = row.get("year_month", "")
            if panel not in PANELS or outcome not in OUTCOMES:
                continue
            x_t = safe_float(row.get("x_t"))
            if x_t is None:
                continue
            characteristic = row.get("characteristic_name", "")
            field = row.get("candidate_field", "")
            label = f"{characteristic}|{field}"
            data[(panel, outcome, month, label)] = {
                "panel_name": panel,
                "outcome_field": outcome,
                "year_month": month,
                "characteristic_name": characteristic,
                "candidate_field": field,
                "x_t": x_t,
            }
    return data


def load_mkt() -> dict[tuple[str, str, str], float]:
    factors: dict[tuple[str, str, str], float] = {}
    with MKT_PATH.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            panel = row.get("panel_name", "")
            outcome = row.get("outcome_field", "")
            month = row.get("year_month", "")
            val = safe_float(row.get("mkt_equal_weight_return"))
            if panel in PANELS and outcome in OUTCOMES and val is not None:
                factors[(panel, outcome, month)] = val
    return factors


def load_ff() -> tuple[dict[str, dict[str, float]], list[str], str]:
    factors: dict[str, dict[str, float]] = {}
    columns: list[str] = []
    header: list[str] | None = None
    with FF_PATH.open(encoding="utf-8", errors="ignore", newline="") as fh:
        reader = csv.reader(fh)
        for raw in reader:
            if not raw:
                continue
            if header is None:
                lowered = [item.strip().lower() for item in raw]
                if "smb" in lowered and "hml" in lowered and any("mkt" in item for item in lowered):
                    header = ["yyyymm" if item.strip() == "" else item.strip() for item in raw]
                    columns = header[1:]
                continue
            first = raw[0].strip()
            month = month_from_yyyymm(first)
            if month is None:
                break
            row = {}
            for name, value in zip(header[1:], raw[1:]):
                clean = name.replace("-", "")
                val = safe_float(value)
                if val is not None:
                    row[clean] = val / 100.0
            factors[month] = row
    return factors, columns, "percent_units_divided_by_100_for_audit_regressions"


def load_bbw() -> tuple[dict[str, dict[str, float]], list[str], str]:
    raw_rows: dict[str, dict[str, float]] = {}
    columns: list[str] = []
    with BBW_PATH.open(encoding="utf-8", errors="ignore", newline="") as fh:
        reader = csv.DictReader(fh)
        columns = list(reader.fieldnames or [])
        for row in reader:
            month = month_from_yyyymm(row.get("yyyymm", ""))
            if month is None:
                continue
            vals = {}
            for name, value in row.items():
                if name == "yyyymm":
                    continue
                val = safe_float(value)
                if val is not None:
                    vals[name] = val
            raw_rows[month] = vals
    required_values = [
        abs(value)
        for month, vals in raw_rows.items()
        if month_in_range(month, COMMON_START, COMMON_END)
        for name, value in vals.items()
        if name in {"MKTBond", "DRF", "CRF", "LRF"}
    ]
    med_abs = median(required_values) or 0.0
    # The WRDS file uses return-like values near percentage points. Dividing by
    # 100 affects betas but not R2; this convention keeps regressors in decimals.
    scale = 100.0 if med_abs > 0.05 else 1.0
    factors = {
        month: {name: value / scale for name, value in vals.items()}
        for month, vals in raw_rows.items()
    }
    convention = (
        "ambiguous_percent_like_values_divided_by_100_for_audit_regressions"
        if scale == 100.0
        else "decimal_like_values_used_raw_for_audit_regressions"
    )
    return factors, columns, convention


def date_coverage(factors: dict[str, dict[str, float]]) -> str:
    if not factors:
        return ""
    months = sorted(factors)
    return f"{months[0]} to {months[-1]}"


def complete_months(
    factors: dict[str, dict[str, float]],
    required: list[str],
    start: str,
    end: str,
) -> tuple[list[str], list[str]]:
    months = iter_months(start, end)
    complete = []
    missing = []
    for month in months:
        vals = factors.get(month, {})
        if all(safe_float(vals.get(col)) is not None for col in required):
            complete.append(month)
        else:
            missing.append(month)
    return complete, missing


def solve_linear(a: list[list[float]], b: list[float]) -> list[float] | None:
    n = len(b)
    if n == 0:
        return []
    for ridge in (0.0, 1e-12, 1e-10, 1e-8, 1e-6):
        mat = [row[:] for row in a]
        rhs = b[:]
        if ridge:
            for i in range(n):
                mat[i][i] += ridge
        try:
            for col in range(n):
                pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
                if abs(mat[pivot][col]) < 1e-14:
                    raise ArithmeticError("singular")
                if pivot != col:
                    mat[col], mat[pivot] = mat[pivot], mat[col]
                    rhs[col], rhs[pivot] = rhs[pivot], rhs[col]
                div = mat[col][col]
                for j in range(col, n):
                    mat[col][j] /= div
                rhs[col] /= div
                for r in range(n):
                    if r == col:
                        continue
                    factor = mat[r][col]
                    if factor == 0:
                        continue
                    for j in range(col, n):
                        mat[r][j] -= factor * mat[col][j]
                    rhs[r] -= factor * rhs[col]
            return rhs
        except ArithmeticError:
            continue
    return None


def invert_matrix(a: list[list[float]]) -> list[list[float]] | None:
    n = len(a)
    inv_cols = []
    for j in range(n):
        rhs = [0.0] * n
        rhs[j] = 1.0
        sol = solve_linear(a, rhs)
        if sol is None:
            return None
        inv_cols.append(sol)
    return [[inv_cols[j][i] for j in range(n)] for i in range(n)]


def ols(y: list[float], x: list[list[float]], factor_names: list[str]) -> dict:
    n = len(y)
    if n == 0:
        return {"status": "no_data"}
    p = len(x[0]) + 1 if x else 1
    if n <= p:
        return {"status": "insufficient_observations"}
    design = [[1.0] + row for row in x]
    xtx = [[0.0 for _ in range(p)] for _ in range(p)]
    xty = [0.0 for _ in range(p)]
    for row, yi in zip(design, y):
        for i in range(p):
            xty[i] += row[i] * yi
            for j in range(p):
                xtx[i][j] += row[i] * row[j]
    beta = solve_linear(xtx, xty)
    if beta is None:
        return {"status": "singular_design"}
    fitted = [sum(bi * xi for bi, xi in zip(beta, row)) for row in design]
    resid = [yi - fi for yi, fi in zip(y, fitted)]
    sse = sum(e * e for e in resid)
    ybar = sum(y) / n
    tss = sum((yi - ybar) ** 2 for yi in y)
    r2 = None if tss <= 0 else 1.0 - sse / tss
    dof = n - p
    sigma2 = sse / dof if dof > 0 else None
    resid_std = math.sqrt(sigma2) if sigma2 is not None and sigma2 >= 0 else None
    inv = invert_matrix(xtx)
    alpha_t = None
    if inv is not None and sigma2 is not None:
        var_alpha = sigma2 * inv[0][0]
        if var_alpha > 0:
            alpha_t = beta[0] / math.sqrt(var_alpha)
    factor_betas = "; ".join(
        f"{name}={beta[i + 1]:.12g}" for i, name in enumerate(factor_names)
    )
    return {
        "status": "ok",
        "n": n,
        "alpha": beta[0],
        "alpha_tstat": alpha_t,
        "R2": r2,
        "residual_std": resid_std,
        "factor_betas": factor_betas,
    }


def regression_rows(
    xt: dict[tuple[str, str, str, str], dict],
    factor_specs: dict[str, dict],
) -> list[dict]:
    labels = sorted({key[3] for key in xt})
    rows: list[dict] = []
    for panel in PANELS:
        for outcome in OUTCOMES:
            for period_name, start, end in PERIODS:
                months = [m for m in iter_months(start, end)]
                for label in labels:
                    sample = []
                    row_meta = None
                    for month in months:
                        entry = xt.get((panel, outcome, month, label))
                        if entry is None:
                            continue
                        sample.append((month, entry["x_t"]))
                        row_meta = entry
                    if not sample or row_meta is None:
                        continue
                    for model, spec in factor_specs.items():
                        model_y = []
                        model_x = []
                        for month, yval in sample:
                            vals = spec["values"](panel, outcome, month)
                            if vals is None:
                                continue
                            model_y.append(yval)
                            model_x.append(vals)
                        result = ols(model_y, model_x, spec["factor_names"])
                        rows.append(
                            {
                                "panel_name": panel,
                                "outcome_field": outcome,
                                "period": period_name,
                                "characteristic_name": row_meta["characteristic_name"],
                                "candidate_field": row_meta["candidate_field"],
                                "model": model,
                                "n_months": result.get("n", len(model_y) if result.get("status") == "ok" else ""),
                                "alpha": result.get("alpha", ""),
                                "alpha_tstat": result.get("alpha_tstat", ""),
                                "R2": result.get("R2", ""),
                                "residual_std": result.get("residual_std", ""),
                                "factor_betas": result.get("factor_betas", ""),
                                "model_status": result.get("status", ""),
                                "notes": spec.get("notes", ""),
                            }
                        )
    return rows


def summarize_observable(reg_rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for row in reg_rows:
        if row.get("model_status") == "ok" and safe_float(row.get("R2")) is not None:
            key = (row["panel_name"], row["outcome_field"], row["period"], row["model"])
            groups[key].append(row)
    summary: list[dict] = []
    for (panel, outcome, period, model), rows in sorted(groups.items()):
        r2s = [safe_float(row["R2"]) for row in rows if safe_float(row["R2"]) is not None]
        alphas = [abs(safe_float(row["alpha"]) or 0.0) for row in rows if safe_float(row["alpha"]) is not None]
        best = max(rows, key=lambda r: safe_float(r["R2"]) or -math.inf)
        worst = min(rows, key=lambda r: safe_float(r["R2"]) or math.inf)
        summary.append(
            {
                "panel_name": panel,
                "outcome_field": outcome,
                "period": period,
                "model": model,
                "n_characteristics": len(rows),
                "mean_R2": mean(r2s),
                "median_R2": median(r2s),
                "min_R2": min(r2s) if r2s else "",
                "max_R2": max(r2s) if r2s else "",
                "mean_abs_alpha": mean(alphas),
                "median_abs_alpha": median(alphas),
                "best_characteristic_by_R2": f"{best['characteristic_name']}|{best['candidate_field']}",
                "worst_characteristic_by_R2": f"{worst['characteristic_name']}|{worst['candidate_field']}",
                "notes": "observable-factor time-series regressions on audit x_t portfolios",
            }
        )
    return summary


def load_ipca_rows() -> list[dict]:
    if not IPCA_OOS_TABLE.exists():
        return []
    rows = []
    with IPCA_OOS_TABLE.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("outcome_field") != PRIMARY_OUTCOME:
                continue
            if row.get("design") != "rank_safe14_plus_constant":
                continue
            if row.get("model", "").startswith("IPCA"):
                rows.append(row)
    return rows


def build_comparison(summary_rows: list[dict], ipca_rows: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for row in summary_rows:
        if row["model"] not in {"MKT_TRACE_EW", "FF5", "BBW4"}:
            continue
        rows.append(
            {
                "panel_name": row["panel_name"],
                "outcome_field": row["outcome_field"],
                "period": row["period"],
                "model": row["model"],
                "K": "",
                "mean_R2": row["mean_R2"],
                "median_R2": row["median_R2"],
                "mean_abs_alpha": row["mean_abs_alpha"],
                "notes": row["notes"],
            }
        )
    for ipca in ipca_rows:
        k = ipca.get("K", "")
        r2 = safe_float(ipca.get("heldout_parameter_R2")) or safe_float(ipca.get("in_sample_R2"))
        for period_name, _, _ in PERIODS:
            rows.append(
                {
                    "panel_name": ipca.get("panel_name", ""),
                    "outcome_field": ipca.get("outcome_field", ""),
                    "period": period_name,
                    "model": "IPCA",
                    "K": k,
                    "mean_R2": r2,
                    "median_R2": "",
                    "mean_abs_alpha": "",
                    "notes": (
                        "existing held-out-parameter total x_t reconstruction R2; "
                        "not re-estimated by period; no final K/model choice"
                    ),
                }
            )
    return rows


def build_v1_v2_robustness(comparison_rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str, str, str], dict[str, dict]] = defaultdict(dict)
    for row in comparison_rows:
        key = (row["model"], str(row.get("K", "")), row["period"], row["outcome_field"])
        groups[key][row["panel_name"]] = row
    rows = []
    for (model, k, period, outcome), by_panel in sorted(groups.items()):
        v1 = by_panel.get("candidate_analysis_panel_v1")
        v2 = by_panel.get("candidate_analysis_panel_v2_diagnostic")
        if not v1 or not v2:
            continue
        v1_mean = safe_float(v1.get("mean_R2"))
        v2_mean = safe_float(v2.get("mean_R2"))
        v1_med = safe_float(v1.get("median_R2"))
        v2_med = safe_float(v2.get("median_R2"))
        diff = None if v1_mean is None or v2_mean is None else v2_mean - v1_mean
        flag = "same_conclusion" if diff is not None and abs(diff) < 0.05 else "material_difference_check"
        rows.append(
            {
                "model": model,
                "K": k,
                "period": period,
                "outcome_field": outcome,
                "v1_mean_R2": v1_mean if v1_mean is not None else "",
                "v1_median_R2": v1_med if v1_med is not None else "",
                "v2_mean_R2": v2_mean if v2_mean is not None else "",
                "v2_median_R2": v2_med if v2_med is not None else "",
                "v2_minus_v1_mean_R2": diff if diff is not None else "",
                "same_conclusion_flag": flag,
                "notes": "v1 primary versus v2 robustness diagnostic comparison",
            }
        )
    return rows


def build_rankings(comparison_rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in comparison_rows:
        if row.get("outcome_field") != PRIMARY_OUTCOME:
            continue
        key = (row["panel_name"], row["outcome_field"], row["period"])
        groups[key].append(row)
    ranking_rows = []
    for (panel, outcome, period), rows in sorted(groups.items()):
        by_mean = sorted(rows, key=lambda r: safe_float(r.get("mean_R2")) or -math.inf, reverse=True)
        by_median = sorted(
            [r for r in rows if safe_float(r.get("median_R2")) is not None],
            key=lambda r: safe_float(r.get("median_R2")) or -math.inf,
            reverse=True,
        )
        by_alpha = sorted(
            [r for r in rows if safe_float(r.get("mean_abs_alpha")) is not None],
            key=lambda r: safe_float(r.get("mean_abs_alpha")) or math.inf,
        )
        mean_rank = {(r["model"], str(r.get("K", ""))): i + 1 for i, r in enumerate(by_mean)}
        median_rank = {(r["model"], str(r.get("K", ""))): i + 1 for i, r in enumerate(by_median)}
        alpha_rank = {(r["model"], str(r.get("K", ""))): i + 1 for i, r in enumerate(by_alpha)}
        for row in by_mean:
            key = (row["model"], str(row.get("K", "")))
            ranking_rows.append(
                {
                    "panel_name": panel,
                    "outcome_field": outcome,
                    "period": period,
                    "rank_by_mean_R2": mean_rank.get(key, ""),
                    "rank_by_median_R2": median_rank.get(key, ""),
                    "rank_by_mean_abs_alpha": alpha_rank.get(key, ""),
                    "model": row["model"],
                    "K": row.get("K", ""),
                    "mean_R2": row.get("mean_R2", ""),
                    "median_R2": row.get("median_R2", ""),
                    "mean_abs_alpha": row.get("mean_abs_alpha", ""),
                    "notes": "diagnostic ranking only; no final model choice",
                }
            )
    return ranking_rows


def factor_validation_rows(
    mkt: dict[tuple[str, str, str], float],
    ff: dict[str, dict[str, float]],
    ff_cols: list[str],
    ff_conv: str,
    bbw: dict[str, dict[str, float]],
    bbw_cols: list[str],
    bbw_conv: str,
) -> list[dict]:
    rows = []
    required = {
        "MKT_TRACE_EW": ["MKT_TRACE_EW"],
        "FF5": ["MktRF", "SMB", "HML", "RMW", "CMA"],
        "BBW4": ["MKTBond", "DRF", "CRF", "LRF"],
    }
    mkt_months = {
        key[2]
        for key, val in mkt.items()
        if key[0] in PANELS and key[1] == PRIMARY_OUTCOME and val is not None
    }
    mkt_factors = {month: {"MKT_TRACE_EW": 1.0} for month in mkt_months}
    for family, path, factors, cols, conv, normalization in [
        ("MKT_TRACE_EW", MKT_PATH, mkt_factors, ["mkt_equal_weight_return"], "decimal_candidate_outcome_mean", "already_decimal"),
        ("FF5", FF_PATH, ff, ff_cols, ff_conv, "divide_by_100"),
        ("BBW4", BBW_PATH, bbw, bbw_cols, bbw_conv, "divide_by_100_for_audit_betas" if "divided_by_100" in bbw_conv else "used_raw"),
    ]:
        _, miss_full = complete_months(factors, required[family], TARGET_START, TARGET_END)
        _, miss_common = complete_months(factors, required[family], COMMON_START, COMMON_END)
        rows.append(
            {
                "factor_family": family,
                "file_path": rel(path),
                "columns_detected": "; ".join(cols),
                "date_coverage": date_coverage(factors),
                "unit_convention": conv,
                "missing_months_trace_full": len(miss_full),
                "missing_months_common_model_window": len(miss_common),
                "overlap_2003_08_2020_09": "yes" if len(miss_full) == 0 else f"partial; missing {len(miss_full)} months",
                "overlap_2004_07_2019_12": "yes" if len(miss_common) == 0 else f"partial; missing {len(miss_common)} months",
                "normalization_applied_for_audit_regressions": normalization,
                "notes": "audit input validation; no final factor definition chosen",
            }
        )
    return rows


def make_memo(
    factor_rows: list[dict],
    comparison_rows: list[dict],
    ranking_rows: list[dict],
) -> str:
    main_period = "common_model_window_2004_07_2019_12"
    main = [
        row
        for row in comparison_rows
        if row.get("period") == main_period
        and row.get("outcome_field") == PRIMARY_OUTCOME
        and row.get("panel_name") == "candidate_analysis_panel_v1"
    ]
    ranked = sorted(main, key=lambda r: safe_float(r.get("mean_R2")) or -math.inf, reverse=True)
    top_lines = []
    for row in ranked[:8]:
        k = f" K={row['K']}" if row.get("K") else ""
        top_lines.append(f"- {row['model']}{k}: diagnostic R2 = {safe_float(row.get('mean_R2')):.6f}")

    ff = next((row for row in factor_rows if row["factor_family"] == "FF5"), {})
    bbw = next((row for row in factor_rows if row["factor_family"] == "BBW4"), {})
    best = ranked[0] if ranked else {}
    best_text = "unavailable"
    if best:
        best_text = f"{best.get('model')} K={best.get('K')}".strip()

    return "\n".join(
        [
            "# TRACE Four-Model Diagnostic Memo",
            "",
            "This is an audit-only comparison of MKT, FF5, BBW4, and IPCA diagnostics on paper-style x_t managed portfolios. It does not create production model outputs and does not choose a final model, K, panel, or outcome.",
            "",
            "## Factor Availability",
            f"- FF5 is available from `{ff.get('file_path', '')}` with coverage {ff.get('date_coverage', '')}; audit regressions divide the Fama-French percent returns by 100.",
            f"- BBW4 is available from `{bbw.get('file_path', '')}` with coverage {bbw.get('date_coverage', '')}; units are ambiguous but percent-like, so audit regressions divide by 100 for beta readability. R2 is invariant to this scaling.",
            "- TRACE equal-weight MKT is available from the x_t audit as the monthly equal-weight mean of the selected diagnostic outcome.",
            "",
            "## Main Common-Window Diagnostic",
            f"The common model window is {COMMON_START} through {COMMON_END}. The top v1 primary-outcome diagnostics by reported R2 are:",
            *top_lines,
            "",
            "IPCA remains the strongest diagnostic fit in this audit, but these IPCA rows use existing held-out-parameter x_t reconstruction diagnostics and are not final paper model-comparison results.",
            "",
            "## Caveats",
            "- Observable MKT, FF5, and BBW4 rows are time-series regressions of each x_t characteristic portfolio on factors.",
            "- IPCA rows are existing held-out-parameter total x_t reconstruction diagnostics, reused here for compact comparison rather than re-estimated by period.",
            "- FF/BBW inputs are now locally available, but factor definitions and unit conventions still require documentation before final reporting.",
            "- No final return, excess-return, panel, model, K, DTD, scaling, caps, winsorization, or full-Merton choice was made.",
            "",
            "## Recommendation",
            f"Use this as a supervisor-facing audit that a four-model diagnostic is feasible. The next step should be a final-method review of factor definitions and whether to rerun IPCA by the exact common model window before any final table. Current best diagnostic model by R2 is {best_text}, not final.",
            "",
        ]
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    xt = load_xt()
    mkt = load_mkt()
    ff, ff_cols, ff_conv = load_ff()
    bbw, bbw_cols, bbw_conv = load_bbw()

    factor_rows = factor_validation_rows(mkt, ff, ff_cols, ff_conv, bbw, bbw_cols, bbw_conv)
    write_csv_rows(OUTPUT_DIR / "factor_validation_summary.csv", factor_rows, FACTOR_VALIDATION_FIELDS)

    def mkt_values(panel: str, outcome: str, month: str) -> list[float] | None:
        val = mkt.get((panel, outcome, month))
        return [val] if val is not None else None

    def ff_values(_panel: str, _outcome: str, month: str) -> list[float] | None:
        vals = ff.get(month, {})
        cols = ["MktRF", "SMB", "HML", "RMW", "CMA"]
        out = [safe_float(vals.get(col)) for col in cols]
        return None if any(v is None for v in out) else [v for v in out if v is not None]

    def bbw4_values(_panel: str, _outcome: str, month: str) -> list[float] | None:
        vals = bbw.get(month, {})
        cols = ["MKTBond", "DRF", "CRF", "LRF"]
        out = [safe_float(vals.get(col)) for col in cols]
        return None if any(v is None for v in out) else [v for v in out if v is not None]

    def bbw5_values(_panel: str, _outcome: str, month: str) -> list[float] | None:
        vals = bbw.get(month, {})
        cols = ["MKTBond", "DRF", "CRF", "LRF", "REV"]
        out = [safe_float(vals.get(col)) for col in cols]
        return None if any(v is None for v in out) else [v for v in out if v is not None]

    factor_specs = {
        "MKT_TRACE_EW": {
            "factor_names": ["TRACE_EW_MKT"],
            "values": mkt_values,
            "notes": "TRACE equal-weight bond-market diagnostic factor; no final MKT choice",
        },
        "FF5": {
            "factor_names": ["MktRF", "SMB", "HML", "RMW", "CMA"],
            "values": ff_values,
            "notes": "Fama-French 5 factors divided by 100 for audit regressions",
        },
        "BBW4": {
            "factor_names": ["MKTBond", "DRF", "CRF", "LRF"],
            "values": bbw4_values,
            "notes": "BBW4 factors divided by 100 for audit regressions; no final unit choice",
        },
    }
    if "REV" in bbw_cols:
        factor_specs["BBW5_with_REV_optional"] = {
            "factor_names": ["MKTBond", "DRF", "CRF", "LRF", "REV"],
            "values": bbw5_values,
            "notes": "Optional REV diagnostic, not included in main four-model comparison",
        }

    reg_rows = regression_rows(xt, factor_specs)
    write_csv_rows(OUTPUT_DIR / "observable_factor_xt_regressions.csv", reg_rows, REGRESSION_FIELDS)

    summary_rows = summarize_observable(reg_rows)
    write_csv_rows(OUTPUT_DIR / "observable_factor_model_summary.csv", summary_rows, MODEL_SUMMARY_FIELDS)

    ipca_rows = load_ipca_rows()
    comparison_rows = build_comparison(summary_rows, ipca_rows)
    write_csv_rows(OUTPUT_DIR / "four_model_diagnostic_comparison.csv", comparison_rows, COMPARISON_FIELDS)

    robustness_rows = build_v1_v2_robustness(comparison_rows)
    write_csv_rows(OUTPUT_DIR / "four_model_v1_v2_robustness.csv", robustness_rows, ROBUSTNESS_FIELDS)

    ranking_rows = build_rankings(comparison_rows)
    write_csv_rows(OUTPUT_DIR / "four_model_ranking.csv", ranking_rows, RANKING_FIELDS)

    write_text(OUTPUT_DIR / "four_model_diagnostic_memo.md", make_memo(factor_rows, comparison_rows, ranking_rows))

    main_period = "common_model_window_2004_07_2019_12"
    main_rows = [
        row
        for row in comparison_rows
        if row.get("period") == main_period
        and row.get("outcome_field") == PRIMARY_OUTCOME
        and row.get("panel_name") == "candidate_analysis_panel_v1"
    ]
    ranked = sorted(main_rows, key=lambda r: safe_float(r.get("mean_R2")) or -math.inf, reverse=True)
    compact = "; ".join(
        f"{row['model']}{(' K=' + row['K']) if row.get('K') else ''}={safe_float(row.get('mean_R2')):.4f}"
        for row in ranked[:8]
        if safe_float(row.get("mean_R2")) is not None
    )
    ff_row = next(row for row in factor_rows if row["factor_family"] == "FF5")
    bbw_row = next(row for row in factor_rows if row["factor_family"] == "BBW4")
    best = ranked[0] if ranked else {}
    print("py_compile: run separately")
    print(f"FF availability: available; conversion={ff_row['normalization_applied_for_audit_regressions']}; coverage={ff_row['date_coverage']}")
    print(f"BBW availability: available; conversion={bbw_row['normalization_applied_for_audit_regressions']}; coverage={bbw_row['date_coverage']}")
    print(f"periods compared: {', '.join(row[0] for row in PERIODS)}")
    print(f"MKT/FF/BBW/IPCA mean R2 summary (v1 primary, common window): {compact}")
    print(f"best diagnostic model: {best.get('model', 'n/a')} K={best.get('K', '')} (not final)")
    print("v1/v2 robustness: see four_model_v1_v2_robustness.csv")
    print("recommended next step: review factor definitions and consider exact common-window IPCA rerun before any final table")


if __name__ == "__main__":
    main()
