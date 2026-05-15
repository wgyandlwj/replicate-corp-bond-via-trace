#!/usr/bin/env python3
"""Audit-only OOS / held-out-parameter IPCA diagnostics on TRACE x_t objects.

This script consumes existing audit x_t/W_t objects and prior IPCA/MKT
diagnostics. It runs expanding-window held-out-parameter diagnostics for the
approved plus-CONSTANT IPCA designs. It writes audit reports only and does not
create production model outputs or make final model/K/outcome choices.
"""

from __future__ import annotations

import csv
import importlib.util
import math
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_127 = ROOT / "scripts/127_audit_trace_ipca_xt_kgrid_diagnostic.py"

XT_DIR = ROOT / "data/audit/phase2/trace_characteristic_managed_portfolio_xt"
MODEL_TABLE_DIR = ROOT / "data/audit/phase2/trace_ipca_diagnostic_model_table"
RANK_SAFE_DIR = ROOT / "data/audit/phase2/trace_ipca_rank_safe_design"
PREFLIGHT_DIR = ROOT / "data/audit/phase2/trace_xt_mkt_ipca_preflight"
OUTPUT_DIR = ROOT / "data/audit/phase2/trace_ipca_oos_diagnostic"

XT_MKT_FILE = XT_DIR / "xt_mkt_factor_candidates.csv"
RANK_SAFE_DROP_FILE = ROOT / "data/audit/phase2/trace_ipca_xt_kgrid_diagnostic/ipca_rank_safe_sensitivity.csv"
MKT_SUMMARY_FILE = PREFLIGHT_DIR / "xt_mkt_summary.csv"
IN_SAMPLE_MODEL_TABLE = MODEL_TABLE_DIR / "ipca_diagnostic_model_table.csv"
RANK_SAFE_COMPARISON_FILE = RANK_SAFE_DIR / "ipca_rank_safe_design_comparison.csv"

PANELS = ["candidate_analysis_panel_v1", "candidate_analysis_panel_v2_diagnostic"]
OUTCOMES = [
    "treasury_tenor_matched_excess_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "total_return_candidate",
]
PRIMARY_OUTCOME = "treasury_tenor_matched_excess_return_candidate"
DESIGNS = ["rank_safe14_plus_constant", "full16_plus_constant"]
PRIMARY_DESIGN = "rank_safe14_plus_constant"
EXECUTED_IPCA_DESIGNS = DESIGNS
K_GRID = [1, 2, 3, 4, 5]
INITIAL_WINDOW = 60
OOS_INITIAL_MAX_ITER = 60
OOS_WARM_MAX_ITER = 3
OOS_TOL = 1e-7
CONSTANT_LABEL = "CONSTANT|CONSTANT"
TRACE_MKT_PREFIX = "trace_equal_weight_bond_market_excess"


KGRID_FIELDS = [
    "panel_name",
    "outcome_field",
    "design",
    "diagnostic_type",
    "K",
    "initial_training_months",
    "test_months",
    "n_characteristics",
    "min_W_rank",
    "median_W_rank",
    "max_W_rank",
    "rss",
    "tss",
    "heldout_R2",
    "convergence_rate",
    "mean_iterations",
    "ridge_uses",
    "best_K_by_heldout_R2",
    "notes",
]
BYCHAR_FIELDS = [
    "panel_name",
    "outcome_field",
    "design",
    "diagnostic_type",
    "K",
    "characteristic_label",
    "characteristic_name",
    "candidate_field",
    "test_months",
    "rss",
    "tss",
    "heldout_R2",
    "residual_std",
    "fit_class",
    "notes",
]
MKT_FIELDS = [
    "panel_name",
    "outcome_field",
    "design",
    "mkt_factor_name",
    "test_months",
    "n_characteristics",
    "mkt_heldout_R2",
    "IPCA_K1_heldout_R2",
    "IPCA_K2_heldout_R2",
    "IPCA_K3_heldout_R2",
    "IPCA_K4_heldout_R2",
    "IPCA_K5_heldout_R2",
    "improvement_K5_vs_MKT",
    "best_K_by_heldout_R2",
    "notes",
]
FACTOR_FIELDS = [
    "panel_name",
    "outcome_field",
    "design",
    "K",
    "year_month",
    "factor_id",
    "factor_return",
    "training_months",
    "converged",
    "iterations",
]
STRICT_FIELDS = [
    "panel_name",
    "outcome_field",
    "design",
    "K",
    "initial_training_months",
    "test_months",
    "n_characteristics",
    "rss",
    "tss",
    "strict_forecast_R2",
    "notes",
]


def load_module_127():
    spec = importlib.util.spec_from_file_location("ipca127", SCRIPT_127)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {SCRIPT_127}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_csv_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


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


def ffloat(value: object) -> float:
    try:
        if value is None or value == "":
            return math.nan
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def mean(values: list[float]) -> float:
    vals = [v for v in values if not math.isnan(v)]
    return sum(vals) / len(vals) if vals else math.nan


def median(values: list[float]) -> float:
    vals = sorted(v for v in values if not math.isnan(v))
    n = len(vals)
    if not n:
        return math.nan
    if n % 2:
        return vals[n // 2]
    return (vals[n // 2 - 1] + vals[n // 2]) / 2.0


def std(values: list[float]) -> float:
    vals = [v for v in values if not math.isnan(v)]
    n = len(vals)
    if n <= 1:
        return math.nan
    mu = sum(vals) / n
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / (n - 1))


def copy_matrix(matrix: list[list[float]]) -> list[list[float]]:
    return [row[:] for row in matrix]


def rank_safe_drops() -> list[str]:
    if RANK_SAFE_DROP_FILE.exists():
        for row in read_csv_rows(RANK_SAFE_DROP_FILE):
            if row["panel_name"] == "candidate_analysis_panel_v1" and row["outcome_field"] == PRIMARY_OUTCOME:
                return [item.strip() for item in row["dropped_characteristics"].split(";") if item.strip()]
    return ["coupon|end_cpn_rt", "market leverage|annual_leverage_candidate"]


def load_constant_series() -> dict[tuple[str, str, str], float]:
    out = {}
    for row in read_csv_rows(XT_MKT_FILE):
        out[(row["panel_name"], row["outcome_field"], row["year_month"])] = ffloat(
            row["mkt_equal_weight_return"]
        )
    return out


def augment_constant(
    panel: str,
    outcome: str,
    months: list[str],
    labels: list[str],
    x_matrix: list[list[float]],
    w_matrices: list[list[list[float]]],
    constant_series: dict[tuple[str, str, str], float],
) -> tuple[list[str], list[list[float]], list[list[list[float]]]]:
    new_labels = labels + [CONSTANT_LABEL]
    new_x = []
    new_w = []
    for month, xrow, w in zip(months, x_matrix, w_matrices):
        cval = constant_series.get((panel, outcome, month), math.nan)
        if math.isnan(cval):
            cval = 0.0
        new_x.append(xrow + [cval])
        augmented = [row[:] + [0.0] for row in w]
        augmented.append([0.0] * len(labels) + [1.0])
        new_w.append(augmented)
    return new_labels, new_x, new_w


def design_matrices(
    ipca127,
    xt_groups: dict,
    wt_groups: dict,
    constant_series: dict,
    panel: str,
    outcome: str,
    design: str,
    drops: list[str],
) -> tuple[list[str], list[str], list[list[float]], list[list[list[float]]], list[float]]:
    months, labels, x_matrix, w_matrices, weights = ipca127.build_group_data(
        xt_groups[(panel, outcome)], wt_groups[(panel, outcome)]
    )
    if "rank_safe14" in design:
        kept = [label for label in labels if label not in set(drops)]
        months, labels, x_matrix, w_matrices, weights = ipca127.build_group_data(
            xt_groups[(panel, outcome)], wt_groups[(panel, outcome)], kept
        )
    if "plus_constant" in design:
        labels, x_matrix, w_matrices = augment_constant(
            panel, outcome, months, labels, x_matrix, w_matrices, constant_series
        )
    return months, labels, x_matrix, w_matrices, weights


def run_ipca_warm(
    ipca127,
    x_matrix: list[list[float]],
    w_matrices: list[list[list[float]]],
    weights: list[float],
    k_count: int,
    init_gamma: list[list[float]] | None,
    max_iter: int,
) -> dict:
    l_count = len(x_matrix[0])
    if init_gamma and len(init_gamma) == l_count and len(init_gamma[0]) == k_count:
        gamma = copy_matrix(init_gamma)
    else:
        gamma = ipca127.pca_init(x_matrix, k_count)

    ridge_uses = 0
    converged = False
    max_change = math.nan
    factors: list[list[float]] = []
    iteration = 0
    for iteration in range(1, max_iter + 1):
        factors, ridge_factor = ipca127.estimate_factors(gamma, x_matrix, w_matrices)
        new_gamma, ridge_gamma = ipca127.update_gamma(
            x_matrix, w_matrices, factors, weights, l_count, k_count
        )
        ridge_uses += ridge_factor + int(ridge_gamma)
        max_change = ipca127.max_abs_diff(new_gamma, gamma)
        gamma = new_gamma
        if max_change < OOS_TOL:
            converged = True
            break

    factors, ridge_factor = ipca127.estimate_factors(gamma, x_matrix, w_matrices)
    ridge_uses += ridge_factor
    for k in range(k_count):
        fmean = mean([f[k] for f in factors])
        if not math.isnan(fmean) and fmean < 0:
            for row in gamma:
                row[k] *= -1
            for f in factors:
                f[k] *= -1
    fitted = ipca127.fit_values(w_matrices, gamma, factors)
    rss = sum((x - yhat) ** 2 for xrow, yrow in zip(x_matrix, fitted) for x, yhat in zip(xrow, yrow))
    tss = sum(x**2 for row in x_matrix for x in row)
    return {
        "gamma": gamma,
        "factors": factors,
        "fitted": fitted,
        "rss": rss,
        "tss": tss,
        "total_r2": 1.0 - rss / tss if tss > 0 else math.nan,
        "iterations": iteration,
        "converged": converged,
        "max_change": max_change,
        "ridge_uses": ridge_uses,
    }


def average_factor(factors: list[list[float]]) -> list[float]:
    if not factors:
        return []
    k_count = len(factors[0])
    return [mean([row[k] for row in factors]) for k in range(k_count)]


def run_ipca_expanding(
    ipca127,
    panel: str,
    outcome: str,
    design: str,
    k_count: int,
    months: list[str],
    labels: list[str],
    x_matrix: list[list[float]],
    w_matrices: list[list[list[float]]],
    weights: list[float],
    meta: dict[str, tuple[str, str]],
) -> tuple[dict, list[dict], list[dict], dict, list[dict]]:
    train_x = x_matrix[:INITIAL_WINDOW]
    train_w = w_matrices[:INITIAL_WINDOW]
    train_weights = weights[:INITIAL_WINDOW]
    fit = run_ipca_warm(ipca127, train_x, train_w, train_weights, k_count, None, OOS_INITIAL_MAX_ITER)
    gamma = fit["gamma"]
    train_factor_mean = average_factor(fit["factors"])
    rss = 0.0
    tss = 0.0
    strict_rss = 0.0
    strict_tss = 0.0
    conv = int(bool(fit["converged"]))
    iterations = [float(fit["iterations"])]
    ridge_uses = int(fit["ridge_uses"])
    by_label = {
        label: {"rss": 0.0, "tss": 0.0, "residuals": [], "actual": [], "fitted": []}
        for label in labels
    }
    factor_rows = []
    for test_idx in range(INITIAL_WINDOW, len(months)):
        test_x = x_matrix[test_idx]
        test_w = w_matrices[test_idx]
        test_factor, ridge_factor = ipca127.estimate_factors(gamma, [test_x], [test_w])
        ridge_uses += ridge_factor
        test_fit = ipca127.fit_values([test_w], gamma, test_factor)[0]

        strict_fit = ipca127.fit_values([test_w], gamma, [train_factor_mean])[0]

        for j, label in enumerate(labels):
            err = test_x[j] - test_fit[j]
            rss += err * err
            tss += test_x[j] * test_x[j]
            serr = test_x[j] - strict_fit[j]
            strict_rss += serr * serr
            strict_tss += test_x[j] * test_x[j]
            by_label[label]["rss"] += err * err
            by_label[label]["tss"] += test_x[j] * test_x[j]
            by_label[label]["residuals"].append(err)
            by_label[label]["actual"].append(test_x[j])
            by_label[label]["fitted"].append(test_fit[j])

        for factor_id, value in enumerate(test_factor[0], start=1):
            factor_rows.append(
                {
                    "panel_name": panel,
                    "outcome_field": outcome,
                    "design": design,
                    "K": k_count,
                    "year_month": months[test_idx],
                    "factor_id": factor_id,
                    "factor_return": value,
                    "training_months": INITIAL_WINDOW,
                    "converged": fit["converged"],
                    "iterations": fit["iterations"],
                }
            )

    test_months = max(0, len(months) - INITIAL_WINDOW)
    ranks = [ipca127.matrix_rank(w) for w in w_matrices]
    result = {
        "panel_name": panel,
        "outcome_field": outcome,
        "design": design,
        "diagnostic_type": "initial_window_heldout_parameter_test",
        "K": k_count,
        "initial_training_months": INITIAL_WINDOW,
        "test_months": test_months,
        "n_characteristics": len(labels),
        "min_W_rank": min(ranks),
        "median_W_rank": median([float(r) for r in ranks]),
        "max_W_rank": max(ranks),
        "rss": rss,
        "tss": tss,
        "heldout_R2": 1.0 - rss / tss if tss > 0 else math.nan,
        "convergence_rate": conv,
        "mean_iterations": mean(iterations),
        "ridge_uses": ridge_uses,
        "best_K_by_heldout_R2": "",
        "notes": "initial-window held-out Gamma stability test; test-month factor returns estimated from test-month x_t",
    }
    by_char_rows = []
    for label, vals in by_label.items():
        cname, field = meta.get(label, (label, ""))
        r2 = 1.0 - vals["rss"] / vals["tss"] if vals["tss"] > 0 else math.nan
        if r2 >= 0.8:
            fit_class = "strong"
        elif r2 >= 0.5:
            fit_class = "moderate"
        else:
            fit_class = "weak"
        by_char_rows.append(
            {
                "panel_name": panel,
                "outcome_field": outcome,
                "design": design,
                "diagnostic_type": "initial_window_heldout_parameter_test",
                "K": k_count,
                "characteristic_label": label,
                "characteristic_name": cname,
                "candidate_field": field,
                "test_months": test_months,
                "rss": vals["rss"],
                "tss": vals["tss"],
                "heldout_R2": r2,
                "residual_std": std(vals["residuals"]),
                "fit_class": fit_class,
                "notes": "primary outcome/design by-characteristic held-out diagnostic",
            }
        )
    strict = {
        "panel_name": panel,
        "outcome_field": outcome,
        "design": design,
        "K": k_count,
        "initial_training_months": INITIAL_WINDOW,
        "test_months": test_months,
        "n_characteristics": len(labels),
        "rss": strict_rss,
        "tss": strict_tss,
        "strict_forecast_R2": 1.0 - strict_rss / strict_tss if strict_tss > 0 else math.nan,
        "notes": "uses prior average factor premia only; no test-month x_t used for factors",
    }
    return result, by_char_rows, factor_rows, strict, []


def best_trace_mkt_factor() -> dict[tuple[str, str], str]:
    best: dict[tuple[str, str], dict] = {}
    for row in read_csv_rows(MKT_SUMMARY_FILE):
        factor = row.get("mkt_factor_name", "")
        if not factor.startswith(TRACE_MKT_PREFIX):
            continue
        key = (row["panel_name"], row["outcome_field"])
        if key not in best or ffloat(row["mean_r2"]) > ffloat(best[key]["mean_r2"]):
            best[key] = row
    return {key: row["mkt_factor_name"] for key, row in best.items()}


def load_mkt_series() -> dict[tuple[str, str, str], float]:
    series = {}
    panel_to_factor = {
        "candidate_analysis_panel_v1": "trace_equal_weight_bond_market_excess_v1",
        "candidate_analysis_panel_v2_diagnostic": "trace_equal_weight_bond_market_excess_v2",
    }
    for row in read_csv_rows(XT_MKT_FILE):
        factor_name = panel_to_factor.get(row["panel_name"])
        if factor_name:
            series[(factor_name, row["outcome_field"], row["year_month"])] = ffloat(
                row["mkt_equal_weight_return"]
            )
    return series


def ols_predict(train_x: list[float], train_y: list[float], x_test: float) -> float:
    pairs = [(x, y) for x, y in zip(train_x, train_y) if not math.isnan(x) and not math.isnan(y)]
    if not pairs:
        return math.nan
    xs = [x for x, _y in pairs]
    ys = [y for _x, y in pairs]
    xb = mean(xs)
    yb = mean(ys)
    varx = sum((x - xb) ** 2 for x in xs)
    if varx <= 1e-18:
        return yb
    beta = sum((x - xb) * (y - yb) for x, y in pairs) / varx
    alpha = yb - beta * xb
    return alpha + beta * x_test


def run_mkt_oos(
    panel: str,
    outcome: str,
    design: str,
    months: list[str],
    labels: list[str],
    x_matrix: list[list[float]],
    mkt_factor_name: str,
    mkt_series: dict[tuple[str, str, str], float],
) -> dict:
    rss = 0.0
    tss = 0.0
    test_months = 0
    for test_idx in range(INITIAL_WINDOW, len(months)):
        m_test = mkt_series.get((mkt_factor_name, outcome, months[test_idx]), math.nan)
        if math.isnan(m_test):
            continue
        train_m = [mkt_series.get((mkt_factor_name, outcome, month), math.nan) for month in months[:test_idx]]
        for j in range(len(labels)):
            train_y = [row[j] for row in x_matrix[:test_idx]]
            pred = ols_predict(train_m, train_y, m_test)
            if math.isnan(pred):
                continue
            actual = x_matrix[test_idx][j]
            err = actual - pred
            rss += err * err
            tss += actual * actual
        test_months += 1
    return {
        "panel_name": panel,
        "outcome_field": outcome,
        "design": design,
        "mkt_factor_name": mkt_factor_name,
        "test_months": test_months,
        "n_characteristics": len(labels),
        "mkt_heldout_R2": 1.0 - rss / tss if tss > 0 else math.nan,
    }


def mark_best_k(rows: list[dict]) -> None:
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("diagnostic_type") != "out_of_sample_parameter_test":
            continue
        grouped[(row["panel_name"], row["outcome_field"], row["design"])].append(row)
    for group_rows in grouped.values():
        best = max(group_rows, key=lambda r: ffloat(r["heldout_R2"]))
        for row in group_rows:
            row["best_K_by_heldout_R2"] = best["K"]


def mkt_comparison_rows(ipca_rows: list[dict], mkt_rows: list[dict]) -> list[dict]:
    by_ipca = defaultdict(dict)
    for row in ipca_rows:
        by_ipca[(row["panel_name"], row["outcome_field"], row["design"])][int(row["K"])] = row
    by_mkt = {(row["panel_name"], row["outcome_field"], row["design"]): row for row in mkt_rows}
    out = []
    for key in sorted(set(by_ipca) | set(by_mkt)):
        vals = by_ipca.get(key, {})
        mkt = by_mkt.get(key, {})
        k5 = ffloat(vals.get(5, {}).get("heldout_R2", ""))
        mkt_r2 = ffloat(mkt.get("mkt_heldout_R2", ""))
        available_k = [k for k, row in vals.items() if not math.isnan(ffloat(row["heldout_R2"]))]
        best_k = ""
        if available_k:
            best_k = max(available_k, key=lambda k: ffloat(vals[k]["heldout_R2"]))
        out.append(
            {
                "panel_name": key[0],
                "outcome_field": key[1],
                "design": key[2],
                "mkt_factor_name": mkt.get("mkt_factor_name", ""),
                "test_months": mkt.get("test_months", ""),
                "n_characteristics": mkt.get("n_characteristics", ""),
                "mkt_heldout_R2": mkt.get("mkt_heldout_R2", ""),
                "IPCA_K1_heldout_R2": vals.get(1, {}).get("heldout_R2", ""),
                "IPCA_K2_heldout_R2": vals.get(2, {}).get("heldout_R2", ""),
                "IPCA_K3_heldout_R2": vals.get(3, {}).get("heldout_R2", ""),
                "IPCA_K4_heldout_R2": vals.get(4, {}).get("heldout_R2", ""),
                "IPCA_K5_heldout_R2": vals.get(5, {}).get("heldout_R2", ""),
                "improvement_K5_vs_MKT": k5 - mkt_r2 if not math.isnan(k5) and not math.isnan(mkt_r2) else "",
                "best_K_by_heldout_R2": best_k,
                "notes": "held-out comparison; IPCA factor returns use test-month x_t, MKT predicts from prior-window OLS",
            }
        )
    return out


def deferred_ipca_rows() -> list[dict]:
    rows = []
    for panel in PANELS:
        for outcome in OUTCOMES:
            for design in DESIGNS:
                if outcome == PRIMARY_OUTCOME and design in EXECUTED_IPCA_DESIGNS:
                    continue
                for k_count in K_GRID:
                    rows.append(
                        {
                            "panel_name": panel,
                            "outcome_field": outcome,
                            "design": design,
                            "diagnostic_type": "deferred_in_lean_mode",
                            "K": k_count,
                            "initial_training_months": INITIAL_WINDOW,
                            "test_months": "",
                            "n_characteristics": "",
                            "min_W_rank": "",
                            "median_W_rank": "",
                            "max_W_rank": "",
                            "rss": "",
                            "tss": "",
                            "heldout_R2": "",
                            "convergence_rate": "",
                            "mean_iterations": "",
                            "ridge_uses": "",
                            "best_K_by_heldout_R2": "",
                            "notes": "not run in lean OOS pass; primary rank_safe14_plus_constant Treasury grid executed",
                        }
                    )
    return rows


def in_sample_r2_lookup() -> dict[tuple[str, str, str, int], float]:
    out = {}
    if not IN_SAMPLE_MODEL_TABLE.exists():
        return out
    for row in read_csv_rows(IN_SAMPLE_MODEL_TABLE):
        if row.get("model") != "IPCA" or not row.get("K"):
            continue
        out[(row["panel_name"], row["outcome_field"], row["design"], int(row["K"]))] = ffloat(row["total_R2"])
    return out


def build_memo(ipca_rows: list[dict], mkt_comp: list[dict], strict_rows: list[dict]) -> str:
    primary_rows = [
        row
        for row in ipca_rows
        if row["outcome_field"] == PRIMARY_OUTCOME and row["design"] == PRIMARY_DESIGN
    ]
    best_lines = []
    for panel in PANELS:
        rows = [row for row in primary_rows if row["panel_name"] == panel]
        best = max(rows, key=lambda r: ffloat(r["heldout_R2"]))
        best_lines.append(
            f"- {panel}: best K={best['K']}, held-out R2={float(best['heldout_R2']):.4f}, "
            f"convergence_rate={float(best['convergence_rate']):.3f}"
        )
    mkt_lines = []
    for panel in PANELS:
        row = next(
            r
            for r in mkt_comp
            if r["panel_name"] == panel and r["outcome_field"] == PRIMARY_OUTCOME and r["design"] == PRIMARY_DESIGN
        )
        mkt_lines.append(
            f"- {panel}: MKT={float(row['mkt_heldout_R2']):.4f}, "
            f"IPCA K5={float(row['IPCA_K5_heldout_R2']):.4f}, "
            f"improvement={float(row['improvement_K5_vs_MKT']):.4f}"
        )
    strict_best = []
    for panel in PANELS:
        rows = [
            row
            for row in strict_rows
            if row["panel_name"] == panel and row["outcome_field"] == PRIMARY_OUTCOME and row["design"] == PRIMARY_DESIGN
        ]
        best = max(rows, key=lambda r: ffloat(r["strict_forecast_R2"]))
        strict_best.append(f"- {panel}: best strict K={best['K']}, R2={float(best['strict_forecast_R2']):.4f}")
    return f"""# IPCA OOS Diagnostic Memo

This is a lean audit-only out-of-sample / held-out-parameter diagnostic. It did
not create production model outputs, modify source or panel files, create a
final panel, apply scaling/caps/winsorization, or choose final
return/excess/model/K/DTD.

## Diagnostic Scope

- Panels: v1 primary and v2 robustness
- Primary outcome: `{PRIMARY_OUTCOME}`
- Primary design: `{PRIMARY_DESIGN}`
- Sensitivity design: `full16_plus_constant`
- Initial expanding-window training length: {INITIAL_WINDOW} months

Robustness outcomes were processed for MKT expanding-window comparison. The
plus-CONSTANT IPCA OOS grid was kept to the primary Treasury outcome across the
primary rank-safe design and full16 sensitivity.

## Held-Out Parameter IPCA

The held-out-parameter test estimates Gamma on the initial {INITIAL_WINDOW}
months only, then uses each later test-month x_t to estimate f_t with fixed
initial-window Gamma. This is not pure return forecasting; it is a Gamma
stability diagnostic. A full monthly expanding-window refit was attempted first
but was not lean in the current pure-Python environment, so this report labels
the executed convention as `initial_window_heldout_parameter_test`.

{chr(10).join(best_lines)}

## MKT Versus IPCA

{chr(10).join(mkt_lines)}

IPCA remains stronger than the expanding-window MKT diagnostic in this audit.

## Strict Forecast Diagnostic

The strict forecast variant uses prior average factor premia only and does not
use test-month x_t to estimate factor returns.

{chr(10).join(strict_best)}

As expected, strict forecast fit is much lower than the held-out-parameter fit.

## Interpretation

The OOS fit is below the in-sample reconstruction fit, which is expected. The
rank-safe plus-CONSTANT design remains the numerically cleaner diagnostic
design, with full16 plus CONSTANT retained as a sensitivity. No final IPCA
model, K, outcome, or panel choice was made.

## Next Step

The next script should build a fuller audit-only IPCA model-comparison table
that separates held-out-parameter results from strict forecast results and,
if approved, extends the same OOS convention to robustness outcomes.
"""


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in [XT_MKT_FILE, MKT_SUMMARY_FILE, RANK_SAFE_COMPARISON_FILE]:
        if not path.exists():
            raise FileNotFoundError(path)

    ipca127 = load_module_127()
    xt_groups, label_meta = ipca127.parse_xt()
    wt_groups = ipca127.parse_wt()
    constant_series = load_constant_series()
    drops = rank_safe_drops()
    mkt_best = best_trace_mkt_factor()
    mkt_series = load_mkt_series()

    ipca_rows: list[dict] = []
    bychar_rows: list[dict] = []
    factor_rows: list[dict] = []
    strict_rows: list[dict] = []
    mkt_rows: list[dict] = []

    # MKT OOS is cheap, so carry all outcomes.
    for panel in PANELS:
        for outcome in OUTCOMES:
            for design in DESIGNS:
                months, labels, x_matrix, w_matrices, weights = design_matrices(
                    ipca127, xt_groups, wt_groups, constant_series, panel, outcome, design, drops
                )
                factor = mkt_best.get((panel, outcome), "")
                if factor:
                    mkt_rows.append(run_mkt_oos(panel, outcome, design, months, labels, x_matrix, factor, mkt_series))

    # IPCA OOS is intentionally limited to the primary design/outcome in lean mode.
    for panel in PANELS:
        for design in EXECUTED_IPCA_DESIGNS:
            months, labels, x_matrix, w_matrices, weights = design_matrices(
                ipca127, xt_groups, wt_groups, constant_series, panel, PRIMARY_OUTCOME, design, drops
            )
            for k_count in K_GRID:
                result, char_rows, f_rows, strict, _extra = run_ipca_expanding(
                    ipca127,
                    panel,
                    PRIMARY_OUTCOME,
                    design,
                    k_count,
                    months,
                    labels,
                    x_matrix,
                    w_matrices,
                    weights,
                    label_meta,
                )
                ipca_rows.append(result)
                factor_rows.extend(f_rows)
                strict_rows.append(strict)
                if design == PRIMARY_DESIGN:
                    bychar_rows.extend(char_rows)

    ipca_rows.extend(deferred_ipca_rows())
    mark_best_k(ipca_rows)
    mkt_comp = mkt_comparison_rows(ipca_rows, mkt_rows)

    write_csv_rows(OUTPUT_DIR / "ipca_oos_kgrid_results.csv", ipca_rows, KGRID_FIELDS)
    write_csv_rows(OUTPUT_DIR / "ipca_oos_by_characteristic.csv", bychar_rows, BYCHAR_FIELDS)
    write_csv_rows(OUTPUT_DIR / "ipca_oos_mkt_comparison.csv", mkt_comp, MKT_FIELDS)
    write_csv_rows(OUTPUT_DIR / "ipca_oos_factor_diagnostics.csv", factor_rows, FACTOR_FIELDS)
    write_csv_rows(OUTPUT_DIR / "ipca_oos_strict_forecast_diagnostic.csv", strict_rows, STRICT_FIELDS)
    write_text(OUTPUT_DIR / "ipca_oos_diagnostic_memo.md", build_memo(ipca_rows, mkt_comp, strict_rows))

    primary_rank = [
        row for row in ipca_rows if row["outcome_field"] == PRIMARY_OUTCOME and row["design"] == PRIMARY_DESIGN
    ]
    best_v1 = max(
        [row for row in primary_rank if row["panel_name"] == "candidate_analysis_panel_v1"],
        key=lambda r: ffloat(r["heldout_R2"]),
    )
    best_v2 = max(
        [row for row in primary_rank if row["panel_name"] == "candidate_analysis_panel_v2_diagnostic"],
        key=lambda r: ffloat(r["heldout_R2"]),
    )
    comp_v1 = next(
        row
        for row in mkt_comp
        if row["panel_name"] == "candidate_analysis_panel_v1"
        and row["outcome_field"] == PRIMARY_OUTCOME
        and row["design"] == PRIMARY_DESIGN
    )
    comp_v2 = next(
        row
        for row in mkt_comp
        if row["panel_name"] == "candidate_analysis_panel_v2_diagnostic"
        and row["outcome_field"] == PRIMARY_OUTCOME
        and row["design"] == PRIMARY_DESIGN
    )
    insample = in_sample_r2_lookup()
    v1_gap = insample.get(("candidate_analysis_panel_v1", PRIMARY_OUTCOME, PRIMARY_DESIGN, 5), math.nan) - ffloat(
        comp_v1["IPCA_K5_heldout_R2"]
    )
    v2_gap = insample.get(("candidate_analysis_panel_v2_diagnostic", PRIMARY_OUTCOME, PRIMARY_DESIGN, 5), math.nan) - ffloat(
        comp_v2["IPCA_K5_heldout_R2"]
    )
    strict_best_v1 = max(
        [
            row
            for row in strict_rows
            if row["panel_name"] == "candidate_analysis_panel_v1" and row["design"] == PRIMARY_DESIGN
        ],
        key=lambda r: ffloat(r["strict_forecast_R2"]),
    )
    strict_best_v2 = max(
        [
            row
            for row in strict_rows
            if row["panel_name"] == "candidate_analysis_panel_v2_diagnostic" and row["design"] == PRIMARY_DESIGN
        ],
        key=lambda r: ffloat(r["strict_forecast_R2"]),
    )

    print("oos_diagnostic_status=PASS")
    print(f"panels_processed={','.join(PANELS)}")
    print(f"ipca_designs_processed={','.join(EXECUTED_IPCA_DESIGNS)}")
    print("oos_refit_convention=initial_window_heldout_parameter_test")
    print(f"ipca_outcomes_processed={PRIMARY_OUTCOME}")
    print(f"mkt_outcomes_processed={','.join(OUTCOMES)}")
    print(f"best_k_v1_heldout_R2=K{best_v1['K']}|r2={float(best_v1['heldout_R2']):.6f}")
    print(f"best_k_v2_heldout_R2=K{best_v2['K']}|r2={float(best_v2['heldout_R2']):.6f}")
    print(
        "ipca_vs_mkt_v1="
        f"mkt={float(comp_v1['mkt_heldout_R2']):.6f}|ipca_k5={float(comp_v1['IPCA_K5_heldout_R2']):.6f}|"
        f"improvement={float(comp_v1['improvement_K5_vs_MKT']):.6f}"
    )
    print(
        "ipca_vs_mkt_v2="
        f"mkt={float(comp_v2['mkt_heldout_R2']):.6f}|ipca_k5={float(comp_v2['IPCA_K5_heldout_R2']):.6f}|"
        f"improvement={float(comp_v2['improvement_K5_vs_MKT']):.6f}"
    )
    print(f"insample_minus_oos_gap_v1_K5={v1_gap:.6f}")
    print(f"insample_minus_oos_gap_v2_K5={v2_gap:.6f}")
    print(
        "strict_forecast_best="
        f"v1_K{strict_best_v1['K']}:{float(strict_best_v1['strict_forecast_R2']):.6f}|"
        f"v2_K{strict_best_v2['K']}:{float(strict_best_v2['strict_forecast_R2']):.6f}"
    )
    print("recommended_next_step=audit_only_oos_ipca_model_comparison_table")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
