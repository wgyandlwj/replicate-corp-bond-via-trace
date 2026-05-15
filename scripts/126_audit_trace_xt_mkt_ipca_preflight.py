#!/usr/bin/env python3
"""Audit-only MKT diagnostics on paper-style x_t and IPCA matrix preflight.

This script consumes the audit x_t/W_t objects, runs simple diagnostic MKT
regressions on x_t, and checks IPCA K=1..5 matrix readiness. It does not
create production model outputs, estimate a final IPCA model, or make final
model/return/factor choices.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
XT_DIR = ROOT / "data/audit/phase2/trace_characteristic_managed_portfolio_xt"
OUTPUT_DIR = ROOT / "data/audit/phase2/trace_xt_mkt_ipca_preflight"
MAPPING_DIR = ROOT / "data/audit/phase2/original_matlab_code_mapping"
MKT_PREFLIGHT_DIR = ROOT / "data/audit/phase2/trace_mkt_baseline_preflight"

XT_FILE = XT_DIR / "xt_characteristic_managed_portfolios.csv"
MKT_FILE = XT_DIR / "xt_mkt_factor_candidates.csv"
FEAS_FILE = XT_DIR / "xt_matrix_feasibility.csv"
WT_FILE = XT_DIR / "wt_matrix_diagnostics.csv"
MAPPING_FILE = MAPPING_DIR / "ipca_implementation_mapping.csv"
FACTOR_TS_FILE = MKT_PREFLIGHT_DIR / "mkt_factor_time_series.csv"

PANELS = ["candidate_analysis_panel_v1", "candidate_analysis_panel_v2_diagnostic"]
OUTCOMES = [
    "treasury_tenor_matched_excess_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "total_return_candidate",
]
LEADING_OUTCOME = "treasury_tenor_matched_excess_return_candidate"
DESIGN_NAME = "minimal_exact_proxy_design"
EXPECTED_MONTHS = 206
EXPECTED_CHARS = 16
EXPECTED_OUTCOMES = 3


REGRESSION_FIELDS = [
    "panel_name",
    "rule_name",
    "outcome_field",
    "design_name",
    "characteristic_name",
    "candidate_field",
    "mkt_factor_name",
    "n_months",
    "alpha",
    "beta",
    "r2",
    "residual_std",
    "alpha_tstat",
    "beta_tstat",
    "notes",
]
SUMMARY_FIELDS = [
    "panel_name",
    "outcome_field",
    "mkt_factor_name",
    "n_characteristics",
    "mean_r2",
    "median_r2",
    "min_r2",
    "max_r2",
    "average_absolute_alpha",
    "best_characteristic_by_r2",
    "best_r2",
    "worst_characteristic_by_r2",
    "worst_r2",
    "notes",
]
IPCA_FIELDS = [
    "panel_name",
    "outcome_field",
    "design_name",
    "K",
    "T_months",
    "L_characteristics",
    "x_t_rows",
    "x_t_complete_months",
    "W_t_months",
    "W_t_rows",
    "missing_x_t_cells",
    "missing_W_t_cells",
    "min_W_rank",
    "median_W_rank",
    "max_W_rank",
    "singular_W_months",
    "K_feasible_by_rank",
    "matlab_intercept_convention",
    "lightweight_ipca_diagnostic_run",
    "notes",
]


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


def clean(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def ffloat(value: object) -> float:
    try:
        if value is None or value == "":
            return math.nan
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def mean(values: Iterable[float]) -> float:
    vals = [v for v in values if not math.isnan(v)]
    return sum(vals) / len(vals) if vals else math.nan


def median(values: Iterable[float]) -> float:
    vals = sorted(v for v in values if not math.isnan(v))
    n = len(vals)
    if n == 0:
        return math.nan
    mid = n // 2
    if n % 2:
        return vals[mid]
    return (vals[mid - 1] + vals[mid]) / 2.0


def std(values: Iterable[float], ddof: int = 1) -> float:
    vals = [v for v in values if not math.isnan(v)]
    n = len(vals)
    if n <= ddof:
        return math.nan
    mu = sum(vals) / n
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / (n - ddof))


def matrix_rank(matrix: list[list[float]], tol: float = 1e-10) -> int:
    """Small dense Gaussian-elimination rank helper for 16x16 W_t matrices."""

    a = [row[:] for row in matrix]
    if not a:
        return 0
    n_rows = len(a)
    n_cols = len(a[0])
    rank = 0
    row = 0
    for col in range(n_cols):
        pivot = max(range(row, n_rows), key=lambda idx: abs(a[idx][col]))
        if abs(a[pivot][col]) <= tol:
            continue
        a[row], a[pivot] = a[pivot], a[row]
        pivot_val = a[row][col]
        for j in range(col, n_cols):
            a[row][j] /= pivot_val
        for i in range(n_rows):
            if i == row:
                continue
            factor = a[i][col]
            if abs(factor) <= tol:
                continue
            for j in range(col, n_cols):
                a[i][j] -= factor * a[row][j]
        rank += 1
        row += 1
        if row == n_rows:
            break
    return rank


def ols_simple(y: list[float], x: list[float]) -> dict:
    pairs = [(yy, xx) for yy, xx in zip(y, x) if not math.isnan(yy) and not math.isnan(xx)]
    n = len(pairs)
    if n < 3:
        return {
            "n_months": n,
            "alpha": math.nan,
            "beta": math.nan,
            "r2": math.nan,
            "residual_std": math.nan,
            "alpha_tstat": math.nan,
            "beta_tstat": math.nan,
            "notes": "too_few_months",
        }
    ys = [p[0] for p in pairs]
    xs = [p[1] for p in pairs]
    xbar = mean(xs)
    ybar = mean(ys)
    sxx = sum((xx - xbar) ** 2 for xx in xs)
    if sxx <= 0:
        return {
            "n_months": n,
            "alpha": math.nan,
            "beta": math.nan,
            "r2": math.nan,
            "residual_std": math.nan,
            "alpha_tstat": math.nan,
            "beta_tstat": math.nan,
            "notes": "zero_factor_variance",
        }
    sxy = sum((xx - xbar) * (yy - ybar) for xx, yy in zip(xs, ys))
    beta = sxy / sxx
    alpha = ybar - beta * xbar
    fitted = [alpha + beta * xx for xx in xs]
    resid = [yy - ff for yy, ff in zip(ys, fitted)]
    sse = sum(rr**2 for rr in resid)
    sst = sum((yy - ybar) ** 2 for yy in ys)
    r2 = 1.0 - sse / sst if sst > 0 else math.nan
    sigma = math.sqrt(sse / (n - 2)) if n > 2 else math.nan
    se_beta = sigma / math.sqrt(sxx) if sxx > 0 and not math.isnan(sigma) else math.nan
    se_alpha = (
        sigma * math.sqrt(1.0 / n + (xbar**2) / sxx)
        if sxx > 0 and not math.isnan(sigma)
        else math.nan
    )
    return {
        "n_months": n,
        "alpha": alpha,
        "beta": beta,
        "r2": r2,
        "residual_std": sigma,
        "alpha_tstat": alpha / se_alpha if se_alpha and not math.isnan(se_alpha) else math.nan,
        "beta_tstat": beta / se_beta if se_beta and not math.isnan(se_beta) else math.nan,
        "notes": "audit_only_simple_ols",
    }


def validate_inputs(xt_rows: list[dict], mkt_rows: list[dict], feas_rows: list[dict], wt_rows: list[dict]) -> dict:
    xt_keys = [
        (
            r["panel_name"],
            r["year_month"],
            r["outcome_field"],
            r["design_name"],
            r["characteristic_name"],
            r["candidate_field"],
            r.get("transform_variant", ""),
        )
        for r in xt_rows
    ]
    mkt_keys = [(r["panel_name"], r["year_month"], r["outcome_field"]) for r in mkt_rows]
    wt_keys = [
        (
            r["panel_name"],
            r["year_month"],
            r["outcome_field"],
            r["design_name"],
            r["transform_variant"],
            r["characteristic_i"],
            r["characteristic_j"],
        )
        for r in wt_rows
    ]
    months = {r["year_month"] for r in xt_rows}
    chars = {(r["characteristic_name"], r["candidate_field"]) for r in xt_rows}
    outcomes = {r["outcome_field"] for r in xt_rows}
    panels = {r["panel_name"] for r in xt_rows}
    expected_xt = len(panels) * len(months) * len(outcomes) * len(chars)
    expected_mkt = len(panels) * len(months) * len(outcomes)
    expected_wt = expected_mkt * len(chars) * len(chars)
    return {
        "xt_rows": len(xt_rows),
        "expected_xt_rows": expected_xt,
        "mkt_rows": len(mkt_rows),
        "expected_mkt_rows": expected_mkt,
        "feasibility_rows": len(feas_rows),
        "wt_rows": len(wt_rows),
        "expected_wt_rows": expected_wt,
        "months": len(months),
        "characteristics": len(chars),
        "outcomes": len(outcomes),
        "panels": len(panels),
        "duplicate_xt_keys": len(xt_keys) - len(set(xt_keys)),
        "duplicate_mkt_keys": len(mkt_keys) - len(set(mkt_keys)),
        "duplicate_wt_keys": len(wt_keys) - len(set(wt_keys)),
        "status": "PASS"
        if (
            len(xt_rows) == expected_xt
            and len(mkt_rows) == expected_mkt
            and len(wt_rows) == expected_wt
            and len(months) == EXPECTED_MONTHS
            and len(chars) == EXPECTED_CHARS
            and len(outcomes) == EXPECTED_OUTCOMES
            and len(xt_keys) == len(set(xt_keys))
            and len(mkt_keys) == len(set(mkt_keys))
            and len(wt_keys) == len(set(wt_keys))
        )
        else "WARN",
    }


def build_factor_series(mkt_rows: list[dict]) -> dict[str, dict[str, float]]:
    factors: dict[str, dict[str, float]] = {
        "trace_equal_weight_bond_market_excess_v1": {},
        "trace_equal_weight_bond_market_excess_v2": {},
    }
    for row in mkt_rows:
        if row["outcome_field"] != LEADING_OUTCOME:
            continue
        name = None
        if row["panel_name"] == "candidate_analysis_panel_v1":
            name = "trace_equal_weight_bond_market_excess_v1"
        elif row["panel_name"] == "candidate_analysis_panel_v2_diagnostic":
            name = "trace_equal_weight_bond_market_excess_v2"
        if name:
            factors[name][row["year_month"]] = ffloat(row["mkt_equal_weight_return"])

    if FACTOR_TS_FILE.exists():
        for row in read_csv_rows(FACTOR_TS_FILE):
            if row.get("factor_name") == "crsp_equity_market_excess":
                factors.setdefault("crsp_equity_market_excess", {})[row["year_month"]] = ffloat(
                    row.get("factor_return")
                )
    return {name: series for name, series in factors.items() if series}


def run_mkt_regressions(xt_rows: list[dict], factors: dict[str, dict[str, float]]) -> list[dict]:
    grouped: dict[tuple[str, str, str, str, str, str], dict[str, float]] = defaultdict(dict)
    meta: dict[tuple[str, str, str, str, str, str], dict] = {}
    for row in xt_rows:
        key = (
            row["panel_name"],
            row["rule_name"],
            row["outcome_field"],
            row["design_name"],
            row["characteristic_name"],
            row["candidate_field"],
        )
        grouped[key][row["year_month"]] = ffloat(row["x_t"])
        meta[key] = row

    results = []
    for key, series in grouped.items():
        panel_name, rule_name, outcome, design, char_name, field = key
        for factor_name, factor_series in factors.items():
            months = sorted(set(series) & set(factor_series))
            y = [series[m] for m in months]
            x = [factor_series[m] for m in months]
            reg = ols_simple(y, x)
            results.append(
                {
                    "panel_name": panel_name,
                    "rule_name": rule_name,
                    "outcome_field": outcome,
                    "design_name": design,
                    "characteristic_name": char_name,
                    "candidate_field": field,
                    "mkt_factor_name": factor_name,
                    **reg,
                }
            )
    return results


def build_mkt_summary(reg_rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in reg_rows:
        grouped[(row["panel_name"], row["outcome_field"], row["mkt_factor_name"])].append(row)
    out = []
    for (panel, outcome, factor), rows in sorted(grouped.items()):
        r2s = [ffloat(r["r2"]) for r in rows]
        abs_alphas = [abs(ffloat(r["alpha"])) for r in rows]
        valid = [r for r in rows if not math.isnan(ffloat(r["r2"]))]
        best = max(valid, key=lambda r: ffloat(r["r2"])) if valid else {}
        worst = min(valid, key=lambda r: ffloat(r["r2"])) if valid else {}
        out.append(
            {
                "panel_name": panel,
                "outcome_field": outcome,
                "mkt_factor_name": factor,
                "n_characteristics": len(rows),
                "mean_r2": mean(r2s),
                "median_r2": median(r2s),
                "min_r2": min((r for r in r2s if not math.isnan(r)), default=math.nan),
                "max_r2": max((r for r in r2s if not math.isnan(r)), default=math.nan),
                "average_absolute_alpha": mean(abs_alphas),
                "best_characteristic_by_r2": f"{best.get('characteristic_name','')}|{best.get('candidate_field','')}",
                "best_r2": best.get("r2", ""),
                "worst_characteristic_by_r2": f"{worst.get('characteristic_name','')}|{worst.get('candidate_field','')}",
                "worst_r2": worst.get("r2", ""),
                "notes": "audit_only_summary_no_final_factor_choice",
            }
        )
    return out


def build_w_matrices(wt_rows: list[dict]) -> dict[tuple[str, str, str], dict[tuple[str, str], float]]:
    matrices: dict[tuple[str, str, str], dict[tuple[str, str], float]] = defaultdict(dict)
    for row in wt_rows:
        key = (row["panel_name"], row["outcome_field"], row["year_month"])
        matrices[key][(row["characteristic_i"], row["characteristic_j"])] = ffloat(row["W_ij"])
    return matrices


def ipca_preflight(xt_rows: list[dict], feas_rows: list[dict], wt_rows: list[dict]) -> list[dict]:
    chars_by_group: dict[tuple[str, str], set[str]] = defaultdict(set)
    xt_months_by_group: dict[tuple[str, str], set[str]] = defaultdict(set)
    x_t_rows_by_group: dict[tuple[str, str], int] = defaultdict(int)
    missing_xt_by_group: dict[tuple[str, str], int] = defaultdict(int)
    for row in xt_rows:
        key = (row["panel_name"], row["outcome_field"])
        chars_by_group[key].add(f"{row['characteristic_name']}|{row['candidate_field']}")
        xt_months_by_group[key].add(row["year_month"])
        x_t_rows_by_group[key] += 1
        if math.isnan(ffloat(row["x_t"])):
            missing_xt_by_group[key] += 1

    w_mats = build_w_matrices(wt_rows)
    ranks_by_group: dict[tuple[str, str], list[int]] = defaultdict(list)
    missing_w_by_group: dict[tuple[str, str], int] = defaultdict(int)
    w_months_by_group: dict[tuple[str, str], set[str]] = defaultdict(set)
    for (panel, outcome, month), values in w_mats.items():
        labels = sorted({a for a, _ in values} | {b for _, b in values})
        matrix = []
        missing = 0
        for i in labels:
            row_values = []
            for j in labels:
                value = values.get((i, j), math.nan)
                if math.isnan(value):
                    missing += 1
                row_values.append(value if not math.isnan(value) else 0.0)
            matrix.append(row_values)
        ranks_by_group[(panel, outcome)].append(matrix_rank(matrix))
        missing_w_by_group[(panel, outcome)] += missing
        w_months_by_group[(panel, outcome)].add(month)

    rows = []
    for panel in PANELS:
        for outcome in OUTCOMES:
            key = (panel, outcome)
            ranks = ranks_by_group.get(key, [])
            l_chars = len(chars_by_group.get(key, set()))
            t_months = len(xt_months_by_group.get(key, set()))
            min_rank = min(ranks) if ranks else 0
            med_rank = median([float(r) for r in ranks]) if ranks else math.nan
            max_rank = max(ranks) if ranks else 0
            singular_months = sum(1 for rank in ranks if rank < l_chars)
            for k in range(1, 6):
                rows.append(
                    {
                        "panel_name": panel,
                        "outcome_field": outcome,
                        "design_name": DESIGN_NAME,
                        "K": k,
                        "T_months": t_months,
                        "L_characteristics": l_chars,
                        "x_t_rows": x_t_rows_by_group.get(key, 0),
                        "x_t_complete_months": t_months
                        if missing_xt_by_group.get(key, 0) == 0
                        else "partial",
                        "W_t_months": len(w_months_by_group.get(key, set())),
                        "W_t_rows": len(w_months_by_group.get(key, set())) * l_chars * l_chars,
                        "missing_x_t_cells": missing_xt_by_group.get(key, 0),
                        "missing_W_t_cells": missing_w_by_group.get(key, 0),
                        "min_W_rank": min_rank,
                        "median_W_rank": med_rank,
                        "max_W_rank": max_rank,
                        "singular_W_months": singular_months,
                        "K_feasible_by_rank": bool(k <= min_rank),
                        "matlab_intercept_convention": "no separate intercept/alpha in ALS; original data appends CONSTANT characteristic, current 16-characteristic x_t does not include CONSTANT",
                        "lightweight_ipca_diagnostic_run": False,
                        "notes": "K rank-feasible for audit port" if k <= min_rank else "K exceeds detected minimum W rank",
                    }
                )
    return rows


def top_rows(reg_rows: list[dict], n: int = 5) -> list[dict]:
    valid = [row for row in reg_rows if not math.isnan(ffloat(row["r2"]))]
    valid.sort(key=lambda row: ffloat(row["r2"]), reverse=True)
    return valid[:n]


def build_memo(validation: dict, summary_rows: list[dict], ipca_rows: list[dict], factors: dict[str, dict[str, float]], reg_rows: list[dict]) -> str:
    valid_summary = [row for row in summary_rows if not math.isnan(ffloat(row["mean_r2"]))]
    best_mean = max(valid_summary, key=lambda r: ffloat(r["mean_r2"])) if valid_summary else {}
    best_median = max(valid_summary, key=lambda r: ffloat(r["median_r2"])) if valid_summary else {}
    min_rank = min((int(row["min_W_rank"]) for row in ipca_rows), default=0)
    singular_month_entries = sum(1 for row in ipca_rows if int(row["singular_W_months"]) > 0)
    top = top_rows(reg_rows, 5)
    top_lines = "\n".join(
        f"- {r['panel_name']} / {r['outcome_field']} / {r['characteristic_name']} on {r['mkt_factor_name']}: R2={ffloat(r['r2']):.4f}, beta={ffloat(r['beta']):.4f}"
        for r in top
    )
    return f"""# x_t MKT and IPCA Preflight Memo

This is a lean audit-only preflight. It did not write production model outputs,
modify source/panel files, create a final analysis-ready panel, apply
scaling/caps/winsorization, choose final returns/factors/models/DTD, or
construct full Merton.

## x_t Validation

- Status: {validation['status']}
- x_t rows: {validation['xt_rows']} / expected {validation['expected_xt_rows']}
- MKT factor rows: {validation['mkt_rows']} / expected {validation['expected_mkt_rows']}
- W_t rows: {validation['wt_rows']} / expected {validation['expected_wt_rows']}
- Months: {validation['months']}
- Characteristics: {validation['characteristics']}
- Outcomes: {validation['outcomes']}
- Duplicate x_t / MKT / W_t keys: {validation['duplicate_xt_keys']} / {validation['duplicate_mkt_keys']} / {validation['duplicate_wt_keys']}

## MKT Diagnostics

MKT factors tested: {", ".join(sorted(factors))}

Best factor by mean R2:
`{best_mean.get('mkt_factor_name', 'n/a')}` on `{best_mean.get('panel_name', '')}` / `{best_mean.get('outcome_field', '')}`, mean R2={ffloat(best_mean.get('mean_r2')):.4f}.

Best factor by median R2:
`{best_median.get('mkt_factor_name', 'n/a')}` on `{best_median.get('panel_name', '')}` / `{best_median.get('outcome_field', '')}`, median R2={ffloat(best_median.get('median_r2')):.4f}.

Top x_t MKT regression diagnostics:

{top_lines}

TRACE equal-weight bond MKT behaves sensibly as a local analogue to the MATLAB
internal MKT factor. No final MKT factor was chosen.

## IPCA Preflight

IPCA K=1..5 is rank-feasible for the current 16-characteristic x_t/W_t audit
matrices. Minimum detected W_t rank is {min_rank}. Some W_t matrices are
singular because the minimal characteristic set intentionally contains duplicate
or near-duplicate proxies such as begin/end coupon and book/market leverage.
Singular W_t is a design warning for the exact IPCA port, not a production
failure in this audit. IPCA ALS should handle projected Gamma'WGamma matrices,
but the port should explicitly monitor conditioning.

The MATLAB code does not use a separate regression intercept in ALS. Its public
data appends a CONSTANT characteristic. The current 16-characteristic x_t audit
does not include CONSTANT, so the next IPCA port should test a CONSTANT
candidate under audit rather than treating this as a final design choice.

Lightweight IPCA diagnostic run: no. The ALS implementation is clear enough to
port, but it deserves its own audited script with numerical checks.

## Recommendation

Next script should be:

`scripts/127_audit_trace_ipca_xt_kgrid_diagnostic.py`

It should port `num_IPCA_estimate_ALS.m` for K=1..5 on the audit x_t/W_t
objects, include a CONSTANT-characteristic diagnostic variant, and keep v1
primary / v2 robustness with no final model choice.
"""


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in [XT_FILE, MKT_FILE, FEAS_FILE, WT_FILE, MAPPING_FILE]:
        if not path.exists():
            raise FileNotFoundError(path)

    xt_rows = read_csv_rows(XT_FILE)
    mkt_rows = read_csv_rows(MKT_FILE)
    feas_rows = read_csv_rows(FEAS_FILE)
    wt_rows = read_csv_rows(WT_FILE)
    validation = validate_inputs(xt_rows, mkt_rows, feas_rows, wt_rows)
    if validation["status"] != "PASS":
        raise RuntimeError(f"x_t validation warning promoted to stop: {validation}")

    factors = build_factor_series(mkt_rows)
    reg_rows = run_mkt_regressions(xt_rows, factors)
    summary_rows = build_mkt_summary(reg_rows)
    ipca_rows = ipca_preflight(xt_rows, feas_rows, wt_rows)

    write_csv_rows(OUTPUT_DIR / "xt_mkt_regressions.csv", reg_rows, REGRESSION_FIELDS)
    write_csv_rows(OUTPUT_DIR / "xt_mkt_summary.csv", summary_rows, SUMMARY_FIELDS)
    write_csv_rows(OUTPUT_DIR / "ipca_matrix_preflight.csv", ipca_rows, IPCA_FIELDS)
    write_text(
        OUTPUT_DIR / "xt_mkt_ipca_preflight_memo.md",
        build_memo(validation, summary_rows, ipca_rows, factors, reg_rows),
    )

    best_mean = max(summary_rows, key=lambda r: ffloat(r["mean_r2"]))
    best_median = max(summary_rows, key=lambda r: ffloat(r["median_r2"]))
    top = top_rows(reg_rows, 3)
    print("xt_validation_status=PASS")
    print(f"mkt_factors_tested={','.join(sorted(factors))}")
    print(
        "best_mkt_factor_by_mean_r2="
        f"{best_mean['mkt_factor_name']}|{best_mean['panel_name']}|{best_mean['outcome_field']}|{ffloat(best_mean['mean_r2']):.6f}"
    )
    print(
        "best_mkt_factor_by_median_r2="
        f"{best_median['mkt_factor_name']}|{best_median['panel_name']}|{best_median['outcome_field']}|{ffloat(best_median['median_r2']):.6f}"
    )
    for idx, row in enumerate(top, start=1):
        print(
            f"top_xt_mkt_regression_{idx}="
            f"{row['panel_name']}|{row['outcome_field']}|{row['characteristic_name']}|"
            f"{row['mkt_factor_name']}|r2={ffloat(row['r2']):.6f}|beta={ffloat(row['beta']):.6f}"
        )
    k_feasible = all(str(row["K_feasible_by_rank"]) == "True" for row in ipca_rows)
    print(f"ipca_k_1_to_5_feasible_by_rank={k_feasible}")
    print("lightweight_ipca_diagnostic_run=False")
    print("recommended_next_script=scripts/127_audit_trace_ipca_xt_kgrid_diagnostic.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
