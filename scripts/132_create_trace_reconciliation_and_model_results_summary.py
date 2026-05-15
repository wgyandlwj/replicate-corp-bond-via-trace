#!/usr/bin/env python3
"""Create a compact supervisor-facing TRACE results summary package.

This script reads existing audit outputs and formats a concise reconciliation
and model-diagnostic summary. It does not rerun estimation, write production
outputs, or make final choices.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DECISION_DIR = ROOT / "data/audit/phase2/trace_reconciliation_decision_package"
TABLE1_DIR = ROOT / "data/audit/phase2/trace_table1_v1_v2_side_by_side"
PAPER_TABLE_DIR = ROOT / "data/audit/phase2/trace_managed_portfolio_model_sweep/paper_style_tables"
XT_DIR = ROOT / "data/audit/phase2/trace_characteristic_managed_portfolio_xt"
MKT_IPCA_DIR = ROOT / "data/audit/phase2/trace_xt_mkt_ipca_preflight"
IPCA_TABLE_DIR = ROOT / "data/audit/phase2/trace_ipca_diagnostic_model_table"
OOS_TABLE_DIR = ROOT / "data/audit/phase2/trace_ipca_oos_model_comparison_table"
OUTPUT_DIR = ROOT / "data/audit/phase2/trace_results_summary_package"

SAMPLE_FILE = DECISION_DIR / "trace_sample_anchor_comparison.csv"
TABLE1_FILE = DECISION_DIR / "trace_table1_paper_v1_v2_comparison.csv"
V1_QUINTILE_FILE = PAPER_TABLE_DIR / "paper_style_v1_primary_quintile_table.csv"
V2_QUINTILE_FILE = PAPER_TABLE_DIR / "paper_style_v2_robustness_quintile_table.csv"
XT_FEAS_FILE = XT_DIR / "xt_matrix_feasibility.csv"
OOS_MODEL_FILE = OOS_TABLE_DIR / "ipca_oos_model_comparison_table.csv"
OOS_V1V2_FILE = OOS_TABLE_DIR / "ipca_oos_v1_v2_comparison.csv"

PRIMARY_OUTCOME = "treasury_tenor_matched_excess_return_candidate"
PRIMARY_DESIGN = "rank_safe14_plus_constant"


SAMPLE_FIELDS = [
    "row_name",
    "rows",
    "bonds",
    "row_gap",
    "bond_gap",
    "total_return_mean",
    "rf_mean",
    "excess_return_mean",
    "table1_score",
    "notes",
]
PORT_FIELDS = [
    "panel",
    "rank_by_abs_mean",
    "characteristic",
    "candidate_field",
    "mapping_class",
    "mean_q5_minus_q1_treasury_excess",
    "tstat_q5_minus_q1_treasury_excess",
    "suggested_direction_nonfinal",
    "notes",
]
MODEL_FIELDS = [
    "panel",
    "model",
    "K",
    "diagnostic_type",
    "R2",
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


def ffloat(value: object) -> float:
    try:
        if value is None or value == "":
            return math.nan
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def fmt(value: object, digits: int = 4) -> str:
    val = ffloat(value)
    return "" if math.isnan(val) else f"{val:.{digits}f}"


def table1_metric(metric: str, panel: str) -> str:
    for row in read_csv_rows(TABLE1_FILE):
        if row["metric"] == metric:
            return row.get(panel, "")
    return ""


def sample_rows() -> list[dict]:
    sample = {row["sample"]: row for row in read_csv_rows(SAMPLE_FILE)}
    rows = [
        {
            "row_name": "paper anchor",
            "rows": sample["paper_anchor"]["rows"],
            "bonds": sample["paper_anchor"]["bonds"],
            "row_gap": "0",
            "bond_gap": "0",
            "total_return_mean": table1_metric("total return mean", "paper"),
            "rf_mean": table1_metric("RF mean", "paper"),
            "excess_return_mean": table1_metric("Treasury-matched excess mean", "paper")
            or table1_metric("simple RF excess mean", "paper"),
            "table1_score": "",
            "notes": "WRDS/TRACE paper target sample; returns shown in percentage units",
        }
    ]
    for label, sample_key in [("v1", "v1"), ("v2", "v2")]:
        rows.append(
            {
                "row_name": label,
                "rows": sample[sample_key]["rows"],
                "bonds": sample[sample_key]["bonds"],
                "row_gap": sample[sample_key]["row_gap"],
                "bond_gap": sample[sample_key]["bond_gap"],
                "total_return_mean": table1_metric("total return mean", label),
                "rf_mean": table1_metric("RF mean", label),
                "excess_return_mean": table1_metric("Treasury-matched excess mean", label),
                "table1_score": table1_metric("combined Table I score", label),
                "notes": "v1 primary" if label == "v1" else "v2 robustness; Table I fit improves but sample gap widens",
            }
        )
    return rows


def top_portfolio_rows(path: Path, panel: str, n: int = 5) -> list[dict]:
    rows = read_csv_rows(path)
    rows = sorted(rows, key=lambda r: abs(ffloat(r["mean_q5_minus_q1_treasury_excess"])), reverse=True)
    out = []
    for idx, row in enumerate(rows[:n], start=1):
        out.append(
            {
                "panel": panel,
                "rank_by_abs_mean": idx,
                "characteristic": row["characteristic"],
                "candidate_field": row["candidate_field"],
                "mapping_class": row["mapping_class"],
                "mean_q5_minus_q1_treasury_excess": row["mean_q5_minus_q1_treasury_excess"],
                "tstat_q5_minus_q1_treasury_excess": row["tstat_q5_minus_q1_treasury_excess"],
                "suggested_direction_nonfinal": row["suggested_direction_nonfinal"],
                "notes": "quintile diagnostic only; paper-style x_t is the model-comparison object",
            }
        )
    return out


def managed_portfolio_summary() -> list[dict]:
    return top_portfolio_rows(V1_QUINTILE_FILE, "v1 primary") + top_portfolio_rows(
        V2_QUINTILE_FILE, "v2 robustness"
    )


def model_rows() -> list[dict]:
    rows = read_csv_rows(OOS_MODEL_FILE)
    out = []
    for panel in ["candidate_analysis_panel_v1", "candidate_analysis_panel_v2_diagnostic"]:
        short = "v1" if panel == "candidate_analysis_panel_v1" else "v2"
        for row in rows:
            if row["panel_name"] != panel or row["outcome_field"] != PRIMARY_OUTCOME:
                continue
            if row["design"] != PRIMARY_DESIGN:
                continue
            if row["model"] == "MKT":
                out.append(
                    {
                        "panel": short,
                        "model": "MKT",
                        "K": "",
                        "diagnostic_type": "TRACE equal-weight MKT held-out diagnostic",
                        "R2": row["mkt_R2"],
                        "notes": "diagnostic factor only; no final market factor choice",
                    }
                )
            elif row["model"].startswith("IPCA K="):
                out.append(
                    {
                        "panel": short,
                        "model": "IPCA",
                        "K": row["K"],
                        "diagnostic_type": "held-out-parameter",
                        "R2": row["heldout_parameter_R2"],
                        "notes": "test-month factors use test-month x_t; no final K/model choice",
                    }
                )
                if row["K"] == "5":
                    out.append(
                        {
                            "panel": short,
                            "model": "IPCA",
                            "K": row["K"],
                            "diagnostic_type": "strict forecast",
                            "R2": row["strict_forecast_R2"],
                            "notes": "uses prior information only; weak in current diagnostic",
                        }
                    )
    return out


def xt_feasibility_summary() -> tuple[int, int, int]:
    rows = [
        row
        for row in read_csv_rows(XT_FEAS_FILE)
        if row["outcome_field"] == PRIMARY_OUTCOME and row["design_name"] == "minimal_exact_proxy_design"
    ]
    months = len({(row["panel_name"], row["year_month"]) for row in rows})
    feasible = sum(1 for row in rows if row["feasible_for_ipca"] == "True")
    total = len(rows)
    return months, feasible, total


def one_page_summary(sample: list[dict], models: list[dict]) -> str:
    v1 = next(row for row in sample if row["row_name"] == "v1")
    v2 = next(row for row in sample if row["row_name"] == "v2")
    v1_mkt = next(row for row in models if row["panel"] == "v1" and row["model"] == "MKT")
    v2_mkt = next(row for row in models if row["panel"] == "v2" and row["model"] == "MKT")
    v1_k5 = next(
        row
        for row in models
        if row["panel"] == "v1" and row["model"] == "IPCA" and row["K"] == "5" and row["diagnostic_type"] == "held-out-parameter"
    )
    v2_k5 = next(
        row
        for row in models
        if row["panel"] == "v2" and row["model"] == "IPCA" and row["K"] == "5" and row["diagnostic_type"] == "held-out-parameter"
    )
    months, feasible, total = xt_feasibility_summary()
    return f"""# TRACE Reconciliation And Model Diagnostics Summary

## Target

Target paper: WRDS/TRACE “Reconciling TRACE bond returns” (`ssrn-4069478`).
Target sample anchor: 144,933 rows and 4,380 CUSIP+symbol bonds.

## Candidate Panels

- v1 primary: {v1['rows']} rows / {v1['bonds']} bonds; gap {v1['row_gap']} rows / {v1['bond_gap']} bonds.
- v2 robustness: {v2['rows']} rows / {v2['bonds']} bonds; gap {v2['row_gap']} rows / {v2['bond_gap']} bonds.

Current stance: keep v1 primary because it is closer to the sample anchor; keep
v2 as robustness because Table I fit improves.

## Table I

- v1 total return mean: {fmt(v1['total_return_mean'])}% versus paper 0.5000%.
- v2 total return mean: {fmt(v2['total_return_mean'])}% versus paper 0.5000%.
- v1 Table I score: {fmt(v1['table1_score'])}.
- v2 Table I score: {fmt(v2['table1_score'])}.
- Treasury-matched excess is the leading diagnostic excess outcome, not final.

## Managed Portfolios And x_t

Quintile managed-portfolio diagnostics are descriptive. The paper-style
model-comparison object is `x_t = Z_t' r_t / N_t` after MATLAB-style
rank-demeaning. x_t/IPCA matrix feasibility is {feasible}/{total} panel-month
outcome rows across {months} panel-months for the primary Treasury outcome.

## MKT And IPCA Diagnostics

- v1 TRACE EW MKT held-out R2: {fmt(v1_mkt['R2'])}; IPCA K=5 held-out-parameter R2: {fmt(v1_k5['R2'])}.
- v2 TRACE EW MKT held-out R2: {fmt(v2_mkt['R2'])}; IPCA K=5 held-out-parameter R2: {fmt(v2_k5['R2'])}.
- K=5 is strongest in the current audit, but no final K is chosen.

## Strict Forecast Caveat

Held-out-parameter R2 estimates test-month factors from test-month x_t. It is
not strict forecasting. Strict forecast diagnostics are weak and should be
reported separately.

## Remaining Choices

Final panel, outcome, excess-return measure, model, K, DTD variant, scaling,
caps/winsorization, and paper factor inputs remain unset. FF/BBW inputs are not
locally validated; industry portfolios need an industry classifier.
"""


def caveats_next_steps() -> str:
    return """# TRACE Results Caveats And Next Steps

## Current Stance

- v1 remains primary because it is closer to the paper sample anchor.
- v2 remains robustness because it improves Table I fit but is farther from the row/bond anchor.
- Treasury-matched excess is the leading diagnostic outcome, not final.
- IPCA K=5 is strongest by diagnostic fit, not final K.

## Caveats

- Held-out-parameter IPCA is not strict forecasting because test-month factors are estimated from test-month x_t.
- Strict forecast diagnostics are weak.
- Highest-coupon representative selection and static history remain documented reconciliation choices.
- FF/BBW factors are not locally validated.
- Industry portfolios are unavailable without an industry classifier.
- Missing/proxy paper characteristics remain unresolved.

## Supervisor Decision Points

1. Confirm whether v1 should remain the primary sample for reporting.
2. Decide whether v2 should be shown as robustness only.
3. Confirm Treasury-matched excess as the next diagnostic outcome, without making it final.
4. Decide whether to port the exact MATLAB IPCA routine before any final model table.
5. Decide whether to source FF/BBW factors and an industry classifier.
6. Decide whether strict forecast diagnostics should be included or kept as a caveat.
7. Approve any future production-style audit table scope before final choices.
"""


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in [
        SAMPLE_FILE,
        TABLE1_FILE,
        V1_QUINTILE_FILE,
        V2_QUINTILE_FILE,
        XT_FEAS_FILE,
        OOS_MODEL_FILE,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    samples = sample_rows()
    portfolios = managed_portfolio_summary()
    models = model_rows()

    write_text(OUTPUT_DIR / "trace_results_one_page_summary.md", one_page_summary(samples, models))
    write_csv_rows(OUTPUT_DIR / "trace_sample_and_table1_summary.csv", samples, SAMPLE_FIELDS)
    write_csv_rows(OUTPUT_DIR / "trace_managed_portfolio_summary.csv", portfolios, PORT_FIELDS)
    write_csv_rows(OUTPUT_DIR / "trace_model_comparison_summary.csv", models, MODEL_FIELDS)
    write_text(OUTPUT_DIR / "trace_results_caveats_and_next_steps.md", caveats_next_steps())

    v1 = next(row for row in samples if row["row_name"] == "v1")
    v2 = next(row for row in samples if row["row_name"] == "v2")
    v1_k5 = next(row for row in models if row["panel"] == "v1" and row["model"] == "IPCA" and row["K"] == "5" and row["diagnostic_type"] == "held-out-parameter")
    v2_k5 = next(row for row in models if row["panel"] == "v2" and row["model"] == "IPCA" and row["K"] == "5" and row["diagnostic_type"] == "held-out-parameter")
    print("results_summary_package_status=PASS")
    print("primary_panel=candidate_analysis_panel_v1")
    print("robustness_panel=candidate_analysis_panel_v2_diagnostic")
    print(f"table1_stance=v1_score_{float(v1['table1_score']):.4f}_v2_score_{float(v2['table1_score']):.4f}")
    print(f"mkt_vs_ipca_stance=v1_ipca_k5_{float(v1_k5['R2']):.6f}_v2_ipca_k5_{float(v2_k5['R2']):.6f}")
    print("strict_forecast_caveat=weak_and_not_same_as_heldout_parameter_R2")
    print("supervisor_decision_points=panel_scope,outcome,K,exact_matlab_port,FF_BBW_inputs,industry_classifier")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
