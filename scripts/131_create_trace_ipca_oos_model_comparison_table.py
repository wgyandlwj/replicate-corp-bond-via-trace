#!/usr/bin/env python3
"""Create compact audit-only IPCA OOS model-comparison tables.

This script summarizes existing in-sample IPCA, held-out-parameter IPCA,
strict-forecast, and MKT diagnostics. It does not rerun estimation, create
production outputs, or choose final models/K/outcomes.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
IN_SAMPLE_DIR = ROOT / "data/audit/phase2/trace_ipca_diagnostic_model_table"
OOS_DIR = ROOT / "data/audit/phase2/trace_ipca_oos_diagnostic"
PREFLIGHT_DIR = ROOT / "data/audit/phase2/trace_xt_mkt_ipca_preflight"
RANK_SAFE_DIR = ROOT / "data/audit/phase2/trace_ipca_rank_safe_design"
OUTPUT_DIR = ROOT / "data/audit/phase2/trace_ipca_oos_model_comparison_table"

IN_SAMPLE_FILE = IN_SAMPLE_DIR / "ipca_diagnostic_model_table.csv"
OOS_KGRID_FILE = OOS_DIR / "ipca_oos_kgrid_results.csv"
OOS_MKT_FILE = OOS_DIR / "ipca_oos_mkt_comparison.csv"
STRICT_FILE = OOS_DIR / "ipca_oos_strict_forecast_diagnostic.csv"
MKT_SUMMARY_FILE = PREFLIGHT_DIR / "xt_mkt_summary.csv"
RANK_SAFE_COMPARISON_FILE = RANK_SAFE_DIR / "ipca_rank_safe_design_comparison.csv"

PANELS = ["candidate_analysis_panel_v1", "candidate_analysis_panel_v2_diagnostic"]
PRIMARY_OUTCOME = "treasury_tenor_matched_excess_return_candidate"
DESIGNS = ["rank_safe14_plus_constant", "full16_plus_constant"]
PRIMARY_DESIGN = "rank_safe14_plus_constant"
K_GRID = ["1", "2", "3", "4", "5"]


MODEL_FIELDS = [
    "panel_name",
    "outcome_field",
    "design",
    "model",
    "K",
    "in_sample_R2",
    "heldout_parameter_R2",
    "strict_forecast_R2",
    "mkt_R2",
    "improvement_vs_mkt",
    "in_sample_minus_heldout",
    "heldout_minus_strict_forecast_gap",
    "notes",
]
V1V2_FIELDS = [
    "model",
    "K",
    "design",
    "v1_heldout_R2",
    "v2_heldout_R2",
    "v1_strict_forecast_R2",
    "v2_strict_forecast_R2",
    "v2_minus_v1_heldout",
    "notes",
]
SUMMARY_FIELDS = [
    "row_name",
    "interpretation",
    "whether_it_supports_IPCA_structure",
    "whether_it_supports_forecasting",
    "caveat",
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


def fmt(value: float | str) -> str:
    if isinstance(value, str):
        return value
    return "" if math.isnan(value) else f"{value:.12g}"


def load_lookups() -> tuple[dict, dict, dict, dict]:
    insample = {}
    for row in read_csv_rows(IN_SAMPLE_FILE):
        if row["outcome_field"] != PRIMARY_OUTCOME:
            continue
        key = (row["panel_name"], row["model"], row["design"], row.get("K", ""))
        insample[key] = row

    heldout = {}
    for row in read_csv_rows(OOS_KGRID_FILE):
        if row["outcome_field"] != PRIMARY_OUTCOME:
            continue
        if row.get("diagnostic_type") == "deferred_in_lean_mode":
            continue
        key = (row["panel_name"], row["design"], row["K"])
        heldout[key] = row

    strict = {}
    for row in read_csv_rows(STRICT_FILE):
        if row["outcome_field"] != PRIMARY_OUTCOME:
            continue
        key = (row["panel_name"], row["design"], row["K"])
        strict[key] = row

    mkt = {}
    for row in read_csv_rows(OOS_MKT_FILE):
        if row["outcome_field"] != PRIMARY_OUTCOME:
            continue
        key = (row["panel_name"], row["design"])
        mkt[key] = row

    return insample, heldout, strict, mkt


def build_model_table(insample: dict, heldout: dict, strict: dict, mkt: dict) -> list[dict]:
    rows = []
    for panel in PANELS:
        mkt_insample = insample.get((panel, "MKT", "TRACE_EW_MKT", ""), {})
        for design in DESIGNS:
            mkt_row = mkt.get((panel, design), {})
            rows.append(
                {
                    "panel_name": panel,
                    "outcome_field": PRIMARY_OUTCOME,
                    "design": design,
                    "model": "MKT",
                    "K": "",
                    "in_sample_R2": mkt_insample.get("total_R2", ""),
                    "heldout_parameter_R2": "",
                    "strict_forecast_R2": "",
                    "mkt_R2": mkt_row.get("mkt_heldout_R2", ""),
                    "improvement_vs_mkt": "",
                    "in_sample_minus_heldout": "",
                    "heldout_minus_strict_forecast_gap": "",
                    "notes": "TRACE equal-weight MKT diagnostic; mkt_R2 is expanding-window OLS held-out R2",
                }
            )
            for k in K_GRID:
                in_row = insample.get((panel, "IPCA", design, k), {})
                h_row = heldout.get((panel, design, k), {})
                s_row = strict.get((panel, design, k), {})
                in_r2 = ffloat(in_row.get("total_R2", ""))
                h_r2 = ffloat(h_row.get("heldout_R2", ""))
                s_r2 = ffloat(s_row.get("strict_forecast_R2", ""))
                m_r2 = ffloat(mkt_row.get("mkt_heldout_R2", ""))
                diagnostic_type = h_row.get("diagnostic_type", "heldout_parameter")
                rows.append(
                    {
                        "panel_name": panel,
                        "outcome_field": PRIMARY_OUTCOME,
                        "design": design,
                        "model": f"IPCA K={k}",
                        "K": k,
                        "in_sample_R2": in_row.get("total_R2", ""),
                        "heldout_parameter_R2": h_row.get("heldout_R2", ""),
                        "strict_forecast_R2": s_row.get("strict_forecast_R2", ""),
                        "mkt_R2": mkt_row.get("mkt_heldout_R2", ""),
                        "improvement_vs_mkt": fmt(h_r2 - m_r2) if not math.isnan(h_r2) and not math.isnan(m_r2) else "",
                        "in_sample_minus_heldout": fmt(in_r2 - h_r2)
                        if not math.isnan(in_r2) and not math.isnan(h_r2)
                        else "",
                        "heldout_minus_strict_forecast_gap": fmt(h_r2 - s_r2)
                        if not math.isnan(h_r2) and not math.isnan(s_r2)
                        else "",
                        "notes": f"source=ipca_oos_kgrid_results.csv; diagnostic_type={diagnostic_type}; "
                        "test-month factors use test-month x_t; no final K/model choice",
                    }
                )
    return rows


def build_v1_v2(model_rows: list[dict]) -> list[dict]:
    by_key = {
        (row["panel_name"], row["design"], row["model"], row["K"]): row
        for row in model_rows
    }
    out = []
    for design in DESIGNS:
        for model, k in [("MKT", "")] + [(f"IPCA K={k}", k) for k in K_GRID]:
            v1 = by_key.get(("candidate_analysis_panel_v1", design, model, k), {})
            v2 = by_key.get(("candidate_analysis_panel_v2_diagnostic", design, model, k), {})
            v1_h = ffloat(v1.get("mkt_R2" if model == "MKT" else "heldout_parameter_R2", ""))
            v2_h = ffloat(v2.get("mkt_R2" if model == "MKT" else "heldout_parameter_R2", ""))
            out.append(
                {
                    "model": model,
                    "K": k,
                    "design": design,
                    "v1_heldout_R2": fmt(v1_h),
                    "v2_heldout_R2": fmt(v2_h),
                    "v1_strict_forecast_R2": "" if model == "MKT" else v1.get("strict_forecast_R2", ""),
                    "v2_strict_forecast_R2": "" if model == "MKT" else v2.get("strict_forecast_R2", ""),
                    "v2_minus_v1_heldout": fmt(v2_h - v1_h)
                    if not math.isnan(v1_h) and not math.isnan(v2_h)
                    else "",
                    "notes": "v2 minus v1 diagnostic comparison only; no panel promotion",
                }
            )
    return out


def get_row(rows: list[dict], panel: str, design: str, model: str, k: str = "") -> dict:
    for row in rows:
        if row["panel_name"] == panel and row["design"] == design and row["model"] == model and row["K"] == k:
            return row
    return {}


def build_interpretation(rows: list[dict]) -> list[dict]:
    mkt_v1 = get_row(rows, "candidate_analysis_panel_v1", PRIMARY_DESIGN, "MKT")
    ipca5_v1 = get_row(rows, "candidate_analysis_panel_v1", PRIMARY_DESIGN, "IPCA K=5", "5")
    strict5 = ffloat(ipca5_v1.get("strict_forecast_R2", ""))
    return [
        {
            "row_name": "MKT baseline",
            "interpretation": f"TRACE equal-weight MKT held-out R2 is {ffloat(mkt_v1.get('mkt_R2')):.4f} for v1 under the primary design.",
            "whether_it_supports_IPCA_structure": "baseline only",
            "whether_it_supports_forecasting": "limited baseline diagnostic",
            "caveat": "MKT is a diagnostic TRACE equal-weight factor, not a final paper factor choice.",
        },
        *[
            {
                "row_name": f"IPCA K={k}",
                "interpretation": "Held-out-parameter R2 rises with K in the current audit."
                if k != "5"
                else "K=5 is strongest by held-out-parameter R2 in both v1 and v2.",
                "whether_it_supports_IPCA_structure": "yes, as a held-out-parameter x_t reconstruction diagnostic",
                "whether_it_supports_forecasting": "no direct forecast claim",
                "caveat": "Test-month factor returns are estimated from test-month x_t, so this is not strict return forecasting.",
            }
            for k in K_GRID
        ],
        {
            "row_name": "strict forecast diagnostic",
            "interpretation": f"Strict forecast R2 is near zero or negative; v1 K5 strict R2 is {strict5:.4f}.",
            "whether_it_supports_IPCA_structure": "not the primary structural test",
            "whether_it_supports_forecasting": "no",
            "caveat": "Uses prior average factor premia only, so it is much harder than held-out-parameter reconstruction.",
        },
    ]


def build_memo(model_rows: list[dict], v1v2_rows: list[dict]) -> str:
    v1_mkt = get_row(model_rows, "candidate_analysis_panel_v1", PRIMARY_DESIGN, "MKT")
    v2_mkt = get_row(model_rows, "candidate_analysis_panel_v2_diagnostic", PRIMARY_DESIGN, "MKT")
    v1_k5 = get_row(model_rows, "candidate_analysis_panel_v1", PRIMARY_DESIGN, "IPCA K=5", "5")
    v2_k5 = get_row(model_rows, "candidate_analysis_panel_v2_diagnostic", PRIMARY_DESIGN, "IPCA K=5", "5")
    v1_full5 = get_row(model_rows, "candidate_analysis_panel_v1", "full16_plus_constant", "IPCA K=5", "5")
    v2_full5 = get_row(model_rows, "candidate_analysis_panel_v2_diagnostic", "full16_plus_constant", "IPCA K=5", "5")
    source_type = v1_k5["notes"].split("diagnostic_type=", 1)[1].split(";", 1)[0]
    return f"""# IPCA OOS Model-Comparison Diagnostic Memo

This is an audit-only summary of existing diagnostics. It did not rerun IPCA,
create production model outputs, modify source/panel files, create a final
panel, apply scaling/caps/winsorization, or choose final
return/excess/model/K/DTD.

## Main Result

For the primary diagnostic design `rank_safe14_plus_constant`, held-out-parameter
IPCA improves over the TRACE equal-weight MKT diagnostic:

- v1 MKT R2 {float(v1_mkt['mkt_R2']):.4f} vs IPCA K=5 held-out R2 {float(v1_k5['heldout_parameter_R2']):.4f}
- v2 MKT R2 {float(v2_mkt['mkt_R2']):.4f} vs IPCA K=5 held-out R2 {float(v2_k5['heldout_parameter_R2']):.4f}

K=5 is strongest by held-out-parameter R2 in both panels. The v2 robustness
panel does not change that conclusion.

Source consistency note: these values are read directly from the current
`ipca_oos_kgrid_results.csv` rows with diagnostic type `{source_type}`. The
table uses the persisted CSV as the source of truth and does not rerun IPCA.

## In-Sample Versus Held-Out

- v1 K=5 in-sample minus held-out gap: {float(v1_k5['in_sample_minus_heldout']):.4f}
- v2 K=5 in-sample minus held-out gap: {float(v2_k5['in_sample_minus_heldout']):.4f}

The held-out fit is lower than the in-sample x_t reconstruction fit, as expected,
but remains high in this diagnostic.

## Strict Forecast

Strict forecast R2 is much lower:

- v1 K=5 strict R2: {float(v1_k5['strict_forecast_R2']):.4f}
- v2 K=5 strict R2: {float(v2_k5['strict_forecast_R2']):.4f}

This is expected because strict forecast uses prior information only and does not
estimate test-month factor returns from test-month x_t. It should not be mixed
with held-out-parameter R2.

## Sensitivity

The `full16_plus_constant` sensitivity also favors K=5:

- v1 full16 K=5 held-out R2: {float(v1_full5['heldout_parameter_R2']):.4f}
- v2 full16 K=5 held-out R2: {float(v2_full5['heldout_parameter_R2']):.4f}

`rank_safe14_plus_constant` remains the cleaner diagnostic design because it
uses the rank-safe characteristic set and includes the MATLAB-style CONSTANT.

## What Can Be Reported

It is reasonable to report that audit-only held-out-parameter IPCA diagnostics
fit x_t better than the TRACE equal-weight MKT diagnostic, with K=5 strongest in
this run.

## What Should Not Be Claimed

Do not claim a final model, final K, final outcome, final panel, or strict
forecasting success. These are diagnostic x_t model-comparison summaries, not a
final paper model-comparison table.

## Next Step

Before a final model-comparison table, either port the exact MATLAB IPCA routine
more literally or approve a production-style audit table that fixes the OOS
convention, panel scope, outcome, K grid, and reporting metrics.
"""


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in [
        IN_SAMPLE_FILE,
        OOS_KGRID_FILE,
        OOS_MKT_FILE,
        STRICT_FILE,
        MKT_SUMMARY_FILE,
        RANK_SAFE_COMPARISON_FILE,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    insample, heldout, strict, mkt = load_lookups()
    model_rows = build_model_table(insample, heldout, strict, mkt)
    v1v2_rows = build_v1_v2(model_rows)
    summary_rows = build_interpretation(model_rows)

    write_csv_rows(OUTPUT_DIR / "ipca_oos_model_comparison_table.csv", model_rows, MODEL_FIELDS)
    write_csv_rows(OUTPUT_DIR / "ipca_oos_v1_v2_comparison.csv", v1v2_rows, V1V2_FIELDS)
    write_csv_rows(OUTPUT_DIR / "ipca_oos_interpretation_summary.csv", summary_rows, SUMMARY_FIELDS)
    write_text(OUTPUT_DIR / "ipca_oos_model_comparison_memo.md", build_memo(model_rows, v1v2_rows))

    v1_k5 = get_row(model_rows, "candidate_analysis_panel_v1", PRIMARY_DESIGN, "IPCA K=5", "5")
    v2_k5 = get_row(model_rows, "candidate_analysis_panel_v2_diagnostic", PRIMARY_DESIGN, "IPCA K=5", "5")
    v1_mkt = get_row(model_rows, "candidate_analysis_panel_v1", PRIMARY_DESIGN, "MKT")
    v2_mkt = get_row(model_rows, "candidate_analysis_panel_v2_diagnostic", PRIMARY_DESIGN, "MKT")
    print("oos_model_comparison_table_status=PASS")
    print(f"v1_heldout_K5_R2={float(v1_k5['heldout_parameter_R2']):.6f}")
    print(f"v2_heldout_K5_R2={float(v2_k5['heldout_parameter_R2']):.6f}")
    print(
        "mkt_vs_ipca_v1="
        f"mkt={float(v1_mkt['mkt_R2']):.6f}|ipca_k5={float(v1_k5['heldout_parameter_R2']):.6f}|"
        f"improvement={float(v1_k5['improvement_vs_mkt']):.6f}"
    )
    print(
        "mkt_vs_ipca_v2="
        f"mkt={float(v2_mkt['mkt_R2']):.6f}|ipca_k5={float(v2_k5['heldout_parameter_R2']):.6f}|"
        f"improvement={float(v2_k5['improvement_vs_mkt']):.6f}"
    )
    print(
        "strict_forecast_summary="
        f"v1_k5={float(v1_k5['strict_forecast_R2']):.6f}|v2_k5={float(v2_k5['strict_forecast_R2']):.6f}"
    )
    print("recommended_interpretation=heldout_parameter_IPCA_supports_x_t_structure_not_strict_forecast_success")
    print("next_step=approve_fixed_oos_convention_or_port_exact_matlab_ipca_before_final_table")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
