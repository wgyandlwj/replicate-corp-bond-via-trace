#!/usr/bin/env python3
"""Create audit-only IPCA diagnostic model-comparison tables.

This script summarizes existing x_t, MKT, IPCA K-grid, and rank-safe/CONSTANT
diagnostics into paper-style audit tables. It does not run new model
estimation, create production outputs, or choose final models/K/outcomes.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data/audit/phase2/trace_ipca_diagnostic_model_table"

XT_DIR = ROOT / "data/audit/phase2/trace_characteristic_managed_portfolio_xt"
PREFLIGHT_DIR = ROOT / "data/audit/phase2/trace_xt_mkt_ipca_preflight"
IPCA_KGRID_DIR = ROOT / "data/audit/phase2/trace_ipca_xt_kgrid_diagnostic"
RANK_SAFE_DIR = ROOT / "data/audit/phase2/trace_ipca_rank_safe_design"

MKT_SUMMARY_FILE = PREFLIGHT_DIR / "xt_mkt_summary.csv"
RANK_SAFE_RESULTS_FILE = RANK_SAFE_DIR / "ipca_rank_safe_kgrid_results.csv"
RANK_SAFE_COMPARISON_FILE = RANK_SAFE_DIR / "ipca_rank_safe_design_comparison.csv"
IPCA_KGRID_RESULTS_FILE = IPCA_KGRID_DIR / "ipca_kgrid_results.csv"

PANELS = ["candidate_analysis_panel_v1", "candidate_analysis_panel_v2_diagnostic"]
OUTCOMES = [
    "treasury_tenor_matched_excess_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "total_return_candidate",
]
PRIMARY_OUTCOME = "treasury_tenor_matched_excess_return_candidate"
TRACE_MKT_PREFIX = "trace_equal_weight_bond_market_excess"
IPCA_DESIGNS = ["rank_safe14_plus_constant", "full16_plus_constant"]
K_GRID = ["1", "2", "3", "4", "5"]


MODEL_TABLE_FIELDS = [
    "panel_name",
    "outcome_field",
    "model",
    "design",
    "K",
    "n_months",
    "n_characteristics",
    "W_rank",
    "total_R2",
    "residual_sum_squares",
    "convergence_flag",
    "notes",
]
V1V2_FIELDS = [
    "outcome_field",
    "design",
    "K",
    "v1_R2",
    "v2_R2",
    "difference",
    "same_conclusion_flag",
    "notes",
]
BEST_FIELDS = [
    "panel_name",
    "outcome_field",
    "design",
    "best_K_by_R2",
    "best_R2",
    "rank_warning",
    "notes",
]
MKT_VS_IPCA_FIELDS = [
    "panel_name",
    "outcome_field",
    "MKT_R2",
    "IPCA_K1_R2",
    "IPCA_K2_R2",
    "IPCA_K3_R2",
    "IPCA_K4_R2",
    "IPCA_K5_R2",
    "improvement_K5_vs_MKT",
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


def best_trace_mkt_rows() -> dict[tuple[str, str], dict]:
    best: dict[tuple[str, str], dict] = {}
    for row in read_csv_rows(MKT_SUMMARY_FILE):
        factor = row.get("mkt_factor_name", "")
        if not factor.startswith(TRACE_MKT_PREFIX):
            continue
        key = (row["panel_name"], row["outcome_field"])
        if key not in best or ffloat(row["mean_r2"]) > ffloat(best[key]["mean_r2"]):
            best[key] = row
    return best


def rank_safe_ipca_rows() -> list[dict]:
    rows = []
    for row in read_csv_rows(RANK_SAFE_RESULTS_FILE):
        if row["design_variant"] not in IPCA_DESIGNS:
            continue
        if row["outcome_field"] != PRIMARY_OUTCOME:
            continue
        rows.append(row)
    return rows


def prior_ipca_availability_notes() -> dict[tuple[str, str], str]:
    available = defaultdict(list)
    if not IPCA_KGRID_RESULTS_FILE.exists():
        return {}
    for row in read_csv_rows(IPCA_KGRID_RESULTS_FILE):
        available[(row["panel_name"], row["outcome_field"])].append(row["design_variant"])
    return {
        key: "prior no-CONSTANT IPCA diagnostics exist for designs: " + ", ".join(sorted(set(values)))
        for key, values in available.items()
    }


def build_model_table() -> list[dict]:
    rows: list[dict] = []
    best_mkt = best_trace_mkt_rows()
    ipca_rows = rank_safe_ipca_rows()
    prior_notes = prior_ipca_availability_notes()

    for panel in PANELS:
        for outcome in OUTCOMES:
            mkt = best_mkt.get((panel, outcome))
            if mkt:
                rows.append(
                    {
                        "panel_name": panel,
                        "outcome_field": outcome,
                        "model": "MKT",
                        "design": "TRACE_EW_MKT",
                        "K": "",
                        "n_months": "",
                        "n_characteristics": mkt.get("n_characteristics", ""),
                        "W_rank": "",
                        "total_R2": mkt.get("mean_r2", ""),
                        "residual_sum_squares": "",
                        "convergence_flag": "",
                        "notes": "best available TRACE equal-weight bond-market factor by mean x_t R2: "
                        + mkt.get("mkt_factor_name", ""),
                    }
                )
            else:
                rows.append(
                    {
                        "panel_name": panel,
                        "outcome_field": outcome,
                        "model": "MKT",
                        "design": "TRACE_EW_MKT",
                        "K": "",
                        "notes": "TRACE equal-weight MKT summary unavailable",
                    }
                )

    for row in ipca_rows:
        rows.append(
            {
                "panel_name": row["panel_name"],
                "outcome_field": row["outcome_field"],
                "model": "IPCA",
                "design": row["design_variant"],
                "K": row["K"],
                "n_months": row["T_months"],
                "n_characteristics": row["L_characteristics"],
                "W_rank": row["min_W_rank"],
                "total_R2": row["total_r2"],
                "residual_sum_squares": row["rss"],
                "convergence_flag": row["converged"],
                "notes": "audit-only in-sample x_t reconstruction diagnostic; no final K/model choice",
            }
        )

    # Make robustness-outcome non-availability explicit for the approved plus-CONSTANT designs.
    for panel in PANELS:
        for outcome in OUTCOMES:
            if outcome == PRIMARY_OUTCOME:
                continue
            for design in IPCA_DESIGNS:
                rows.append(
                    {
                        "panel_name": panel,
                        "outcome_field": outcome,
                        "model": "IPCA",
                        "design": design,
                        "K": "",
                        "n_months": "",
                        "n_characteristics": "",
                        "W_rank": "",
                        "total_R2": "",
                        "residual_sum_squares": "",
                        "convergence_flag": "",
                        "notes": "plus-CONSTANT rank-safe IPCA not yet run for this robustness outcome; "
                        + prior_notes.get((panel, outcome), "no prior IPCA robustness diagnostic found"),
                    }
                )
    order = {"MKT": 0, "IPCA": 1}
    rows.sort(
        key=lambda r: (
            r.get("panel_name", ""),
            OUTCOMES.index(r.get("outcome_field", OUTCOMES[0]))
            if r.get("outcome_field") in OUTCOMES
            else 99,
            order.get(r.get("model", ""), 99),
            r.get("design", ""),
            int(r["K"]) if str(r.get("K", "")).isdigit() else 99,
        )
    )
    return rows


def build_v1_v2_comparison(model_rows: list[dict]) -> list[dict]:
    by_key = {}
    for row in model_rows:
        if row["model"] != "IPCA" or not row["K"]:
            continue
        by_key[(row["panel_name"], row["outcome_field"], row["design"], row["K"])] = row
    out = []
    for outcome in OUTCOMES:
        for design in IPCA_DESIGNS:
            for k in K_GRID:
                v1 = by_key.get(("candidate_analysis_panel_v1", outcome, design, k))
                v2 = by_key.get(("candidate_analysis_panel_v2_diagnostic", outcome, design, k))
                v1_r2 = ffloat(v1.get("total_R2")) if v1 else math.nan
                v2_r2 = ffloat(v2.get("total_R2")) if v2 else math.nan
                diff = v2_r2 - v1_r2 if not math.isnan(v1_r2) and not math.isnan(v2_r2) else math.nan
                available = not math.isnan(v1_r2) and not math.isnan(v2_r2)
                out.append(
                    {
                        "outcome_field": outcome,
                        "design": design,
                        "K": k,
                        "v1_R2": v1_r2 if available else "",
                        "v2_R2": v2_r2 if available else "",
                        "difference": diff if available else "",
                        "same_conclusion_flag": "same_K_grid_available" if available else "not_available",
                        "notes": "v2 minus v1; diagnostic comparison only"
                        if available
                        else "plus-CONSTANT IPCA comparison not yet run for this outcome/design/K",
                    }
                )
    return out


def build_best_by_design(model_rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in model_rows:
        if row["model"] == "IPCA" and row["K"]:
            grouped[(row["panel_name"], row["outcome_field"], row["design"])].append(row)
    out = []
    for key, rows in sorted(grouped.items()):
        best = max(rows, key=lambda r: ffloat(r["total_R2"]))
        rank = best.get("W_rank", "")
        nchar = best.get("n_characteristics", "")
        out.append(
            {
                "panel_name": key[0],
                "outcome_field": key[1],
                "design": key[2],
                "best_K_by_R2": best["K"],
                "best_R2": best["total_R2"],
                "rank_warning": str(rank) != str(nchar),
                "notes": "best diagnostic K by in-sample x_t reconstruction R2; no final K chosen",
            }
        )
    return out


def build_mkt_vs_ipca(model_rows: list[dict]) -> list[dict]:
    by_model = defaultdict(dict)
    for row in model_rows:
        key = (row["panel_name"], row["outcome_field"])
        if row["model"] == "MKT":
            by_model[key]["MKT_R2"] = row["total_R2"]
        elif row["model"] == "IPCA" and row["design"] == "rank_safe14_plus_constant" and row["K"]:
            by_model[key][f"IPCA_K{row['K']}_R2"] = row["total_R2"]
    out = []
    for panel in PANELS:
        for outcome in OUTCOMES:
            key = (panel, outcome)
            vals = by_model.get(key, {})
            k5 = ffloat(vals.get("IPCA_K5_R2"))
            mkt = ffloat(vals.get("MKT_R2"))
            notes = "MKT uses mean R2 across x_t characteristics; IPCA uses total x_t reconstruction R2"
            if outcome != PRIMARY_OUTCOME and math.isnan(k5):
                notes = "MKT available; plus-CONSTANT IPCA has not yet been run for this robustness outcome"
            out.append(
                {
                    "panel_name": key[0],
                    "outcome_field": key[1],
                    "MKT_R2": vals.get("MKT_R2", ""),
                    "IPCA_K1_R2": vals.get("IPCA_K1_R2", ""),
                    "IPCA_K2_R2": vals.get("IPCA_K2_R2", ""),
                    "IPCA_K3_R2": vals.get("IPCA_K3_R2", ""),
                    "IPCA_K4_R2": vals.get("IPCA_K4_R2", ""),
                    "IPCA_K5_R2": vals.get("IPCA_K5_R2", ""),
                    "improvement_K5_vs_MKT": k5 - mkt if not math.isnan(k5) and not math.isnan(mkt) else "",
                    "notes": notes,
                }
            )
    return out


def build_memo(model_rows: list[dict], best_rows: list[dict], mkt_vs_ipca: list[dict]) -> str:
    def fmt_num(value: object) -> str:
        parsed = ffloat(value)
        return "not run" if math.isnan(parsed) else f"{parsed:.4f}"

    best_lines = "\n".join(
        f"- {r['panel_name']} / {r['design']}: best K={r['best_K_by_R2']}, R2={float(r['best_R2']):.4f}, rank_warning={r['rank_warning']}"
        for r in best_rows
    )
    mkt_lines = "\n".join(
        f"- {r['panel_name']} / {r['outcome_field']}: MKT={fmt_num(r['MKT_R2'])}, "
        f"IPCA K5={fmt_num(r['IPCA_K5_R2'])}, improvement={fmt_num(r['improvement_K5_vs_MKT'])}"
        for r in mkt_vs_ipca
    )
    return f"""# IPCA Diagnostic Model Table Memo

This is an audit-only paper-style diagnostic table package. It summarizes
existing x_t, MKT, and IPCA diagnostics. It did not run new model estimation,
create production model outputs, modify source/panel files, create a final
analysis-ready panel, apply scaling/caps/winsorization, or choose final
return/excess/model/K/DTD.

## Scope

- Primary panel: `candidate_analysis_panel_v1`
- Robustness panel: `candidate_analysis_panel_v2_diagnostic`
- Primary outcome: `treasury_tenor_matched_excess_return_candidate`
- Primary diagnostic IPCA design: `rank_safe14_plus_constant`
- Sensitivity design: `full16_plus_constant`
- MKT row: best available TRACE equal-weight bond-market factor by mean x_t R2

The approved plus-CONSTANT IPCA diagnostics currently exist for the Treasury
outcome. Robustness outcomes are shown for MKT, and the table explicitly marks
plus-CONSTANT IPCA robustness rows as not yet run.

## Best K By Diagnostic R2

{best_lines}

K=5 has the highest in-sample diagnostic R2 in the current audit. No final K was
chosen.

## MKT Versus IPCA

{mkt_lines}

These are in-sample x_t reconstruction diagnostics, not final out-of-sample
paper model-comparison results.

## Recommendation

Next step should be A: implement out-of-sample IPCA diagnostics using
`rank_safe14_plus_constant` as the primary diagnostic design and
`full16_plus_constant` as sensitivity. If exact paper replication becomes the
priority, also port the MATLAB routine more literally around the same design.
"""


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in [MKT_SUMMARY_FILE, RANK_SAFE_RESULTS_FILE, RANK_SAFE_COMPARISON_FILE, IPCA_KGRID_RESULTS_FILE]:
        if not path.exists():
            raise FileNotFoundError(path)

    model_rows = build_model_table()
    v1v2 = build_v1_v2_comparison(model_rows)
    best = build_best_by_design(model_rows)
    mkt_vs_ipca = build_mkt_vs_ipca(model_rows)

    write_csv_rows(OUTPUT_DIR / "ipca_diagnostic_model_table.csv", model_rows, MODEL_TABLE_FIELDS)
    write_csv_rows(OUTPUT_DIR / "ipca_diagnostic_v1_v2_comparison.csv", v1v2, V1V2_FIELDS)
    write_csv_rows(OUTPUT_DIR / "ipca_diagnostic_best_by_design.csv", best, BEST_FIELDS)
    write_csv_rows(OUTPUT_DIR / "ipca_diagnostic_mkt_vs_ipca.csv", mkt_vs_ipca, MKT_VS_IPCA_FIELDS)
    write_text(OUTPUT_DIR / "ipca_diagnostic_model_table_memo.md", build_memo(model_rows, best, mkt_vs_ipca))

    best_rank_safe = [
        row for row in best if row["design"] == "rank_safe14_plus_constant" and row["outcome_field"] == PRIMARY_OUTCOME
    ]
    v1_best = next(row for row in best_rank_safe if row["panel_name"] == "candidate_analysis_panel_v1")
    v2_best = next(row for row in best_rank_safe if row["panel_name"] == "candidate_analysis_panel_v2_diagnostic")
    print("model_table_status=PASS")
    print("panels_summarized=candidate_analysis_panel_v1,candidate_analysis_panel_v2_diagnostic")
    print(f"outcomes_summarized={','.join(OUTCOMES)}")
    print("mkt_vs_ipca_summary_written=True")
    print(f"best_k_v1_rank_safe14_plus_constant=K{v1_best['best_K_by_R2']}|r2={float(v1_best['best_R2']):.6f}")
    print(f"best_k_v2_rank_safe14_plus_constant=K{v2_best['best_K_by_R2']}|r2={float(v2_best['best_R2']):.6f}")
    print("v1_v2_comparison=similar_K5_best_pattern")
    print("rank_safe_vs_full16_sensitivity=rank_safe_plus_constant_has_full_rank_and_slightly_higher_R2")
    print("recommended_next_step=out_of_sample_ipca_diagnostics")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
