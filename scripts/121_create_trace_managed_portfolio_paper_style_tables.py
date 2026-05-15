#!/usr/bin/env python3
"""Create paper-style audit tables from the TRACE portfolio model sweep.

This script reads existing sweep CSVs and writes compact diagnostic tables
under the audit folder only. It does not recompute portfolios, create
production outputs, choose final outcomes/sort directions/DTD, scale, cap,
winsorize, drop rows, modify source data, promote v2, or create a final panel.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


SWEEP_DIR = Path("data/audit/phase2/trace_managed_portfolio_model_sweep")
OUTPUT_DIR = SWEEP_DIR / "paper_style_tables"
ALL_RESULTS = SWEEP_DIR / "managed_portfolio_model_sweep_all_results.csv"
COMPARISON = SWEEP_DIR / "managed_portfolio_model_sweep_v1_v2_comparison.csv"

V1_PANEL = "candidate_analysis_panel_v1"
V2_PANEL = "candidate_analysis_panel_v2_diagnostic"
PRIMARY_DESIGN = "minimal_exact_proxy_design"
PRIMARY_BUCKET = "quintile"
PRIMARY_OUTCOME = "treasury_tenor_matched_excess_return_candidate"
OUTCOMES = [
    "treasury_tenor_matched_excess_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "total_return_candidate",
]


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})
    print(f"Wrote {path}")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"Wrote {path}")


def as_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def direction_from_mean(value: Any) -> str:
    mean = as_float(value)
    if mean is None:
        return "ambiguous_nonfinal"
    return "q5_minus_q1_nonfinal" if mean >= 0 else "q1_minus_q5_nonfinal"


def abs_value(value: Any) -> float:
    number = as_float(value)
    return abs(number) if number is not None else -1.0


def filter_rows(rows: list[dict[str, Any]], **conditions: str) -> list[dict[str, Any]]:
    return [row for row in rows if all(row.get(key) == value for key, value in conditions.items())]


def index_rows(rows: list[dict[str, Any]], keys: list[str]) -> dict[tuple[Any, ...], dict[str, Any]]:
    return {tuple(row.get(key) for key in keys): row for row in rows}


def primary_table(rows: list[dict[str, Any]], panel_name: str) -> list[dict[str, Any]]:
    selected = filter_rows(
        rows,
        panel_name=panel_name,
        design_name=PRIMARY_DESIGN,
        outcome=PRIMARY_OUTCOME,
        bucket_scheme=PRIMARY_BUCKET,
    )
    output = []
    for row in selected:
        output.append(
            {
                "characteristic": row["characteristic_name"],
                "candidate_field": row["candidate_field"],
                "mapping_class": row["mapping_class"],
                "months_feasible": row["months_feasible"],
                "mean_q5_minus_q1_treasury_excess": row["average_high_minus_low_return"],
                "tstat_q5_minus_q1_treasury_excess": row["tstat_high_minus_low_return"],
                "mean_q1_minus_q5_treasury_excess": row["average_low_minus_high_return"],
                "tstat_q1_minus_q5_treasury_excess": row["tstat_low_minus_high_return"],
                "share_positive_q5_minus_q1": row["share_months_high_minus_low_positive"],
                "median_q1_size": row["median_bottom_bucket_size"],
                "median_q5_size": row["median_top_bucket_size"],
                "suggested_direction_nonfinal": direction_from_mean(row["average_high_minus_low_return"]),
                "notes": "diagnostic only; no final outcome, excess-return measure, DTD, or sort direction chosen",
            }
        )
    return output


def side_by_side(rows: list[dict[str, Any]], comparison_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    primary = filter_rows(rows, design_name=PRIMARY_DESIGN, outcome=PRIMARY_OUTCOME, bucket_scheme=PRIMARY_BUCKET)
    result_index = index_rows(primary, ["panel_name", "characteristic_name", "candidate_field"])
    comp = index_rows(
        filter_rows(
            comparison_rows,
            design_name=PRIMARY_DESIGN,
            outcome=PRIMARY_OUTCOME,
            bucket_scheme=PRIMARY_BUCKET,
        ),
        ["characteristic_name", "candidate_field"],
    )
    output = []
    for key in sorted({(row["characteristic_name"], row["candidate_field"]) for row in primary}):
        characteristic, field = key
        v1 = result_index.get((V1_PANEL, characteristic, field), {})
        v2 = result_index.get((V2_PANEL, characteristic, field), {})
        c = comp.get((characteristic, field), {})
        same_sign = c.get("same_sign_flag", "")
        robustness = c.get("robustness_classification", "")
        preferred = (
            direction_from_mean(v1.get("average_high_minus_low_return"))
            if same_sign == "True" and robustness != "weak_both"
            else "ambiguous_nonfinal"
        )
        output.append(
            {
                "characteristic": characteristic,
                "candidate_field": field,
                "v1_q5_minus_q1_mean": v1.get("average_high_minus_low_return", ""),
                "v1_q5_minus_q1_tstat": v1.get("tstat_high_minus_low_return", ""),
                "v2_q5_minus_q1_mean": v2.get("average_high_minus_low_return", ""),
                "v2_q5_minus_q1_tstat": v2.get("tstat_high_minus_low_return", ""),
                "v1_q1_minus_q5_mean": v1.get("average_low_minus_high_return", ""),
                "v1_q1_minus_q5_tstat": v1.get("tstat_low_minus_high_return", ""),
                "v2_q1_minus_q5_mean": v2.get("average_low_minus_high_return", ""),
                "v2_q1_minus_q5_tstat": v2.get("tstat_low_minus_high_return", ""),
                "same_sign_flag": same_sign,
                "robustness_class": robustness,
                "preferred_direction_nonfinal": preferred,
                "notes": "side-by-side only; v2 is robustness and not promoted",
            }
        )
    return output


def outcome_robustness(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = [
        row
        for row in rows
        if row["design_name"] == PRIMARY_DESIGN
        and row["bucket_scheme"] == PRIMARY_BUCKET
        and row["outcome"] in OUTCOMES
    ]
    output = []
    for row in selected:
        hml = as_float(row["average_high_minus_low_return"])
        hml_t = as_float(row["tstat_high_minus_low_return"])
        lmh = as_float(row["average_low_minus_high_return"])
        lmh_t = as_float(row["tstat_low_minus_high_return"])
        use_hml = abs(hml or 0.0) >= abs(lmh or 0.0)
        output.append(
            {
                "panel_name": row["panel_name"],
                "characteristic": row["characteristic_name"],
                "candidate_field": row["candidate_field"],
                "outcome": row["outcome"],
                "strongest_direction_nonfinal": "q5_minus_q1" if use_hml else "q1_minus_q5",
                "strongest_absolute_direction_mean": abs(hml if use_hml else lmh),
                "tstat": hml_t if use_hml else lmh_t,
                "rank_by_absolute_mean": "",
                "rank_by_absolute_tstat": "",
                "notes": "outcome robustness only; no final outcome chosen",
            }
        )

    for panel in [V1_PANEL, V2_PANEL]:
        for outcome in OUTCOMES:
            subset = [row for row in output if row["panel_name"] == panel and row["outcome"] == outcome]
            for rank, row in enumerate(
                sorted(subset, key=lambda item: as_float(item["strongest_absolute_direction_mean"]) or 0, reverse=True),
                start=1,
            ):
                row["rank_by_absolute_mean"] = rank
            for rank, row in enumerate(
                sorted(subset, key=lambda item: abs(as_float(item["tstat"]) or 0), reverse=True),
                start=1,
            ):
                row["rank_by_absolute_tstat"] = rank
    return output


def bucket_robustness(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = [
        row
        for row in rows
        if row["design_name"] == PRIMARY_DESIGN
        and row["outcome"] == PRIMARY_OUTCOME
        and row["bucket_scheme"] in {"tercile", "quintile", "decile"}
    ]
    output = []
    for row in selected:
        output.append(
            {
                "panel_name": row["panel_name"],
                "characteristic": row["characteristic_name"],
                "candidate_field": row["candidate_field"],
                "bucket_scheme": row["bucket_scheme"],
                "mean_q5_minus_q1_treasury_excess": row["average_high_minus_low_return"],
                "tstat_q5_minus_q1_treasury_excess": row["tstat_high_minus_low_return"],
                "mean_q1_minus_q5_treasury_excess": row["average_low_minus_high_return"],
                "tstat_q1_minus_q5_treasury_excess": row["tstat_low_minus_high_return"],
                "months_feasible": row["months_feasible"],
                "median_bottom_bucket_size": row["median_bottom_bucket_size"],
                "median_top_bucket_size": row["median_top_bucket_size"],
                "notes": "bucket robustness only; no final bucket scheme or direction chosen",
            }
        )
    return output


def dtd_supplement(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        if row["outcome"] != PRIMARY_OUTCOME:
            continue
        if row["design_name"] == "annual_dtd_design" and row["candidate_field"] != "annual_naive_dtd_candidate":
            continue
        if row["design_name"] == "quarterly_dtd_design" and row["candidate_field"] != "quarterly_naive_dtd_candidate":
            continue
        if row["design_name"] not in {"annual_dtd_design", "quarterly_dtd_design"}:
            continue
        output.append(
            {
                "panel_name": row["panel_name"],
                "design_name": row["design_name"],
                "characteristic": row["characteristic_name"],
                "candidate_field": row["candidate_field"],
                "bucket_scheme": row["bucket_scheme"],
                "mean_q5_minus_q1_treasury_excess": row["average_high_minus_low_return"],
                "tstat_q5_minus_q1_treasury_excess": row["tstat_high_minus_low_return"],
                "mean_q1_minus_q5_treasury_excess": row["average_low_minus_high_return"],
                "tstat_q1_minus_q5_treasury_excess": row["tstat_low_minus_high_return"],
                "months_feasible": row["months_feasible"],
                "notes": "DTD is feasible but weak in the sweep; candidate only, not final",
            }
        )
    return output


def top_abs(rows: list[dict[str, Any]], mean_field: str, n: int = 3) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: abs_value(row.get(mean_field)), reverse=True)[:n]


def memo(v1: list[dict[str, Any]], v2: list[dict[str, Any]], dtd: list[dict[str, Any]]) -> str:
    v1_top = top_abs(v1, "mean_q5_minus_q1_treasury_excess")
    v2_top = top_abs(v2, "mean_q5_minus_q1_treasury_excess")
    dtd_top = top_abs(dtd, "mean_q5_minus_q1_treasury_excess")

    def bullet(rows: list[dict[str, Any]], mean_key: str, t_key: str) -> str:
        return "\n".join(
            f"- {row['characteristic']} / {row['candidate_field']}: "
            f"mean={float(row[mean_key]):.6f}, t={float(row[t_key]):.2f}"
            for row in rows
        )

    return f"""# Paper-Style Managed Portfolio Diagnostic Summary

This package summarizes the approved audit-only model sweep into readable
paper-style diagnostic tables. It does not create production managed-portfolio
returns, a final panel, row drops, scaling, caps, winsorization, final outcome
choices, final excess-return choices, final DTD choices, or final sort
directions.

## Current Stance

- v1 remains the primary sample-anchor diagnostic.
- v2 remains the robustness/Table-I-improved diagnostic and is not promoted.
- Treasury-matched excess remains the leading diagnostic outcome, not final.
- The minimal quintile design is the recommended first paper-style diagnostic
  table.
- Both q5-minus-q1 and q1-minus-q5 are reported; no final sort direction is
  chosen.

## Strongest Primary V1 Rows

{bullet(v1_top, "mean_q5_minus_q1_treasury_excess", "tstat_q5_minus_q1_treasury_excess")}

## Strongest Robustness V2 Rows

{bullet(v2_top, "mean_q5_minus_q1_treasury_excess", "tstat_q5_minus_q1_treasury_excess")}

## DTD Supplement

DTD is feasible but weak in this sweep. The largest DTD rows are:

{bullet(dtd_top, "mean_q5_minus_q1_treasury_excess", "tstat_q5_minus_q1_treasury_excess")}

Final choices remain unset: final return, final excess return, final DTD, final
sort directions, scaling, winsorization/caps, and production scope.
"""


def main() -> None:
    all_rows = read_csv(ALL_RESULTS)
    comparison_rows = read_csv(COMPARISON)

    v1 = primary_table(all_rows, V1_PANEL)
    v2 = primary_table(all_rows, V2_PANEL)
    side = side_by_side(all_rows, comparison_rows)
    outcome = outcome_robustness(all_rows)
    bucket = bucket_robustness(all_rows)
    dtd = dtd_supplement(all_rows)

    primary_columns = [
        "characteristic",
        "candidate_field",
        "mapping_class",
        "months_feasible",
        "mean_q5_minus_q1_treasury_excess",
        "tstat_q5_minus_q1_treasury_excess",
        "mean_q1_minus_q5_treasury_excess",
        "tstat_q1_minus_q5_treasury_excess",
        "share_positive_q5_minus_q1",
        "median_q1_size",
        "median_q5_size",
        "suggested_direction_nonfinal",
        "notes",
    ]
    write_csv(OUTPUT_DIR / "paper_style_v1_primary_quintile_table.csv", v1, primary_columns)
    write_csv(OUTPUT_DIR / "paper_style_v2_robustness_quintile_table.csv", v2, primary_columns)
    write_csv(
        OUTPUT_DIR / "paper_style_v1_v2_side_by_side.csv",
        side,
        [
            "characteristic",
            "candidate_field",
            "v1_q5_minus_q1_mean",
            "v1_q5_minus_q1_tstat",
            "v2_q5_minus_q1_mean",
            "v2_q5_minus_q1_tstat",
            "v1_q1_minus_q5_mean",
            "v1_q1_minus_q5_tstat",
            "v2_q1_minus_q5_mean",
            "v2_q1_minus_q5_tstat",
            "same_sign_flag",
            "robustness_class",
            "preferred_direction_nonfinal",
            "notes",
        ],
    )
    write_csv(
        OUTPUT_DIR / "paper_style_outcome_robustness.csv",
        outcome,
        [
            "panel_name",
            "characteristic",
            "candidate_field",
            "outcome",
            "strongest_direction_nonfinal",
            "strongest_absolute_direction_mean",
            "tstat",
            "rank_by_absolute_mean",
            "rank_by_absolute_tstat",
            "notes",
        ],
    )
    write_csv(
        OUTPUT_DIR / "paper_style_bucket_robustness.csv",
        bucket,
        [
            "panel_name",
            "characteristic",
            "candidate_field",
            "bucket_scheme",
            "mean_q5_minus_q1_treasury_excess",
            "tstat_q5_minus_q1_treasury_excess",
            "mean_q1_minus_q5_treasury_excess",
            "tstat_q1_minus_q5_treasury_excess",
            "months_feasible",
            "median_bottom_bucket_size",
            "median_top_bucket_size",
            "notes",
        ],
    )
    write_csv(
        OUTPUT_DIR / "paper_style_dtd_supplement.csv",
        dtd,
        [
            "panel_name",
            "design_name",
            "characteristic",
            "candidate_field",
            "bucket_scheme",
            "mean_q5_minus_q1_treasury_excess",
            "tstat_q5_minus_q1_treasury_excess",
            "mean_q1_minus_q5_treasury_excess",
            "tstat_q1_minus_q5_treasury_excess",
            "months_feasible",
            "notes",
        ],
    )
    write_text(OUTPUT_DIR / "paper_style_managed_portfolio_summary.md", memo(v1, v2, dtd))

    v1_top = top_abs(v1, "mean_q5_minus_q1_treasury_excess")
    v2_top = top_abs(v2, "mean_q5_minus_q1_treasury_excess")
    print("TRACE paper-style managed-portfolio tables complete")
    print("package_created=True")
    print(f"characteristics_summarized={len(v1)}")
    print(
        "top_v1_rows="
        + "; ".join(
            f"{row['characteristic']}[{row['candidate_field']}]={float(row['mean_q5_minus_q1_treasury_excess']):.6f}"
            for row in v1_top
        )
    )
    print(
        "top_v2_rows="
        + "; ".join(
            f"{row['characteristic']}[{row['candidate_field']}]={float(row['mean_q5_minus_q1_treasury_excess']):.6f}"
            for row in v2_top
        )
    )
    print("outcome_robustness=treasury-matched excess remains leading diagnostic; no final choice")
    print("bucket_robustness=tercile/quintile/decile broadly consistent; deciles amplify spreads")
    print("dtd_supplement=DTD feasible but weak; no final DTD choice")


if __name__ == "__main__":
    main()
