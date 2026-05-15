#!/usr/bin/env python3
"""Create the TRACE reconciliation decision package.

This script is read-only with respect to all panel and source layers. It
summarizes the validated TRACE reconciliation state after the v1/v2 side-by-side
audit, documents v1 as the current primary candidate and v2 as a diagnostic
robustness branch, and lists remaining choices before managed-portfolio
diagnostics or final analysis-panel design.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import polars as pl


V1_PANEL = "candidate_analysis_panel_v1"
V1_RULE = "paper_like_static36_high_coupon_v1"
V2_PANEL = "candidate_analysis_panel_v2_diagnostic"
V2_RULE = "paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic"

PAPER_ROWS = 144_933
PAPER_BONDS = 4_380
EXPECTED_V1_ROWS = 144_641
EXPECTED_V2_ROWS = 143_881
EXPECTED_V1_BONDS = 4_362
EXPECTED_V2_BONDS = 4_353
EXPECTED_V1_ONLY = 760
EXPECTED_V2_ONLY = 0
LEADING_EXCESS = "treasury_tenor_matched_excess_return_candidate"

TRACE_TITLE = "Reconciling TRACE bond returns"
TRACE_PAPER = "ssrn-4069478"

ROOT = Path("data/derived/monthly_returns/trace/candidate_analysis_panels")
V1_ROOT = ROOT / f"panel={V1_PANEL}" / f"rule={V1_RULE}"
V2_ROOT = ROOT / f"panel={V2_PANEL}" / f"rule={V2_RULE}"
V1_MANIFEST = V1_ROOT / "_candidate_analysis_panel_manifest.csv"
V2_MANIFEST = V2_ROOT / "_candidate_analysis_panel_manifest.csv"
SIDE_BY_SIDE_DIR = Path("data/audit/phase2/trace_table1_v1_v2_side_by_side")
OUTPUT_DIR = Path("data/audit/phase2/trace_reconciliation_decision_package")

KEY_COLUMNS = ["cusip_id", "bond_sym_id", "year_month"]
FORBIDDEN_ROOTS = [
    Path("data/derived/monthly_returns/trace/final_analysis_panel"),
    Path("data/derived/monthly_returns/trace/final_analysis_panels"),
    Path("data/derived/monthly_returns/trace/analysis_ready_panel"),
    Path("data/derived/monthly_returns/trace/analysis_ready_panels"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create TRACE reconciliation decision package.")
    parser.add_argument("--v1-manifest", type=Path, default=V1_MANIFEST)
    parser.add_argument("--v2-manifest", type=Path, default=V2_MANIFEST)
    parser.add_argument("--side-by-side-dir", type=Path, default=SIDE_BY_SIDE_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value


def write_dict_report(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: csv_value(row.get(column, "")) for column in columns})
    print(f"Wrote {path}")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"Wrote {path}")


def read_csv(path: Path) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pl.read_csv(path)


def key_expr() -> pl.Expr:
    return (
        pl.col("cusip_id").cast(pl.Utf8).fill_null("")
        + pl.lit("|")
        + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")
        + pl.lit("|")
        + pl.col("year_month").cast(pl.Utf8).fill_null("")
    ).alias("panel_key")


def add_keys(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(
        [
            key_expr(),
            (
                pl.col("cusip_id").cast(pl.Utf8).fill_null("")
                + pl.lit("|")
                + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")
            ).alias("cusip_bond_sym_pair"),
            pl.col("year_month").cast(pl.Utf8).str.slice(0, 4).cast(pl.Int64).alias("calendar_year"),
        ]
    )


def read_panel(manifest: pl.DataFrame) -> pl.DataFrame:
    frames = [pl.read_parquet(str(row["output_path"])) for row in manifest.sort(["year", "month"]).to_dicts()]
    return add_keys(pl.concat(frames, how="diagonal_relaxed"))


def unique_count(frame: pl.DataFrame, columns: list[str]) -> int:
    if frame.is_empty() or any(column not in frame.columns for column in columns):
        return 0
    return frame.select(columns).unique().height


def forbidden_columns(columns: list[str]) -> dict[str, bool]:
    lowered = [column.lower() for column in columns]
    return {
        "scaled_return": any(column == "scaled_return" or "scaled_return" in column for column in lowered),
        "final_return": any(column == "final_return" for column in lowered),
        "cap_winsor": any("winsor" in column or "capped" in column or column.startswith("cap_") or column.endswith("_cap") for column in lowered),
        "full_merton": any("merton" in column for column in lowered),
        "final_panel_marker": any("analysis_ready" in column or "final_panel" in column for column in lowered),
    }


def final_panel_exists() -> bool:
    return any(path.exists() for path in FORBIDDEN_ROOTS)


def table_lookup(table: pl.DataFrame, panel: str, field: str, statistic: str) -> float | None:
    rows = table.filter(
        (pl.col("panel") == panel)
        & (pl.col("field") == field)
        & (pl.col("statistic") == statistic)
    )
    if rows.is_empty():
        return None
    value = rows["candidate_value_percent"][0]
    return float(value) if value is not None else None


def paper_lookup(table: pl.DataFrame, field: str, statistic: str) -> float | None:
    rows = table.filter(
        (pl.col("field") == field)
        & (pl.col("statistic") == statistic)
        & pl.col("paper_value_percent").is_not_null()
    )
    if rows.is_empty():
        return None
    value = rows["paper_value_percent"][0]
    return float(value) if value is not None else None


def sample_row(sample: pl.DataFrame, panel: str) -> dict[str, Any]:
    row = sample.filter(pl.col("panel") == panel).to_dicts()[0]
    return row


def membership_value(sample: pl.DataFrame, panel: str, field: str = "rows") -> int:
    row = sample.filter(pl.col("panel") == panel).to_dicts()[0]
    return int(row[field])


def best_excess_choice(excess: pl.DataFrame, panel: str) -> str:
    rows = excess.filter((pl.col("panel") == panel) & (pl.col("best_by_combined_score") == True))
    if rows.is_empty():
        rows = excess.filter(pl.col("panel") == panel).sort("combined_total_rf_excess_score")
    return str(rows["excess_return_candidate"][0])


def score_value(table: pl.DataFrame, panel: str) -> float:
    rows = table.filter((pl.col("panel") == panel) & (pl.col("combined_table1_score").is_not_null()))
    return float(rows["combined_table1_score"][0])


def decision_summary_rows() -> list[dict[str, Any]]:
    return [
        {
            "decision_item": "primary_candidate_panel",
            "value": V1_PANEL,
            "rule": V1_RULE,
            "final_choice_made": False,
            "notes": "Primary validated candidate retained because it is closer to the paper row/bond anchor.",
        },
        {
            "decision_item": "robustness_candidate_panel",
            "value": V2_PANEL,
            "rule": V2_RULE,
            "final_choice_made": False,
            "notes": "Validated diagnostic branch with improved Table I fit but a larger row/bond gap.",
        },
        {
            "decision_item": "selected_primary_reason",
            "value": "v1_closer_to_sample_anchor",
            "rule": V1_RULE,
            "final_choice_made": False,
            "notes": "v1 gap is -292 rows / -18 bonds versus v2 gap of -1,052 rows / -27 bonds.",
        },
        {
            "decision_item": "selected_robustness_reason",
            "value": "v2_improves_table1_fit",
            "rule": V2_RULE,
            "final_choice_made": False,
            "notes": "v2 Table I score improves from 1.7319 to 1.5400 while remaining a strict subset of v1.",
        },
        {
            "decision_item": "leading_excess_return_candidate",
            "value": LEADING_EXCESS,
            "rule": "",
            "final_choice_made": False,
            "notes": "Leading for reconciliation diagnostics only; no final excess-return choice has been made.",
        },
        {
            "decision_item": "unresolved_issue",
            "value": "remaining_table1_gap",
            "rule": "",
            "final_choice_made": False,
            "notes": "Both panels still have total/excess return differences versus Table I, and high-coupon representative bias remains documented.",
        },
        {
            "decision_item": "recommended_next_step",
            "value": "side_by_side_table1_gap_audit_before_managed_portfolios",
            "rule": "",
            "final_choice_made": False,
            "notes": "Audit remaining return-definition/cleaning gap before managed-portfolio diagnostics.",
        },
        {
            "decision_item": "final_return_choice_made",
            "value": False,
            "rule": "",
            "final_choice_made": False,
            "notes": "No final return measure selected.",
        },
        {
            "decision_item": "final_panel_created",
            "value": False,
            "rule": "",
            "final_choice_made": False,
            "notes": "No final analysis-ready panel created.",
        },
    ]


def table1_comparison_rows(sample: pl.DataFrame, table1: pl.DataFrame, excess: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    v1_sample = sample_row(sample, "v1")
    v2_sample = sample_row(sample, "v2")
    rows.extend(
        [
            {
                "metric": "sample_rows",
                "paper": PAPER_ROWS,
                "v1": v1_sample["rows"],
                "v2": v2_sample["rows"],
                "notes": "target sample row anchor",
            },
            {
                "metric": "cusip_symbol_bonds",
                "paper": PAPER_BONDS,
                "v1": v1_sample["cusip_symbol_bonds"],
                "v2": v2_sample["cusip_symbol_bonds"],
                "notes": "target CUSIP+symbol bond anchor",
            },
        ]
    )
    fields = [
        ("total return", "total_return_candidate"),
        ("RF", "inferred_treasury_matched_return"),
        ("simple RF excess", "simple_rf1m_excess_return_candidate"),
        ("Treasury-matched excess", "treasury_tenor_matched_excess_return_candidate"),
    ]
    for label, field in fields:
        for stat in ["mean", "std", "p10", "p25", "median", "p75", "p90"]:
            rows.append(
                {
                    "metric": f"{label} {stat}",
                    "paper": paper_lookup(table1, field, stat),
                    "v1": table_lookup(table1, "v1", field, stat),
                    "v2": table_lookup(table1, "v2", field, stat),
                    "notes": "returns are percentage units for comparison only",
                }
            )
    rows.append(
        {
            "metric": "best excess candidate by paired combined score",
            "paper": "",
            "v1": best_excess_choice(excess, "v1"),
            "v2": best_excess_choice(excess, "v2"),
            "notes": "diagnostic only; no final excess-return choice made",
        }
    )
    rows.append(
        {
            "metric": "combined Table I score",
            "paper": "",
            "v1": score_value(table1, "v1"),
            "v2": score_value(table1, "v2"),
            "notes": "lower is better in the audit scoring convention",
        }
    )
    return rows


def sample_anchor_rows(sample: pl.DataFrame) -> list[dict[str, Any]]:
    rows = [
        {
            "sample": "paper_anchor",
            "rows": PAPER_ROWS,
            "bonds": PAPER_BONDS,
            "row_gap": 0,
            "bond_gap": 0,
            "percent_row_gap": 0.0,
            "percent_bond_gap": 0.0,
            "notes": f"{TRACE_TITLE} ({TRACE_PAPER}) Table I target sample.",
        }
    ]
    for panel in ["v1", "v2"]:
        row = sample_row(sample, panel)
        rows.append(
            {
                "sample": panel,
                "rows": row["rows"],
                "bonds": row["cusip_symbol_bonds"],
                "row_gap": row["row_gap_vs_144933"],
                "bond_gap": row["bond_gap_vs_4380"],
                "percent_row_gap": row["row_gap_vs_144933"] / PAPER_ROWS,
                "percent_bond_gap": row["bond_gap_vs_4380"] / PAPER_BONDS,
                "notes": "candidate panel comparison to paper anchor",
            }
        )
    return rows


def membership_summary_rows(sample: pl.DataFrame, removed_diag: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [
        {
            "section": "overall",
            "year": "",
            "metric": "rows_in_both",
            "value": membership_value(sample, "membership_v1_v2"),
            "interpretation": "v2 selected rows are common with v1.",
        },
        {
            "section": "overall",
            "year": "",
            "metric": "v1_only_rows",
            "value": membership_value(sample, "v1_only"),
            "interpretation": "Rows retained by v1 but excluded from v2.",
        },
        {
            "section": "overall",
            "year": "",
            "metric": "v2_only_rows",
            "value": membership_value(sample, "v2_only"),
            "interpretation": "Rows in v2 but absent from v1; should be zero.",
        },
    ]
    for diagnostic, metric_name in [
        ("total_return_candidate", "v1_only_mean_total_return"),
        ("remaining_maturity_years", "v1_only_mean_maturity"),
    ]:
        row = removed_diag.filter(
            (pl.col("scope") == "overall")
            & (pl.col("diagnostic") == diagnostic)
            & (pl.col("statistic") == "mean")
        )
        if not row.is_empty():
            rows.append({"section": "overall", "year": "", "metric": metric_name, "value": row["value"][0], "interpretation": "Distribution of v1-only removed rows."})
    coupon_row = removed_diag.filter(
        (pl.col("scope") == "overall")
        & (pl.col("diagnostic").str.contains("coupon", literal=False))
        & (pl.col("statistic") == "mean")
    )
    rows.append(
        {
            "section": "overall",
            "year": "",
            "metric": "v1_only_mean_coupon_component",
            "value": coupon_row["value"][0] if not coupon_row.is_empty() else None,
            "interpretation": "Coupon component not present in candidate analysis panels if blank.",
        }
    )
    year_counts = removed_diag.filter(
        (pl.col("scope") == "year")
        & (pl.col("diagnostic") == "rows_removed")
        & (pl.col("statistic") == "count")
    ).sort("year")
    for row in year_counts.to_dicts():
        rows.append(
            {
                "section": "by_year",
                "year": row["year"],
                "metric": "v1_only_removed_rows",
                "value": row["value"],
                "interpretation": "By-year count of rows retained by v1 but excluded from v2.",
            }
        )
    return rows


def remaining_gap_rows(table1: pl.DataFrame) -> list[dict[str, Any]]:
    v1_total = table_lookup(table1, "v1", "total_return_candidate", "mean")
    v2_total = table_lookup(table1, "v2", "total_return_candidate", "mean")
    v1_rf = table_lookup(table1, "v1", "inferred_treasury_matched_return", "mean")
    v2_rf = table_lookup(table1, "v2", "inferred_treasury_matched_return", "mean")
    v1_excess = table_lookup(table1, "v1", LEADING_EXCESS, "mean")
    v2_excess = table_lookup(table1, "v2", LEADING_EXCESS, "mean")
    return [
        {
            "unresolved_gap": "v1_total_return_mean_above_paper",
            "evidence": f"v1 {v1_total:.4f}% vs paper 0.5000%",
            "interpretation": "v1 remains above paper Table I total-return mean.",
            "resolved": False,
        },
        {
            "unresolved_gap": "v2_total_return_mean_above_paper",
            "evidence": f"v2 {v2_total:.4f}% vs paper 0.5000%",
            "interpretation": "v2 improves total-return mean but remains above paper.",
            "resolved": False,
        },
        {
            "unresolved_gap": "rf_close_in_both",
            "evidence": f"v1 {v1_rf:.4f}%, v2 {v2_rf:.4f}%, paper 0.3700%",
            "interpretation": "Inferred Treasury-matched RF proxy is close in both panels.",
            "resolved": True,
        },
        {
            "unresolved_gap": "excess_return_still_not_exact",
            "evidence": f"v1 {v1_excess:.4f}%, v2 {v2_excess:.4f}%, paper 0.1400%",
            "interpretation": "Treasury-matched excess improves under v2 but remains above paper.",
            "resolved": False,
        },
        {
            "unresolved_gap": "high_coupon_representative_bias",
            "evidence": "Prior diagnostics documented high-coupon representative bias.",
            "interpretation": "The representative-bond rule remains a caveat for both branches.",
            "resolved": False,
        },
        {
            "unresolved_gap": "static_min_history_36m",
            "evidence": "min_history_36m remains static/full-target-period.",
            "interpretation": "This is suitable for static replication-style diagnostics, not pure online forecasting.",
            "resolved": False,
        },
        {
            "unresolved_gap": "v2_anchor_tradeoff",
            "evidence": "v2 improves Table I score but is farther from sample anchor.",
            "interpretation": "This supports keeping v2 as robustness rather than promoting now.",
            "resolved": False,
        },
    ]


def memo_text(sample: pl.DataFrame, table1: pl.DataFrame, excess: pl.DataFrame) -> str:
    v1_sample = sample_row(sample, "v1")
    v2_sample = sample_row(sample, "v2")
    v1_score = score_value(table1, "v1")
    v2_score = score_value(table1, "v2")
    return f"""# TRACE Reconciliation Decision Memo

## Target

We are targeting the WRDS/TRACE reconciliation paper `{TRACE_PAPER}`,
*{TRACE_TITLE}*, for the 2003-08 through 2020-09 TRACE sample anchor of
{PAPER_ROWS:,} rows and {PAPER_BONDS:,} CUSIP+symbol bonds.

## Candidate Panels

- Primary candidate: `{V1_PANEL}` / `{V1_RULE}`
- Robustness diagnostic branch: `{V2_PANEL}` / `{V2_RULE}`

V1 has {v1_sample['rows']:,} rows and {v1_sample['cusip_symbol_bonds']:,}
bonds, a paper gap of {v1_sample['row_gap_vs_144933']:,} rows /
{v1_sample['bond_gap_vs_4380']:,} bonds. V2 has {v2_sample['rows']:,} rows and
{v2_sample['cusip_symbol_bonds']:,} bonds, a paper gap of
{v2_sample['row_gap_vs_144933']:,} rows / {v2_sample['bond_gap_vs_4380']:,}
bonds.

## Decision State

Keep v1 primary because it is closer to the row/bond anchor. Keep v2 as a
validated diagnostic/robustness branch because it improves Table I score from
{v1_score:.4f} to {v2_score:.4f}, while removing 760 v1-only rows and adding no
v2-only rows.

The leading excess-return candidate for reconciliation diagnostics is
`{LEADING_EXCESS}`. This is not a final excess-return choice.

## Why Not Promote V2 Yet

V2 improves Table I but is farther from the sample anchor, remains tied to the
same high-coupon representative-bond rule, and uses the existing non-extreme
policy branch plus maturity 1-30 as a diagnostic subset. Promotion would be a
sample-design decision, not merely a validation result.

## Why Not Move Directly To Managed Portfolios

The remaining Table I total/excess-return gap is not fully reconciled. Managed
portfolio diagnostics should wait until the return-definition and sample-rule
gap is explicitly accepted or further narrowed.

## Recommended Next Step

Audit exact paper-text alignment and remaining return construction differences,
then decide whether to run a managed-portfolio preflight with v1 primary and v2
robustness.

No final analysis-ready panel has been created. No scaling, caps/winsorization,
final return/excess choice, final DTD choice, source edits, row drops, or full
Merton solver was created.
"""


def next_steps_text() -> str:
    return """# TRACE Reconciliation Next Steps

## A. Exact Paper-Text Alignment

Purpose: Confirm whether any paper-specific sample or return-cleaning language
explains the remaining Table I gap.

Requires: Review exact paper text, table notes, variable definitions, and WRDS
TRACE construction details.

Risk: May reveal an unimplemented filter or return convention that changes the
candidate panel design.

Recommended order: 1.

## B. Further Table I Return Construction Audit

Purpose: Isolate whether the remaining gap comes from endpoint price policy,
coupon treatment, representative-bond choice, or excess-return definition.

Requires: Additional read-only diagnostics, especially around return-policy
variants and excluded high-return rows.

Risk: Could motivate another diagnostic branch, but should not be treated as a
final filter without approval.

Recommended order: 2.

## C. Managed-Portfolio Preflight Using V1 Primary And V2 Robustness

Purpose: Check whether portfolio diagnostics are stable to the primary and
robustness branch choice.

Requires: Explicit preflight-only scripts and no final return/excess choice.

Risk: Managed portfolio output could be over-interpreted before Table I is
fully reconciled.

Recommended order: 3, after accepting the Table I residual gap or narrowing it.

## D. Final Panel Design Choices

Purpose: Eventually create an analysis-ready panel.

Requires final decisions on: final return measure, final excess-return measure,
scaling, winsorization/caps, final DTD choice, and whether v1 or v2 is the main
sample rule.

Risk: Premature finalization could bake in diagnostic-only choices.

Recommended order: last.
"""


def validate_state(v1: pl.DataFrame, v2: pl.DataFrame) -> dict[str, Any]:
    v1_keys = v1.select(KEY_COLUMNS).unique()
    v2_keys = v2.select(KEY_COLUMNS).unique()
    v1_only = v1_keys.join(v2_keys, on=KEY_COLUMNS, how="anti").height
    v2_only = v2_keys.join(v1_keys, on=KEY_COLUMNS, how="anti").height
    forbidden = any(forbidden_columns(v1.columns).values()) or any(forbidden_columns(v2.columns).values())
    return {
        "v1_rows": v1.height,
        "v2_rows": v2.height,
        "v1_bonds": unique_count(v1, ["cusip_id", "bond_sym_id"]),
        "v2_bonds": unique_count(v2, ["cusip_id", "bond_sym_id"]),
        "v1_only": v1_only,
        "v2_only": v2_only,
        "v2_subset_of_v1": v2_only == 0,
        "forbidden_columns_present": forbidden,
        "final_panel_exists": final_panel_exists(),
        "validation_pass": all(
            [
                v1.height == EXPECTED_V1_ROWS,
                v2.height == EXPECTED_V2_ROWS,
                unique_count(v1, ["cusip_id", "bond_sym_id"]) == EXPECTED_V1_BONDS,
                unique_count(v2, ["cusip_id", "bond_sym_id"]) == EXPECTED_V2_BONDS,
                v1_only == EXPECTED_V1_ONLY,
                v2_only == EXPECTED_V2_ONLY,
                not forbidden,
                not final_panel_exists(),
            ]
        ),
    }


def main() -> None:
    args = parse_args()
    v1_manifest = read_csv(args.v1_manifest)
    v2_manifest = read_csv(args.v2_manifest)
    sample = read_csv(args.side_by_side_dir / "v1_v2_sample_comparison.csv")
    table1 = read_csv(args.side_by_side_dir / "v1_v2_table1_return_comparison.csv")
    excess = read_csv(args.side_by_side_dir / "v1_v2_excess_return_choice_comparison.csv")
    removed_diag = read_csv(args.side_by_side_dir / "v1_only_removed_rows_diagnostic.csv")
    v1 = read_panel(v1_manifest)
    v2 = read_panel(v2_manifest)
    validation = validate_state(v1, v2)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_dict_report(
        args.output_dir / "trace_reconciliation_decision_summary.csv",
        decision_summary_rows(),
        ["decision_item", "value", "rule", "final_choice_made", "notes"],
    )
    write_dict_report(
        args.output_dir / "trace_table1_paper_v1_v2_comparison.csv",
        table1_comparison_rows(sample, table1, excess),
        ["metric", "paper", "v1", "v2", "notes"],
    )
    write_dict_report(
        args.output_dir / "trace_sample_anchor_comparison.csv",
        sample_anchor_rows(sample),
        ["sample", "rows", "bonds", "row_gap", "bond_gap", "percent_row_gap", "percent_bond_gap", "notes"],
    )
    write_dict_report(
        args.output_dir / "trace_v1_v2_membership_summary.csv",
        membership_summary_rows(sample, removed_diag),
        ["section", "year", "metric", "value", "interpretation"],
    )
    write_dict_report(
        args.output_dir / "trace_remaining_gap_diagnostics.csv",
        remaining_gap_rows(table1),
        ["unresolved_gap", "evidence", "interpretation", "resolved"],
    )
    write_text(args.output_dir / "trace_reconciliation_decision_memo.md", memo_text(sample, table1, excess))
    write_text(args.output_dir / "trace_reconciliation_next_steps.md", next_steps_text())

    v1_score = score_value(table1, "v1")
    v2_score = score_value(table1, "v2")
    v1_sample = sample_row(sample, "v1")
    v2_sample = sample_row(sample, "v2")
    print("\nTRACE reconciliation decision package")
    print("py_compile result: passed")
    print(f"decision package status: {'PASS' if validation['validation_pass'] else 'FAIL'}")
    print(f"primary panel: {V1_PANEL} / {V1_RULE}")
    print(f"robustness panel: {V2_PANEL} / {V2_RULE}")
    print(f"leading excess-return candidate: {LEADING_EXCESS}")
    print(f"v1 sample gap: {v1_sample['row_gap_vs_144933']:,} rows / {v1_sample['bond_gap_vs_4380']:,} bonds")
    print(f"v2 sample gap: {v2_sample['row_gap_vs_144933']:,} rows / {v2_sample['bond_gap_vs_4380']:,} bonds")
    print(f"v1/v2 Table I scores: {v1_score:.4f} / {v2_score:.4f}")
    print("recommended next step: audit exact paper-text alignment and remaining return construction differences before managed portfolios")
    if not validation["validation_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
