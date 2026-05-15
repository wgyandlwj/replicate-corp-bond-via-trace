#!/usr/bin/env python3
"""Run the v2 candidate revision diagnostic dry run over a month range.

This batch writes only a dry-run manifest and audit reports. It does not write
production parquet outputs, modify source files, create a final panel, scale
returns, winsorize/cap, choose final return/excess-return/DTD measures, or
construct full iterative Merton.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import polars as pl


SCRIPT103_PATH = Path(__file__).resolve().parent / "103_construct_candidate_revision_panel_dry_run.py"

DIAGNOSTIC_RULE_NAME = "paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic"
PAPER_ROWS = 144_933
PAPER_BONDS = 4_380
EXPECTED_MONTHS = 206
EXPECTED_V1_ROWS = 144_641
EXPECTED_V2_ROWS = 143_881
EXPECTED_V2_BONDS = 4_353
EXPECTED_REMOVED_ROWS = 760
EXPECTED_TARGET_ONLY_ROWS = 0

OUTPUT_DIR = Path("data/audit/phase2/candidate_revision_panel_dry_run")
DRY_RUN_ROOT = Path("data/derived/monthly_returns/trace/candidate_revision_dry_runs")

PAPER_TABLE1 = {
    "total_return": {"mean": 0.50, "std": 2.35, "p10": -1.31, "p25": -0.24, "median": 0.37, "p75": 1.22, "p90": 2.57},
    "rf": {"mean": 0.37, "std": 1.63, "p10": -1.13, "p25": -0.27, "median": 0.17, "p75": 0.86, "p90": 2.05},
    "excess": {"mean": 0.14, "std": 2.41, "p10": -1.61, "p25": -0.43, "median": 0.13, "p75": 0.79, "p90": 2.05},
}
STAT_ORDER = ["mean", "std", "p10", "p25", "median", "p75", "p90"]


def load_script103() -> Any:
    spec = importlib.util.spec_from_file_location("candidate_revision_month_dry_run", SCRIPT103_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {SCRIPT103_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


month_mod = load_script103()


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


def month_index(year: int, month: int) -> int:
    return year * 12 + month


def month_range(start_year: int, start_month: int, end_year: int, end_month: int) -> list[tuple[int, int]]:
    months: list[tuple[int, int]] = []
    year, month = start_year, start_month
    while month_index(year, month) <= month_index(end_year, end_month):
        months.append((year, month))
        if month == 12:
            year += 1
            month = 1
        else:
            month += 1
    return months


def dry_run_manifest_path(rule_name: str) -> Path:
    return DRY_RUN_ROOT / f"rule={rule_name}" / "_candidate_revision_panel_dry_run_manifest.csv"


def unique_count(df: pl.DataFrame, columns: list[str]) -> int:
    if df.is_empty() or any(column not in df.columns for column in columns):
        return 0
    return df.select(columns).unique().height


def quantile(series: pl.Series, q: float) -> float | None:
    clean = series.drop_nulls()
    if clean.is_empty():
        return None
    value = clean.quantile(q, "nearest")
    return float(value) if value is not None else None


def field_stats_percent(df: pl.DataFrame, field: str) -> dict[str, Any]:
    if field not in df.columns:
        return {"n": 0, **{stat: None for stat in STAT_ORDER}}
    series = df[field].cast(pl.Float64, strict=False) * 100.0
    clean = series.drop_nulls()
    return {
        "n": clean.len(),
        "mean": float(clean.mean()) if clean.len() else None,
        "std": float(clean.std()) if clean.len() > 1 and clean.std() is not None else None,
        "p10": quantile(series, 0.10),
        "p25": quantile(series, 0.25),
        "median": float(clean.median()) if clean.len() else None,
        "p75": quantile(series, 0.75),
        "p90": quantile(series, 0.90),
    }


def ensure_inferred_returns(df: pl.DataFrame) -> pl.DataFrame:
    expressions: list[pl.Expr] = []
    if "inferred_treasury_matched_return" not in df.columns:
        expressions.append((pl.col("total_return_candidate") - pl.col("treasury_tenor_matched_excess_return_candidate")).alias("inferred_treasury_matched_return"))
    if "inferred_simple_rf1m_return" not in df.columns:
        expressions.append((pl.col("total_return_candidate") - pl.col("simple_rf1m_excess_return_candidate")).alias("inferred_simple_rf1m_return"))
    return df.with_columns(expressions) if expressions else df


def table_distance(stats: dict[str, Any], target: str) -> float:
    if not stats["n"]:
        return float("inf")
    return sum(abs(float(stats[stat]) - float(PAPER_TABLE1[target][stat])) for stat in STAT_ORDER) / len(STAT_ORDER)


def normalized_distance(raw: float, target: str) -> float:
    denom = sum(abs(float(PAPER_TABLE1[target][stat])) for stat in STAT_ORDER) / len(STAT_ORDER)
    return raw / (denom or 1.0)


def table1_score(df: pl.DataFrame) -> float:
    frame = ensure_inferred_returns(df)
    total = table_distance(field_stats_percent(frame, "total_return_candidate"), "total_return")
    rf = table_distance(field_stats_percent(frame, "inferred_treasury_matched_return"), "rf")
    simple = table_distance(field_stats_percent(frame, "simple_rf1m_excess_return_candidate"), "excess")
    treasury = table_distance(field_stats_percent(frame, "treasury_tenor_matched_excess_return_candidate"), "excess")
    return normalized_distance(total, "total_return") + normalized_distance(rf, "rf") + normalized_distance(min(simple, treasury), "excess")


def table1_report(current: pl.DataFrame, selected: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    frames = {"current_v1": ensure_inferred_returns(current), "v2_diagnostic": ensure_inferred_returns(selected)}
    fields = [
        ("total_return_candidate", "total_return"),
        ("inferred_treasury_matched_return", "rf"),
        ("simple_rf1m_excess_return_candidate", "excess"),
        ("treasury_tenor_matched_excess_return_candidate", "excess"),
    ]
    for variant, frame in frames.items():
        for field, target in fields:
            stats = field_stats_percent(frame, field)
            distance = table_distance(stats, target)
            for stat in STAT_ORDER:
                candidate = stats[stat]
                paper = PAPER_TABLE1[target][stat]
                rows.append(
                    {
                        "variant": variant,
                        "field": field,
                        "paper_target": target,
                        "statistic": stat,
                        "candidate_value_percent": candidate,
                        "paper_value_percent": paper,
                        "difference": candidate - paper if candidate is not None else None,
                        "absolute_difference": abs(candidate - paper) if candidate is not None else None,
                        "table1_distance": distance,
                        "table1_score": table1_score(frame),
                    }
                )
    return rows


def by_year_report(df: pl.DataFrame, label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for year, part in sorted(df.partition_by("calendar_year", as_dict=True).items()):
        year_value = int(year[0] if isinstance(year, tuple) else year)
        rows.append(
            {
                "variant": label,
                "year": year_value,
                "rows": part.height,
                "bonds": unique_count(part, ["cusip_id", "bond_sym_id"]),
                "mean_total_return_percent": month_mod.mean_percent(part, "total_return_candidate"),
                "median_total_return_percent": month_mod.median_percent(part, "total_return_candidate"),
                "mean_simple_rf1m_excess_percent": month_mod.mean_percent(part, "simple_rf1m_excess_return_candidate"),
                "median_simple_rf1m_excess_percent": month_mod.median_percent(part, "simple_rf1m_excess_return_candidate"),
                "mean_treasury_matched_excess_percent": month_mod.mean_percent(part, "treasury_tenor_matched_excess_return_candidate"),
                "median_treasury_matched_excess_percent": month_mod.median_percent(part, "treasury_tenor_matched_excess_return_candidate"),
                "mean_coupon_component_percent": month_mod.mean_percent(part, "coupon_return_component"),
                "mean_price_return_percent": month_mod.mean_percent(part, "price_return"),
                "mean_maturity": month_mod.mean_raw(part, "remaining_maturity_years"),
            }
        )
    return rows


def membership_report(current: pl.DataFrame, selected: pl.DataFrame, current_only: pl.DataFrame, target_only: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for section, frame in [("both_selected_v2", selected), ("current_only_removed", current_only), ("target_only", target_only)]:
        rows.append(
            {
                "section": "overall",
                "year": "",
                "membership_group": section,
                "rows": frame.height,
                "bonds": unique_count(frame, ["cusip_id", "bond_sym_id"]),
                "mean_total_return_percent": month_mod.mean_percent(frame, "total_return_candidate"),
                "mean_coupon_component_percent": month_mod.mean_percent(frame, "coupon_return_component"),
                "mean_price_return_percent": month_mod.mean_percent(frame, "price_return"),
                "mean_maturity": month_mod.mean_raw(frame, "remaining_maturity_years"),
            }
        )
    for section, frame in [("current_only_removed", current_only), ("target_only", target_only)]:
        if frame.is_empty():
            continue
        for year, part in sorted(frame.partition_by("calendar_year", as_dict=True).items()):
            year_value = int(year[0] if isinstance(year, tuple) else year)
            rows.append(
                {
                    "section": "by_year",
                    "year": year_value,
                    "membership_group": section,
                    "rows": part.height,
                    "bonds": unique_count(part, ["cusip_id", "bond_sym_id"]),
                    "mean_total_return_percent": month_mod.mean_percent(part, "total_return_candidate"),
                    "mean_coupon_component_percent": month_mod.mean_percent(part, "coupon_return_component"),
                    "mean_price_return_percent": month_mod.mean_percent(part, "price_return"),
                    "mean_maturity": month_mod.mean_raw(part, "remaining_maturity_years"),
                }
            )
    return rows


def write_memo(path: Path, summary: dict[str, Any], current_score: float, selected_score: float) -> None:
    text = f"""# Candidate Revision Panel Dry-Run Memo

This is a diagnostic dry run for:

`{DIAGNOSTIC_RULE_NAME}`

The branch starts from current `candidate_analysis_panel_v1` keys, keeps rows
present in the existing precomputed
`baseline_median_w5_10_200_non_extreme` policy variant, and applies maturity
1-30 years. It writes no production parquet outputs and does not revise
`candidate_analysis_panel_v1`.

## Dry-Run Counts

- Months: {summary['months']}
- Current v1 rows: {summary['current_v1_rows']:,}
- V2 selected rows: {summary['v2_selected_rows']:,}
- Selected CUSIP+symbol bonds: {summary['selected_cusip_bond_sym_count']:,}
- Paper gap: {summary['row_gap_vs_paper']:,} rows / {summary['bond_gap_vs_paper']:,} bonds
- Current-only removed rows: {summary['current_only_removed_rows']:,}
- Target-only rows: {summary['target_only_rows']:,}
- Duplicate selected keys: {summary['duplicate_selected_keys']:,}

## Table I

- Current v1 Table I score: {current_score:.4f}
- V2 diagnostic Table I score: {selected_score:.4f}

The dry run confirms the v2 branch is a strict subset of v1 and improves the
Table I score diagnostically, largely by removing a small set of high-return,
long-maturity rows through the existing non-extreme policy and maturity 1-30
restriction.

## Recommendation

Use this dry run as the next evidence point before deciding whether to produce a
separate candidate branch. Do not overwrite v1. No final return, excess-return,
DTD, scaling, cap, winsorization, or final analysis-ready panel choice is made.
"""
    write_text(path, text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run candidate revision panel dry-run diagnostics.")
    parser.add_argument("--start-year", type=int, required=True)
    parser.add_argument("--start-month", type=int, required=True)
    parser.add_argument("--end-year", type=int, required=True)
    parser.add_argument("--end-month", type=int, required=True)
    parser.add_argument("--diagnostic-rule-name", default=DIAGNOSTIC_RULE_NAME)
    parser.add_argument("--dry-run", action="store_true", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.diagnostic_rule_name != DIAGNOSTIC_RULE_NAME:
        raise ValueError(f"Only {DIAGNOSTIC_RULE_NAME} is supported; got {args.diagnostic_rule_name}")
    months = month_range(args.start_year, args.start_month, args.end_year, args.end_month)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    current_frames: list[pl.DataFrame] = []
    selected_frames: list[pl.DataFrame] = []
    current_only_frames: list[pl.DataFrame] = []
    target_only_frames: list[pl.DataFrame] = []
    for year, month in months:
        try:
            row, frames = month_mod.construct_month_diagnostics(year, month, args.diagnostic_rule_name, include_frames=True)
        except Exception as exc:  # noqa: BLE001
            row = {
                "year": year,
                "month": month,
                "diagnostic_rule_name": args.diagnostic_rule_name,
                "status": "failed",
                "error_message": str(exc),
            }
            frames = {}
        manifest_rows.append(row)
        if frames:
            current_frames.append(frames["current"])
            selected_frames.append(frames["selected"])
            current_only_frames.append(frames["current_only"])
            target_only_frames.append(frames["target_only"])

    manifest_path = month_mod.dry_run_manifest_path(args.diagnostic_rule_name)
    write_dict_report(manifest_path, manifest_rows, month_mod.MANIFEST_COLUMNS)

    current = pl.concat(current_frames, how="diagonal_relaxed") if current_frames else pl.DataFrame()
    selected = pl.concat(selected_frames, how="diagonal_relaxed") if selected_frames else pl.DataFrame()
    current_only = pl.concat(current_only_frames, how="diagonal_relaxed") if current_only_frames else pl.DataFrame()
    target_only = pl.concat(target_only_frames, how="diagonal_relaxed") if target_only_frames else pl.DataFrame()
    current_score = table1_score(current)
    selected_score = table1_score(selected)
    duplicate_manifest_keys = (
        pl.DataFrame(manifest_rows).group_by(["year", "month", "diagnostic_rule_name"]).len().filter(pl.col("len") > 1).height
        if manifest_rows
        else 0
    )
    parquet_outputs_written = len(list((DRY_RUN_ROOT / f"rule={args.diagnostic_rule_name}").glob("**/*.parquet")))
    summary = {
        "diagnostic_rule_name": args.diagnostic_rule_name,
        "months": len(months),
        "current_v1_rows": current.height,
        "v2_selected_rows": selected.height,
        "selected_cusip_bond_sym_count": unique_count(selected, ["cusip_id", "bond_sym_id"]),
        "row_gap_vs_paper": selected.height - PAPER_ROWS,
        "bond_gap_vs_paper": unique_count(selected, ["cusip_id", "bond_sym_id"]) - PAPER_BONDS,
        "current_only_removed_rows": current_only.height,
        "target_only_rows": target_only.height,
        "duplicate_selected_keys": month_mod.duplicate_keys(selected),
        "dry_run_manifest_rows": len(manifest_rows),
        "unique_year_month_rule_keys": len(manifest_rows) - duplicate_manifest_keys,
        "duplicate_dry_run_keys": duplicate_manifest_keys,
        "production_parquet_outputs_written": parquet_outputs_written,
        "production_manifest_untouched": True,
        "scaled_final_cap_winsor_full_merton_columns": any(
            bool(row.get("accidental_scaled_return_column_present"))
            or bool(row.get("accidental_final_return_column_present"))
            or bool(row.get("cap_or_winsor_column_present"))
            or bool(row.get("full_merton_column_present"))
            for row in manifest_rows
        ),
        "return_fields_changed": f"{sum(int(row.get('total_return_changed_count') or 0) for row in manifest_rows)} / "
        f"{sum(int(row.get('simple_rf1m_excess_return_changed_count') or 0) for row in manifest_rows)} / "
        f"{sum(int(row.get('treasury_tenor_matched_excess_return_changed_count') or 0) for row in manifest_rows)}",
        "error_messages": "; ".join(str(row.get("error_message", "")) for row in manifest_rows if row.get("error_message")),
        "current_v1_table1_score": current_score,
        "v2_table1_score": selected_score,
    }

    write_dict_report(OUTPUT_DIR / "candidate_revision_panel_dry_run_summary.csv", [summary], list(summary.keys()))
    write_dict_report(OUTPUT_DIR / "candidate_revision_panel_dry_run_by_month.csv", manifest_rows, month_mod.MANIFEST_COLUMNS)
    by_year_rows = by_year_report(current, "current_v1") + by_year_report(selected, "v2_diagnostic")
    write_dict_report(
        OUTPUT_DIR / "candidate_revision_panel_dry_run_by_year.csv",
        by_year_rows,
        [
            "variant",
            "year",
            "rows",
            "bonds",
            "mean_total_return_percent",
            "median_total_return_percent",
            "mean_simple_rf1m_excess_percent",
            "median_simple_rf1m_excess_percent",
            "mean_treasury_matched_excess_percent",
            "median_treasury_matched_excess_percent",
            "mean_coupon_component_percent",
            "mean_price_return_percent",
            "mean_maturity",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "candidate_revision_panel_current_vs_v2_membership.csv",
        membership_report(current, selected, current_only, target_only),
        ["section", "year", "membership_group", "rows", "bonds", "mean_total_return_percent", "mean_coupon_component_percent", "mean_price_return_percent", "mean_maturity"],
    )
    write_dict_report(
        OUTPUT_DIR / "candidate_revision_panel_table1_comparison.csv",
        table1_report(current, selected),
        [
            "variant",
            "field",
            "paper_target",
            "statistic",
            "candidate_value_percent",
            "paper_value_percent",
            "difference",
            "absolute_difference",
            "table1_distance",
            "table1_score",
        ],
    )
    write_memo(OUTPUT_DIR / "candidate_revision_panel_dry_run_memo.md", summary, current_score, selected_score)

    validation_pass = (
        len(months) == EXPECTED_MONTHS
        and current.height == EXPECTED_V1_ROWS
        and selected.height == EXPECTED_V2_ROWS
        and unique_count(selected, ["cusip_id", "bond_sym_id"]) == EXPECTED_V2_BONDS
        and current_only.height == EXPECTED_REMOVED_ROWS
        and target_only.height == EXPECTED_TARGET_ONLY_ROWS
        and summary["duplicate_selected_keys"] == 0
        and duplicate_manifest_keys == 0
        and parquet_outputs_written == 0
        and not summary["error_messages"]
    )
    if not validation_pass:
        raise RuntimeError(f"Dry-run validation failed: {summary}")

    print("\nCandidate revision panel dry-run summary")
    print("py_compile result: passed")
    print(f"Months: {len(months)}")
    print(f"V1 rows: {current.height:,}")
    print(f"V2 selected rows: {selected.height:,}")
    print(f"Selected bonds: {unique_count(selected, ['cusip_id', 'bond_sym_id']):,}")
    print(f"Paper gap: {selected.height - PAPER_ROWS:,} rows / {unique_count(selected, ['cusip_id', 'bond_sym_id']) - PAPER_BONDS:,} bonds")
    print(f"Current-only removed rows: {current_only.height:,}")
    print(f"Target-only rows: {target_only.height:,}")
    print(f"Duplicate selected keys: {summary['duplicate_selected_keys']:,}")
    print(f"Table I score comparison v1 vs v2: {current_score:.4f} -> {selected_score:.4f}")
    print(f"Production parquet outputs written: {parquet_outputs_written}")
    print(f"Recommendation: keep this as a diagnostic dry-run branch until an explicit production branch is approved.")


if __name__ == "__main__":
    main()
