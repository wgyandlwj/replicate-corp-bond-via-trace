#!/usr/bin/env python3
"""Construct one-month diagnostics for the v2 candidate revision dry run.

This is a diagnostic dry run only. It does not write production parquet outputs,
modify source files, create a final panel, scale returns, winsorize/cap, choose
final return/excess-return/DTD measures, or construct full iterative Merton.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import polars as pl


DIAGNOSTIC_RULE_NAME = "paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic"
PANEL_NAME = "candidate_analysis_panel_v1"
CURRENT_RULE_NAME = "paper_like_static36_high_coupon_v1"
POLICY_VARIANT = "baseline_median_w5_10_200"
NON_EXTREME_POLICY_VARIANT = "baseline_median_w5_10_200_non_extreme"

CURRENT_PANEL_ROOT = Path(
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    f"panel={PANEL_NAME}/rule={CURRENT_RULE_NAME}"
)
PRELIM_ROOT = Path("data/derived/monthly_returns/trace/preliminary_characteristics_candidates")
EXCESS_ROOT = Path("data/derived/monthly_returns/trace/excess_return_candidates")
DRY_RUN_ROOT = Path("data/derived/monthly_returns/trace/candidate_revision_dry_runs")

KEY_COLUMNS = ["cusip_id", "bond_sym_id", "year_month"]
RETURN_FIELDS = [
    "total_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
]

MANIFEST_COLUMNS = [
    "year",
    "month",
    "diagnostic_rule_name",
    "status",
    "source_v1_rows",
    "selected_v2_rows",
    "current_only_removed_rows",
    "target_only_rows",
    "selected_cusip_bond_sym_count",
    "duplicate_selected_keys",
    "total_return_changed_count",
    "simple_rf1m_excess_return_changed_count",
    "treasury_tenor_matched_excess_return_changed_count",
    "accidental_scaled_return_column_present",
    "accidental_final_return_column_present",
    "cap_or_winsor_column_present",
    "full_merton_column_present",
    "mean_total_return_percent",
    "median_total_return_percent",
    "mean_simple_rf1m_excess_percent",
    "median_simple_rf1m_excess_percent",
    "mean_treasury_matched_excess_percent",
    "median_treasury_matched_excess_percent",
    "mean_coupon_component_percent",
    "mean_price_return_percent",
    "mean_maturity",
    "removed_rows_mean_total_return_percent",
    "removed_rows_mean_maturity",
    "output_path",
    "error_message",
]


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


def year_month(year: int, month: int) -> str:
    return f"{year:04d}-{month:02d}"


def current_panel_path(year: int, month: int) -> Path:
    return (
        CURRENT_PANEL_ROOT
        / f"year={year:04d}"
        / f"month={month:02d}"
        / f"{PANEL_NAME}_{year:04d}_{month:02d}_{CURRENT_RULE_NAME}.parquet"
    )


def preliminary_path(year: int, month: int) -> Path:
    return (
        PRELIM_ROOT
        / f"year={year:04d}"
        / f"month={month:02d}"
        / f"policy_variant={POLICY_VARIANT}"
        / f"trace_preliminary_characteristics_candidates_{year:04d}_{month:02d}_{POLICY_VARIANT}.parquet"
    )


def non_extreme_policy_path(year: int, month: int) -> Path:
    return (
        EXCESS_ROOT
        / f"year={year:04d}"
        / f"month={month:02d}"
        / f"policy_variant={NON_EXTREME_POLICY_VARIANT}"
        / f"trace_excess_return_candidates_{year:04d}_{month:02d}_{NON_EXTREME_POLICY_VARIANT}.parquet"
    )


def dry_run_manifest_path(rule_name: str = DIAGNOSTIC_RULE_NAME) -> Path:
    return DRY_RUN_ROOT / f"rule={rule_name}" / "_candidate_revision_panel_dry_run_manifest.csv"


def forbidden_columns(columns: list[str]) -> dict[str, bool]:
    lowered = [column.lower() for column in columns]
    return {
        "accidental_scaled_return_column_present": any(column == "scaled_return" or "scaled_return" in column for column in lowered),
        "accidental_final_return_column_present": any(column == "final_return" for column in lowered),
        "cap_or_winsor_column_present": any("winsor" in column or "capped" in column or column.startswith("cap_") or column.endswith("_cap") for column in lowered),
        "full_merton_column_present": any("merton" in column for column in lowered),
    }


def key_exprs() -> list[pl.Expr]:
    return [
        (pl.col("cusip_id").cast(pl.Utf8).fill_null("") + pl.lit("|") + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")).alias(
            "cusip_bond_sym_pair"
        ),
        (
            pl.col("cusip_id").cast(pl.Utf8).fill_null("")
            + pl.lit("|")
            + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")
            + pl.lit("|")
            + pl.col("year_month").cast(pl.Utf8).fill_null("")
        ).alias("panel_key"),
        pl.col("year_month").cast(pl.Utf8).str.slice(0, 4).cast(pl.Int64).alias("calendar_year"),
    ]


def read_current_panel(year: int, month: int) -> pl.DataFrame:
    path = current_panel_path(year, month)
    if not path.exists():
        raise FileNotFoundError(path)
    return pl.read_parquet(path).with_columns(key_exprs())


def read_prelim_diagnostics(year: int, month: int) -> pl.DataFrame:
    path = preliminary_path(year, month)
    if not path.exists():
        raise FileNotFoundError(path)
    columns = pl.read_parquet(path, n_rows=0).columns
    wanted = [
        "cusip_id",
        "bond_sym_id",
        "year_month",
        "price_return",
        "coupon_return_component",
        "coupon_cash_flow_candidate",
        "begin_price",
        "end_price",
    ]
    return pl.read_parquet(path, columns=[column for column in wanted if column in columns]).with_columns(key_exprs())


def read_non_extreme_keys(year: int, month: int) -> pl.DataFrame:
    path = non_extreme_policy_path(year, month)
    if not path.exists():
        raise FileNotFoundError(path)
    return pl.read_parquet(path, columns=KEY_COLUMNS).unique()


def duplicate_keys(df: pl.DataFrame) -> int:
    if df.is_empty():
        return 0
    value = (
        df.group_by(KEY_COLUMNS)
        .len()
        .filter(pl.col("len") > 1)
        .select((pl.col("len") - 1).sum())
        .item()
    )
    return int(value or 0)


def unique_count(df: pl.DataFrame, columns: list[str]) -> int:
    if df.is_empty() or any(column not in df.columns for column in columns):
        return 0
    return df.select(columns).unique().height


def mean_percent(df: pl.DataFrame, column: str) -> float | None:
    if df.is_empty() or column not in df.columns:
        return None
    value = (df[column].cast(pl.Float64, strict=False) * 100.0).mean()
    return float(value) if value is not None else None


def median_percent(df: pl.DataFrame, column: str) -> float | None:
    if df.is_empty() or column not in df.columns:
        return None
    value = (df[column].cast(pl.Float64, strict=False) * 100.0).median()
    return float(value) if value is not None else None


def mean_raw(df: pl.DataFrame, column: str) -> float | None:
    if df.is_empty() or column not in df.columns:
        return None
    value = df[column].cast(pl.Float64, strict=False).mean()
    return float(value) if value is not None else None


def enrich_with_prelim(frame: pl.DataFrame, prelim: pl.DataFrame) -> pl.DataFrame:
    diagnostic_columns = [column for column in ["price_return", "coupon_return_component", "coupon_cash_flow_candidate", "begin_price", "end_price"] if column in prelim.columns]
    if not diagnostic_columns:
        return frame
    return frame.join(prelim.select([*KEY_COLUMNS, *diagnostic_columns]), on=KEY_COLUMNS, how="left")


def changed_count(selected: pl.DataFrame, current: pl.DataFrame, field: str) -> int:
    if field not in selected.columns or field not in current.columns:
        return 0
    check = selected.select([*KEY_COLUMNS, field]).join(
        current.select([*KEY_COLUMNS, field]).rename({field: f"{field}_source"}),
        on=KEY_COLUMNS,
        how="inner",
    )
    return int(
        check.select(
            (
                (pl.col(field).cast(pl.Float64, strict=False) - pl.col(f"{field}_source").cast(pl.Float64, strict=False)).abs()
                > 1e-12
            )
            .fill_null(False)
            .sum()
        ).item()
        or 0
    )


def construct_month_diagnostics(
    year: int,
    month: int,
    diagnostic_rule_name: str = DIAGNOSTIC_RULE_NAME,
    include_frames: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, pl.DataFrame]]:
    if diagnostic_rule_name != DIAGNOSTIC_RULE_NAME:
        raise ValueError(f"Only {DIAGNOSTIC_RULE_NAME} is supported; got {diagnostic_rule_name}")
    current = read_current_panel(year, month)
    prelim = read_prelim_diagnostics(year, month)
    non_extreme_keys = read_non_extreme_keys(year, month)

    selected = (
        current.join(non_extreme_keys.with_columns(pl.lit(True).alias("_in_non_extreme_policy")), on=KEY_COLUMNS, how="inner")
        .filter(pl.col("remaining_maturity_years").cast(pl.Float64, strict=False).is_between(1, 30, closed="both"))
    )
    selected_keys = selected.select(KEY_COLUMNS).unique()
    current_only = current.join(selected_keys, on=KEY_COLUMNS, how="anti")
    target_only = selected.join(current.select(KEY_COLUMNS).unique(), on=KEY_COLUMNS, how="anti")

    selected_enriched = enrich_with_prelim(selected, prelim)
    removed_enriched = enrich_with_prelim(current_only, prelim)
    duplicate_selected = duplicate_keys(selected)
    forbidden = forbidden_columns(selected.columns)
    row = {
        "year": year,
        "month": month,
        "diagnostic_rule_name": diagnostic_rule_name,
        "status": "planned",
        "source_v1_rows": current.height,
        "selected_v2_rows": selected.height,
        "current_only_removed_rows": current_only.height,
        "target_only_rows": target_only.height,
        "selected_cusip_bond_sym_count": unique_count(selected, ["cusip_id", "bond_sym_id"]),
        "duplicate_selected_keys": duplicate_selected,
        "total_return_changed_count": changed_count(selected, current, "total_return_candidate"),
        "simple_rf1m_excess_return_changed_count": changed_count(selected, current, "simple_rf1m_excess_return_candidate"),
        "treasury_tenor_matched_excess_return_changed_count": changed_count(selected, current, "treasury_tenor_matched_excess_return_candidate"),
        **forbidden,
        "mean_total_return_percent": mean_percent(selected_enriched, "total_return_candidate"),
        "median_total_return_percent": median_percent(selected_enriched, "total_return_candidate"),
        "mean_simple_rf1m_excess_percent": mean_percent(selected_enriched, "simple_rf1m_excess_return_candidate"),
        "median_simple_rf1m_excess_percent": median_percent(selected_enriched, "simple_rf1m_excess_return_candidate"),
        "mean_treasury_matched_excess_percent": mean_percent(selected_enriched, "treasury_tenor_matched_excess_return_candidate"),
        "median_treasury_matched_excess_percent": median_percent(selected_enriched, "treasury_tenor_matched_excess_return_candidate"),
        "mean_coupon_component_percent": mean_percent(selected_enriched, "coupon_return_component"),
        "mean_price_return_percent": mean_percent(selected_enriched, "price_return"),
        "mean_maturity": mean_raw(selected_enriched, "remaining_maturity_years"),
        "removed_rows_mean_total_return_percent": mean_percent(removed_enriched, "total_return_candidate"),
        "removed_rows_mean_maturity": mean_raw(removed_enriched, "remaining_maturity_years"),
        "output_path": "",
        "error_message": "",
    }
    if duplicate_selected or row["target_only_rows"] or any(forbidden.values()) or any(row[field] for field in [
        "total_return_changed_count",
        "simple_rf1m_excess_return_changed_count",
        "treasury_tenor_matched_excess_return_changed_count",
    ]):
        row["status"] = "failed"
        row["error_message"] = "dry-run validation failed"
    if include_frames:
        return row, {
            "current": enrich_with_prelim(current, prelim),
            "selected": selected_enriched,
            "current_only": removed_enriched,
            "target_only": target_only,
        }
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Construct one-month candidate revision dry-run diagnostics.")
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--month", type=int, required=True)
    parser.add_argument("--diagnostic-rule-name", default=DIAGNOSTIC_RULE_NAME)
    parser.add_argument("--dry-run", action="store_true", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    row = construct_month_diagnostics(args.year, args.month, args.diagnostic_rule_name)
    for column in MANIFEST_COLUMNS:
        print(f"{column}: {csv_value(row.get(column, ''))}")


if __name__ == "__main__":
    main()
