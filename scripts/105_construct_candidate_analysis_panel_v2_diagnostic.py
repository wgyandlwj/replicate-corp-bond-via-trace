#!/usr/bin/env python3
"""Construct one month of the v2 diagnostic candidate analysis panel branch.

This creates a separate diagnostic branch only:
panel=candidate_analysis_panel_v2_diagnostic,
rule=paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic.

It does not revise candidate_analysis_panel_v1, modify source files, create a
final analysis-ready panel, scale returns, winsorize/cap, choose final return or
DTD measures, apply extra production filters beyond the approved v2 diagnostic
branch rule, or construct full iterative Merton.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import polars as pl


PANEL_NAME = "candidate_analysis_panel_v2_diagnostic"
RULE_NAME = "paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic"
PARENT_PANEL_NAME = "candidate_analysis_panel_v1"
PARENT_RULE_NAME = "paper_like_static36_high_coupon_v1"
POLICY_VARIANT = "baseline_median_w5_10_200"
NON_EXTREME_POLICY_VARIANT = "baseline_median_w5_10_200_non_extreme"

CURRENT_V1_ROOT = Path(
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    f"panel={PARENT_PANEL_NAME}/rule={PARENT_RULE_NAME}"
)
PRELIM_ROOT = Path("data/derived/monthly_returns/trace/preliminary_characteristics_candidates")
EXCESS_ROOT = Path("data/derived/monthly_returns/trace/excess_return_candidates")
OUTPUT_ROOT = Path("data/derived/monthly_returns/trace/candidate_analysis_panels")

KEY_COLUMNS = ["cusip_id", "bond_sym_id", "year_month"]
RETURN_FIELDS = [
    "total_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
]
SAMPLE_RULE_CAVEAT = (
    "highest-coupon representative rule remains month-local; min_history_36m remains "
    "static/full-target-period; v2 additionally requires existing non-extreme return-policy "
    "membership and maturity 1-30 years"
)

MANIFEST_COLUMNS = [
    "year",
    "month",
    "panel_name",
    "rule_name",
    "status",
    "parent_v1_rows",
    "selected_v2_rows",
    "current_only_removed_rows",
    "target_only_rows",
    "selected_cusip_symbol_bonds",
    "duplicate_selected_keys",
    "total_return_changed_count",
    "simple_rf1m_excess_return_changed_count",
    "treasury_tenor_matched_excess_return_changed_count",
    "accidental_scaled_return_column_present",
    "accidental_final_return_column_present",
    "cap_or_winsor_column_present",
    "full_merton_column_present",
    "output_path",
    "runtime_seconds",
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


def validate_names(panel_name: str, rule_name: str) -> None:
    if panel_name != PANEL_NAME:
        raise ValueError(f"Only panel {PANEL_NAME} is supported; got {panel_name}")
    if rule_name != RULE_NAME:
        raise ValueError(f"Only rule {RULE_NAME} is supported; got {rule_name}")


def year_month(year: int, month: int) -> str:
    return f"{year:04d}-{month:02d}"


def current_panel_path(year: int, month: int) -> Path:
    return (
        CURRENT_V1_ROOT
        / f"year={year:04d}"
        / f"month={month:02d}"
        / f"{PARENT_PANEL_NAME}_{year:04d}_{month:02d}_{PARENT_RULE_NAME}.parquet"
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


def output_path(year: int, month: int, panel_name: str = PANEL_NAME, rule_name: str = RULE_NAME, output_root: Path = OUTPUT_ROOT) -> Path:
    return (
        output_root
        / f"panel={panel_name}"
        / f"rule={rule_name}"
        / f"year={year:04d}"
        / f"month={month:02d}"
        / f"{panel_name}_{year:04d}_{month:02d}_{rule_name}.parquet"
    )


def manifest_path(panel_name: str = PANEL_NAME, rule_name: str = RULE_NAME, output_root: Path = OUTPUT_ROOT) -> Path:
    return output_root / f"panel={panel_name}" / f"rule={rule_name}" / "_candidate_analysis_panel_manifest.csv"


def dry_run_manifest_path(panel_name: str = PANEL_NAME, rule_name: str = RULE_NAME, output_root: Path = OUTPUT_ROOT) -> Path:
    return output_root / f"panel={panel_name}" / f"rule={rule_name}" / "_candidate_analysis_panel_dry_run_manifest.csv"


def forbidden_columns(columns: list[str]) -> dict[str, bool]:
    lowered = [column.lower() for column in columns]
    return {
        "accidental_scaled_return_column_present": any(column == "scaled_return" or "scaled_return" in column for column in lowered),
        "accidental_final_return_column_present": any(column == "final_return" for column in lowered),
        "cap_or_winsor_column_present": any("winsor" in column or "capped" in column or column.startswith("cap_") or column.endswith("_cap") for column in lowered),
        "full_merton_column_present": any("merton" in column for column in lowered),
    }


def duplicate_keys(frame: pl.DataFrame) -> int:
    if frame.is_empty():
        return 0
    value = (
        frame.group_by(KEY_COLUMNS)
        .len()
        .filter(pl.col("len") > 1)
        .select((pl.col("len") - 1).sum())
        .item()
    )
    return int(value or 0)


def unique_count(frame: pl.DataFrame, columns: list[str]) -> int:
    if frame.is_empty() or any(column not in frame.columns for column in columns):
        return 0
    return frame.select(columns).unique().height


def read_current_panel(year: int, month: int) -> pl.DataFrame:
    path = current_panel_path(year, month)
    if not path.exists():
        raise FileNotFoundError(path)
    return pl.read_parquet(path)


def read_non_extreme_keys(year: int, month: int) -> pl.DataFrame:
    path = non_extreme_policy_path(year, month)
    if not path.exists():
        raise FileNotFoundError(path)
    return pl.read_parquet(path, columns=KEY_COLUMNS).unique()


def validate_required_inputs(year: int, month: int) -> None:
    for path in [current_panel_path(year, month), preliminary_path(year, month), non_extreme_policy_path(year, month)]:
        if not path.exists():
            raise FileNotFoundError(path)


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


def construct_v2_frame(year: int, month: int) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    validate_required_inputs(year, month)
    current = read_current_panel(year, month)
    non_extreme_keys = read_non_extreme_keys(year, month)
    selected = (
        current.join(non_extreme_keys.with_columns(pl.lit(True).alias("_non_extreme_policy_key_present")), on=KEY_COLUMNS, how="inner")
        .filter(pl.col("remaining_maturity_years").cast(pl.Float64, strict=False).is_between(1, 30, closed="both"))
        .drop("_non_extreme_policy_key_present")
        .with_columns(
            [
                pl.lit(PANEL_NAME).alias("panel_name"),
                pl.lit(RULE_NAME).alias("rule_name"),
                pl.lit(PARENT_PANEL_NAME).alias("parent_panel_name"),
                pl.lit(PARENT_RULE_NAME).alias("parent_rule_name"),
                pl.lit(True).alias("diagnostic_branch_flag"),
                pl.lit(True).alias("non_extreme_policy_key_required_flag"),
                pl.lit(True).alias("maturity_1_30_required_flag"),
                pl.lit(SAMPLE_RULE_CAVEAT).alias("sample_rule_caveat"),
            ]
        )
    )
    selected_keys = selected.select(KEY_COLUMNS).unique()
    current_only = current.join(selected_keys, on=KEY_COLUMNS, how="anti")
    target_only = selected.join(current.select(KEY_COLUMNS).unique(), on=KEY_COLUMNS, how="anti")
    return current, selected, current_only, target_only


def validate_v2_frame(frame: pl.DataFrame, current: pl.DataFrame) -> dict[str, Any]:
    target_only = frame.select(KEY_COLUMNS).unique().join(current.select(KEY_COLUMNS).unique(), on=KEY_COLUMNS, how="anti")
    checks = {
        "target_only_rows": target_only.height,
        "duplicate_selected_keys": duplicate_keys(frame),
        "total_return_changed_count": changed_count(frame, current, "total_return_candidate"),
        "simple_rf1m_excess_return_changed_count": changed_count(frame, current, "simple_rf1m_excess_return_candidate"),
        "treasury_tenor_matched_excess_return_changed_count": changed_count(frame, current, "treasury_tenor_matched_excess_return_candidate"),
        **forbidden_columns(frame.columns),
    }
    return checks


def summarize_month(
    year: int,
    month: int,
    panel_name: str,
    rule_name: str,
    status: str,
    current: pl.DataFrame,
    selected: pl.DataFrame,
    current_only: pl.DataFrame,
    target_only: pl.DataFrame,
    runtime_seconds: float,
    error_message: str = "",
    output_root: Path = OUTPUT_ROOT,
) -> dict[str, Any]:
    checks = validate_v2_frame(selected, current) if not selected.is_empty() else {**forbidden_columns(selected.columns), "target_only_rows": target_only.height}
    return {
        "year": year,
        "month": month,
        "panel_name": panel_name,
        "rule_name": rule_name,
        "status": status,
        "parent_v1_rows": current.height,
        "selected_v2_rows": selected.height,
        "current_only_removed_rows": current_only.height,
        "target_only_rows": target_only.height,
        "selected_cusip_symbol_bonds": unique_count(selected, ["cusip_id", "bond_sym_id"]),
        "duplicate_selected_keys": checks.get("duplicate_selected_keys", 0),
        "total_return_changed_count": checks.get("total_return_changed_count", 0),
        "simple_rf1m_excess_return_changed_count": checks.get("simple_rf1m_excess_return_changed_count", 0),
        "treasury_tenor_matched_excess_return_changed_count": checks.get("treasury_tenor_matched_excess_return_changed_count", 0),
        "accidental_scaled_return_column_present": checks.get("accidental_scaled_return_column_present", False),
        "accidental_final_return_column_present": checks.get("accidental_final_return_column_present", False),
        "cap_or_winsor_column_present": checks.get("cap_or_winsor_column_present", False),
        "full_merton_column_present": checks.get("full_merton_column_present", False),
        "output_path": str(output_path(year, month, panel_name, rule_name, output_root)),
        "runtime_seconds": runtime_seconds,
        "error_message": error_message,
    }


def validate_output_file(path: Path, current: pl.DataFrame, expected_rows: int) -> None:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pl.read_parquet(path)
    checks = validate_v2_frame(frame, current)
    if frame.height != expected_rows:
        raise ValueError(f"row count mismatch for {path}: {frame.height} != {expected_rows}")
    if checks["target_only_rows"] or checks["duplicate_selected_keys"] or any(checks[key] for key in checks if key not in {"target_only_rows", "duplicate_selected_keys"}):
        raise ValueError(f"output validation failed for {path}: {checks}")
    if "panel_name" not in frame.columns or "rule_name" not in frame.columns:
        raise ValueError(f"missing panel/rule fields in {path}")
    if frame["panel_name"].drop_nulls().unique().to_list() != [PANEL_NAME]:
        raise ValueError(f"panel_name mismatch in {path}")
    if frame["rule_name"].drop_nulls().unique().to_list() != [RULE_NAME]:
        raise ValueError(f"rule_name mismatch in {path}")


def construct_month(
    year: int,
    month: int,
    panel_name: str = PANEL_NAME,
    rule_name: str = RULE_NAME,
    output_root: Path = OUTPUT_ROOT,
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    validate_names(panel_name, rule_name)
    start = time.time()
    final_path = output_path(year, month, panel_name, rule_name, output_root)
    current, selected, current_only, target_only = construct_v2_frame(year, month)
    if dry_run:
        return summarize_month(year, month, panel_name, rule_name, "planned", current, selected, current_only, target_only, time.time() - start, output_root=output_root)
    if final_path.exists() and not overwrite:
        validate_output_file(final_path, current, selected.height)
        return summarize_month(year, month, panel_name, rule_name, "skipped_existing", current, selected, current_only, target_only, time.time() - start, "output already exists", output_root)

    checks = validate_v2_frame(selected, current)
    if checks["target_only_rows"] or checks["duplicate_selected_keys"] or any(
        checks[key]
        for key in [
            "total_return_changed_count",
            "simple_rf1m_excess_return_changed_count",
            "treasury_tenor_matched_excess_return_changed_count",
            "accidental_scaled_return_column_present",
            "accidental_final_return_column_present",
            "cap_or_winsor_column_present",
            "full_merton_column_present",
        ]
    ):
        raise ValueError(f"v2 validation failed for {year_month(year, month)}: {checks}")

    final_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=final_path.name, suffix=".tmp.parquet", dir=final_path.parent, delete=False) as handle:
        tmp_path = Path(handle.name)
    try:
        selected.write_parquet(tmp_path)
        validate_output_file(tmp_path, current, selected.height)
        os.replace(tmp_path, final_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return summarize_month(year, month, panel_name, rule_name, "success", current, selected, current_only, target_only, time.time() - start, output_root=output_root)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Construct one month of v2 diagnostic candidate analysis panel.")
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--month", type=int, required=True)
    parser.add_argument("--panel-name", default=PANEL_NAME)
    parser.add_argument("--rule-name", default=RULE_NAME)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    row = construct_month(args.year, args.month, args.panel_name, args.rule_name, args.output_root, args.overwrite, args.dry_run)
    for column in MANIFEST_COLUMNS:
        print(f"{column}: {csv_value(row.get(column, ''))}")


if __name__ == "__main__":
    main()
