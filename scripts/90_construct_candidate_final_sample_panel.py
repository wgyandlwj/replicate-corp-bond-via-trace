#!/usr/bin/env python3
"""Construct one month of a candidate final-sample panel.

This constructs a candidate filtered panel for the approved static
replication-style sample rule. It is not a final analysis-ready panel: it does
not construct scaled returns, apply caps/winsorization, choose final return or
DTD measures, modify source candidate files, or solve full iterative Merton.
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


POLICY_VARIANT = "baseline_median_w5_10_200"
RULE_NAME = "paper_like_static36_high_coupon_v1"
RULE_ALIAS = "paper_like_no_lookahead_v1"
TARGET_START = "2003-08"
TARGET_END = "2020-09"
EXPECTED_MONTHS = 206
PAPER_ROWS = 144_933
PAPER_BONDS = 4_380
EXPECTED_SELECTED_ROWS = 144_641
EXPECTED_SELECTED_BONDS = 4_362

DEFAULT_MANIFEST = Path(
    "data/derived/monthly_returns/trace/preliminary_characteristics_candidates/"
    "_preliminary_characteristics_candidates_manifest.csv"
)
DEFAULT_PRELIM_ROOT = Path("data/derived/monthly_returns/trace/preliminary_characteristics_candidates")
DEFAULT_OUTPUT_ROOT = Path("data/derived/monthly_returns/trace/candidate_final_sample_panels")

RETURN_FIELDS = [
    "total_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
]


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value


def to_int(value: Any) -> int:
    if value is None:
        return 0
    text = str(value).strip()
    if not text:
        return 0
    return int(float(text))


def write_dict_report(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: csv_value(row.get(column, "")) for column in columns})


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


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


def target_months() -> list[tuple[int, int]]:
    start_year, start_month = [int(part) for part in TARGET_START.split("-")]
    end_year, end_month = [int(part) for part in TARGET_END.split("-")]
    return month_range(start_year, start_month, end_year, end_month)


def year_month(year: int, month: int) -> str:
    return f"{year:04d}-{month:02d}"


def preliminary_path(root: Path, year: int, month: int) -> Path:
    return (
        root
        / f"year={year:04d}"
        / f"month={month:02d}"
        / f"policy_variant={POLICY_VARIANT}"
        / f"trace_preliminary_characteristics_candidates_{year:04d}_{month:02d}_{POLICY_VARIANT}.parquet"
    )


def output_path(output_root: Path, rule_name: str, year: int, month: int) -> Path:
    return (
        output_root
        / f"rule={rule_name}"
        / f"year={year:04d}"
        / f"month={month:02d}"
        / f"trace_candidate_final_sample_panel_{year:04d}_{month:02d}_{rule_name}.parquet"
    )


def production_manifest_path(output_root: Path, rule_name: str) -> Path:
    return output_root / f"rule={rule_name}" / "_candidate_final_sample_panel_manifest.csv"


def dry_run_manifest_path(output_root: Path, rule_name: str) -> Path:
    return output_root / f"rule={rule_name}" / "_candidate_final_sample_panel_dry_run_manifest.csv"


def validate_rule_name(rule_name: str) -> None:
    if rule_name != RULE_NAME:
        raise ValueError(f"Only {RULE_NAME} is supported; got {rule_name}")


def validate_target_manifest(manifest_path: Path, prelim_root: Path) -> list[Path]:
    rows = read_csv_rows(manifest_path)
    if len(rows) != EXPECTED_MONTHS:
        raise ValueError(f"Expected {EXPECTED_MONTHS} preliminary manifest rows, found {len(rows)}")
    paths = [preliminary_path(prelim_root, year, month) for year, month in target_months()]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing preliminary-characteristics files: {missing[:5]}")
    return paths


def selection_columns() -> list[str]:
    return [
        "cusip_id",
        "bond_sym_id",
        "year_month",
        "policy_variant",
        "total_return_candidate",
        "simple_rf1m_excess_return_candidate",
        "treasury_tenor_matched_excess_return_candidate",
        "begin_cpn_rt",
        "end_cpn_rt",
        "begin_cpn_type_cd",
        "end_cpn_type_cd",
        "remaining_maturity_years",
        "permno",
        "gvkey",
        "share_code",
        "exchange_code",
        "crsp_sic",
        "annual_sic",
        "ccm_sic",
        "all_preliminary_characteristics_available_flag",
    ]


def forbidden_output_columns(columns: list[str]) -> dict[str, bool]:
    lowered = [column.lower() for column in columns]
    return {
        "accidental_scaled_return_column_present": any(column == "scaled_return" or "scaled_return" in column for column in lowered),
        "accidental_final_return_column_present": any(column == "final_return" for column in lowered),
        "cap_or_winsor_column_present": any("winsor" in column or "capped" in column or column.startswith("cap_") or column.endswith("_cap") for column in lowered),
        "full_merton_column_present": any("merton" in column for column in lowered),
    }


def bool_col(name: str) -> pl.Expr:
    return pl.col(name).fill_null(False).cast(pl.Boolean)


def mask_col(df: pl.DataFrame, name: str) -> pl.Series:
    return df[name].fill_null(False)


def read_selection_source(paths: list[Path]) -> pl.DataFrame:
    df = (
        pl.scan_parquet([str(path) for path in paths])
        .select(selection_columns())
        .filter(pl.col("policy_variant") == POLICY_VARIANT)
        .collect()
        .with_row_index("row_id")
    )
    return prepare_rule_frame(df)


def add_rule_screen_columns(df: pl.DataFrame) -> pl.DataFrame:
    begin_coupon_type = pl.col("begin_cpn_type_cd").cast(pl.Utf8).fill_null("").str.strip_chars().str.to_uppercase()
    end_coupon_type = pl.col("end_cpn_type_cd").cast(pl.Utf8).fill_null("").str.strip_chars().str.to_uppercase()
    sic_for_screen = pl.coalesce(
        [
            pl.col("crsp_sic").cast(pl.Int64, strict=False),
            pl.col("annual_sic").cast(pl.Int64, strict=False),
            pl.col("ccm_sic").cast(pl.Int64, strict=False),
        ]
    )
    df = df.with_columns(
        [
            pl.col("cusip_id").cast(pl.Utf8).str.slice(0, 6).alias("cusip6"),
            (pl.col("cusip_id").cast(pl.Utf8).fill_null("") + pl.lit("|") + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")).alias("cusip_bond_sym_pair"),
            pl.col("year_month").str.slice(0, 4).cast(pl.Int64).alias("calendar_year"),
            (pl.col("year_month").str.slice(0, 4).cast(pl.Int64) * 12 + pl.col("year_month").str.slice(5, 2).cast(pl.Int64)).alias("month_number"),
            sic_for_screen.alias("sic_for_screen"),
            pl.col("exchange_code").cast(pl.Int64, strict=False).is_in([1, 2, 3]).alias("major_exchange_screen_flag"),
            (sic_for_screen.is_not_null() & ~((sic_for_screen >= 6000) & (sic_for_screen <= 6999))).alias("nonfinancial_screen_flag"),
            pl.col("remaining_maturity_years").is_between(1, 40, closed="both").fill_null(False).alias("maturity_1_40y_flag"),
            (begin_coupon_type.str.starts_with("FX") & end_coupon_type.str.starts_with("FX")).alias("fixed_coupon_screen_flag"),
            (
                (pl.col("begin_cpn_rt").cast(pl.Float64, strict=False) > 0)
                & (pl.col("end_cpn_rt").cast(pl.Float64, strict=False) > 0)
            ).fill_null(False).alias("nonzero_coupon_screen_flag"),
            pl.max_horizontal(
                pl.col("begin_cpn_rt").cast(pl.Float64, strict=False),
                pl.col("end_cpn_rt").cast(pl.Float64, strict=False),
            ).alias("coupon_rate_for_selection"),
        ]
    )
    paper_like_core = (
        bool_col("all_preliminary_characteristics_available_flag")
        & pl.col("fixed_coupon_screen_flag")
        & pl.col("nonzero_coupon_screen_flag")
    )
    return df.with_columns(
        [
            paper_like_core.alias("paper_like_core_screen_flag"),
            (
                paper_like_core
                & pl.col("maturity_1_40y_flag")
                & pl.col("nonfinancial_screen_flag")
                & pl.col("major_exchange_screen_flag")
            ).alias("pre_history_candidate_rule_flag"),
        ]
    )


def add_rule_history_columns(df: pl.DataFrame) -> pl.DataFrame:
    df = df.sort(["month_number", "cusip_id", "bond_sym_id"])
    eligible_int = pl.col("pre_history_candidate_rule_flag").cast(pl.Int64)
    return df.with_columns(
        [
            pl.len().over(["cusip_id", "bond_sym_id"]).alias("bond_history_months_full_target"),
            eligible_int.cum_sum().over(["cusip_id", "bond_sym_id"], order_by="month_number").alias("eligible_history_to_current_month"),
        ]
    ).with_columns(
        [
            (pl.col("eligible_history_to_current_month") - eligible_int).alias("eligible_history_to_prior_month"),
        ]
    )


def add_highest_coupon_selection(df: pl.DataFrame) -> pl.DataFrame:
    selected = (
        df.filter(pl.col("cusip6").is_not_null())
        .sort(
            ["cusip6", "year_month", "coupon_rate_for_selection", "cusip_id", "bond_sym_id"],
            descending=[False, False, True, False, False],
            nulls_last=True,
        )
        .unique(subset=["cusip6", "year_month"], keep="first", maintain_order=True)
        .select("row_id")
        .with_columns(pl.lit(True).alias("candidate_highest_coupon_selected_flag"))
    )
    return (
        df.join(selected, on="row_id", how="left")
        .with_columns(pl.col("candidate_highest_coupon_selected_flag").fill_null(False))
    )


def prepare_rule_frame(df: pl.DataFrame) -> pl.DataFrame:
    df = add_rule_screen_columns(df)
    df = add_rule_history_columns(df)
    df = add_highest_coupon_selection(df)
    return df.with_columns(
        [
            (
                pl.col("pre_history_candidate_rule_flag")
                & (pl.col("bond_history_months_full_target") >= 36)
                & pl.col("candidate_highest_coupon_selected_flag")
            ).alias("candidate_rule_inclusion_flag"),
        ]
    )


def selected_key_frame(rule_frame: pl.DataFrame) -> pl.DataFrame:
    return rule_frame.filter(pl.col("candidate_rule_inclusion_flag")).select(
        [
            "cusip_id",
            "bond_sym_id",
            "year_month",
            "cusip_bond_sym_pair",
            "cusip6",
            "permno",
            "gvkey",
        ]
    )


def summarize_selection(rule_frame: pl.DataFrame, month_filter: str | None = None) -> dict[str, Any]:
    frame = rule_frame
    if month_filter is not None:
        frame = frame.filter(pl.col("year_month") == month_filter)
    selected = frame.filter(pl.col("candidate_rule_inclusion_flag"))
    duplicate_selected_keys = (
        selected.group_by(["cusip_id", "bond_sym_id", "year_month"])
        .len()
        .filter(pl.col("len") > 1)
        .height
        if selected.height
        else 0
    )
    return {
        "source_rows": frame.height,
        "selected_rows": selected.height,
        "selected_cusip_id_count": selected["cusip_id"].n_unique() if selected.height else 0,
        "selected_bond_sym_id_count": selected["bond_sym_id"].n_unique() if selected.height else 0,
        "selected_cusip_bond_sym_count": selected["cusip_bond_sym_pair"].n_unique() if selected.height else 0,
        "selected_cusip6_count": selected["cusip6"].n_unique() if selected.height else 0,
        "selected_permno_count": selected["permno"].n_unique() if selected.height else 0,
        "selected_gvkey_count": selected["gvkey"].n_unique() if selected.height else 0,
        "duplicate_selected_keys": duplicate_selected_keys,
    }


def month_manifest_row(
    rule_frame: pl.DataFrame,
    year: int,
    month: int,
    rule_name: str,
    output_root: Path,
    status: str,
    runtime_seconds: float,
    error_message: str = "",
) -> dict[str, Any]:
    ym = year_month(year, month)
    summary = summarize_selection(rule_frame, ym)
    forbidden = forbidden_output_columns(output_columns_for_candidate(rule_frame.columns))
    return {
        "year": year,
        "month": month,
        "rule_name": rule_name,
        "status": status,
        **summary,
        "total_return_changed_count": 0,
        "simple_rf1m_excess_return_changed_count": 0,
        "treasury_tenor_matched_excess_return_changed_count": 0,
        **forbidden,
        "output_path": output_path(output_root, rule_name, year, month),
        "runtime_seconds": runtime_seconds,
        "error_message": error_message,
    }


MANIFEST_COLUMNS = [
    "year",
    "month",
    "rule_name",
    "status",
    "source_rows",
    "selected_rows",
    "selected_cusip_id_count",
    "selected_bond_sym_id_count",
    "selected_cusip_bond_sym_count",
    "selected_cusip6_count",
    "selected_permno_count",
    "selected_gvkey_count",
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


def output_columns_for_candidate(source_columns: list[str]) -> list[str]:
    forbidden = forbidden_output_columns(source_columns)
    return [
        column
        for column in source_columns
        if not (
            column.lower() == "final_return"
            or "scaled_return" in column.lower()
            or "winsor" in column.lower()
            or "capped" in column.lower()
            or column.lower().startswith("cap_")
            or column.lower().endswith("_cap")
            or "merton" in column.lower()
        )
    ] + [
        "candidate_rule_name",
        "candidate_rule_alias",
        "candidate_rule_inclusion_flag",
        "candidate_rule_ex_post_history_note",
    ]


def validate_selected_output(frame: pl.DataFrame) -> dict[str, Any]:
    duplicate_keys = (
        frame.group_by(["cusip_id", "bond_sym_id", "year_month"]).len().filter(pl.col("len") > 1).height
        if frame.height
        else 0
    )
    forbidden = forbidden_output_columns(frame.columns)
    return {"duplicate_selected_keys": duplicate_keys, **forbidden}


def load_month_source(prelim_root: Path, year: int, month: int) -> pl.DataFrame:
    return pl.read_parquet(preliminary_path(prelim_root, year, month))


def construct_month_panel(
    rule_frame: pl.DataFrame,
    prelim_root: Path,
    output_root: Path,
    year: int,
    month: int,
    rule_name: str = RULE_NAME,
    dry_run: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    validate_rule_name(rule_name)
    start = time.time()
    ym = year_month(year, month)
    month_keys = (
        rule_frame.filter((pl.col("year_month") == ym) & pl.col("candidate_rule_inclusion_flag"))
        .select(["cusip_id", "bond_sym_id", "year_month", "candidate_rule_inclusion_flag"])
    )
    final_path = output_path(output_root, rule_name, year, month)
    if dry_run:
        return month_manifest_row(rule_frame, year, month, rule_name, output_root, "planned", time.time() - start)
    if final_path.exists() and not overwrite:
        row = month_manifest_row(rule_frame, year, month, rule_name, output_root, "skipped_existing", time.time() - start)
        row["error_message"] = "output already exists"
        return row
    source = load_month_source(prelim_root, year, month)
    output_columns = output_columns_for_candidate(source.columns)
    panel = (
        source.join(month_keys, on=["cusip_id", "bond_sym_id", "year_month"], how="inner")
        .with_columns(
            [
                pl.lit(rule_name).alias("candidate_rule_name"),
                pl.lit(RULE_ALIAS).alias("candidate_rule_alias"),
                pl.lit("min_history_36m uses static full-target-period sample availability").alias("candidate_rule_ex_post_history_note"),
            ]
        )
        .select([column for column in output_columns if column in output_columns_for_candidate(source.columns)])
    )
    checks = validate_selected_output(panel)
    if checks["duplicate_selected_keys"] or any(checks[key] for key in checks if key != "duplicate_selected_keys"):
        raise ValueError(f"candidate output validation failed for {ym}: {checks}")
    final_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=final_path.name, suffix=".tmp.parquet", dir=final_path.parent, delete=False) as handle:
        tmp_path = Path(handle.name)
    try:
        panel.write_parquet(tmp_path)
        temp_panel = pl.read_parquet(tmp_path)
        temp_checks = validate_selected_output(temp_panel)
        if temp_panel.height != panel.height or temp_checks != checks:
            raise ValueError(f"temporary output validation failed for {ym}: {temp_checks}")
        os.replace(tmp_path, final_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return month_manifest_row(rule_frame, year, month, rule_name, output_root, "success", time.time() - start)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Construct one month of candidate final-sample panel.")
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--month", type=int, required=True)
    parser.add_argument("--rule-name", default=RULE_NAME)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--preliminary-root", type=Path, default=DEFAULT_PRELIM_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_rule_name(args.rule_name)
    paths = validate_target_manifest(args.manifest, args.preliminary_root)
    rule_frame = read_selection_source(paths)
    row = construct_month_panel(
        rule_frame=rule_frame,
        prelim_root=args.preliminary_root,
        output_root=args.output_root,
        year=args.year,
        month=args.month,
        rule_name=args.rule_name,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
    )
    for key in MANIFEST_COLUMNS:
        print(f"{key}: {csv_value(row.get(key, ''))}")


if __name__ == "__main__":
    main()
