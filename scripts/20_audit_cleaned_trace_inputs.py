#!/usr/bin/env python3
"""Audit approved final Dick-Nielsen cleaned TRACE transaction files.

This script is intentionally read-only with respect to the approved cleaned
TRACE Parquet files. It does not rerun cleaning, merge TRACE master data,
construct prices, construct returns, or apply corporate-bond universe filters.
It only reads the canonical final-cleaned manifest and writes audit CSV files.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl


REQUIRED_COLUMNS = [
    "cusip_id",
    "bond_sym_id",
    "trd_exctn_dt",
    "trd_exctn_tm",
    "rptd_pr",
    "entrd_vol_qt",
    "rpt_side_cd",
    "rpt_side_cd_clean",
    "cntra_mp_id",
]

CODE_FREQUENCY_FIELDS = [
    "rpt_side_cd",
    "rpt_side_cd_clean",
    "cntra_mp_id",
    "buy_cpcty_cd",
    "sell_cpcty_cd",
    "cmsn_trd",
    "scrty_type_cd",
    "sub_prdct",
    "trdg_mkt_cd",
    "dissem_fl",
]

PRICE_OUTLIER_COLUMNS = [
    "period",
    "cusip_id",
    "bond_sym_id",
    "trd_exctn_dt",
    "trd_exctn_tm",
    "rptd_pr",
    "entrd_vol_qt",
    "rpt_side_cd",
    "rpt_side_cd_clean",
    "cntra_mp_id",
    "trc_st",
    "source_file",
]

MONTH_END_PREVIEW_COLUMNS = [
    "cusip_id",
    "year_month",
    "n_trades_in_month",
    "first_trade_date_in_month",
    "last_trade_date_in_month",
    "days_from_last_trade_to_month_end",
    "has_trade_on_month_end",
    "has_trade_within_1_business_day_of_month_end",
    "has_trade_within_5_business_days_of_month_end",
    "has_trade_within_10_business_days_of_month_end",
]

PRICE_EXTREME_HIGH_THRESHOLD = 200.0
SCHEMA_COMPARISON_IGNORE_COLUMNS = {"month"}


@dataclass(frozen=True)
class PeriodFile:
    period: str
    path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create read-only Phase 2 input audits for final Dick-Nielsen "
            "cleaned TRACE transaction files."
        )
    )
    parser.add_argument(
        "--cleaned-dir",
        type=Path,
        default=Path("data/cleaned/btds"),
        help="Root directory containing approved final cleaned TRACE outputs.",
    )
    parser.add_argument(
        "--canonical-manifest",
        type=Path,
        default=None,
        help=(
            "Canonical final-cleaned manifest. Defaults to "
            "<cleaned-dir>/_dick_nielsen_cleaning_manifest_canonical.csv."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/cleaned_inputs"),
        help="Output directory for Phase 2 cleaned-input audit CSV files.",
    )
    parser.add_argument(
        "--periods",
        nargs="*",
        default=None,
        help=(
            "Optional period labels to audit, such as 2002-07 2007. "
            "Defaults to all canonical manifest periods."
        ),
    )
    parser.add_argument(
        "--price-outlier-sample-size",
        type=int,
        default=200,
        help="Maximum total suspicious-price sample rows to write.",
    )
    return parser.parse_args()


def read_manifest(path: Path, periods: list[str] | None) -> list[PeriodFile]:
    selected = set(periods or [])
    files: list[PeriodFile] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            period = row["period_label"]
            if selected and period not in selected:
                continue
            raw_path = row.get("actual_output_path") or row.get("expected_output_path")
            if not raw_path:
                raise ValueError(f"Manifest row for {period} has no output path")
            files.append(PeriodFile(period=period, path=Path(raw_path)))

    if selected:
        found = {item.period for item in files}
        missing = sorted(selected - found)
        if missing:
            joined = ", ".join(missing)
            raise ValueError(f"Requested periods are not in the manifest: {joined}")

    if not files:
        raise ValueError(f"No target periods found in manifest {path}")
    return files


def scan_period(path: Path) -> pl.LazyFrame:
    return pl.scan_parquet(path, hive_partitioning=False)


def is_blank_or_null(column: str) -> pl.Expr:
    return pl.col(column).is_null() | (pl.col(column) == "")


def is_nonblank(column: str) -> pl.Expr:
    return pl.col(column).is_not_null() & (pl.col(column) != "")


def explicit_value(column: str) -> pl.Expr:
    return (
        pl.when(pl.col(column).is_null())
        .then(pl.lit("<NULL>"))
        .when(pl.col(column) == "")
        .then(pl.lit("<BLANK>"))
        .otherwise(pl.col(column).cast(pl.String))
    )


def trade_date_expr() -> pl.Expr:
    return pl.col("trd_exctn_dt").str.strptime(pl.Date, format="%Y-%m-%d", strict=False)


def price_expr() -> pl.Expr:
    return pl.col("rptd_pr").cast(pl.Float64, strict=False)


def volume_expr() -> pl.Expr:
    return pl.col("entrd_vol_qt").cast(pl.Float64, strict=False)


def bool_sum(expr: pl.Expr, name: str) -> pl.Expr:
    return expr.fill_null(False).sum().cast(pl.Int64).alias(name)


def write_report(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_csv(path)
    print(f"Wrote {path}")


def write_empty_report(path: Path, columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(schema={column: pl.String for column in columns}).write_csv(path)
    print(f"Wrote {path}")


def schema_check(
    item: PeriodFile, actual_columns: list[str], expected_columns: list[str]
) -> dict[str, Any]:
    comparable_actual = [
        column for column in actual_columns if column not in SCHEMA_COMPARISON_IGNORE_COLUMNS
    ]
    comparable_expected = [
        column for column in expected_columns if column not in SCHEMA_COMPARISON_IGNORE_COLUMNS
    ]
    missing_expected = [
        column for column in comparable_expected if column not in comparable_actual
    ]
    extra_columns = [
        column for column in comparable_actual if column not in comparable_expected
    ]
    missing_required = [column for column in REQUIRED_COLUMNS if column not in actual_columns]
    return {
        "period": item.period,
        "column_count": len(actual_columns),
        "missing_expected_columns": "|".join(missing_expected),
        "extra_columns": "|".join(extra_columns),
        "all_required_columns_present": not missing_required,
    }


def require_columns(actual_columns: list[str], columns: list[str], path: Path) -> None:
    missing = [column for column in columns if column not in actual_columns]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"Missing required columns in {path}: {joined}")


def period_summary_and_distributions(
    item: PeriodFile,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    parsed_date = trade_date_expr()
    price = price_expr()
    volume = volume_expr()
    lazy_frame = scan_period(item.path).with_columns(
        parsed_date.alias("__trade_date"),
        price.alias("__price"),
        volume.alias("__volume"),
    )

    stats = lazy_frame.select(
        pl.len().cast(pl.Int64).alias("n_rows"),
        pl.col("cusip_id")
        .filter(is_nonblank("cusip_id"))
        .n_unique()
        .cast(pl.Int64)
        .alias("n_unique_cusip_id"),
        pl.col("bond_sym_id")
        .filter(is_nonblank("bond_sym_id"))
        .n_unique()
        .cast(pl.Int64)
        .alias("n_unique_bond_sym_id"),
        pl.col("__trade_date").min().alias("min_trd_exctn_dt"),
        pl.col("__trade_date").max().alias("max_trd_exctn_dt"),
        pl.col("__trade_date")
        .filter(pl.col("__trade_date").is_not_null())
        .n_unique()
        .cast(pl.Int64)
        .alias("n_trade_dates"),
        is_blank_or_null("cusip_id").sum().cast(pl.Int64).alias("n_blank_cusip_id"),
        is_blank_or_null("bond_sym_id")
        .sum()
        .cast(pl.Int64)
        .alias("n_blank_bond_sym_id"),
        is_blank_or_null("rptd_pr").sum().cast(pl.Int64).alias("n_blank_rptd_pr"),
        is_blank_or_null("entrd_vol_qt")
        .sum()
        .cast(pl.Int64)
        .alias("n_blank_entrd_vol_qt"),
        is_blank_or_null("trd_exctn_dt")
        .sum()
        .cast(pl.Int64)
        .alias("n_blank_trd_exctn_dt"),
        is_blank_or_null("trd_exctn_tm")
        .sum()
        .cast(pl.Int64)
        .alias("n_blank_trd_exctn_tm"),
        bool_sum(is_nonblank("rptd_pr") & pl.col("__price").is_null(), "n_price_parse_fail"),
        bool_sum(
            is_nonblank("entrd_vol_qt") & pl.col("__volume").is_null(),
            "n_volume_parse_fail",
        ),
        pl.col("__price").is_not_null().sum().cast(pl.Int64).alias("n_price_parseable"),
        bool_sum(pl.col("__price") <= 0, "n_price_nonpositive"),
        bool_sum(pl.col("__price") < 1, "n_price_lt_1"),
        bool_sum(pl.col("__price") < 10, "n_price_lt_10"),
        bool_sum(pl.col("__price") > 200, "n_price_gt_200"),
        bool_sum(pl.col("__price") > 500, "n_price_gt_500"),
        bool_sum(pl.col("__price") > 1000, "n_price_gt_1000"),
        pl.col("__price").min().alias("price_min"),
        pl.col("__price").quantile(0.01).alias("price_p01"),
        pl.col("__price").quantile(0.05).alias("price_p05"),
        pl.col("__price").median().alias("price_median"),
        pl.col("__price").quantile(0.95).alias("price_p95"),
        pl.col("__price").quantile(0.99).alias("price_p99"),
        pl.col("__price").max().alias("price_max"),
        pl.col("__volume").is_not_null().sum().cast(pl.Int64).alias("n_volume_parseable"),
        bool_sum(pl.col("__volume") <= 0, "n_volume_nonpositive"),
        pl.col("__volume").min().alias("volume_min"),
        pl.col("__volume").quantile(0.01).alias("volume_p01"),
        pl.col("__volume").quantile(0.05).alias("volume_p05"),
        pl.col("__volume").median().alias("volume_median"),
        pl.col("__volume").quantile(0.95).alias("volume_p95"),
        pl.col("__volume").quantile(0.99).alias("volume_p99"),
        pl.col("__volume").max().alias("volume_max"),
    ).collect()

    summary = stats.select(
        pl.lit(item.period).alias("period"),
        pl.lit(str(item.path)).alias("file_path"),
        "n_rows",
        "n_unique_cusip_id",
        "n_unique_bond_sym_id",
        "min_trd_exctn_dt",
        "max_trd_exctn_dt",
        "n_trade_dates",
        "n_blank_cusip_id",
        "n_blank_bond_sym_id",
        "n_blank_rptd_pr",
        "n_blank_entrd_vol_qt",
        "n_blank_trd_exctn_dt",
        "n_blank_trd_exctn_tm",
        "n_price_parse_fail",
        "n_volume_parse_fail",
    )

    price_distribution = stats.select(
        pl.lit(item.period).alias("period"),
        "n_price_parseable",
        "n_price_nonpositive",
        "n_price_lt_1",
        "n_price_lt_10",
        "n_price_gt_200",
        "n_price_gt_500",
        "n_price_gt_1000",
        "price_min",
        "price_p01",
        "price_p05",
        "price_median",
        "price_p95",
        "price_p99",
        "price_max",
    )

    volume_distribution = stats.select(
        pl.lit(item.period).alias("period"),
        "n_volume_parseable",
        "n_volume_nonpositive",
        "volume_min",
        "volume_p01",
        "volume_p05",
        "volume_median",
        "volume_p95",
        "volume_p99",
        "volume_max",
    )

    return summary, price_distribution, volume_distribution


def monthly_trade_coverage(item: PeriodFile) -> pl.DataFrame:
    lazy_frame = scan_period(item.path).with_columns(
        trade_date_expr().alias("__trade_date"),
    )
    dated = lazy_frame.filter(pl.col("__trade_date").is_not_null()).with_columns(
        pl.col("__trade_date").dt.strftime("%Y-%m").alias("year_month")
    )
    monthly_counts = dated.group_by("year_month").agg(
        pl.len().cast(pl.Int64).alias("n_rows"),
        pl.col("cusip_id")
        .filter(is_nonblank("cusip_id"))
        .n_unique()
        .cast(pl.Int64)
        .alias("n_unique_cusip_id"),
        pl.col("bond_sym_id")
        .filter(is_nonblank("bond_sym_id"))
        .n_unique()
        .cast(pl.Int64)
        .alias("n_unique_bond_sym_id"),
        pl.col("__trade_date").n_unique().cast(pl.Int64).alias("n_trade_dates"),
    )
    trades_per_cusip_month = (
        dated.filter(is_nonblank("cusip_id"))
        .group_by(["year_month", "cusip_id"])
        .agg(pl.len().cast(pl.Int64).alias("__n_trades"))
        .group_by("year_month")
        .agg(
            pl.col("__n_trades").median().alias("median_trades_per_cusip_month"),
            pl.col("__n_trades").quantile(0.25).alias("p25_trades_per_cusip_month"),
            pl.col("__n_trades").quantile(0.75).alias("p75_trades_per_cusip_month"),
            pl.col("__n_trades").quantile(0.95).alias("p95_trades_per_cusip_month"),
        )
    )
    return (
        monthly_counts.join(trades_per_cusip_month, on="year_month", how="left")
        .collect()
        .sort("year_month")
    )


def daily_coverage(item: PeriodFile) -> pl.DataFrame:
    lazy_frame = scan_period(item.path).with_columns(
        trade_date_expr().alias("__trade_date"),
        price_expr().alias("__price"),
        volume_expr().alias("__volume"),
    )
    return (
        lazy_frame.filter(pl.col("__trade_date").is_not_null())
        .group_by("__trade_date")
        .agg(
            pl.len().cast(pl.Int64).alias("n_rows"),
            pl.col("cusip_id")
            .filter(is_nonblank("cusip_id"))
            .n_unique()
            .cast(pl.Int64)
            .alias("n_unique_cusip_id"),
            pl.col("bond_sym_id")
            .filter(is_nonblank("bond_sym_id"))
            .n_unique()
            .cast(pl.Int64)
            .alias("n_unique_bond_sym_id"),
            pl.col("__price").is_not_null().sum().cast(pl.Int64).alias("n_prices_parseable"),
            bool_sum(pl.col("__price") <= 0, "n_prices_nonpositive"),
            bool_sum(pl.col("__price") > PRICE_EXTREME_HIGH_THRESHOLD, "n_prices_extreme_high"),
            pl.col("__volume")
            .is_not_null()
            .sum()
            .cast(pl.Int64)
            .alias("n_volumes_parseable"),
            bool_sum(pl.col("__volume") <= 0, "n_volumes_nonpositive"),
        )
        .collect()
        .rename({"__trade_date": "trd_exctn_dt"})
        .sort("trd_exctn_dt")
    )


def code_frequencies(item: PeriodFile, actual_columns: list[str]) -> pl.DataFrame:
    frames: list[pl.DataFrame] = []
    for field in CODE_FREQUENCY_FIELDS:
        if field not in actual_columns:
            frames.append(
                pl.DataFrame(
                    {
                        "period": [item.period],
                        "variable": [field],
                        "value": ["<MISSING_COLUMN>"],
                        "n": [0],
                    }
                )
            )
            continue
        frame = (
            scan_period(item.path)
            .select(explicit_value(field).alias("value"))
            .group_by("value")
            .agg(pl.len().cast(pl.Int64).alias("n"))
            .collect()
            .with_columns(
                pl.lit(item.period).alias("period"),
                pl.lit(field).alias("variable"),
            )
            .select(["period", "variable", "value", "n"])
        )
        frames.append(frame)
    return pl.concat(frames, how="vertical").sort(["period", "variable", "value"])


def price_outlier_sample(
    item: PeriodFile, actual_columns: list[str], remaining: int
) -> pl.DataFrame:
    if remaining <= 0:
        return pl.DataFrame(schema={column: pl.String for column in PRICE_OUTLIER_COLUMNS})

    optional_columns = ["trc_st", "source_file"]
    select_exprs: list[pl.Expr] = [pl.lit(item.period).alias("period")]
    for column in PRICE_OUTLIER_COLUMNS[1:]:
        if column in actual_columns:
            select_exprs.append(pl.col(column).cast(pl.String).alias(column))
        else:
            select_exprs.append(pl.lit(None, dtype=pl.String).alias(column))

    lazy_frame = scan_period(item.path).with_columns(price_expr().alias("__price"))
    suspicious_price = (
        pl.col("__price").is_null()
        | (pl.col("__price") <= 0)
        | (pl.col("__price") < 1)
        | (pl.col("__price") > 200)
        | (pl.col("__price") > 500)
        | (pl.col("__price") > 1000)
    )
    return (
        lazy_frame.filter(suspicious_price.fill_null(False))
        .select(select_exprs)
        .limit(remaining)
        .collect()
    )


def collect_unique_identifiers(item: PeriodFile) -> tuple[set[str], set[str]]:
    frame = (
        scan_period(item.path)
        .select("cusip_id", "bond_sym_id")
        .unique()
        .collect()
    )
    cusips = set(
        frame.filter(is_nonblank("cusip_id")).get_column("cusip_id").to_list()
    )
    symbols = set(
        frame.filter(is_nonblank("bond_sym_id")).get_column("bond_sym_id").to_list()
    )
    return cusips, symbols


def make_business_calendar(start: date, end: date) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    current = start
    business_day_index = -1
    while current <= end:
        if current.weekday() < 5:
            business_day_index += 1
        rows.append({"date": current, "business_day_index": business_day_index})
        current += timedelta(days=1)
    return pl.DataFrame(rows)


def month_end_coverage_preview(
    item: PeriodFile, business_calendar: pl.DataFrame
) -> pl.DataFrame:
    lazy_frame = scan_period(item.path).with_columns(
        trade_date_expr().alias("__trade_date"),
    )
    grouped = (
        lazy_frame.filter(pl.col("__trade_date").is_not_null() & is_nonblank("cusip_id"))
        .with_columns(
            pl.col("__trade_date").dt.strftime("%Y-%m").alias("year_month"),
            pl.col("__trade_date").dt.month_end().alias("__month_end"),
        )
        .group_by(["cusip_id", "year_month"])
        .agg(
            pl.len().cast(pl.Int64).alias("n_trades_in_month"),
            pl.col("__trade_date").min().alias("first_trade_date_in_month"),
            pl.col("__trade_date").max().alias("last_trade_date_in_month"),
            pl.col("__month_end").max().alias("__month_end"),
        )
        .collect()
    )
    last_trade_calendar = business_calendar.rename(
        {
            "date": "last_trade_date_in_month",
            "business_day_index": "__last_trade_business_day_index",
        }
    )
    month_end_calendar = business_calendar.rename(
        {
            "date": "__month_end",
            "business_day_index": "__month_end_business_day_index",
        }
    )
    return (
        grouped.join(last_trade_calendar, on="last_trade_date_in_month", how="left")
        .join(month_end_calendar, on="__month_end", how="left")
        .with_columns(
            (pl.col("__month_end") - pl.col("last_trade_date_in_month"))
            .dt.total_days()
            .cast(pl.Int64)
            .alias("days_from_last_trade_to_month_end"),
            (
                pl.col("__month_end_business_day_index")
                - pl.col("__last_trade_business_day_index")
            )
            .cast(pl.Int64)
            .alias("__business_days_from_last_trade_to_month_end"),
        )
        .with_columns(
            (pl.col("days_from_last_trade_to_month_end") == 0).alias(
                "has_trade_on_month_end"
            ),
            (pl.col("__business_days_from_last_trade_to_month_end") <= 1).alias(
                "has_trade_within_1_business_day_of_month_end"
            ),
            (pl.col("__business_days_from_last_trade_to_month_end") <= 5).alias(
                "has_trade_within_5_business_days_of_month_end"
            ),
            (pl.col("__business_days_from_last_trade_to_month_end") <= 10).alias(
                "has_trade_within_10_business_days_of_month_end"
            ),
        )
        .select(MONTH_END_PREVIEW_COLUMNS)
        .sort(["year_month", "cusip_id"])
    )


def append_csv(frame: pl.DataFrame, path: Path, include_header: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if include_header else "a"
    with path.open(mode, encoding="utf-8", newline="") as handle:
        frame.write_csv(handle, include_header=include_header)


def main() -> int:
    args = parse_args()
    manifest = args.canonical_manifest or (
        args.cleaned_dir / "_dick_nielsen_cleaning_manifest_canonical.csv"
    )
    period_files = read_manifest(manifest, args.periods)

    for item in period_files:
        if not item.path.exists():
            raise FileNotFoundError(f"Cleaned period file does not exist: {item.path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    first_schema = scan_period(period_files[0].path).collect_schema()
    expected_columns = [
        column
        for column in first_schema.keys()
        if column not in SCHEMA_COMPARISON_IGNORE_COLUMNS
    ]

    calendar = make_business_calendar(date(2002, 1, 1), date(2020, 12, 31))
    month_end_path = args.output_dir / "cleaned_input_month_end_coverage_preview.csv"
    month_end_written = False

    schema_rows: list[dict[str, Any]] = []
    summary_frames: list[pl.DataFrame] = []
    monthly_frames: list[pl.DataFrame] = []
    daily_frames: list[pl.DataFrame] = []
    price_distribution_frames: list[pl.DataFrame] = []
    volume_distribution_frames: list[pl.DataFrame] = []
    code_frequency_frames: list[pl.DataFrame] = []
    outlier_frames: list[pl.DataFrame] = []

    all_cusips: set[str] = set()
    all_symbols: set[str] = set()

    for item in period_files:
        print(f"Auditing {item.period}: {item.path}", flush=True)
        schema = scan_period(item.path).collect_schema()
        actual_columns = list(schema.keys())
        schema_rows.append(schema_check(item, actual_columns, expected_columns))
        require_columns(actual_columns, REQUIRED_COLUMNS, item.path)

        summary, price_distribution, volume_distribution = period_summary_and_distributions(
            item
        )
        summary_frames.append(summary)
        price_distribution_frames.append(price_distribution)
        volume_distribution_frames.append(volume_distribution)
        monthly_frames.append(monthly_trade_coverage(item))
        daily_frames.append(daily_coverage(item))
        code_frequency_frames.append(code_frequencies(item, actual_columns))

        sample_rows_so_far = sum(frame.height for frame in outlier_frames)
        remaining = max(args.price_outlier_sample_size - sample_rows_so_far, 0)
        if remaining:
            outlier_frames.append(price_outlier_sample(item, actual_columns, remaining))

        period_cusips, period_symbols = collect_unique_identifiers(item)
        all_cusips.update(period_cusips)
        all_symbols.update(period_symbols)

        month_end_frame = month_end_coverage_preview(item, calendar)
        append_csv(month_end_frame, month_end_path, include_header=not month_end_written)
        month_end_written = True

    if not month_end_written:
        write_empty_report(month_end_path, MONTH_END_PREVIEW_COLUMNS)
    else:
        print(f"Wrote {month_end_path}")

    schema_frame = pl.DataFrame(schema_rows)
    period_summary = pl.concat(summary_frames, how="vertical")
    monthly_coverage = pl.concat(monthly_frames, how="vertical").sort("year_month")
    daily = pl.concat(daily_frames, how="vertical").sort("trd_exctn_dt")
    price_distribution = pl.concat(price_distribution_frames, how="vertical")
    volume_distribution = pl.concat(volume_distribution_frames, how="vertical")
    code_frequency = pl.concat(code_frequency_frames, how="vertical").sort(
        ["period", "variable", "value"]
    )
    if outlier_frames:
        outliers = pl.concat(outlier_frames, how="vertical").select(PRICE_OUTLIER_COLUMNS)
    else:
        outliers = pl.DataFrame(schema={column: pl.String for column in PRICE_OUTLIER_COLUMNS})

    write_report(period_summary, args.output_dir / "cleaned_input_period_summary.csv")
    write_report(monthly_coverage, args.output_dir / "cleaned_input_monthly_trade_coverage.csv")
    write_report(daily, args.output_dir / "cleaned_input_daily_coverage.csv")
    write_report(
        price_distribution,
        args.output_dir / "cleaned_input_price_distribution_by_period.csv",
    )
    write_report(
        volume_distribution,
        args.output_dir / "cleaned_input_volume_distribution_by_period.csv",
    )
    write_report(code_frequency, args.output_dir / "cleaned_input_code_frequencies.csv")
    write_report(outliers, args.output_dir / "cleaned_input_price_outlier_sample.csv")
    write_report(schema_frame, args.output_dir / "cleaned_input_schema_check.csv")

    total_rows = int(period_summary.get_column("n_rows").sum())
    total_price_parse_failures = int(period_summary.get_column("n_price_parse_fail").sum())
    total_volume_parse_failures = int(period_summary.get_column("n_volume_parse_fail").sum())
    total_nonpositive_prices = int(price_distribution.get_column("n_price_nonpositive").sum())
    total_extreme_high_prices = int(price_distribution.get_column("n_price_gt_200").sum())
    total_nonpositive_volumes = int(
        volume_distribution.get_column("n_volume_nonpositive").sum()
    )

    print("")
    print("Phase 2 cleaned TRACE input audit summary")
    print(f"  total rows: {total_rows:,}")
    print(f"  total unique cusip_id: {len(all_cusips):,}")
    print(f"  total unique bond_sym_id: {len(all_symbols):,}")
    print(f"  number of periods: {len(period_files):,}")
    print(f"  number of period files: {len(period_files):,}")
    print(f"  total price parse failures: {total_price_parse_failures:,}")
    print(
        "  total nonpositive prices: "
        f"{total_nonpositive_prices:,}"
    )
    print(
        "  total extreme high prices "
        f"(price > {PRICE_EXTREME_HIGH_THRESHOLD:g}): {total_extreme_high_prices:,}"
    )
    print(f"  total volume parse failures: {total_volume_parse_failures:,}")
    print(f"  total nonpositive volumes: {total_nonpositive_volumes:,}")
    print("  month-end business-day flags use weekday-only approximation, no holidays")
    print(f"  output dir: {args.output_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
