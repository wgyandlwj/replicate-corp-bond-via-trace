#!/usr/bin/env python3
"""Audit TRACE master fields needed for Phase 2 return construction.

This script is intentionally read-only. It does not modify Phase 1 scripts,
cleaned transaction files, or raw master data. It does not merge master data
into cleaned trades, construct prices, construct returns, or apply universe
filters. It only writes audit CSV files.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl


CODE_FREQUENCY_FIELDS = [
    "sub_prdct_type",
    "debt_type_cd",
    "scrty_type_cd",
    "scrty_sbtp_cd",
    "cpn_type_cd",
    "ind_144a",
    "cnvrb_fl",
    "grade",
    "dissem",
]

BLANK_COUNT_FIELDS = [
    "cusip_id",
    "sym_cd",
    "cpn_rt",
    "cpn_type_cd",
    "mtrty_dt",
    "STDT",
    "ENDDT",
    "sub_prdct_type",
    "debt_type_cd",
    "scrty_type_cd",
    "scrty_sbtp_cd",
    "ind_144a",
    "cnvrb_fl",
    "grade",
]

SAMPLE_COLUMNS = [
    "cusip_id",
    "sym_cd",
    "issuer_nm",
    "scrty_ds",
    "sub_prdct_type",
    "debt_type_cd",
    "scrty_type_cd",
    "scrty_sbtp_cd",
    "cpn_rt",
    "cpn_type_cd",
    "mtrty_dt",
    "ind_144a",
    "cnvrb_fl",
    "grade",
]

REQUIRED_MASTER_COLUMNS = sorted(
    set(
        CODE_FREQUENCY_FIELDS
        + BLANK_COUNT_FIELDS
        + SAMPLE_COLUMNS
        + ["COMPANY_SYMBOL", "STDT", "ENDDT"]
    )
)


@dataclass(frozen=True)
class PeriodFile:
    period: str
    path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit TRACE master return-construction fields without merging trades."
    )
    parser.add_argument(
        "--master-parquet",
        type=Path,
        default=Path("data/parquet_raw/master/trace_master_file.parquet"),
        help="TRACE master Parquet file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/master"),
        help="Output directory for Phase 2 master audit CSV files.",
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
            "Canonical cleaned-trade manifest for traded-CUSIP overlap. Defaults to "
            "<cleaned-dir>/_dick_nielsen_cleaning_manifest_canonical.csv."
        ),
    )
    parser.add_argument(
        "--duplicate-sample-size",
        type=int,
        default=200,
        help="Maximum rows for duplicate-CUSIP sample.",
    )
    parser.add_argument(
        "--overlap-sample-size",
        type=int,
        default=200,
        help="Maximum rows for effective-interval overlap sample.",
    )
    parser.add_argument(
        "--skip-traded-cusip-overlap",
        action="store_true",
        help=(
            "Skip scanning cleaned trades for master_traded_cusip_overlap.csv. "
            "The output row will contain null counts."
        ),
    )
    return parser.parse_args()


def scan_master(path: Path) -> pl.LazyFrame:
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


def coupon_expr() -> pl.Expr:
    return pl.col("cpn_rt").cast(pl.Float64, strict=False)


def maturity_date_expr() -> pl.Expr:
    return pl.col("mtrty_dt").str.strptime(pl.Date, format="%Y-%m-%d", strict=False)


def stdt_expr() -> pl.Expr:
    return pl.col("STDT").str.strptime(pl.Date, format="%Y-%m-%d", strict=False)


def enddt_expr() -> pl.Expr:
    return pl.col("ENDDT").str.strptime(pl.Date, format="%Y-%m-%d", strict=False)


def bool_sum(expr: pl.Expr, name: str) -> pl.Expr:
    return expr.fill_null(False).sum().cast(pl.Int64).alias(name)


def require_columns(path: Path, columns: list[str]) -> None:
    schema = scan_master(path).collect_schema()
    missing = [column for column in columns if column not in schema]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"Missing required columns in {path}: {joined}")


def write_report(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_csv(path)
    print(f"Wrote {path}")


def master_summary(master_path: Path) -> pl.DataFrame:
    lazy_frame = scan_master(master_path)
    return lazy_frame.select(
        pl.len().cast(pl.Int64).alias("n_rows"),
        pl.col("cusip_id")
        .filter(is_nonblank("cusip_id"))
        .n_unique()
        .cast(pl.Int64)
        .alias("n_unique_cusip_id"),
        pl.col("sym_cd")
        .filter(is_nonblank("sym_cd"))
        .n_unique()
        .cast(pl.Int64)
        .alias("n_unique_sym_cd"),
        pl.struct(["cusip_id", "sym_cd"])
        .filter(is_nonblank("cusip_id") & is_nonblank("sym_cd"))
        .n_unique()
        .cast(pl.Int64)
        .alias("n_unique_cusip_sym_pairs"),
        is_blank_or_null("cusip_id").sum().cast(pl.Int64).alias("n_blank_cusip_id"),
        is_blank_or_null("sym_cd").sum().cast(pl.Int64).alias("n_blank_sym_cd"),
        is_blank_or_null("cpn_rt").sum().cast(pl.Int64).alias("n_blank_cpn_rt"),
        is_blank_or_null("cpn_type_cd")
        .sum()
        .cast(pl.Int64)
        .alias("n_blank_cpn_type_cd"),
        is_blank_or_null("mtrty_dt").sum().cast(pl.Int64).alias("n_blank_mtrty_dt"),
        is_blank_or_null("STDT").sum().cast(pl.Int64).alias("n_blank_stdt"),
        is_blank_or_null("ENDDT").sum().cast(pl.Int64).alias("n_blank_enddt"),
        is_blank_or_null("sub_prdct_type")
        .sum()
        .cast(pl.Int64)
        .alias("n_blank_sub_prdct_type"),
        is_blank_or_null("debt_type_cd")
        .sum()
        .cast(pl.Int64)
        .alias("n_blank_debt_type_cd"),
        is_blank_or_null("scrty_type_cd")
        .sum()
        .cast(pl.Int64)
        .alias("n_blank_scrty_type_cd"),
        is_blank_or_null("scrty_sbtp_cd")
        .sum()
        .cast(pl.Int64)
        .alias("n_blank_scrty_sbtp_cd"),
        is_blank_or_null("ind_144a").sum().cast(pl.Int64).alias("n_blank_ind_144a"),
        is_blank_or_null("cnvrb_fl").sum().cast(pl.Int64).alias("n_blank_cnvrb_fl"),
        is_blank_or_null("grade").sum().cast(pl.Int64).alias("n_blank_grade"),
    ).collect()


def code_frequencies(master_path: Path) -> pl.DataFrame:
    frames: list[pl.DataFrame] = []
    for field in CODE_FREQUENCY_FIELDS:
        frame = (
            scan_master(master_path)
            .select(explicit_value(field).alias("value"))
            .group_by("value")
            .agg(pl.len().cast(pl.Int64).alias("n"))
            .collect()
            .with_columns(pl.lit(field).alias("variable"))
            .select(["variable", "value", "n"])
        )
        frames.append(frame)

    return (
        pl.concat(frames, how="vertical")
        .with_columns((pl.col("n") / pl.col("n").sum().over("variable")).alias("share"))
        .sort(["variable", "n"], descending=[False, True])
    )


def scalar_string(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def coupon_maturity_parseability(master_path: Path) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []

    parse_specs = [
        ("cpn_rt", "cpn_rt", coupon_expr(), "numeric"),
        ("mtrty_dt", "mtrty_dt", maturity_date_expr(), "date"),
        ("stdt", "STDT", stdt_expr(), "date"),
        ("enddt", "ENDDT", enddt_expr(), "date"),
    ]

    for output_field, raw_field, parsed_expr, parse_type in parse_specs:
        lazy_frame = scan_master(master_path).with_columns(parsed_expr.alias("__parsed"))
        exprs: list[pl.Expr] = [
            pl.len().cast(pl.Int64).alias("n_rows"),
            is_blank_or_null(raw_field)
            .sum()
            .cast(pl.Int64)
            .alias("n_blank_or_null"),
            bool_sum(is_nonblank(raw_field) & pl.col("__parsed").is_not_null(), "n_parseable"),
            bool_sum(is_nonblank(raw_field) & pl.col("__parsed").is_null(), "n_not_parseable"),
            pl.col("__parsed").min().alias("min_value_or_date"),
            pl.col("__parsed").max().alias("max_value_or_date"),
        ]
        if parse_type == "numeric":
            exprs.extend(
                [
                    pl.col("__parsed").quantile(0.01).alias("p01"),
                    pl.col("__parsed").median().alias("p50"),
                    pl.col("__parsed").quantile(0.99).alias("p99"),
                ]
            )
        else:
            exprs.extend(
                [
                    pl.lit(None, dtype=pl.Float64).alias("p01"),
                    pl.lit(None, dtype=pl.Float64).alias("p50"),
                    pl.lit(None, dtype=pl.Float64).alias("p99"),
                ]
            )

        stats = lazy_frame.select(exprs).collect().row(0, named=True)
        rows.append(
            {
                "field": output_field,
                "n_rows": int(stats["n_rows"]),
                "n_blank_or_null": int(stats["n_blank_or_null"]),
                "n_parseable": int(stats["n_parseable"]),
                "n_not_parseable": int(stats["n_not_parseable"]),
                "min_value_or_date": scalar_string(stats["min_value_or_date"]),
                "max_value_or_date": scalar_string(stats["max_value_or_date"]),
                "p01": stats["p01"],
                "p50": stats["p50"],
                "p99": stats["p99"],
            }
        )

    return pl.DataFrame(rows)


def duplicate_key_stats(
    master_path: Path, key_type: str, key_columns: list[str]
) -> pl.DataFrame:
    key_filter = pl.all_horizontal([is_nonblank(column) for column in key_columns])
    key_counts = (
        scan_master(master_path)
        .filter(key_filter)
        .group_by(key_columns)
        .agg(pl.len().cast(pl.Int64).alias("n_rows_per_key"))
    )
    return key_counts.select(
        pl.lit(key_type).alias("key_type"),
        pl.len().cast(pl.Int64).alias("n_keys"),
        pl.col("n_rows_per_key").min().cast(pl.Int64).alias("min_rows_per_key"),
        pl.col("n_rows_per_key").quantile(0.50).alias("p50_rows_per_key"),
        pl.col("n_rows_per_key").quantile(0.75).alias("p75_rows_per_key"),
        pl.col("n_rows_per_key").quantile(0.95).alias("p95_rows_per_key"),
        pl.col("n_rows_per_key").quantile(0.99).alias("p99_rows_per_key"),
        pl.col("n_rows_per_key").max().cast(pl.Int64).alias("max_rows_per_key"),
    ).collect()


def duplicate_structure(master_path: Path) -> pl.DataFrame:
    return pl.concat(
        [
            duplicate_key_stats(master_path, "cusip_id", ["cusip_id"]),
            duplicate_key_stats(master_path, "sym_cd", ["sym_cd"]),
            duplicate_key_stats(
                master_path, "cusip_id+sym_cd", ["cusip_id", "sym_cd"]
            ),
        ],
        how="vertical",
    )


def parsed_interval_frame(master_path: Path, key_columns: list[str]) -> pl.LazyFrame:
    key_filter = pl.all_horizontal([is_nonblank(column) for column in key_columns])
    return (
        scan_master(master_path)
        .with_columns(
            stdt_expr().alias("__stdt"),
            enddt_expr().alias("__enddt"),
        )
        .filter(
            key_filter
            & pl.col("__stdt").is_not_null()
            & pl.col("__enddt").is_not_null()
        )
        .sort(key_columns + ["__stdt", "__enddt"])
        .with_columns(
            pl.col("__enddt")
            .cum_max()
            .shift(1)
            .over(key_columns)
            .alias("__previous_max_enddt")
        )
        .with_columns(
            (
                pl.col("__previous_max_enddt").is_not_null()
                & (pl.col("__stdt") <= pl.col("__previous_max_enddt"))
            ).alias("__has_overlap"),
            (
                pl.col("__previous_max_enddt").is_not_null()
                & (
                    pl.col("__stdt")
                    > (pl.col("__previous_max_enddt") + pl.duration(days=1))
                )
            ).alias("__has_gap"),
        )
    )


def groups_with_interval_condition(
    master_path: Path, key_columns: list[str], flag_column: str
) -> int:
    frame = (
        parsed_interval_frame(master_path, key_columns)
        .group_by(key_columns)
        .agg(pl.col(flag_column).any().alias("__any_flag"))
        .filter(pl.col("__any_flag"))
        .select(pl.len().cast(pl.Int64).alias("n_groups"))
        .collect()
    )
    return int(frame.item())


def effective_interval_audit(master_path: Path) -> pl.DataFrame:
    lazy_frame = scan_master(master_path).with_columns(
        stdt_expr().alias("__stdt"),
        enddt_expr().alias("__enddt"),
    )
    stats = lazy_frame.select(
        bool_sum(
            pl.col("__stdt").is_not_null() & pl.col("__enddt").is_not_null(),
            "n_rows_with_parseable_stdt_enddt",
        ),
        bool_sum(
            pl.col("__stdt").is_not_null()
            & pl.col("__enddt").is_not_null()
            & (pl.col("__stdt") > pl.col("__enddt")),
            "n_rows_with_stdt_after_enddt",
        ),
        bool_sum(pl.col("__stdt").is_null(), "n_rows_with_missing_stdt"),
        bool_sum(pl.col("__enddt").is_null(), "n_rows_with_missing_enddt"),
    ).collect()

    return stats.with_columns(
        pl.lit(
            groups_with_interval_condition(master_path, ["cusip_id"], "__has_overlap"),
            dtype=pl.Int64,
        ).alias("number_of_cusips_with_overlapping_effective_intervals"),
        pl.lit(
            groups_with_interval_condition(master_path, ["cusip_id"], "__has_gap"),
            dtype=pl.Int64,
        ).alias("number_of_cusips_with_gaps_between_intervals"),
        pl.lit(
            groups_with_interval_condition(
                master_path, ["cusip_id", "sym_cd"], "__has_overlap"
            ),
            dtype=pl.Int64,
        ).alias("number_of_cusip_sym_cd_groups_with_overlapping_intervals"),
        pl.lit(
            groups_with_interval_condition(master_path, ["cusip_id", "sym_cd"], "__has_gap"),
            dtype=pl.Int64,
        ).alias("number_of_cusip_sym_cd_groups_with_gaps"),
    )


def sample_select_exprs(include_parsed: bool = False) -> list[pl.Expr]:
    exprs: list[pl.Expr] = [
        pl.col("cusip_id"),
        pl.col("sym_cd"),
        pl.col("COMPANY_SYMBOL").alias("company_symbol"),
        pl.col("issuer_nm"),
        pl.col("scrty_ds"),
        pl.col("sub_prdct_type"),
        pl.col("debt_type_cd"),
        pl.col("scrty_type_cd"),
        pl.col("scrty_sbtp_cd"),
        pl.col("cpn_rt"),
        pl.col("cpn_type_cd"),
        pl.col("mtrty_dt"),
        pl.col("ind_144a"),
        pl.col("cnvrb_fl"),
        pl.col("grade"),
        pl.col("STDT").alias("stdt"),
        pl.col("ENDDT").alias("enddt"),
    ]
    if include_parsed:
        exprs.extend(
            [
                pl.col("__stdt").alias("parsed_stdt"),
                pl.col("__enddt").alias("parsed_enddt"),
                pl.col("__previous_max_enddt").alias("previous_max_enddt"),
            ]
        )
    return exprs


def sample_duplicate_cusips(master_path: Path, sample_size: int) -> pl.DataFrame:
    duplicate_cusips = (
        scan_master(master_path)
        .filter(is_nonblank("cusip_id"))
        .group_by("cusip_id")
        .agg(pl.len().cast(pl.Int64).alias("__n_rows_for_cusip"))
        .filter(pl.col("__n_rows_for_cusip") > 1)
        .sort("__n_rows_for_cusip", descending=True)
        .select("cusip_id", "__n_rows_for_cusip")
    )
    return (
        scan_master(master_path)
        .join(duplicate_cusips, on="cusip_id", how="inner")
        .sort(["__n_rows_for_cusip", "cusip_id", "STDT", "ENDDT"], descending=[True, False, False, False])
        .select(sample_select_exprs())
        .limit(sample_size)
        .collect()
    )


def sample_interval_overlaps(master_path: Path, sample_size: int) -> pl.DataFrame:
    return (
        parsed_interval_frame(master_path, ["cusip_id"])
        .filter(pl.col("__has_overlap"))
        .sort(["cusip_id", "__stdt", "__enddt"])
        .select(sample_select_exprs(include_parsed=True))
        .limit(sample_size)
        .collect()
    )


def candidate_counts(master_path: Path) -> pl.DataFrame:
    parsed = scan_master(master_path).with_columns(
        coupon_expr().alias("__coupon"),
        maturity_date_expr().alias("__maturity_dt"),
    )

    definitions: list[tuple[str, pl.Expr]] = [
        ("all master rows", pl.lit(True)),
        ("nonblank CUSIP", is_nonblank("cusip_id")),
        ("sub_prdct_type = CORP", pl.col("sub_prdct_type") == "CORP"),
        ("not convertible: cnvrb_fl != Y", pl.col("cnvrb_fl").fill_null("") != "Y"),
        ("non-144A: ind_144a != Y", pl.col("ind_144a").fill_null("") != "Y"),
        ("grade = H", pl.col("grade") == "H"),
        ("grade = I", pl.col("grade") == "I"),
        ("grade = blank", is_blank_or_null("grade")),
        (
            "grade = other",
            is_nonblank("grade") & ~pl.col("grade").is_in(["H", "I"]),
        ),
        (
            "valid maturity date",
            is_nonblank("mtrty_dt") & pl.col("__maturity_dt").is_not_null(),
        ),
        (
            "valid coupon rate",
            is_nonblank("cpn_rt") & pl.col("__coupon").is_not_null(),
        ),
        (
            "valid coupon type (nonblank and not UNKN)",
            is_nonblank("cpn_type_cd") & (pl.col("cpn_type_cd") != "UNKN"),
        ),
    ]

    frames: list[pl.DataFrame] = []
    for definition, filter_expr in definitions:
        frame = (
            parsed.filter(filter_expr)
            .select(
                pl.lit(definition).alias("candidate_definition"),
                pl.len().cast(pl.Int64).alias("n_rows"),
                pl.col("cusip_id")
                .filter(is_nonblank("cusip_id"))
                .n_unique()
                .cast(pl.Int64)
                .alias("n_unique_cusip_id"),
                pl.struct(["cusip_id", "sym_cd"])
                .filter(is_nonblank("cusip_id") & is_nonblank("sym_cd"))
                .n_unique()
                .cast(pl.Int64)
                .alias("n_unique_cusip_sym_pairs"),
            )
            .collect()
        )
        frames.append(frame)

    return pl.concat(frames, how="vertical")


def read_cleaned_manifest(path: Path) -> list[PeriodFile]:
    period_files: list[PeriodFile] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw_path = row.get("actual_output_path") or row.get("expected_output_path")
            if not raw_path:
                continue
            period_files.append(PeriodFile(period=row["period_label"], path=Path(raw_path)))

    if not period_files:
        raise ValueError(f"No cleaned period files found in manifest {path}")
    return period_files


def collect_master_cusips(master_path: Path) -> set[str]:
    frame = (
        scan_master(master_path)
        .select(pl.col("cusip_id").filter(is_nonblank("cusip_id")).unique())
        .collect()
    )
    return set(frame.get_column("cusip_id").to_list())


def collect_cleaned_trade_cusips(period_files: list[PeriodFile]) -> set[str]:
    trade_cusips: set[str] = set()
    for item in period_files:
        if not item.path.exists():
            raise FileNotFoundError(f"Cleaned period file does not exist: {item.path}")
        print(f"Collecting cleaned-trade CUSIPs for {item.period}: {item.path}", flush=True)
        frame = (
            pl.scan_parquet(item.path, hive_partitioning=False)
            .select(pl.col("cusip_id").filter(is_nonblank("cusip_id")).unique())
            .collect()
        )
        trade_cusips.update(frame.get_column("cusip_id").to_list())
    return trade_cusips


def traded_cusip_overlap(
    master_path: Path, manifest_path: Path, skip_overlap: bool
) -> pl.DataFrame:
    if skip_overlap:
        return pl.DataFrame(
            {
                "n_cleaned_trade_unique_cusip_id": [None],
                "n_master_unique_cusip_id": [None],
                "n_trade_cusips_found_in_master": [None],
                "n_trade_cusips_not_found_in_master": [None],
                "n_master_cusips_not_seen_in_cleaned_trades": [None],
            }
        )

    master_cusips = collect_master_cusips(master_path)
    period_files = read_cleaned_manifest(manifest_path)
    trade_cusips = collect_cleaned_trade_cusips(period_files)

    return pl.DataFrame(
        {
            "n_cleaned_trade_unique_cusip_id": [len(trade_cusips)],
            "n_master_unique_cusip_id": [len(master_cusips)],
            "n_trade_cusips_found_in_master": [len(trade_cusips & master_cusips)],
            "n_trade_cusips_not_found_in_master": [len(trade_cusips - master_cusips)],
            "n_master_cusips_not_seen_in_cleaned_trades": [
                len(master_cusips - trade_cusips)
            ],
        }
    )


def main() -> int:
    args = parse_args()
    if not args.master_parquet.exists():
        raise FileNotFoundError(f"TRACE master parquet not found: {args.master_parquet}")
    manifest_path = args.canonical_manifest or (
        args.cleaned_dir / "_dick_nielsen_cleaning_manifest_canonical.csv"
    )

    require_columns(args.master_parquet, REQUIRED_MASTER_COLUMNS)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary = master_summary(args.master_parquet)
    code_freq = code_frequencies(args.master_parquet)
    parseability = coupon_maturity_parseability(args.master_parquet)
    dup_structure = duplicate_structure(args.master_parquet)
    interval_audit = effective_interval_audit(args.master_parquet)
    duplicate_sample = sample_duplicate_cusips(
        args.master_parquet, args.duplicate_sample_size
    )
    overlap_sample = sample_interval_overlaps(args.master_parquet, args.overlap_sample_size)
    candidates = candidate_counts(args.master_parquet)
    traded_overlap = traded_cusip_overlap(
        args.master_parquet, manifest_path, args.skip_traded_cusip_overlap
    )

    write_report(summary, args.output_dir / "master_return_field_summary.csv")
    write_report(code_freq, args.output_dir / "master_code_frequencies.csv")
    write_report(
        parseability, args.output_dir / "master_coupon_maturity_parseability.csv"
    )
    write_report(dup_structure, args.output_dir / "master_duplicate_structure.csv")
    write_report(
        interval_audit, args.output_dir / "master_effective_interval_audit.csv"
    )
    write_report(duplicate_sample, args.output_dir / "master_sample_duplicate_cusips.csv")
    write_report(
        overlap_sample, args.output_dir / "master_sample_interval_overlaps.csv"
    )
    write_report(candidates, args.output_dir / "master_candidate_universe_counts.csv")
    write_report(traded_overlap, args.output_dir / "master_traded_cusip_overlap.csv")

    summary_row = summary.row(0, named=True)
    interval_row = interval_audit.row(0, named=True)
    traded_row = traded_overlap.row(0, named=True)
    parse_rows = {row["field"]: row for row in parseability.iter_rows(named=True)}

    print("")
    print("Phase 2 TRACE master return-field audit summary")
    print(f"  master rows: {int(summary_row['n_rows']):,}")
    print(f"  unique nonblank cusip_id: {int(summary_row['n_unique_cusip_id']):,}")
    print(f"  unique nonblank sym_cd: {int(summary_row['n_unique_sym_cd']):,}")
    print(
        "  unique nonblank cusip_id+sym_cd pairs: "
        f"{int(summary_row['n_unique_cusip_sym_pairs']):,}"
    )
    print(f"  blank cusip_id rows: {int(summary_row['n_blank_cusip_id']):,}")
    print(f"  blank sym_cd rows: {int(summary_row['n_blank_sym_cd']):,}")
    print(
        "  coupon parse failures: "
        f"{int(parse_rows['cpn_rt']['n_not_parseable']):,}"
    )
    print(
        "  maturity date parse failures: "
        f"{int(parse_rows['mtrty_dt']['n_not_parseable']):,}"
    )
    print(
        "  rows with STDT after ENDDT: "
        f"{int(interval_row['n_rows_with_stdt_after_enddt']):,}"
    )
    print(
        "  CUSIPs with overlapping effective intervals: "
        f"{int(interval_row['number_of_cusips_with_overlapping_effective_intervals']):,}"
    )
    print(
        "  CUSIPs with interval gaps: "
        f"{int(interval_row['number_of_cusips_with_gaps_between_intervals']):,}"
    )
    if traded_row["n_cleaned_trade_unique_cusip_id"] is None:
        print("  cleaned-trade CUSIP overlap: skipped")
    else:
        print(
            "  cleaned-trade unique CUSIPs found in master: "
            f"{int(traded_row['n_trade_cusips_found_in_master']):,} / "
            f"{int(traded_row['n_cleaned_trade_unique_cusip_id']):,}"
        )
        print(
            "  cleaned-trade unique CUSIPs not found in master: "
            f"{int(traded_row['n_trade_cusips_not_found_in_master']):,}"
        )
    print(f"  output dir: {args.output_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
