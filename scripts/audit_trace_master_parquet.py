#!/usr/bin/env python3
"""Create raw audit reports for the TRACE master Parquet file."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl


CODE_FREQUENCY_FIELDS = [
    "sub_prdct_type",
    "debt_type_cd",
    "scrty_type_cd",
    "scrty_sbtp_cd",
    "cpn_type_cd",
    "ind_144a",
    "dissem",
    "cnvrb_fl",
    "grade",
]

PARSE_FIELDS = [
    ("cpn_rt", "cpn_rt", "float"),
    ("mtrty_dt", "mtrty_dt", "date"),
    ("stdt", "STDT", "date"),
    ("enddt", "ENDDT", "date"),
]

DUPLICATE_SAMPLE_COLUMNS = [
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

REQUIRED_COLUMNS = sorted(
    set(
        CODE_FREQUENCY_FIELDS
        + [raw for _, raw, _ in PARSE_FIELDS]
        + DUPLICATE_SAMPLE_COLUMNS
        + ["COMPANY_SYMBOL", "ENDDT", "STDT"]
    )
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit the raw TRACE master Parquet file without cleaning it."
    )
    parser.add_argument(
        "--master-parquet",
        type=Path,
        default=Path("data/parquet_raw/master/trace_master_file.parquet"),
        help="Raw TRACE master Parquet file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/master"),
        help="Output directory for TRACE master audit CSV files.",
    )
    parser.add_argument(
        "--duplicate-sample-size",
        type=int,
        default=100,
        help="Number of duplicate-CUSIP master rows to sample.",
    )
    return parser.parse_args()


def scan_master(path: Path) -> pl.LazyFrame:
    return pl.scan_parquet(path, hive_partitioning=False)


def require_columns(lazy_frame: pl.LazyFrame, columns: list[str], path: Path) -> None:
    schema = lazy_frame.collect_schema()
    missing = [column for column in columns if column not in schema]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"Missing required columns in {path}: {joined}")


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
        .otherwise(pl.col(column))
    )


def write_report(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_csv(path)
    print(f"Wrote {path}")


def audit_summary(lazy_frame: pl.LazyFrame) -> pl.DataFrame:
    return lazy_frame.select(
        pl.len().cast(pl.Int64).alias("n_rows"),
        pl.col("cusip_id").filter(is_nonblank("cusip_id")).n_unique().alias("n_cusip_id"),
        pl.col("sym_cd").filter(is_nonblank("sym_cd")).n_unique().alias("n_sym_cd"),
        pl.col("COMPANY_SYMBOL")
        .filter(is_nonblank("COMPANY_SYMBOL"))
        .n_unique()
        .alias("n_company_symbol"),
        pl.col("issuer_nm")
        .filter(is_nonblank("issuer_nm"))
        .n_unique()
        .alias("n_issuer_nm"),
    ).collect()


def audit_code_frequencies(master_path: Path) -> pl.DataFrame:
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
    return pl.concat(frames, how="vertical").sort(["variable", "value"])


def duplicate_distribution(
    lazy_frame: pl.LazyFrame, key_type: str, key_columns: list[str]
) -> pl.DataFrame:
    nonblank_filter = pl.all_horizontal([is_nonblank(column) for column in key_columns])
    return (
        lazy_frame.filter(nonblank_filter)
        .group_by(key_columns)
        .agg(pl.len().cast(pl.Int64).alias("n_rows_per_key"))
        .group_by("n_rows_per_key")
        .agg(pl.len().cast(pl.Int64).alias("n_keys"))
        .collect()
        .with_columns(pl.lit(key_type).alias("key_type"))
        .select(["key_type", "n_rows_per_key", "n_keys"])
        .sort(["key_type", "n_rows_per_key"])
    )


def audit_duplicate_structure(lazy_frame: pl.LazyFrame) -> pl.DataFrame:
    frames = [
        duplicate_distribution(lazy_frame, "cusip_id", ["cusip_id"]),
        duplicate_distribution(lazy_frame, "sym_cd", ["sym_cd"]),
        duplicate_distribution(lazy_frame, "cusip_id+sym_cd", ["cusip_id", "sym_cd"]),
    ]
    return pl.concat(frames, how="vertical").sort(["key_type", "n_rows_per_key"])


def audit_date_coupon_parseability(lazy_frame: pl.LazyFrame) -> pl.DataFrame:
    exprs: list[pl.Expr] = [pl.len().cast(pl.Int64).alias("n_rows")]
    for output_name, raw_name, parse_type in PARSE_FIELDS:
        if parse_type == "float":
            parsed = pl.col(raw_name).cast(pl.Float64, strict=False)
        else:
            parsed = pl.col(raw_name).str.strptime(
                pl.Date, format="%Y-%m-%d", strict=False
            )
        nonblank = is_nonblank(raw_name)
        exprs.extend(
            [
                is_blank_or_null(raw_name)
                .sum()
                .cast(pl.Int64)
                .alias(f"{output_name}__blank"),
                (nonblank & parsed.is_not_null())
                .sum()
                .cast(pl.Int64)
                .alias(f"{output_name}__parseable"),
                (nonblank & parsed.is_null())
                .sum()
                .cast(pl.Int64)
                .alias(f"{output_name}__not_parseable"),
            ]
        )
    stats = lazy_frame.select(exprs).collect().row(0, named=True)
    n_rows = int(stats["n_rows"])
    rows = []
    for output_name, _, _ in PARSE_FIELDS:
        n_blank = int(stats[f"{output_name}__blank"])
        n_parseable = int(stats[f"{output_name}__parseable"])
        n_not_parseable = int(stats[f"{output_name}__not_parseable"])
        n_nonblank = n_rows - n_blank
        rows.append(
            {
                "field": output_name,
                "n_rows": n_rows,
                "n_blank_or_null": n_blank,
                "n_parseable": n_parseable,
                "n_not_parseable": n_not_parseable,
                "parseable_share_nonblank": (
                    n_parseable / n_nonblank if n_nonblank else None
                ),
            }
        )
    return pl.DataFrame(rows)


def audit_duplicate_cusip_sample(
    lazy_frame: pl.LazyFrame, sample_size: int
) -> pl.DataFrame:
    duplicate_cusips = (
        lazy_frame.filter(is_nonblank("cusip_id"))
        .group_by("cusip_id")
        .agg(pl.len().alias("__n_rows_for_cusip"))
        .filter(pl.col("__n_rows_for_cusip") > 1)
        .select("cusip_id")
    )
    return (
        lazy_frame.join(duplicate_cusips, on="cusip_id", how="inner")
        .select(
            DUPLICATE_SAMPLE_COLUMNS
            + [
                pl.col("STDT").alias("stdt"),
                pl.col("ENDDT").alias("enddt"),
            ]
        )
        .limit(sample_size)
        .collect()
    )


def main() -> int:
    args = parse_args()
    lazy_frame = scan_master(args.master_parquet)
    require_columns(lazy_frame, REQUIRED_COLUMNS, args.master_parquet)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    write_report(audit_summary(lazy_frame), args.output_dir / "master_summary.csv")
    write_report(
        audit_code_frequencies(args.master_parquet),
        args.output_dir / "master_code_frequencies.csv",
    )
    write_report(
        audit_duplicate_structure(lazy_frame),
        args.output_dir / "master_duplicate_structure.csv",
    )
    write_report(
        audit_date_coupon_parseability(lazy_frame),
        args.output_dir / "master_date_coupon_parseability.csv",
    )
    write_report(
        audit_duplicate_cusip_sample(lazy_frame, args.duplicate_sample_size),
        args.output_dir / "master_sample_duplicate_cusips.csv",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
