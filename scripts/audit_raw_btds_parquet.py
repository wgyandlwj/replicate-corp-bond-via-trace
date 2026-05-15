#!/usr/bin/env python3
"""Create raw audit reports for yearly TRACE Enhanced BTDS Parquet files."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import polars as pl


BTDS_PARQUET_RE = re.compile(r"^trace_enhanced_btds_(\d{4})_raw\.parquet$")

CODE_FREQUENCY_FIELDS = [
    "trc_st",
    "asof_cd",
    "wis_fl",
    "spcl_trd_fl",
    "sale_cndtn_cd",
    "sale_cndtn2_cd",
    "rpt_side_cd",
    "cntra_mp_id",
    "scrty_type_cd",
    "sub_prdct",
    "trdg_mkt_cd",
    "dissem_fl",
    "rptg_party_type",
    "buy_cpcty_cd",
    "sell_cpcty_cd",
]

BLANK_COUNT_FIELDS = [
    "cusip_id",
    "bond_sym_id",
    "trd_exctn_dt",
    "trd_exctn_tm",
    "trd_rpt_dt",
    "trd_rpt_tm",
    "rptd_pr",
    "entrd_vol_qt",
    "yld_pt",
    "msg_seq_nb",
    "orig_msg_seq_nb",
    "trc_st",
    "rpt_side_cd",
    "cntra_mp_id",
]

NUMERIC_PARSE_FIELDS = [
    "rptd_pr",
    "entrd_vol_qt",
    "yld_pt",
    "buy_cmsn_rt",
    "sell_cmsn_rt",
]

DATE_RANGE_FIELDS = [
    "trd_exctn_dt",
    "trd_rpt_dt",
    "stlmnt_dt",
    "pr_trd_dt",
]

REQUIRED_COLUMNS = sorted(
    set(
        CODE_FREQUENCY_FIELDS
        + BLANK_COUNT_FIELDS
        + NUMERIC_PARSE_FIELDS
        + DATE_RANGE_FIELDS
        + ["bond_sym_id", "cusip_id"]
    )
)


@dataclass(frozen=True)
class YearFile:
    source_year: int
    path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit raw TRACE Enhanced BTDS Parquet files without cleaning them."
    )
    parser.add_argument(
        "--parquet-dir",
        type=Path,
        default=Path("data/parquet_raw/btds"),
        help="Root directory containing year=YYYY BTDS Parquet partitions.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/raw_btds"),
        help="Output directory for raw BTDS audit CSV files.",
    )
    return parser.parse_args()


def discover_year_files(parquet_dir: Path) -> list[YearFile]:
    files: list[YearFile] = []
    for path in parquet_dir.glob("year=*/trace_enhanced_btds_*_raw.parquet"):
        match = BTDS_PARQUET_RE.match(path.name)
        if match is None:
            continue
        files.append(YearFile(source_year=int(match.group(1)), path=path))
    files.sort(key=lambda item: item.source_year)
    if not files:
        raise FileNotFoundError(
            f"No BTDS Parquet files found under {parquet_dir}/year=*"
        )
    return files


def scan_year(path: Path) -> pl.LazyFrame:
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


def explicit_year_month() -> pl.Expr:
    return (
        pl.when(pl.col("trd_exctn_dt").is_null())
        .then(pl.lit("<NULL>"))
        .when(pl.col("trd_exctn_dt") == "")
        .then(pl.lit("<BLANK>"))
        .otherwise(pl.col("trd_exctn_dt").str.slice(0, 7))
        .alias("year_month")
    )


def add_source_year(frame: pl.DataFrame, source_year: int) -> pl.DataFrame:
    return frame.with_columns(pl.lit(source_year, dtype=pl.Int64).alias("source_year"))


def audit_counts_by_year_month(item: YearFile) -> pl.DataFrame:
    lazy_frame = scan_year(item.path)
    return (
        lazy_frame.with_columns(explicit_year_month())
        .group_by("year_month")
        .agg(
            pl.len().cast(pl.Int64).alias("n_rows"),
            pl.col("cusip_id").filter(is_nonblank("cusip_id")).n_unique().alias("n_cusip_id"),
            pl.col("bond_sym_id")
            .filter(is_nonblank("bond_sym_id"))
            .n_unique()
            .alias("n_bond_sym_id"),
        )
        .collect()
        .pipe(add_source_year, item.source_year)
        .select(["source_year", "year_month", "n_rows", "n_cusip_id", "n_bond_sym_id"])
        .sort(["source_year", "year_month"])
    )


def audit_code_frequencies(item: YearFile) -> pl.DataFrame:
    frames: list[pl.DataFrame] = []
    for field in CODE_FREQUENCY_FIELDS:
        lazy_frame = scan_year(item.path)
        frame = (
            lazy_frame.select(explicit_value(field).alias("value"))
            .group_by("value")
            .agg(pl.len().cast(pl.Int64).alias("n"))
            .collect()
            .with_columns(
                pl.lit(item.source_year, dtype=pl.Int64).alias("source_year"),
                pl.lit(field).alias("variable"),
            )
            .select(["source_year", "variable", "value", "n"])
        )
        frames.append(frame)
    return pl.concat(frames, how="vertical").sort(["source_year", "variable", "value"])


def audit_blank_counts(item: YearFile) -> pl.DataFrame:
    lazy_frame = scan_year(item.path)
    stats = (
        lazy_frame.select(
            [pl.len().cast(pl.Int64).alias("n_rows")]
            + [
                is_blank_or_null(field).sum().cast(pl.Int64).alias(field)
                for field in BLANK_COUNT_FIELDS
            ]
        )
        .collect()
        .row(0, named=True)
    )
    n_rows = int(stats["n_rows"])
    rows = [
        {
            "source_year": item.source_year,
            "field": field,
            "n_rows": n_rows,
            "n_blank_or_null": int(stats[field]),
            "blank_or_null_share": int(stats[field]) / n_rows if n_rows else None,
        }
        for field in BLANK_COUNT_FIELDS
    ]
    return pl.DataFrame(rows)


def audit_numeric_parseability(item: YearFile) -> pl.DataFrame:
    lazy_frame = scan_year(item.path)
    exprs: list[pl.Expr] = [pl.len().cast(pl.Int64).alias("n_rows")]
    for field in NUMERIC_PARSE_FIELDS:
        parsed = pl.col(field).cast(pl.Float64, strict=False)
        nonblank = is_nonblank(field)
        exprs.extend(
            [
                is_blank_or_null(field).sum().cast(pl.Int64).alias(f"{field}__blank"),
                (nonblank & parsed.is_not_null())
                .sum()
                .cast(pl.Int64)
                .alias(f"{field}__parseable"),
                (nonblank & parsed.is_null())
                .sum()
                .cast(pl.Int64)
                .alias(f"{field}__not_parseable"),
            ]
        )
    stats = lazy_frame.select(exprs).collect().row(0, named=True)
    n_rows = int(stats["n_rows"])
    rows = []
    for field in NUMERIC_PARSE_FIELDS:
        n_blank = int(stats[f"{field}__blank"])
        n_parseable = int(stats[f"{field}__parseable"])
        n_not_parseable = int(stats[f"{field}__not_parseable"])
        n_nonblank = n_rows - n_blank
        rows.append(
            {
                "source_year": item.source_year,
                "field": field,
                "n_rows": n_rows,
                "n_parseable": n_parseable,
                "n_not_parseable": n_not_parseable,
                "n_blank_or_null": n_blank,
                "parseable_share_nonblank": (
                    n_parseable / n_nonblank if n_nonblank else None
                ),
            }
        )
    return pl.DataFrame(rows)


def audit_date_ranges(item: YearFile) -> pl.DataFrame:
    lazy_frame = scan_year(item.path)
    exprs: list[pl.Expr] = []
    for field in DATE_RANGE_FIELDS:
        nonblank_value = pl.when(is_nonblank(field)).then(pl.col(field))
        exprs.extend(
            [
                nonblank_value.min().alias(f"{field}__min"),
                nonblank_value.max().alias(f"{field}__max"),
                is_blank_or_null(field).sum().cast(pl.Int64).alias(f"{field}__blank"),
            ]
        )
    stats = lazy_frame.select(exprs).collect().row(0, named=True)
    rows = [
        {
            "source_year": item.source_year,
            "field": field,
            "min_value": stats[f"{field}__min"],
            "max_value": stats[f"{field}__max"],
            "n_blank_or_null": int(stats[f"{field}__blank"]),
        }
        for field in DATE_RANGE_FIELDS
    ]
    return pl.DataFrame(rows)


def write_report(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_csv(path)
    print(f"Wrote {path}")


def main() -> int:
    args = parse_args()
    year_files = discover_year_files(args.parquet_dir)

    counts_frames: list[pl.DataFrame] = []
    code_frames: list[pl.DataFrame] = []
    blank_frames: list[pl.DataFrame] = []
    parse_frames: list[pl.DataFrame] = []
    date_frames: list[pl.DataFrame] = []

    for item in year_files:
        print(f"Auditing BTDS source_year={item.source_year}: {item.path}", flush=True)
        require_columns(scan_year(item.path), REQUIRED_COLUMNS, item.path)
        counts_frames.append(audit_counts_by_year_month(item))
        code_frames.append(audit_code_frequencies(item))
        blank_frames.append(audit_blank_counts(item))
        parse_frames.append(audit_numeric_parseability(item))
        date_frames.append(audit_date_ranges(item))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_report(
        pl.concat(counts_frames, how="vertical").sort(["source_year", "year_month"]),
        args.output_dir / "raw_btds_counts_by_year_month.csv",
    )
    write_report(
        pl.concat(code_frames, how="vertical").sort(["source_year", "variable", "value"]),
        args.output_dir / "raw_btds_code_frequencies_by_year.csv",
    )
    write_report(
        pl.concat(blank_frames, how="vertical").sort(["source_year", "field"]),
        args.output_dir / "raw_btds_blank_counts_by_year.csv",
    )
    write_report(
        pl.concat(parse_frames, how="vertical").sort(["source_year", "field"]),
        args.output_dir / "raw_btds_parseability_by_year.csv",
    )
    write_report(
        pl.concat(date_frames, how="vertical").sort(["source_year", "field"]),
        args.output_dir / "raw_btds_date_ranges_by_year.csv",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
