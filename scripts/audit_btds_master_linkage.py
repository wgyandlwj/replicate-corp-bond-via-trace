#!/usr/bin/env python3
"""Audit raw linkage between TRACE BTDS trades and the TRACE master file."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import polars as pl


BTDS_PARQUET_RE = re.compile(r"^trace_enhanced_btds_(\d{4})_raw\.parquet$")


@dataclass(frozen=True)
class YearFile:
    source_year: int
    path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit raw BTDS-to-master linkage. This creates reports only and "
            "does not write a cleaned merged dataset."
        )
    )
    parser.add_argument(
        "--btds-parquet-dir",
        type=Path,
        default=Path("data/parquet_raw/btds"),
        help="Root directory containing year=YYYY BTDS Parquet partitions.",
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
        default=Path("data/audit/linkage"),
        help="Output directory for linkage audit CSV files.",
    )
    parser.add_argument(
        "--unmatched-sample-size",
        type=int,
        default=100,
        help="Maximum number of unmatched CUSIPs sampled per source year.",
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


def scan_btds(path: Path) -> pl.LazyFrame:
    return pl.scan_parquet(path, hive_partitioning=False)


def scan_master(path: Path) -> pl.LazyFrame:
    return pl.scan_parquet(path, hive_partitioning=False)


def is_nonblank(column: str) -> pl.Expr:
    return pl.col(column).is_not_null() & (pl.col(column) != "")


def safe_share(numerator: str, denominator: str, output_name: str) -> pl.Expr:
    return (
        pl.when(pl.col(denominator) > 0)
        .then(pl.col(numerator) / pl.col(denominator))
        .otherwise(None)
        .alias(output_name)
    )


def require_columns(lazy_frame: pl.LazyFrame, columns: list[str], path: Path) -> None:
    schema = lazy_frame.collect_schema()
    missing = [column for column in columns if column not in schema]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"Missing required columns in {path}: {joined}")


def load_master_key_tables(master_path: Path) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    master = scan_master(master_path)
    require_columns(master, ["cusip_id", "sym_cd"], master_path)

    master_cusips = (
        master.select("cusip_id")
        .filter(is_nonblank("cusip_id"))
        .unique()
        .with_columns(pl.lit(True).alias("__master_cusip_match"))
        .collect()
    )
    master_symbols = (
        master.select(pl.col("sym_cd").alias("bond_sym_id"))
        .filter(is_nonblank("bond_sym_id"))
        .unique()
        .with_columns(pl.lit(True).alias("__master_symbol_match"))
        .collect()
    )
    master_pairs = (
        master.select("cusip_id", pl.col("sym_cd").alias("bond_sym_id"))
        .filter(is_nonblank("cusip_id") & is_nonblank("bond_sym_id"))
        .unique()
        .with_columns(pl.lit(True).alias("__master_pair_match"))
        .collect()
    )
    return master_cusips, master_symbols, master_pairs


def add_source_year(frame: pl.DataFrame, source_year: int) -> pl.DataFrame:
    return frame.with_columns(pl.lit(source_year, dtype=pl.Int64).alias("source_year"))


def audit_cusip_match(item: YearFile, master_cusips: pl.DataFrame) -> pl.DataFrame:
    lazy_frame = scan_btds(item.path)
    require_columns(lazy_frame, ["cusip_id"], item.path)
    matched = lazy_frame.select("cusip_id").join(
        master_cusips.lazy(), on="cusip_id", how="left"
    )
    is_matched = pl.col("__master_cusip_match").fill_null(False)
    frame = matched.select(
        pl.len().cast(pl.Int64).alias("n_btds_rows"),
        pl.col("cusip_id")
        .filter(is_nonblank("cusip_id"))
        .n_unique()
        .alias("n_btds_unique_cusip_id"),
        is_nonblank("cusip_id").sum().cast(pl.Int64).alias("n_rows_with_cusip_id"),
        is_matched.sum().cast(pl.Int64).alias("n_rows_cusip_matched_to_master"),
        pl.col("cusip_id")
        .filter(is_matched)
        .n_unique()
        .alias("n_unique_cusip_matched_to_master"),
    ).collect()
    return (
        add_source_year(frame, item.source_year)
        .with_columns(
            safe_share(
                "n_rows_cusip_matched_to_master",
                "n_rows_with_cusip_id",
                "row_match_share",
            ),
            safe_share(
                "n_unique_cusip_matched_to_master",
                "n_btds_unique_cusip_id",
                "unique_cusip_match_share",
            ),
        )
        .select(
            [
                "source_year",
                "n_btds_rows",
                "n_btds_unique_cusip_id",
                "n_rows_with_cusip_id",
                "n_rows_cusip_matched_to_master",
                "row_match_share",
                "n_unique_cusip_matched_to_master",
                "unique_cusip_match_share",
            ]
        )
    )


def audit_symbol_match(item: YearFile, master_symbols: pl.DataFrame) -> pl.DataFrame:
    lazy_frame = scan_btds(item.path)
    require_columns(lazy_frame, ["bond_sym_id"], item.path)
    matched = lazy_frame.select("bond_sym_id").join(
        master_symbols.lazy(), on="bond_sym_id", how="left"
    )
    is_matched = pl.col("__master_symbol_match").fill_null(False)
    frame = matched.select(
        pl.len().cast(pl.Int64).alias("n_btds_rows"),
        pl.col("bond_sym_id")
        .filter(is_nonblank("bond_sym_id"))
        .n_unique()
        .alias("n_btds_unique_bond_sym_id"),
        is_nonblank("bond_sym_id").sum().cast(pl.Int64).alias("n_rows_with_bond_sym_id"),
        is_matched.sum().cast(pl.Int64).alias("n_rows_bond_sym_matched_to_master"),
        pl.col("bond_sym_id")
        .filter(is_matched)
        .n_unique()
        .alias("n_unique_bond_sym_matched_to_master"),
    ).collect()
    return (
        add_source_year(frame, item.source_year)
        .with_columns(
            safe_share(
                "n_rows_bond_sym_matched_to_master",
                "n_rows_with_bond_sym_id",
                "row_match_share",
            ),
            safe_share(
                "n_unique_bond_sym_matched_to_master",
                "n_btds_unique_bond_sym_id",
                "unique_bond_sym_match_share",
            ),
        )
        .select(
            [
                "source_year",
                "n_btds_rows",
                "n_btds_unique_bond_sym_id",
                "n_rows_with_bond_sym_id",
                "n_rows_bond_sym_matched_to_master",
                "row_match_share",
                "n_unique_bond_sym_matched_to_master",
                "unique_bond_sym_match_share",
            ]
        )
    )


def audit_unmatched_cusip_sample(
    item: YearFile, master_cusips: pl.DataFrame, sample_size: int
) -> pl.DataFrame:
    lazy_frame = scan_btds(item.path)
    unmatched = (
        lazy_frame.filter(is_nonblank("cusip_id"))
        .group_by("cusip_id")
        .agg(pl.len().cast(pl.Int64).alias("n_btds_rows_for_cusip"))
        .join(master_cusips.lazy(), on="cusip_id", how="left")
        .filter(~pl.col("__master_cusip_match").fill_null(False))
        .select(
            pl.lit(item.source_year, dtype=pl.Int64).alias("source_year"),
            "cusip_id",
            "n_btds_rows_for_cusip",
        )
        .sort("n_btds_rows_for_cusip", descending=True)
        .limit(sample_size)
        .collect()
    )
    return unmatched


def audit_cusip_symbol_consistency(
    item: YearFile, master_cusips: pl.DataFrame, master_pairs: pl.DataFrame
) -> pl.DataFrame:
    lazy_frame = scan_btds(item.path)
    require_columns(lazy_frame, ["cusip_id", "bond_sym_id"], item.path)
    cusip_matched = (
        lazy_frame.select("cusip_id", "bond_sym_id")
        .join(master_cusips.lazy(), on="cusip_id", how="left")
        .filter(pl.col("__master_cusip_match").fill_null(False))
    )
    pair_matched = cusip_matched.join(
        master_pairs.lazy(), on=["cusip_id", "bond_sym_id"], how="left"
    )
    frame = pair_matched.select(
        pl.len().cast(pl.Int64).alias("n_rows_with_cusip_match"),
        pl.col("__master_pair_match")
        .fill_null(False)
        .sum()
        .cast(pl.Int64)
        .alias("n_rows_symbol_consistent"),
    ).collect()
    return (
        add_source_year(frame, item.source_year)
        .with_columns(
            safe_share(
                "n_rows_symbol_consistent",
                "n_rows_with_cusip_match",
                "symbol_consistency_share",
            )
        )
        .select(
            [
                "source_year",
                "n_rows_with_cusip_match",
                "n_rows_symbol_consistent",
                "symbol_consistency_share",
            ]
        )
    )


def write_report(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_csv(path)
    print(f"Wrote {path}")


def main() -> int:
    args = parse_args()
    year_files = discover_year_files(args.btds_parquet_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading deduplicated master keys from {args.master_parquet}", flush=True)
    master_cusips, master_symbols, master_pairs = load_master_key_tables(
        args.master_parquet
    )
    print(
        "Master key counts: "
        f"{master_cusips.height} CUSIPs, "
        f"{master_symbols.height} symbols, "
        f"{master_pairs.height} CUSIP-symbol pairs",
        flush=True,
    )

    cusip_frames: list[pl.DataFrame] = []
    symbol_frames: list[pl.DataFrame] = []
    unmatched_frames: list[pl.DataFrame] = []
    consistency_frames: list[pl.DataFrame] = []

    for item in year_files:
        print(f"Auditing linkage source_year={item.source_year}: {item.path}", flush=True)
        cusip_frames.append(audit_cusip_match(item, master_cusips))
        symbol_frames.append(audit_symbol_match(item, master_symbols))
        unmatched_frames.append(
            audit_unmatched_cusip_sample(
                item, master_cusips, args.unmatched_sample_size
            )
        )
        consistency_frames.append(
            audit_cusip_symbol_consistency(item, master_cusips, master_pairs)
        )

    write_report(
        pl.concat(cusip_frames, how="vertical").sort("source_year"),
        args.output_dir / "btds_master_cusip_match_by_year.csv",
    )
    write_report(
        pl.concat(symbol_frames, how="vertical").sort("source_year"),
        args.output_dir / "btds_master_symbol_match_by_year.csv",
    )
    write_report(
        pl.concat(unmatched_frames, how="vertical").sort(
            ["source_year", "n_btds_rows_for_cusip"], descending=[False, True]
        ),
        args.output_dir / "btds_master_unmatched_cusips_sample.csv",
    )
    write_report(
        pl.concat(consistency_frames, how="vertical").sort("source_year"),
        args.output_dir / "btds_master_cusip_symbol_consistency.csv",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
