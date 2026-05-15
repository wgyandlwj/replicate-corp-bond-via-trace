#!/usr/bin/env python3
"""Convert raw yearly TRACE Enhanced BTDS CSV files to raw Parquet partitions."""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import polars as pl


CSV_GLOB = "trace_enhanced_btds_*_raw.csv"
YEAR_RE = re.compile(r"^trace_enhanced_btds_(\d{4})_raw\.csv$")


@dataclass(frozen=True)
class TraceCsv:
    year: int
    path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert raw yearly TRACE Enhanced BTDS CSV files into raw Parquet "
            "files under Hive-style year partitions."
        )
    )
    parser.add_argument("--input-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/parquet_raw/btds"),
        help="Root directory for year=YYYY Parquet partitions.",
    )
    parser.add_argument(
        "--years",
        type=int,
        nargs="*",
        help="Optional subset of years to convert. Defaults to all discovered years.",
    )
    parser.add_argument(
        "--compression",
        default="zstd",
        help="Parquet compression codec passed to Polars sink_parquet.",
    )
    parser.add_argument(
        "--row-group-size",
        type=int,
        default=None,
        help="Optional Parquet row group size.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing final Parquet files.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue converting later years if one year fails.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional CSV manifest path. Defaults to <output-root>/_conversion_manifest.csv.",
    )
    return parser.parse_args()


def parse_year(path: Path) -> int:
    match = YEAR_RE.match(path.name)
    if match is None:
        raise ValueError(f"Unexpected TRACE CSV filename: {path.name}")
    return int(match.group(1))


def discover_csvs(input_dir: Path, years: Iterable[int] | None) -> list[TraceCsv]:
    year_filter = set(years or [])
    items = [TraceCsv(parse_year(path), path) for path in input_dir.glob(CSV_GLOB)]
    if year_filter:
        items = [item for item in items if item.year in year_filter]
    items.sort(key=lambda item: item.year)
    if not items:
        raise FileNotFoundError(f"No CSV files found in {input_dir} matching {CSV_GLOB}")
    return items


def read_csv_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            return next(reader)
        except StopIteration as exc:
            raise ValueError(f"CSV file is empty: {path}") from exc


def expected_header(csvs: list[TraceCsv]) -> list[str]:
    expected = read_csv_header(csvs[0].path)
    mismatches: list[str] = []
    for item in csvs[1:]:
        header = read_csv_header(item.path)
        if header != expected:
            mismatches.append(str(item.path))
    if mismatches:
        joined = "\n  ".join(mismatches)
        raise ValueError(f"CSV headers do not match expected header:\n  {joined}")
    return expected


def parquet_path(output_root: Path, item: TraceCsv) -> Path:
    return (
        output_root
        / f"year={item.year}"
        / f"trace_enhanced_btds_{item.year}_raw.parquet"
    )


def schema_columns_and_non_strings(path: Path) -> tuple[list[str], list[str]]:
    schema = pl.scan_parquet(path).collect_schema()
    columns = list(schema.keys())
    non_strings = [name for name, dtype in schema.items() if dtype != pl.String]
    return columns, non_strings


def count_parquet_rows(path: Path) -> int:
    return (
        pl.scan_parquet(path)
        .select(pl.len().alias("row_count"))
        .collect()
        .item()
    )


def validate_parquet(path: Path, columns: list[str]) -> int:
    actual_columns, non_strings = schema_columns_and_non_strings(path)
    if actual_columns != columns:
        raise ValueError(f"Parquet columns do not match expected CSV header: {path}")
    if non_strings:
        joined = ", ".join(non_strings)
        raise TypeError(f"Parquet has non-string raw columns in {path}: {joined}")
    return count_parquet_rows(path)


def convert_one(
    item: TraceCsv,
    output_root: Path,
    columns: list[str],
    compression: str,
    row_group_size: int | None,
    overwrite: bool,
) -> dict[str, str | int]:
    final_path = parquet_path(output_root, item)
    temp_path = final_path.with_name(f".{final_path.name}.tmp")

    result: dict[str, str | int] = {
        "year": item.year,
        "csv_path": str(item.path),
        "csv_size_bytes": item.path.stat().st_size,
        "parquet_path": str(final_path),
        "status": "",
        "row_count": "",
        "parquet_size_bytes": "",
        "elapsed_seconds": "",
        "error": "",
    }

    start = time.perf_counter()
    if final_path.exists() and not overwrite:
        row_count = validate_parquet(final_path, columns)
        result.update(
            {
                "status": "skipped_existing_valid",
                "row_count": row_count,
                "parquet_size_bytes": final_path.stat().st_size,
                "elapsed_seconds": f"{time.perf_counter() - start:.2f}",
            }
        )
        return result

    final_path.parent.mkdir(parents=True, exist_ok=True)
    if temp_path.exists():
        temp_path.unlink()

    lazy_frame = pl.scan_csv(
        item.path,
        has_header=True,
        infer_schema=False,
        try_parse_dates=False,
        missing_utf8_is_empty_string=True,
        low_memory=True,
        ignore_errors=False,
    )

    scan_schema = lazy_frame.collect_schema()
    scan_columns = list(scan_schema.keys())
    non_strings = [name for name, dtype in scan_schema.items() if dtype != pl.String]
    if scan_columns != columns:
        raise ValueError(f"CSV scan columns do not match expected header: {item.path}")
    if non_strings:
        joined = ", ".join(non_strings)
        raise TypeError(f"CSV scan inferred non-string columns despite infer_schema=False: {joined}")

    sink_kwargs: dict[str, object] = {
        "compression": compression,
        "maintain_order": True,
        "mkdir": True,
    }
    if row_group_size is not None:
        sink_kwargs["row_group_size"] = row_group_size

    lazy_frame.sink_parquet(temp_path, **sink_kwargs)
    temp_path.replace(final_path)

    row_count = validate_parquet(final_path, columns)
    result.update(
        {
            "status": "converted",
            "row_count": row_count,
            "parquet_size_bytes": final_path.stat().st_size,
            "elapsed_seconds": f"{time.perf_counter() - start:.2f}",
        }
    )
    return result


def write_manifest(path: Path, rows: list[dict[str, str | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "year",
        "status",
        "row_count",
        "csv_size_bytes",
        "parquet_size_bytes",
        "elapsed_seconds",
        "csv_path",
        "parquet_path",
        "error",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> int:
    args = parse_args()
    csvs = discover_csvs(args.input_dir, args.years)
    columns = expected_header(csvs)
    manifest_path = args.manifest or args.output_root / "_conversion_manifest.csv"

    rows: list[dict[str, str | int]] = []
    failures = 0
    for item in csvs:
        print(f"Converting {item.year}: {item.path}", flush=True)
        try:
            row = convert_one(
                item=item,
                output_root=args.output_root,
                columns=columns,
                compression=args.compression,
                row_group_size=args.row_group_size,
                overwrite=args.overwrite,
            )
            print(
                f"  {row['status']}: {row['row_count']} rows -> {row['parquet_path']}",
                flush=True,
            )
        except Exception as exc:
            failures += 1
            row = {
                "year": item.year,
                "csv_path": str(item.path),
                "csv_size_bytes": item.path.stat().st_size,
                "parquet_path": str(parquet_path(args.output_root, item)),
                "status": "error",
                "row_count": "",
                "parquet_size_bytes": "",
                "elapsed_seconds": "",
                "error": repr(exc),
            }
            print(f"  error: {exc}", file=sys.stderr, flush=True)
            if not args.continue_on_error:
                rows.append(row)
                write_manifest(manifest_path, rows)
                return 1
        rows.append(row)
        write_manifest(manifest_path, rows)

    print(f"Wrote conversion manifest: {manifest_path}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
