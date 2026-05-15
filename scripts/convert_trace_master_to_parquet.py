#!/usr/bin/env python3
"""Convert the raw TRACE master CSV file to raw string-only Parquet."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import polars as pl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert the raw TRACE master CSV file into raw Parquet."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/trace_master_file.csv"),
        help="Raw TRACE master CSV file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/parquet_raw/master/trace_master_file.parquet"),
        help="Output raw Parquet file.",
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
        help="Overwrite an existing final Parquet file.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional manifest CSV path. Defaults to <output-dir>/_conversion_manifest.csv.",
    )
    return parser.parse_args()


def read_csv_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            return next(reader)
        except StopIteration as exc:
            raise ValueError(f"CSV file is empty: {path}") from exc


def count_csv_rows(path: Path) -> int:
    with path.open("rb") as handle:
        line_count = sum(1 for _ in handle)
    return max(line_count - 1, 0)


def parquet_schema(path: Path) -> tuple[list[str], list[str]]:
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
    actual_columns, non_strings = parquet_schema(path)
    if actual_columns != columns:
        raise ValueError(f"Parquet columns do not match CSV header: {path}")
    if non_strings:
        joined = ", ".join(non_strings)
        raise TypeError(f"Parquet has non-string raw columns in {path}: {joined}")
    return count_parquet_rows(path)


def write_manifest(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "status",
        "csv_row_count",
        "row_count",
        "row_count_matches_csv",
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
        writer.writerow(row)


def main() -> int:
    args = parse_args()
    manifest_path = args.manifest or args.output.parent / "_conversion_manifest.csv"
    columns = read_csv_header(args.input)

    row: dict[str, object] = {
        "status": "",
        "csv_row_count": "",
        "row_count": "",
        "row_count_matches_csv": "",
        "csv_size_bytes": args.input.stat().st_size,
        "parquet_size_bytes": "",
        "elapsed_seconds": "",
        "csv_path": str(args.input),
        "parquet_path": str(args.output),
        "error": "",
    }

    start = time.perf_counter()
    try:
        if args.output.exists() and not args.overwrite:
            csv_rows = count_csv_rows(args.input)
            parquet_rows = validate_parquet(args.output, columns)
            row.update(
                {
                    "status": "skipped_existing_valid",
                    "csv_row_count": csv_rows,
                    "row_count": parquet_rows,
                    "row_count_matches_csv": csv_rows == parquet_rows,
                    "parquet_size_bytes": args.output.stat().st_size,
                    "elapsed_seconds": f"{time.perf_counter() - start:.2f}",
                }
            )
            write_manifest(manifest_path, row)
            print(f"Existing Parquet is valid: {args.output}")
            return 0

        args.output.parent.mkdir(parents=True, exist_ok=True)
        temp_path = args.output.with_name(f".{args.output.name}.tmp")
        if temp_path.exists():
            temp_path.unlink()

        lazy_frame = pl.scan_csv(
            args.input,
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
            raise ValueError("CSV scan columns do not match the raw CSV header")
        if non_strings:
            joined = ", ".join(non_strings)
            raise TypeError(f"CSV scan inferred non-string columns: {joined}")

        sink_kwargs: dict[str, object] = {
            "compression": args.compression,
            "maintain_order": True,
            "mkdir": True,
        }
        if args.row_group_size is not None:
            sink_kwargs["row_group_size"] = args.row_group_size

        print(f"Converting {args.input} -> {args.output}", flush=True)
        lazy_frame.sink_parquet(temp_path, **sink_kwargs)
        temp_path.replace(args.output)

        csv_rows = count_csv_rows(args.input)
        parquet_rows = validate_parquet(args.output, columns)
        row.update(
            {
                "status": "converted",
                "csv_row_count": csv_rows,
                "row_count": parquet_rows,
                "row_count_matches_csv": csv_rows == parquet_rows,
                "parquet_size_bytes": args.output.stat().st_size,
                "elapsed_seconds": f"{time.perf_counter() - start:.2f}",
            }
        )
        if csv_rows != parquet_rows:
            row["status"] = "row_count_mismatch"
            raise ValueError(f"CSV rows {csv_rows} != Parquet rows {parquet_rows}")

        write_manifest(manifest_path, row)
        print(f"Converted: {parquet_rows} rows -> {args.output}")
        print(f"Wrote conversion manifest: {manifest_path}")
        return 0
    except Exception as exc:
        row["status"] = "error"
        row["error"] = repr(exc)
        row["elapsed_seconds"] = f"{time.perf_counter() - start:.2f}"
        write_manifest(manifest_path, row)
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
