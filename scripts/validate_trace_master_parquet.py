#!/usr/bin/env python3
"""Validate and report on the raw TRACE master Parquet file."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import polars as pl


KEY_COLUMNS = [
    "cusip_id",
    "sym_cd",
    "COMPANY_SYMBOL",
    "issuer_nm",
    "cpn_rt",
    "mtrty_dt",
    "ind_144a",
    "dissem",
    "cnvrb_fl",
    "grade",
    "STDT",
    "ENDDT",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the raw TRACE master Parquet file and write a report."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/trace_master_file.csv"),
        help="Raw TRACE master CSV file.",
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        default=Path("data/parquet_raw/master/trace_master_file.parquet"),
        help="Raw TRACE master Parquet file.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Report CSV path. Defaults to <parquet-dir>/_validation_report.csv.",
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


def blanks_and_null_expr(column: str) -> list[pl.Expr]:
    return [
        pl.col(column).is_null().sum().alias(f"{column}_null_count"),
        (pl.col(column).fill_null("") == "").sum().alias(f"{column}_blank_or_null_count"),
    ]


def nonblank_min_max_expr(column: str) -> list[pl.Expr]:
    value = pl.when(pl.col(column).is_not_null() & (pl.col(column) != "")).then(
        pl.col(column)
    )
    return [
        value.min().alias(f"{column}_min"),
        value.max().alias(f"{column}_max"),
    ]


def main() -> int:
    args = parse_args()
    report_path = args.report or args.parquet.parent / "_validation_report.csv"
    columns = read_csv_header(args.csv)

    row: dict[str, object] = {
        "dataset": "trace_master_file",
        "status": "ok",
        "csv_path": str(args.csv),
        "csv_size_bytes": args.csv.stat().st_size if args.csv.exists() else "",
        "parquet_path": str(args.parquet),
        "parquet_size_bytes": args.parquet.stat().st_size if args.parquet.exists() else "",
        "csv_row_count": "",
        "row_count": "",
        "row_count_matches_csv": "",
        "column_count": "",
        "expected_column_count": len(columns),
        "columns_match_csv_header": "",
        "all_string_columns": "",
        "non_string_columns": "",
        "missing_columns": "",
        "extra_columns": "",
        "error": "",
    }

    try:
        if not args.parquet.exists():
            row["status"] = "missing_parquet"
        else:
            lazy_frame = pl.scan_parquet(args.parquet)
            schema = lazy_frame.collect_schema()
            actual_columns = list(schema.keys())
            non_string_columns = [
                name for name, dtype in schema.items() if dtype != pl.String
            ]
            missing_columns = [name for name in columns if name not in actual_columns]
            extra_columns = [name for name in actual_columns if name not in columns]

            row.update(
                {
                    "column_count": len(actual_columns),
                    "columns_match_csv_header": actual_columns == columns,
                    "all_string_columns": not non_string_columns,
                    "non_string_columns": "|".join(non_string_columns),
                    "missing_columns": "|".join(missing_columns),
                    "extra_columns": "|".join(extra_columns),
                }
            )

            if actual_columns != columns:
                row["status"] = "schema_mismatch"
            elif non_string_columns:
                row["status"] = "non_string_columns"

            exprs: list[pl.Expr] = [pl.len().alias("row_count")]
            for column in ["mtrty_dt", "STDT", "ENDDT"]:
                if column in actual_columns:
                    exprs.extend(nonblank_min_max_expr(column))
            for column in KEY_COLUMNS:
                if column in actual_columns:
                    exprs.extend(blanks_and_null_expr(column))

            stats = lazy_frame.select(exprs).collect().row(0, named=True)
            row.update(stats)

            csv_rows = count_csv_rows(args.csv)
            row["csv_row_count"] = csv_rows
            row["row_count_matches_csv"] = csv_rows == row["row_count"]
            if csv_rows != row["row_count"] and row["status"] == "ok":
                row["status"] = "row_count_mismatch"
            if row["row_count"] == 0 and row["status"] == "ok":
                row["status"] = "empty_file"
    except Exception as exc:
        row["status"] = "error"
        row["error"] = repr(exc)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    print(f"Wrote validation report: {report_path}")
    print(f"Status: {row['status']}")
    return 0 if row["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
