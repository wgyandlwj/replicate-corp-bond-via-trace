#!/usr/bin/env python3
"""Validate and report on raw TRACE Enhanced BTDS Parquet partitions."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Iterable

import polars as pl


CSV_GLOB = "trace_enhanced_btds_*_raw.csv"
YEAR_RE = re.compile(r"^trace_enhanced_btds_(\d{4})_raw\.csv$")
KEY_COLUMNS = [
    "bond_sym_id",
    "cusip_id",
    "trd_exctn_dt",
    "trd_exctn_tm",
    "trd_rpt_dt",
    "trd_rpt_tm",
    "entrd_vol_qt",
    "rptd_pr",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scan raw TRACE Parquet files and write a validation report."
    )
    parser.add_argument("--csv-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--parquet-root",
        type=Path,
        default=Path("data/parquet_raw/btds"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Report CSV path. Defaults to <parquet-root>/_validation_report.csv.",
    )
    parser.add_argument(
        "--years",
        type=int,
        nargs="*",
        help="Optional subset of years to validate. Defaults to all discovered CSV years.",
    )
    parser.add_argument(
        "--check-csv-row-count",
        action="store_true",
        help="Also count CSV rows and compare them to Parquet rows. This rereads the raw CSVs.",
    )
    return parser.parse_args()


def parse_year(path: Path) -> int:
    match = YEAR_RE.match(path.name)
    if match is None:
        raise ValueError(f"Unexpected TRACE CSV filename: {path.name}")
    return int(match.group(1))


def read_csv_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            return next(reader)
        except StopIteration as exc:
            raise ValueError(f"CSV file is empty: {path}") from exc


def discover_years(csv_dir: Path, years: Iterable[int] | None) -> list[int]:
    year_filter = set(years or [])
    discovered = sorted(parse_year(path) for path in csv_dir.glob(CSV_GLOB))
    if year_filter:
        discovered = [year for year in discovered if year in year_filter]
    if not discovered:
        raise FileNotFoundError(f"No CSV years found in {csv_dir} matching {CSV_GLOB}")
    return discovered


def expected_header(csv_dir: Path, years: list[int]) -> list[str]:
    first_path = csv_dir / f"trace_enhanced_btds_{years[0]}_raw.csv"
    expected = read_csv_header(first_path)
    return expected


def parquet_path(root: Path, year: int) -> Path:
    return root / f"year={year}" / f"trace_enhanced_btds_{year}_raw.parquet"


def csv_path(csv_dir: Path, year: int) -> Path:
    return csv_dir / f"trace_enhanced_btds_{year}_raw.csv"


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


def validate_year(
    year: int,
    csv_dir: Path,
    parquet_root: Path,
    columns: list[str],
    check_csv_row_count: bool,
) -> dict[str, object]:
    source_csv = csv_path(csv_dir, year)
    source_parquet = parquet_path(parquet_root, year)
    row: dict[str, object] = {
        "year": year,
        "status": "ok",
        "csv_path": str(source_csv),
        "csv_size_bytes": source_csv.stat().st_size if source_csv.exists() else "",
        "parquet_path": str(source_parquet),
        "parquet_size_bytes": source_parquet.stat().st_size if source_parquet.exists() else "",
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

    if not source_parquet.exists():
        row["status"] = "missing_parquet"
        return row

    try:
        lazy_frame = pl.scan_parquet(source_parquet)
        schema = lazy_frame.collect_schema()
        actual_columns = list(schema.keys())
        non_string_columns = [name for name, dtype in schema.items() if dtype != pl.String]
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
        for column in ["trd_exctn_dt", "trd_rpt_dt"]:
            if column in actual_columns:
                exprs.extend(nonblank_min_max_expr(column))
        for column in KEY_COLUMNS:
            if column in actual_columns:
                exprs.extend(blanks_and_null_expr(column))

        stats = lazy_frame.select(exprs).collect().row(0, named=True)
        row.update(stats)

        if check_csv_row_count:
            csv_rows = count_csv_rows(source_csv)
            row["csv_row_count"] = csv_rows
            row["row_count_matches_csv"] = csv_rows == row["row_count"]
            if csv_rows != row["row_count"] and row["status"] == "ok":
                row["status"] = "row_count_mismatch"

        if row["row_count"] == 0 and row["status"] == "ok":
            row["status"] = "empty_file"

    except Exception as exc:
        row["status"] = "error"
        row["error"] = repr(exc)

    return row


def write_report(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    years = discover_years(args.csv_dir, args.years)
    columns = expected_header(args.csv_dir, years)
    report_path = args.report or args.parquet_root / "_validation_report.csv"

    rows = [
        validate_year(
            year=year,
            csv_dir=args.csv_dir,
            parquet_root=args.parquet_root,
            columns=columns,
            check_csv_row_count=args.check_csv_row_count,
        )
        for year in years
    ]
    write_report(report_path, rows)

    ok_count = sum(row["status"] == "ok" for row in rows)
    bad_rows = [row for row in rows if row["status"] != "ok"]
    print(f"Wrote validation report: {report_path}")
    print(f"OK years: {ok_count}/{len(rows)}")
    if bad_rows:
        print("Non-OK years:")
        for row in bad_rows:
            print(f"  {row['year']}: {row['status']} {row.get('error', '')}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
