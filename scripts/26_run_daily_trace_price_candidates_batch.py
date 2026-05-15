#!/usr/bin/env python3
"""Batch runner for daily TRACE price-candidate construction.

Runs scripts/25_construct_daily_trace_price_candidates.py one month at a time
over a requested range. The runner does not construct monthly endpoint prices,
returns, price caps, grade filters, or 144A exclusions. It only orchestrates the
approved daily price-candidate constructor.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


MANIFEST_COLUMNS = [
    "year",
    "month",
    "status",
    "input_rows_scanned",
    "candidate_trade_rows",
    "daily_price_rows",
    "unique_cusip_id",
    "unique_bond_sym_id",
    "return_ready_daily_rows",
    "any_price_lt_1",
    "any_price_lt_10",
    "any_price_gt_200",
    "any_price_gt_500",
    "any_price_gt_1000",
    "output_path",
    "runtime_seconds",
    "error_message",
]

FINAL_PRODUCTION_STATUSES = {
    "success",
    "skipped_exists",
    "failed",
    "not_run_after_prior_failure",
}


@dataclass(frozen=True)
class MonthTarget:
    year: int
    month: int


@dataclass(frozen=True)
class PeriodFile:
    period: str
    path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run daily TRACE price-candidate construction month by month."
    )
    parser.add_argument("--start-year", type=int)
    parser.add_argument("--start-month", type=int)
    parser.add_argument("--end-year", type=int)
    parser.add_argument("--end-month", type=int)
    parser.add_argument("--target-year", type=int)
    parser.add_argument("--target-month", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--cleaned-dir",
        type=Path,
        default=Path("data/cleaned/btds"),
    )
    parser.add_argument(
        "--canonical-manifest",
        type=Path,
        default=None,
        help=(
            "Canonical cleaned-output manifest. Defaults to "
            "<cleaned-dir>/_dick_nielsen_cleaning_manifest_canonical.csv."
        ),
    )
    parser.add_argument(
        "--constructor-script",
        type=Path,
        default=Path("scripts/25_construct_daily_trace_price_candidates.py"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/derived/daily_prices/trace"),
    )
    parser.add_argument(
        "--audit-root",
        type=Path,
        default=Path("data/audit/phase2/daily_price_candidates"),
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        default=None,
        help=(
            "Manifest output path. Defaults to the canonical production manifest, "
            "or to a dry-run manifest when --dry-run is supplied."
        ),
    )
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    return parser.parse_args()


def validate_month(year: int, month: int) -> None:
    if month < 1 or month > 12:
        raise ValueError(f"Invalid month {year}-{month:02d}")


def month_index(year: int, month: int) -> int:
    validate_month(year, month)
    return year * 12 + month


def next_month(target: MonthTarget) -> MonthTarget:
    if target.month == 12:
        return MonthTarget(target.year + 1, 1)
    return MonthTarget(target.year, target.month + 1)


def target_months(args: argparse.Namespace) -> list[MonthTarget]:
    has_target = args.target_year is not None or args.target_month is not None
    if has_target:
        if args.target_year is None or args.target_month is None:
            raise ValueError("--target-year and --target-month must be supplied together")
        validate_month(args.target_year, args.target_month)
        return [MonthTarget(args.target_year, args.target_month)]

    required = [args.start_year, args.start_month, args.end_year, args.end_month]
    if any(value is None for value in required):
        raise ValueError(
            "Supply either --target-year/--target-month or the full "
            "--start-year/--start-month/--end-year/--end-month range"
        )
    start = MonthTarget(args.start_year, args.start_month)
    end = MonthTarget(args.end_year, args.end_month)
    if month_index(start.year, start.month) > month_index(end.year, end.month):
        raise ValueError("Start month must be before or equal to end month")

    months: list[MonthTarget] = []
    current = start
    while month_index(current.year, current.month) <= month_index(end.year, end.month):
        months.append(current)
        current = next_month(current)
    return months


def read_manifest(path: Path) -> list[PeriodFile]:
    period_files: list[PeriodFile] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw_path = row.get("actual_output_path") or row.get("expected_output_path")
            if not raw_path:
                continue
            period_files.append(
                PeriodFile(period=row["period_label"], path=Path(raw_path))
            )
    if not period_files:
        raise ValueError(f"No cleaned output periods found in manifest {path}")
    return period_files


def has_cleaned_input(period_files: list[PeriodFile], target: MonthTarget) -> bool:
    month_label = f"{target.year:04d}-{target.month:02d}"
    year_label = f"{target.year:04d}"
    return any(item.period in {month_label, year_label} for item in period_files)


def output_path(output_root: Path, target: MonthTarget) -> Path:
    return (
        output_root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"trace_daily_price_candidates_{target.year:04d}_{target.month:02d}.parquet"
    )


def audit_summary_path(audit_root: Path, target: MonthTarget) -> Path:
    return (
        audit_root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / "daily_price_candidate_summary.csv"
    )


def blank_row(target: MonthTarget, status: str, out_path: Path) -> dict[str, Any]:
    row: dict[str, Any] = {column: "" for column in MANIFEST_COLUMNS}
    row["year"] = target.year
    row["month"] = f"{target.month:02d}"
    row["status"] = status
    row["output_path"] = str(out_path)
    return row


def manifest_key(row: dict[str, Any]) -> tuple[int, int]:
    return int(row["year"]), int(row["month"])


def normalize_manifest_row(row: dict[str, Any]) -> dict[str, Any]:
    normalized = {column: row.get(column, "") for column in MANIFEST_COLUMNS}
    normalized["year"] = int(normalized["year"])
    normalized["month"] = f"{int(normalized['month']):02d}"
    return normalized


def row_from_summary(
    target: MonthTarget,
    status: str,
    out_path: Path,
    summary_path: Path,
) -> dict[str, Any]:
    row = blank_row(target, status, out_path)
    if not summary_path.exists():
        row["error_message"] = f"summary_missing: {summary_path}"
        return row

    with summary_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        row["error_message"] = f"summary_row_count_{len(rows)}: {summary_path}"
        return row

    summary = rows[0]
    mapping = {
        "input_rows_scanned": "input_cleaned_trade_rows_scanned",
        "candidate_trade_rows": "daily_price_candidate_universe_rows",
        "daily_price_rows": "daily_price_rows_output",
        "unique_cusip_id": "unique_cusips",
        "unique_bond_sym_id": "unique_bond_symbols",
        "return_ready_daily_rows": "return_ready_daily_rows",
        "any_price_lt_1": "rows_with_any_price_lt_1",
        "any_price_lt_10": "rows_with_any_price_lt_10",
        "any_price_gt_200": "rows_with_any_price_gt_200",
        "any_price_gt_500": "rows_with_any_price_gt_500",
        "any_price_gt_1000": "rows_with_any_price_gt_1000",
        "runtime_seconds": "runtime_seconds",
    }
    for manifest_col, summary_col in mapping.items():
        row[manifest_col] = summary.get(summary_col, "")
    row["output_path"] = summary.get("output_file") or str(out_path)
    return row


def run_constructor(args: argparse.Namespace, target: MonthTarget) -> tuple[int, float, str]:
    command = [
        sys.executable,
        str(args.constructor_script),
        "--target-year",
        str(target.year),
        "--target-month",
        str(target.month),
        "--duckdb-memory-limit",
        str(args.duckdb_memory_limit),
    ]
    started = time.perf_counter()
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    runtime = time.perf_counter() - started
    message = "\n".join(
        part.strip()
        for part in [result.stdout, result.stderr]
        if part and part.strip()
    )
    return result.returncode, runtime, message


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    seen: set[tuple[str, str]] = set()
    duplicates: list[str] = []
    normalized_rows = [normalize_manifest_row(row) for row in rows]
    for row in normalized_rows:
        key = (str(row["year"]), str(row["month"]))
        if key in seen:
            duplicates.append(f"{key[0]}-{key[1]}")
        seen.add(key)
    if duplicates:
        raise ValueError(
            "Manifest would contain duplicate target months: "
            + ", ".join(sorted(set(duplicates)))
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(sorted(normalized_rows, key=manifest_key))
    print(f"Wrote {path}")


def load_existing_production_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [normalize_manifest_row(row) for row in reader]

    seen: set[tuple[int, int]] = set()
    duplicates: list[str] = []
    final_rows: list[dict[str, Any]] = []
    for row in rows:
        key = manifest_key(row)
        if key in seen:
            duplicates.append(f"{key[0]}-{key[1]:02d}")
        seen.add(key)
        if row["status"] in FINAL_PRODUCTION_STATUSES:
            final_rows.append(row)
    if duplicates:
        raise ValueError(
            "Existing production manifest contains duplicate target months: "
            + ", ".join(sorted(set(duplicates)))
        )
    return final_rows


def upsert_manifest_rows(
    existing_rows: list[dict[str, Any]], current_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    by_month = {manifest_key(row): row for row in existing_rows}
    for row in current_rows:
        by_month[manifest_key(row)] = normalize_manifest_row(row)
    return [by_month[key] for key in sorted(by_month)]


def write_batch_manifest(
    path: Path, current_rows: list[dict[str, Any]], dry_run: bool
) -> None:
    if dry_run:
        write_manifest(path, current_rows)
        return

    existing_rows = load_existing_production_manifest(path)
    write_manifest(path, upsert_manifest_rows(existing_rows, current_rows))


def append_not_run_after_failure(
    rows: list[dict[str, Any]],
    remaining_months: list[MonthTarget],
    output_root: Path,
) -> None:
    for target in remaining_months:
        out_path = output_path(output_root, target)
        rows.append(blank_row(target, "not_run_after_prior_failure", out_path))


def manifest_output_path(args: argparse.Namespace) -> Path:
    if args.manifest_output is not None:
        return args.manifest_output
    filename = (
        "_daily_price_candidates_dry_run_manifest.csv"
        if args.dry_run
        else "_daily_price_candidates_manifest.csv"
    )
    return args.output_root / filename


def main() -> int:
    args = parse_args()
    manifest_output = manifest_output_path(args)
    canonical_manifest = args.canonical_manifest or (
        args.cleaned_dir / "_dick_nielsen_cleaning_manifest_canonical.csv"
    )
    if not canonical_manifest.exists():
        raise FileNotFoundError(f"Canonical manifest not found: {canonical_manifest}")
    if not args.constructor_script.exists():
        raise FileNotFoundError(f"Constructor script not found: {args.constructor_script}")

    period_files = read_manifest(canonical_manifest)
    months = target_months(args)
    rows: list[dict[str, Any]] = []

    for index, target in enumerate(months):
        out_path = output_path(args.output_root, target)
        summary_path = audit_summary_path(args.audit_root, target)

        if not has_cleaned_input(period_files, target):
            row = blank_row(target, "failed", out_path)
            row["error_message"] = "No monthly or annual cleaned manifest input found"
            rows.append(row)
            if not args.continue_on_error:
                append_not_run_after_failure(
                    rows, months[index + 1 :], args.output_root
                )
                write_batch_manifest(manifest_output, rows, args.dry_run)
                raise SystemExit(1)
            continue

        if out_path.exists() and not args.overwrite:
            rows.append(row_from_summary(target, "skipped_exists", out_path, summary_path))
            continue

        if args.dry_run:
            rows.append(blank_row(target, "planned", out_path))
            continue

        returncode, runtime, message = run_constructor(args, target)
        if returncode == 0:
            row = row_from_summary(target, "success", out_path, summary_path)
            if not row["runtime_seconds"]:
                row["runtime_seconds"] = runtime
            rows.append(row)
            continue

        row = blank_row(target, "failed", out_path)
        row["runtime_seconds"] = runtime
        row["error_message"] = message[-5000:]
        rows.append(row)
        if not args.continue_on_error:
            append_not_run_after_failure(rows, months[index + 1 :], args.output_root)
            write_batch_manifest(manifest_output, rows, args.dry_run)
            raise SystemExit(returncode)

    write_batch_manifest(manifest_output, rows, args.dry_run)

    status_counts: dict[str, int] = {}
    for row in rows:
        status = str(row["status"])
        status_counts[status] = status_counts.get(status, 0) + 1

    print("")
    print("Daily TRACE price-candidate batch summary")
    print(f"  dry run: {args.dry_run}")
    print(f"  months requested: {len(months):,}")
    for status in sorted(status_counts):
        print(f"  {status}: {status_counts[status]:,}")
    print(f"  manifest: {manifest_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
