#!/usr/bin/env python3
"""Batch runner for the approved Dick-Nielsen TRACE cleaning pipeline.

Pipeline:
1. scripts/10_clean_trace_error_filters_unified.py
2. scripts/11_clean_trace_agency_interdealer.py

This runner orchestrates approved scripts only. It does not implement or alter
cleaning logic.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from shlex import join as shell_join


MANIFEST_COLUMNS = [
    "target_year",
    "target_month",
    "status",
    "error_filter_input_rows",
    "error_filter_removals",
    "error_filter_output_rows",
    "agency_removals",
    "interdealer_removals",
    "final_cleaned_rows",
    "final_output_path",
    "error_filter_runtime_seconds",
    "agency_interdealer_runtime_seconds",
    "total_runtime_seconds",
    "error_message",
    "timestamp",
]


@dataclass(frozen=True)
class Period:
    year: int
    month: int | None = None

    @property
    def label(self) -> str:
        if self.month is None:
            return str(self.year)
        return f"{self.year}_{self.month:02d}"


@dataclass(frozen=True)
class PeriodPaths:
    target_dir: Path
    error_filter_output: Path
    agency_interdealer_output: Path
    final_output: Path
    work_db: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run approved Dick-Nielsen TRACE cleaning over selected periods."
    )
    parser.add_argument(
        "--btds-parquet-dir",
        type=Path,
        default=Path("data/parquet_raw/btds"),
    )
    parser.add_argument(
        "--error-filter-script",
        type=Path,
        default=Path("scripts/10_clean_trace_error_filters_unified.py"),
    )
    parser.add_argument(
        "--agency-interdealer-script",
        type=Path,
        default=Path("scripts/11_clean_trace_agency_interdealer.py"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/cleaned/btds"))
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    parser.add_argument(
        "--work-db-dir",
        type=Path,
        default=Path("data/cleaned/btds/_work_db"),
    )
    parser.add_argument("--target-year", type=int, default=None)
    parser.add_argument("--target-month", type=int, default=None)
    parser.add_argument("--start-year", type=int, default=None)
    parser.add_argument("--start-month", type=int, default=None)
    parser.add_argument("--end-year", type=int, default=None)
    parser.add_argument("--end-month", type=int, default=None)
    parser.add_argument("--mode", choices=["year", "month"], default="year")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def validate_month(month: int | None, name: str) -> None:
    if month is not None and not 1 <= month <= 12:
        raise ValueError(f"{name} must be between 1 and 12")


def next_month(year: int, month: int) -> tuple[int, int]:
    if month == 12:
        return year + 1, 1
    return year, month + 1


def periods_from_args(args: argparse.Namespace) -> list[Period]:
    validate_month(args.target_month, "--target-month")
    validate_month(args.start_month, "--start-month")
    validate_month(args.end_month, "--end-month")

    has_target = args.target_year is not None
    has_range = args.start_year is not None or args.end_year is not None
    if has_target and has_range:
        raise ValueError("Use either --target-year or start/end range arguments, not both")
    if not has_target and not has_range:
        raise ValueError("Supply --target-year or a start/end range")

    if has_target:
        if args.target_month is None:
            return [Period(args.target_year)]
        return [Period(args.target_year, args.target_month)]

    if args.start_year is None or args.end_year is None:
        raise ValueError("--start-year and --end-year are both required for ranges")

    if args.mode == "year":
        if args.start_year > args.end_year:
            raise ValueError("--start-year must be <= --end-year")
        return [Period(year) for year in range(args.start_year, args.end_year + 1)]

    if args.start_month is None or args.end_month is None:
        raise ValueError("--start-month and --end-month are required in month mode")

    periods: list[Period] = []
    year, month = args.start_year, args.start_month
    end = (args.end_year, args.end_month)
    while (year, month) <= end:
        periods.append(Period(year, month))
        year, month = next_month(year, month)
    if not periods:
        raise ValueError("Range produced no periods")
    return periods


def reject_pilot_output_dir(out_dir: Path) -> None:
    pilot_dir = Path("data/cleaning_pilot/btds").resolve()
    resolved_out_dir = out_dir.resolve()
    if resolved_out_dir == pilot_dir or pilot_dir in resolved_out_dir.parents:
        raise ValueError(
            "--out-dir must not point inside data/cleaning_pilot/btds; "
            "use a production folder such as data/cleaned/btds"
        )


def period_paths(args: argparse.Namespace, period: Period) -> PeriodPaths:
    if period.month is None:
        target_dir = args.out_dir / f"year={period.year}"
        error_filter_name = (
            f"trace_enhanced_btds_{period.year}_clean_error_filters.parquet"
        )
        agency_name = (
            f"trace_enhanced_btds_{period.year}"
            "_clean_error_filters_agency_interdealer.parquet"
        )
        final_name = f"trace_enhanced_btds_{period.year}_clean_dick_nielsen.parquet"
    else:
        target_dir = args.out_dir / f"year={period.year}" / f"month={period.month:02d}"
        error_filter_name = (
            f"trace_enhanced_btds_{period.year}_{period.month:02d}"
            "_clean_error_filters.parquet"
        )
        agency_name = (
            f"trace_enhanced_btds_{period.year}_{period.month:02d}"
            "_clean_error_filters_agency_interdealer.parquet"
        )
        final_name = (
            f"trace_enhanced_btds_{period.year}_{period.month:02d}"
            "_clean_dick_nielsen.parquet"
        )
    work_db = args.work_db_dir / f"error_filters_{period.label}.duckdb"
    return PeriodPaths(
        target_dir=target_dir,
        error_filter_output=target_dir / error_filter_name,
        agency_interdealer_output=target_dir / agency_name,
        final_output=target_dir / final_name,
        work_db=work_db,
    )


def build_error_filter_command(
    args: argparse.Namespace, period: Period, paths: PeriodPaths
) -> list[str]:
    cmd = [
        sys.executable,
        str(args.error_filter_script),
        "--btds-parquet-dir",
        str(args.btds_parquet_dir),
        "--out-dir",
        str(args.out_dir),
        "--log-dir",
        str(args.log_dir),
        "--work-db",
        str(paths.work_db),
        "--target-year",
        str(period.year),
    ]
    if period.month is not None:
        cmd.extend(["--target-month", str(period.month)])
    if args.overwrite:
        cmd.append("--overwrite")
    return cmd


def build_agency_command(
    args: argparse.Namespace, period: Period, paths: PeriodPaths
) -> list[str]:
    cmd = [
        sys.executable,
        str(args.agency_interdealer_script),
        "--input-parquet",
        str(paths.error_filter_output),
        "--out-dir",
        str(args.out_dir),
        "--target-year",
        str(period.year),
    ]
    if period.month is not None:
        cmd.extend(["--target-month", str(period.month)])
    if args.overwrite:
        cmd.append("--overwrite")
    return cmd


def print_plan(args: argparse.Namespace, periods: list[Period]) -> None:
    for period in periods:
        paths = period_paths(args, period)
        print(f"Period: {period.label}")
        print(f"Final output: {paths.final_output}")
        print("Error-filter command:")
        print(f"  {shell_join(build_error_filter_command(args, period, paths))}")
        print("Agency/interdealer command:")
        print(f"  {shell_join(build_agency_command(args, period, paths))}")
        print("Finalize command:")
        print(f"  COPY {paths.agency_interdealer_output} -> {paths.final_output}")


def run_command(cmd: list[str]) -> tuple[int, float, str]:
    started = time.perf_counter()
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail: list[str] = []
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="")
        tail.append(line.rstrip())
        tail = tail[-20:]
    return_code = process.wait()
    runtime = time.perf_counter() - started
    return return_code, runtime, "\n".join(tail)


def read_single_row_csv(path: Path, key_column: str, key_value: str) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row[key_column] == key_value:
                return row
    return {}


def read_reason_count(path: Path, reason: str) -> int:
    if not path.exists():
        return 0
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get("removal_reason") == reason:
                return int(row.get("n_removed", "0") or 0)
    return 0


def read_error_filter_summary(paths: PeriodPaths) -> tuple[int, int, int]:
    path = paths.target_dir / "unified_error_filter_stage_counts.csv"
    if not path.exists():
        return 0, 0, 0
    input_row = read_single_row_csv(path, "stage_name", "remove_blank_cusip_id")
    final_row = read_single_row_csv(path, "stage_name", "post2012_y_reversal")
    with path.open(newline="", encoding="utf-8") as handle:
        removals = sum(
            int(row["rows_removed_in_target_window"] or 0)
            for row in csv.DictReader(handle)
        )
    return (
        int(input_row.get("target_window_rows_before_cleaning", "0") or 0),
        removals,
        int(final_row.get("target_window_rows_after_cleaning", "0") or 0),
    )


def read_final_rows(paths: PeriodPaths) -> int:
    path = paths.target_dir / "agency_interdealer_stage_counts.csv"
    row = read_single_row_csv(path, "stage_name", "final_after_agency_interdealer")
    return int(row.get("n_rows_after", "0") or 0)


def write_manifest_row(manifest_path: Path, row: dict[str, object]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    exists = manifest_path.exists()
    with manifest_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        if not exists:
            writer.writeheader()
        writer.writerow({column: row.get(column, "") for column in MANIFEST_COLUMNS})


def run_period(args: argparse.Namespace, period: Period) -> dict[str, object]:
    paths = period_paths(args, period)
    manifest_path = args.out_dir / "_dick_nielsen_cleaning_manifest.csv"
    started = time.perf_counter()
    timestamp = datetime.now().isoformat(timespec="seconds")

    base_row: dict[str, object] = {
        "target_year": period.year,
        "target_month": "" if period.month is None else f"{period.month:02d}",
        "final_output_path": str(paths.final_output),
        "timestamp": timestamp,
    }

    if paths.final_output.exists() and not args.overwrite:
        row = {
            **base_row,
            "status": "skipped_exists",
            "total_runtime_seconds": 0,
            "error_message": "",
        }
        write_manifest_row(manifest_path, row)
        return row

    paths.target_dir.mkdir(parents=True, exist_ok=True)
    args.work_db_dir.mkdir(parents=True, exist_ok=True)

    error_runtime = 0.0
    agency_runtime = 0.0
    error_message = ""
    status = "success"

    error_cmd = build_error_filter_command(args, period, paths)
    return_code, error_runtime, tail = run_command(error_cmd)
    if return_code != 0:
        status = "failed"
        error_message = f"error filter failed with exit code {return_code}: {tail}"
    else:
        agency_cmd = build_agency_command(args, period, paths)
        return_code, agency_runtime, tail = run_command(agency_cmd)
        if return_code != 0:
            status = "failed"
            error_message = f"agency/interdealer failed with exit code {return_code}: {tail}"

    if status == "success":
        if not paths.agency_interdealer_output.exists():
            status = "failed"
            error_message = f"missing agency/interdealer output: {paths.agency_interdealer_output}"
        else:
            if paths.final_output.exists() and args.overwrite:
                paths.final_output.unlink()
            shutil.copy2(paths.agency_interdealer_output, paths.final_output)

    error_input_rows, error_removals, error_output_rows = read_error_filter_summary(paths)
    agency_counts_path = paths.target_dir / "agency_interdealer_removed_counts_by_reason.csv"
    agency_removals = read_reason_count(
        agency_counts_path, "agency_customer_no_commission"
    )
    interdealer_removals = read_reason_count(
        agency_counts_path, "interdealer_buy_side_duplicate"
    )
    final_cleaned_rows = read_final_rows(paths)

    row = {
        **base_row,
        "status": status,
        "error_filter_input_rows": error_input_rows,
        "error_filter_removals": error_removals,
        "error_filter_output_rows": error_output_rows,
        "agency_removals": agency_removals,
        "interdealer_removals": interdealer_removals,
        "final_cleaned_rows": final_cleaned_rows,
        "error_filter_runtime_seconds": f"{error_runtime:.2f}",
        "agency_interdealer_runtime_seconds": f"{agency_runtime:.2f}",
        "total_runtime_seconds": f"{time.perf_counter() - started:.2f}",
        "error_message": error_message,
    }
    write_manifest_row(manifest_path, row)
    return row


def main() -> int:
    args = parse_args()
    try:
        reject_pilot_output_dir(args.out_dir)
        periods = periods_from_args(args)
    except Exception as exc:
        print(f"argument error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        print_plan(args, periods)
        return 0

    for period in periods:
        row = run_period(args, period)
        print(
            f"period={period.label} status={row['status']} "
            f"final_rows={row.get('final_cleaned_rows', '')} "
            f"final_output={row.get('final_output_path', '')}"
        )
        if row["status"] == "failed" and not args.continue_on_error:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
