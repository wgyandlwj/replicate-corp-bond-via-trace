#!/usr/bin/env python3
"""Batch runner for monthly PERMNO-level daily-equity feature candidates.

Runs script 77 over a requested month range. Supports dry runs with a separate
manifest and chunk-safe production manifest upserts. This creates a reusable
input/characteristic candidate layer, not a TRACE return panel. It does not
create a final panel, drop production rows, construct scaled returns,
cap/winsorize, apply final filters, or construct distance-to-default variables.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def load_constructor() -> Any:
    path = Path(__file__).with_name("77_construct_monthly_daily_equity_features.py")
    spec = importlib.util.spec_from_file_location("monthly_daily_equity_features_constructor", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load constructor from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CONSTRUCTOR = load_constructor()
STAT_COLUMNS = CONSTRUCTOR.STAT_COLUMNS

MANIFEST_COLUMNS = [
    "year",
    "month",
    "status",
    *STAT_COLUMNS,
    "output_path",
    "runtime_seconds",
    "error_message",
]


@dataclass(frozen=True)
class MonthTarget:
    year: int
    month: int

    @property
    def year_month(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run monthly daily-equity feature construction in batches."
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
        "--daily-stock",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/"
            "crsp_daily_stock_validated.parquet"
        ),
    )
    parser.add_argument(
        "--market-index",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_index/"
            "crsp_daily_market_index_validated.parquet"
        ),
    )
    parser.add_argument(
        "--vix-input",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/cboe/"
            "cboe_vix_validated.parquet"
        ),
    )
    parser.add_argument(
        "--permno-universe",
        type=Path,
        default=Path("data/inputs/crsp_stock/crsp_monthly_stock_permno_upload.txt"),
    )
    parser.add_argument(
        "--crsp-monthly-stock",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/"
            "crsp_monthly_stock_validated.csv"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/monthly_daily_equity_features"
        ),
    )
    parser.add_argument("--manifest-output", type=Path)
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_monthly_daily_equity_features_batch_duckdb"),
    )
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


def manifest_output_path(args: argparse.Namespace) -> Path:
    if args.manifest_output is not None:
        return args.manifest_output
    filename = (
        "_monthly_daily_equity_features_dry_run_manifest.csv"
        if args.dry_run
        else "_monthly_daily_equity_features_manifest.csv"
    )
    return args.output_root / filename


def production_manifest_path(args: argparse.Namespace) -> Path:
    return args.output_root / "_monthly_daily_equity_features_manifest.csv"


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    return value


def to_int(value: Any) -> int:
    if value is None:
        return 0
    text = str(value).strip()
    if not text:
        return 0
    return int(float(text))


def read_existing_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def manifest_key(row: dict[str, Any]) -> tuple[int, int]:
    return (to_int(row.get("year")), to_int(row.get("month")))


def validate_unique(rows: list[dict[str, Any]]) -> None:
    keys = [manifest_key(row) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Manifest has duplicate year/month rows")


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows_sorted = sorted(rows, key=lambda row: (to_int(row.get("year")), to_int(row.get("month"))))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in rows_sorted:
            writer.writerow({column: csv_value(row.get(column)) for column in MANIFEST_COLUMNS})


def blank_stats(n_permno_universe: int) -> dict[str, Any]:
    stats = {column: 0 for column in STAT_COLUMNS}
    stats["n_permno_universe"] = n_permno_universe
    stats["n_rows"] = n_permno_universe
    return stats


def base_manifest_row(
    target: CONSTRUCTOR.Target,
    status: str,
    output_path: Path,
    stats: dict[str, Any],
    runtime_seconds: float = 0.0,
    error_message: str = "",
) -> dict[str, Any]:
    row = {
        "year": target.year,
        "month": f"{target.month:02d}",
        "status": status,
        "output_path": str(output_path),
        "runtime_seconds": f"{runtime_seconds:.6f}",
        "error_message": error_message,
    }
    row.update({column: stats.get(column, 0) for column in STAT_COLUMNS})
    return row


def build_targets(args: argparse.Namespace) -> list[CONSTRUCTOR.Target]:
    return [CONSTRUCTOR.Target(month.year, month.month) for month in target_months(args)]


def constructor_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        daily_stock=args.daily_stock,
        market_index=args.market_index,
        vix_input=args.vix_input,
        permno_universe=args.permno_universe,
        crsp_monthly_stock=args.crsp_monthly_stock,
        output_root=args.output_root,
        duckdb_memory_limit=args.duckdb_memory_limit,
        duckdb_temp_dir=args.duckdb_temp_dir,
        overwrite=args.overwrite,
    )


def dry_run_row(
    target: CONSTRUCTOR.Target,
    args: argparse.Namespace,
    n_permno_universe: int,
) -> dict[str, Any]:
    out_path = CONSTRUCTOR.output_path(args.output_root, target)
    status = "skipped_existing" if out_path.exists() and not args.overwrite else "planned"
    return base_manifest_row(target, status, out_path, blank_stats(n_permno_universe))


def run_one(
    con: Any,
    target: CONSTRUCTOR.Target,
    args: argparse.Namespace,
    permnos: list[int],
) -> dict[str, Any]:
    out_path = CONSTRUCTOR.output_path(args.output_root, target)
    start_time = time.monotonic()
    cargs = constructor_args(args)
    if out_path.exists() and not args.overwrite:
        CONSTRUCTOR.load_permno_universe(con, permnos)
        stats = CONSTRUCTOR.collect_stats(con, out_path)
        runtime = time.monotonic() - start_time
        return base_manifest_row(
            target,
            "skipped_existing",
            out_path,
            stats,
            runtime_seconds=runtime,
        )
    stats = CONSTRUCTOR.construct_target(con, target, cargs)
    runtime = time.monotonic() - start_time
    return base_manifest_row(target, "success", out_path, stats, runtime_seconds=runtime)


def upsert_manifest(
    manifest_path: Path,
    new_rows: list[dict[str, Any]],
    requested_keys: set[tuple[int, int]],
) -> list[dict[str, Any]]:
    existing = read_existing_manifest(manifest_path)
    preserved = [row for row in existing if manifest_key(row) not in requested_keys]
    combined = preserved + new_rows
    validate_unique(combined)
    write_manifest(manifest_path, combined)
    return combined


def main() -> None:
    args = parse_args()
    targets = build_targets(args)
    permnos = CONSTRUCTOR.read_permno_universe(args.permno_universe)
    n_permno_universe = len(permnos)
    manifest_path = manifest_output_path(args)
    requested_keys = {(target.year, target.month) for target in targets}
    production_manifest = production_manifest_path(args)
    production_manifest_existed_before = production_manifest.exists()
    production_manifest_mtime_before = (
        production_manifest.stat().st_mtime if production_manifest_existed_before else None
    )

    if args.dry_run:
        rows = [dry_run_row(target, args, n_permno_universe) for target in targets]
        validate_unique(rows)
        write_manifest(manifest_path, rows)
    else:
        con = CONSTRUCTOR.connect(args.duckdb_memory_limit, args.duckdb_temp_dir)
        rows: list[dict[str, Any]] = []
        manifest_rows: list[dict[str, Any]] = []
        for target in targets:
            try:
                row = run_one(con, target, args, permnos)
                rows.append(row)
                if row.get("status") in {"success", "skipped_existing"}:
                    manifest_rows.append(row)
            except Exception as exc:
                out_path = CONSTRUCTOR.output_path(args.output_root, target)
                failed_row = base_manifest_row(
                    target,
                    "failed",
                    out_path,
                    blank_stats(n_permno_universe),
                    error_message=str(exc),
                )
                rows.append(failed_row)
                print(
                    f"Failed {target.year_month}: {exc}",
                    file=sys.stderr,
                )
                if not args.continue_on_error:
                    raise
        if manifest_rows:
            manifest_requested_keys = {manifest_key(row) for row in manifest_rows}
            upsert_manifest(manifest_path, manifest_rows, manifest_requested_keys)

    keys = {manifest_key(row) for row in rows}
    status_counts: dict[str, int] = {}
    for row in rows:
        status = str(row.get("status", ""))
        status_counts[status] = status_counts.get(status, 0) + 1
    total_rows = sum(to_int(row.get("n_rows")) for row in rows)
    production_manifest_untouched = True
    if args.dry_run:
        if production_manifest_existed_before != production_manifest.exists():
            production_manifest_untouched = False
        elif production_manifest_existed_before and production_manifest_mtime_before is not None:
            production_manifest_untouched = (
                production_manifest.stat().st_mtime == production_manifest_mtime_before
            )
    print("Monthly daily-equity feature batch complete.")
    print(f"Dry run: {args.dry_run}")
    print(f"Months in range: {len(targets)}")
    print(f"PERMNO universe size: {n_permno_universe:,}")
    print(f"Planned/processed outputs: {len(rows):,}")
    print(f"Total rows represented: {total_rows:,}")
    print(f"Manifest: {manifest_path}")
    print(f"Unique year/month keys: {len(keys):,}")
    print(f"Duplicate keys: {len(rows) - len(keys):,}")
    print(f"Status counts: {status_counts}")
    if args.dry_run:
        print(f"Production manifest untouched: {production_manifest_untouched}")
    print("Chunk-upsert behavior: preserves rows outside requested range and upserts requested year/month rows.")


if __name__ == "__main__":
    main()
