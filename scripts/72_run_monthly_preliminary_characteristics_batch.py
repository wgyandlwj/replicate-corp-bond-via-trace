#!/usr/bin/env python3
"""Batch runner for preliminary-characteristics candidate construction.

Runs script 71 over a requested target-period month range for the baseline
policy. Supports dry runs with a separate manifest and chunk-safe production
manifest upserts.

This remains a candidate layer. It does not create a final panel, drop rows,
construct scaled returns, apply caps/winsorization, choose final filters, or
modify source return candidate files.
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
    path = Path(__file__).with_name("71_construct_monthly_preliminary_characteristics.py")
    spec = importlib.util.spec_from_file_location("preliminary_characteristics_constructor", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load constructor from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CONSTRUCTOR = load_constructor()
POLICY_VARIANT = CONSTRUCTOR.POLICY_VARIANT
STAT_COLUMNS = CONSTRUCTOR.STAT_COLUMNS

MANIFEST_COLUMNS = [
    "year",
    "month",
    "policy_variant",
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
        description="Run monthly preliminary-characteristics construction in batches."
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
        "--excess-return-manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/excess_return_candidates/"
            "_excess_return_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--excess-return-root",
        type=Path,
        default=Path("data/derived/monthly_returns/trace/excess_return_candidates"),
    )
    parser.add_argument(
        "--bond-crsp-link",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/firm_linkage/"
            "bond_crsp_link_target_baseline_normalized.csv"
        ),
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
        "--crsp-stock-header",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/"
            "crsp_stock_header_validated.csv"
        ),
    )
    parser.add_argument(
        "--crsp-stock-events-names",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/"
            "crsp_stock_events_names_validated.csv"
        ),
    )
    parser.add_argument(
        "--ccm-link",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/firm_linkage/"
            "ccm_link_history_validated.csv"
        ),
    )
    parser.add_argument(
        "--compustat-annual",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/compustat/"
            "compustat_funda_validated.csv"
        ),
    )
    parser.add_argument(
        "--compustat-quarterly",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/compustat/"
            "compustat_fundq_validated.csv"
        ),
    )
    parser.add_argument(
        "--monthly-daily-equity-features-manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/monthly_daily_equity_features/"
            "_monthly_daily_equity_features_manifest.csv"
        ),
    )
    parser.add_argument(
        "--monthly-daily-equity-features-root",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/monthly_daily_equity_features"
        ),
    )
    parser.add_argument(
        "--risk-free",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/risk_free/"
            "monthly_crsp_risk_free_returns_validated.csv"
        ),
    )
    parser.add_argument(
        "--fixed-term-treasury",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/risk_free/"
            "monthly_crsp_fixed_term_treasury_returns_validated.csv"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/preliminary_characteristics_candidates"
        ),
    )
    parser.add_argument("--manifest-output", type=Path)
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_preliminary_characteristics_candidates_batch_duckdb"),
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
        "_preliminary_characteristics_candidates_dry_run_manifest.csv"
        if args.dry_run
        else "_preliminary_characteristics_candidates_manifest.csv"
    )
    return args.output_root / filename


def production_manifest_path(args: argparse.Namespace) -> Path:
    return args.output_root / "_preliminary_characteristics_candidates_manifest.csv"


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


def read_excess_manifest(path: Path) -> dict[tuple[int, int, str], dict[str, Any]]:
    rows: dict[tuple[int, int, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            year = to_int(raw.get("year"))
            month = to_int(raw.get("month"))
            policy = str(raw.get("policy_variant", "")).strip()
            rows[(year, month, policy)] = raw
    return rows


def read_existing_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def manifest_key(row: dict[str, Any]) -> tuple[int, int, str]:
    return (
        to_int(row.get("year")),
        to_int(row.get("month")),
        str(row.get("policy_variant", "")).strip(),
    )


def validate_unique(rows: list[dict[str, Any]]) -> None:
    keys = [manifest_key(row) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Manifest has duplicate year/month/policy_variant rows")


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows_sorted = sorted(
        rows,
        key=lambda row: (
            to_int(row.get("year")),
            to_int(row.get("month")),
            str(row.get("policy_variant", "")),
        ),
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in rows_sorted:
            writer.writerow({column: csv_value(row.get(column)) for column in MANIFEST_COLUMNS})


def blank_stats(n_rows: int) -> dict[str, Any]:
    stats = {column: 0 for column in STAT_COLUMNS}
    stats["n_rows"] = n_rows
    stats["accidental_scaled_return_column_present"] = False
    stats["accidental_final_return_column_present"] = False
    stats["cap_or_winsor_column_present"] = False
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
        "policy_variant": target.policy_variant,
        "status": status,
        "output_path": str(output_path),
        "runtime_seconds": f"{runtime_seconds:.6f}",
        "error_message": error_message,
    }
    row.update({column: stats.get(column, 0) for column in STAT_COLUMNS})
    return row


def build_targets(args: argparse.Namespace) -> list[CONSTRUCTOR.Target]:
    return [
        CONSTRUCTOR.Target(month.year, month.month, POLICY_VARIANT)
        for month in target_months(args)
    ]


def constructor_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        excess_return_root=args.excess_return_root,
        excess_return_manifest=args.excess_return_manifest,
        bond_crsp_link=args.bond_crsp_link,
        crsp_monthly_stock=args.crsp_monthly_stock,
        crsp_stock_header=args.crsp_stock_header,
        crsp_stock_events_names=args.crsp_stock_events_names,
        ccm_link=args.ccm_link,
        compustat_annual=args.compustat_annual,
        compustat_quarterly=args.compustat_quarterly,
        monthly_daily_equity_features_manifest=args.monthly_daily_equity_features_manifest,
        monthly_daily_equity_features_root=args.monthly_daily_equity_features_root,
        risk_free=args.risk_free,
        fixed_term_treasury=args.fixed_term_treasury,
        output_root=args.output_root,
        duckdb_memory_limit=args.duckdb_memory_limit,
        duckdb_temp_dir=args.duckdb_temp_dir,
        overwrite=args.overwrite,
    )


def dry_run_row(
    target: CONSTRUCTOR.Target,
    args: argparse.Namespace,
    excess_rows: dict[tuple[int, int, str], dict[str, Any]],
) -> dict[str, Any]:
    out_path = CONSTRUCTOR.output_path(args.output_root, target)
    source = excess_rows.get((target.year, target.month, target.policy_variant))
    n_rows = to_int(source.get("n_rows")) if source else 0
    status = "skipped_existing" if out_path.exists() and not args.overwrite else "planned"
    return base_manifest_row(target, status, out_path, blank_stats(n_rows))


def run_one(
    con: Any,
    target: CONSTRUCTOR.Target,
    args: argparse.Namespace,
) -> dict[str, Any]:
    out_path = CONSTRUCTOR.output_path(args.output_root, target)
    start_time = time.monotonic()
    cargs = constructor_args(args)
    if out_path.exists() and not args.overwrite:
        stats = CONSTRUCTOR.collect_stats(con, target, args.excess_return_root, out_path)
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
    requested_keys: set[tuple[int, int, str]],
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
    excess_rows = read_excess_manifest(args.excess_return_manifest)
    manifest_path = manifest_output_path(args)
    requested_keys = {(target.year, target.month, target.policy_variant) for target in targets}
    production_manifest_existed_before = production_manifest_path(args).exists()
    production_manifest_mtime_before = (
        production_manifest_path(args).stat().st_mtime
        if production_manifest_existed_before
        else None
    )

    if args.dry_run:
        rows = [dry_run_row(target, args, excess_rows) for target in targets]
        validate_unique(rows)
        write_manifest(manifest_path, rows)
    else:
        con = CONSTRUCTOR.connect(args.duckdb_memory_limit, args.duckdb_temp_dir)
        rows: list[dict[str, Any]] = []
        manifest_rows: list[dict[str, Any]] = []
        for target in targets:
            try:
                row = run_one(con, target, args)
                rows.append(row)
                if row.get("status") in {"success", "skipped_existing"}:
                    manifest_rows.append(row)
            except Exception as exc:
                out_path = CONSTRUCTOR.output_path(args.output_root, target)
                failed_row = base_manifest_row(
                    target,
                    "failed",
                    out_path,
                    blank_stats(0),
                    error_message=str(exc),
                )
                rows.append(failed_row)
                print(f"Failed {target.year_month}: {exc}", file=sys.stderr)
                if not args.continue_on_error:
                    raise
        if manifest_rows:
            manifest_requested_keys = {manifest_key(row) for row in manifest_rows}
            upsert_manifest(manifest_path, manifest_rows, manifest_requested_keys)

    total_rows = sum(to_int(row.get("n_rows")) for row in rows)
    keys = {manifest_key(row) for row in rows}
    status_counts: dict[str, int] = {}
    for row in rows:
        status = str(row.get("status", ""))
        status_counts[status] = status_counts.get(status, 0) + 1
    production_manifest = production_manifest_path(args)
    production_manifest_untouched = True
    if args.dry_run:
        if production_manifest_existed_before != production_manifest.exists():
            production_manifest_untouched = False
        elif production_manifest_existed_before and production_manifest_mtime_before is not None:
            production_manifest_untouched = (
                production_manifest.stat().st_mtime == production_manifest_mtime_before
            )
    print("Monthly preliminary-characteristics candidate batch complete.")
    print(f"Dry run: {args.dry_run}")
    print(f"Policy variant: {POLICY_VARIANT}")
    print(f"Manifest: {manifest_path}")
    print(f"Rows in manifest chunk: {len(rows)}")
    print(f"Unique year/month/policy_variant keys: {len(keys)}")
    print(f"Total rows represented: {total_rows}")
    print(f"Status counts: {status_counts}")
    if args.dry_run:
        print(f"Production manifest untouched: {production_manifest_untouched}")


if __name__ == "__main__":
    main()
