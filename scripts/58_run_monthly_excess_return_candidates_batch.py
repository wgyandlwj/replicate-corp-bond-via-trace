#!/usr/bin/env python3
"""Batch runner for monthly excess-return candidate construction.

Runs scripts/57_construct_monthly_excess_return_candidates.py over a requested
month range and policy variants. Supports dry runs with a separate manifest and
chunk-safe production manifest upserts.

It does not construct scaled returns, apply caps or winsorization, drop rows,
exclude 144A, filter on grade, choose a final endpoint rule, create a final
single-policy panel, or modify existing total-return/policy-applied files.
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
    path = Path(__file__).with_name("57_construct_monthly_excess_return_candidates.py")
    spec = importlib.util.spec_from_file_location("excess_return_constructor", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load constructor from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CONSTRUCTOR = load_constructor()
POLICY_VARIANTS = CONSTRUCTOR.POLICY_VARIANTS

MANIFEST_COLUMNS = [
    "year",
    "month",
    "policy_variant",
    "status",
    "n_rows",
    "n_simple_rf1m_available",
    "n_treasury_tenor_matched_available",
    "n_maturity_join_available",
    "n_treasury_tenor_assigned",
    "n_treasury_return_available",
    "n_rf1m_available",
    "n_simple_rf1m_excess_extreme",
    "n_treasury_tenor_matched_excess_extreme",
    "n_total_return_extreme",
    "n_missing_maturity",
    "n_missing_treasury_return",
    "n_missing_rf1m",
    "n_30y_tenor",
    "n_2009_01_30y_warning_tenor",
    "duplicate_keys",
    "total_return_changed_count",
    "price_return_changed_count",
    "coupon_return_component_changed_count",
    "accidental_scaled_return_column_present",
    "accidental_final_return_column_present",
    "cap_or_winsor_column_present",
    "output_path",
    "runtime_seconds",
    "error_message",
]

STAT_COLUMNS = [
    "n_rows",
    "n_simple_rf1m_available",
    "n_treasury_tenor_matched_available",
    "n_maturity_join_available",
    "n_treasury_tenor_assigned",
    "n_treasury_return_available",
    "n_rf1m_available",
    "n_simple_rf1m_excess_extreme",
    "n_treasury_tenor_matched_excess_extreme",
    "n_total_return_extreme",
    "n_missing_maturity",
    "n_missing_treasury_return",
    "n_missing_rf1m",
    "n_30y_tenor",
    "n_2009_01_30y_warning_tenor",
    "duplicate_keys",
    "total_return_changed_count",
    "price_return_changed_count",
    "coupon_return_component_changed_count",
    "accidental_scaled_return_column_present",
    "accidental_final_return_column_present",
    "cap_or_winsor_column_present",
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
        description="Run monthly excess-return candidate construction in batches."
    )
    parser.add_argument("--start-year", type=int)
    parser.add_argument("--start-month", type=int)
    parser.add_argument("--end-year", type=int)
    parser.add_argument("--end-month", type=int)
    parser.add_argument("--target-year", type=int)
    parser.add_argument("--target-month", type=int)
    parser.add_argument("--policy-variant", choices=POLICY_VARIANTS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--promoted-manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/"
            "total_return_policy_applied_candidates/"
            "_total_return_policy_applied_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--promoted-root",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/"
            "total_return_policy_applied_candidates"
        ),
    )
    parser.add_argument(
        "--total-return-root",
        type=Path,
        default=Path("data/derived/monthly_returns/trace/total_return_candidates"),
    )
    parser.add_argument(
        "--risk-free-input",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/risk_free/"
            "monthly_crsp_risk_free_returns_validated.csv"
        ),
    )
    parser.add_argument(
        "--fixed-term-input",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/risk_free/"
            "monthly_crsp_fixed_term_treasury_returns_validated.csv"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/derived/monthly_returns/trace/excess_return_candidates"),
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        default=None,
        help="Override manifest path. Defaults to production or dry-run manifest.",
    )
    parser.add_argument("--duckdb-memory-limit", default="8GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_excess_return_candidates_batch_duckdb"),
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


def selected_policies(args: argparse.Namespace) -> list[str]:
    return [args.policy_variant] if args.policy_variant else POLICY_VARIANTS


def manifest_output_path(args: argparse.Namespace) -> Path:
    if args.manifest_output is not None:
        return args.manifest_output
    filename = (
        "_excess_return_candidates_dry_run_manifest.csv"
        if args.dry_run
        else "_excess_return_candidates_manifest.csv"
    )
    return args.output_root / filename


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


def read_promoted_manifest(path: Path) -> dict[tuple[int, int, str], dict[str, Any]]:
    rows: dict[tuple[int, int, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            year = to_int(raw.get("year"))
            month = to_int(raw.get("month"))
            policy = str(raw.get("policy_variant", "")).strip()
            rows[(year, month, policy)] = {
                **raw,
                "year": year,
                "month": month,
                "policy_variant": policy,
                "n_rows": to_int(raw.get("n_rows")),
            }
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


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows_sorted = sorted(
        rows,
        key=lambda row: (
            to_int(row.get("year")),
            to_int(row.get("month")),
            POLICY_VARIANTS.index(str(row.get("policy_variant")))
            if str(row.get("policy_variant")) in POLICY_VARIANTS
            else 999,
        ),
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in rows_sorted:
            writer.writerow({column: csv_value(row.get(column)) for column in MANIFEST_COLUMNS})


def validate_unique(rows: list[dict[str, Any]]) -> None:
    keys = [manifest_key(row) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Manifest has duplicate year/month/policy_variant rows")


def blank_stats(n_rows: int) -> dict[str, Any]:
    stats = {column: 0 for column in STAT_COLUMNS}
    stats["n_rows"] = n_rows
    stats["accidental_scaled_return_column_present"] = False
    stats["accidental_final_return_column_present"] = False
    stats["cap_or_winsor_column_present"] = False
    return stats


def base_manifest_row(
    target: Any,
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


def dry_run_row(
    target: Any,
    args: argparse.Namespace,
    promoted_rows: dict[tuple[int, int, str], dict[str, Any]],
) -> dict[str, Any]:
    out_path = CONSTRUCTOR.output_path(args.output_root, target)
    promoted = promoted_rows.get((target.year, target.month, target.policy_variant))
    n_rows = to_int(promoted.get("n_rows")) if promoted else 0
    status = "skipped_existing" if out_path.exists() and not args.overwrite else "planned"
    return base_manifest_row(target, status, out_path, blank_stats(n_rows))


def run_one(
    con: Any,
    target: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    out_path = CONSTRUCTOR.output_path(args.output_root, target)
    input_path = CONSTRUCTOR.promoted_input_path(args.promoted_root, target)
    start_time = time.monotonic()
    if out_path.exists() and not args.overwrite:
        stats = CONSTRUCTOR.collect_stats(con, target, input_path, out_path)
        runtime = time.monotonic() - start_time
        return base_manifest_row(
            target,
            "skipped_existing",
            out_path,
            stats,
            runtime_seconds=runtime,
        )
    stats = CONSTRUCTOR.construct_target(
        con,
        target,
        args.promoted_root,
        args.total_return_root,
        args.risk_free_input,
        args.fixed_term_input,
        args.output_root,
        overwrite=args.overwrite,
    )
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


def build_targets(args: argparse.Namespace) -> list[Any]:
    months = target_months(args)
    policies = selected_policies(args)
    return [
        CONSTRUCTOR.Target(month.year, month.month, policy)
        for month in months
        for policy in policies
    ]


def main() -> None:
    args = parse_args()
    targets = build_targets(args)
    promoted_rows = read_promoted_manifest(args.promoted_manifest)
    manifest_path = manifest_output_path(args)
    requested_keys = {(target.year, target.month, target.policy_variant) for target in targets}

    if args.dry_run:
        rows = [dry_run_row(target, args, promoted_rows) for target in targets]
        validate_unique(rows)
        write_manifest(manifest_path, rows)
    else:
        con = CONSTRUCTOR.connect(args.duckdb_memory_limit, args.duckdb_temp_dir)
        rows: list[dict[str, Any]] = []
        for target in targets:
            try:
                rows.append(run_one(con, target, args))
            except Exception as exc:
                if not args.continue_on_error:
                    raise
                out_path = CONSTRUCTOR.output_path(args.output_root, target)
                rows.append(
                    base_manifest_row(
                        target,
                        "failed",
                        out_path,
                        blank_stats(0),
                        error_message=str(exc),
                    )
                )
        upsert_manifest(manifest_path, rows, requested_keys)

    total_rows = sum(to_int(row.get("n_rows")) for row in rows)
    status_counts: dict[str, int] = {}
    for row in rows:
        status = str(row.get("status", ""))
        status_counts[status] = status_counts.get(status, 0) + 1
    print("Monthly excess-return candidate batch complete.")
    print(f"Dry run: {args.dry_run}")
    print(f"Manifest: {manifest_path}")
    print(f"Rows in manifest chunk: {len(rows)}")
    print(f"Unique year/month/policy_variant keys: {len({manifest_key(row) for row in rows})}")
    print(f"Total rows represented: {total_rows}")
    print(f"Status counts: {status_counts}")


if __name__ == "__main__":
    main()
