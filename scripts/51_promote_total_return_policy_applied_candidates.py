#!/usr/bin/env python3
"""Promote validated policy-applied total-return candidates.

This script copies the validated audit-only policy-applied total-return
candidate panels into a production-style candidate layer under data/derived.
It does not recompute returns, change policy logic, create a final single-policy
analysis-ready panel, construct excess returns, subtract risk-free rates, cap or
winsorize returns, modify source audit panels, exclude 144A, filter on grade, or
choose a final endpoint rule.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


EXPECTED_START_YEAR = 2002
EXPECTED_START_MONTH = 8
EXPECTED_END_YEAR = 2020
EXPECTED_END_MONTH = 9
EXPECTED_MONTHS = 218
POLICY_VARIANTS = [
    "baseline_median_w5_10_200",
    "baseline_median_w5_10_200_non_extreme",
    "baseline_median_w5_1_200",
    "robustness_vwap_w5_10_200",
    "comparison_last_w5_10_200",
    "coverage_median_w10_10_200",
]
POLICY_ORDER = {policy: index for index, policy in enumerate(POLICY_VARIANTS)}
EXPECTED_MONTH_POLICY_OUTPUTS = EXPECTED_MONTHS * len(POLICY_VARIANTS)
MANIFEST_COLUMNS = [
    "year",
    "month",
    "policy_variant",
    "status",
    "n_rows",
    "n_unique_cusip_id",
    "n_unique_bond_sym_id",
    "n_extreme_total_returns",
    "n_abs_gt_100pct",
    "n_endpoint_price_flagged_lt10",
    "n_endpoint_price_flagged_gt200",
    "n_144a_y",
    "n_unknown_grade",
    "duplicate_keys",
    "policy_violations",
    "accidental_excess_return_column_present",
    "accidental_risk_free_return_column_present",
    "accidental_scaled_return_column_present",
    "source_audit_path",
    "output_path",
    "runtime_seconds",
    "error_message",
]
STAT_COLUMNS = [
    "n_rows",
    "n_unique_cusip_id",
    "n_unique_bond_sym_id",
    "n_extreme_total_returns",
    "n_abs_gt_100pct",
    "n_endpoint_price_flagged_lt10",
    "n_endpoint_price_flagged_gt200",
    "n_144a_y",
    "n_unknown_grade",
    "duplicate_keys",
    "policy_violations",
    "accidental_excess_return_column_present",
    "accidental_risk_free_return_column_present",
    "accidental_scaled_return_column_present",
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
        description="Promote validated policy-applied total-return candidates."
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
        "--audit-manifest",
        type=Path,
        default=Path(
            "data/audit/phase2/total_return_policy_applied_full/"
            "_total_return_policy_applied_manifest.csv"
        ),
    )
    parser.add_argument(
        "--validation-dir",
        type=Path,
        default=Path(
            "data/audit/phase2/total_return_policy_applied_full_validation"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/"
            "total_return_policy_applied_candidates"
        ),
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        default=None,
        help=(
            "Manifest output path. Defaults to the canonical candidate manifest, "
            "or to a dry-run manifest when --dry-run is supplied."
        ),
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


def planned_policies(args: argparse.Namespace) -> list[str]:
    if args.policy_variant:
        return [args.policy_variant]
    return POLICY_VARIANTS


def to_int(value: Any) -> int:
    if value is None:
        return 0
    text = str(value).strip()
    if not text:
        return 0
    return int(float(text))


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    return value


def bool_from_csv(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def manifest_output_path(args: argparse.Namespace) -> Path:
    if args.manifest_output is not None:
        return args.manifest_output
    filename = (
        "_total_return_policy_applied_candidates_dry_run_manifest.csv"
        if args.dry_run
        else "_total_return_policy_applied_candidates_manifest.csv"
    )
    return args.output_root / filename


def output_path(output_root: Path, target: MonthTarget, policy_variant: str) -> Path:
    return (
        output_root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"policy_variant={policy_variant}"
        / (
            f"trace_total_return_policy_applied_candidates_"
            f"{target.year:04d}_{target.month:02d}_{policy_variant}.parquet"
        )
    )


def manifest_key(row: dict[str, Any]) -> tuple[int, int, str]:
    return int(row["year"]), int(row["month"]), str(row["policy_variant"])


def normalize_manifest_row(row: dict[str, Any]) -> dict[str, Any]:
    normalized = {column: row.get(column, "") for column in MANIFEST_COLUMNS}
    normalized["year"] = int(normalized["year"])
    normalized["month"] = f"{int(normalized['month']):02d}"
    normalized["policy_variant"] = str(normalized["policy_variant"])
    return normalized


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    normalized_rows = [normalize_manifest_row(row) for row in rows]
    seen: set[tuple[int, int, str]] = set()
    duplicates: list[str] = []
    for row in normalized_rows:
        key = manifest_key(row)
        if key in seen:
            duplicates.append(f"{key[0]}-{key[1]:02d}/{key[2]}")
        seen.add(key)
    if duplicates:
        raise ValueError(
            "Manifest would contain duplicate year/month/policy_variant keys: "
            + ", ".join(sorted(set(duplicates)))
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(
            sorted(
                normalized_rows,
                key=lambda row: (
                    int(row["year"]),
                    int(row["month"]),
                    POLICY_ORDER.get(str(row["policy_variant"]), 999),
                ),
            )
        )
    print(f"Wrote {path}")


def load_existing_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = [normalize_manifest_row(row) for row in csv.DictReader(handle)]
    seen: set[tuple[int, int, str]] = set()
    duplicates: list[str] = []
    for row in rows:
        key = manifest_key(row)
        if key in seen:
            duplicates.append(f"{key[0]}-{key[1]:02d}/{key[2]}")
        seen.add(key)
    if duplicates:
        raise ValueError(
            "Existing manifest contains duplicate year/month/policy_variant keys: "
            + ", ".join(sorted(set(duplicates)))
        )
    return rows


def write_batch_manifest(
    path: Path, current_rows: list[dict[str, Any]], dry_run: bool
) -> None:
    if dry_run:
        write_manifest(path, current_rows)
        return
    by_key = {manifest_key(row): row for row in load_existing_manifest(path)}
    for row in current_rows:
        by_key[manifest_key(row)] = normalize_manifest_row(row)
    write_manifest(path, [by_key[key] for key in sorted(by_key)])


def read_audit_manifest(path: Path) -> dict[tuple[int, int, str], dict[str, Any]]:
    rows: dict[tuple[int, int, str], dict[str, Any]] = {}
    duplicates: list[str] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            year = to_int(raw.get("year"))
            month = to_int(raw.get("month"))
            validate_month(year, month)
            policy_variant = str(raw.get("policy_variant", "")).strip()
            row = dict(raw)
            row["year"] = year
            row["month"] = month
            row["policy_variant"] = policy_variant
            key = (year, month, policy_variant)
            if key in rows:
                duplicates.append(f"{year:04d}-{month:02d}/{policy_variant}")
            rows[key] = row
    if duplicates:
        raise ValueError(
            "Audit manifest contains duplicate year/month/policy_variant keys: "
            + ", ".join(sorted(set(duplicates)))
        )
    return rows


def preflight_validation(validation_dir: Path, audit_manifest_rows: dict[tuple[int, int, str], dict[str, Any]]) -> str:
    validation_path = validation_dir / "policy_applied_manifest_validation.csv"
    if not validation_path.exists():
        raise FileNotFoundError(f"Validation report not found: {validation_path}")
    with validation_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(f"Expected one validation row in {validation_path}, got {len(rows)}")
    row = rows[0]
    checks = {
        "validation_pass": bool_from_csv(row.get("validation_pass")),
        "n_manifest_rows": to_int(row.get("n_manifest_rows")) == EXPECTED_MONTH_POLICY_OUTPUTS,
        "n_unique_year_month_policy_variant_keys": (
            to_int(row.get("n_unique_year_month_policy_variant_keys"))
            == EXPECTED_MONTH_POLICY_OUTPUTS
        ),
        "n_duplicate_manifest_keys": to_int(row.get("n_duplicate_manifest_keys")) == 0,
        "n_expected_months": to_int(row.get("n_expected_months")) == EXPECTED_MONTHS,
        "n_expected_policy_variants": (
            to_int(row.get("n_expected_policy_variants")) == len(POLICY_VARIANTS)
        ),
        "n_expected_month_policy_outputs": (
            to_int(row.get("n_expected_month_policy_outputs"))
            == EXPECTED_MONTH_POLICY_OUTPUTS
        ),
        "n_failed": to_int(row.get("n_failed")) == 0,
        "n_output_files_readable": (
            to_int(row.get("n_output_files_readable"))
            == EXPECTED_MONTH_POLICY_OUTPUTS
        ),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(
            "Promotion preflight validation failed checks: " + ", ".join(failed)
        )
    if len(audit_manifest_rows) != EXPECTED_MONTH_POLICY_OUTPUTS:
        raise ValueError(
            "Audit manifest must contain "
            f"{EXPECTED_MONTH_POLICY_OUTPUTS:,} unique rows, got "
            f"{len(audit_manifest_rows):,}"
        )
    return f"PASS ({validation_path})"


def promotion_row(
    source_row: dict[str, Any] | None,
    target: MonthTarget,
    policy_variant: str,
    output_root: Path,
    status: str,
    runtime_seconds: float | str = "",
    error_message: str = "",
) -> dict[str, Any]:
    row = {column: "" for column in MANIFEST_COLUMNS}
    row["year"] = target.year
    row["month"] = f"{target.month:02d}"
    row["policy_variant"] = policy_variant
    row["status"] = status
    row["output_path"] = str(output_path(output_root, target, policy_variant))
    row["runtime_seconds"] = runtime_seconds
    row["error_message"] = error_message
    if source_row is not None:
        row["source_audit_path"] = source_row.get("output_path", "")
        for column in STAT_COLUMNS:
            row[column] = source_row.get(column, "")
    return row


def requested_pairs(
    months: list[MonthTarget], policies: list[str]
) -> list[tuple[MonthTarget, str]]:
    return [(target, policy_variant) for target in months for policy_variant in policies]


def promote_pair(
    source_row: dict[str, Any],
    target: MonthTarget,
    policy_variant: str,
    output_root: Path,
    overwrite: bool,
) -> tuple[str, float, str]:
    source_path = Path(str(source_row.get("output_path", "")))
    out_path = output_path(output_root, target, policy_variant)
    if not source_path.exists():
        return "failed", 0.0, f"source audit panel missing: {source_path}"
    if out_path.exists() and not overwrite:
        return "skipped_exists", 0.0, ""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if out_path.exists() and overwrite:
        out_path.unlink()
    shutil.copy2(source_path, out_path)
    runtime = time.perf_counter() - started
    return "success", runtime, ""


def main() -> int:
    args = parse_args()
    manifest_output = manifest_output_path(args)
    if not args.audit_manifest.exists():
        raise FileNotFoundError(f"Audit manifest not found: {args.audit_manifest}")

    audit_manifest_rows = read_audit_manifest(args.audit_manifest)
    preflight_status = preflight_validation(args.validation_dir, audit_manifest_rows)

    months = target_months(args)
    policies = planned_policies(args)
    pairs = requested_pairs(months, policies)

    rows: list[dict[str, Any]] = []
    had_failure = False
    production_manifest_touched = False
    if args.dry_run:
        for target, policy_variant in pairs:
            source_row = audit_manifest_rows.get((target.year, target.month, policy_variant))
            out_path = output_path(args.output_root, target, policy_variant)
            if source_row is None:
                status = "failed"
                error_message = "source audit manifest row missing"
            elif not Path(str(source_row.get("output_path", ""))).exists():
                status = "failed"
                error_message = f"source audit panel missing: {source_row.get('output_path', '')}"
            else:
                status = "skipped_exists" if out_path.exists() and not args.overwrite else "planned"
                error_message = ""
            rows.append(
                promotion_row(
                    source_row,
                    target,
                    policy_variant,
                    args.output_root,
                    status,
                    error_message=error_message,
                )
            )
        write_batch_manifest(manifest_output, rows, dry_run=True)
    else:
        for target, policy_variant in pairs:
            source_row = audit_manifest_rows.get((target.year, target.month, policy_variant))
            if source_row is None:
                row = promotion_row(
                    None,
                    target,
                    policy_variant,
                    args.output_root,
                    "failed",
                    error_message="source audit manifest row missing",
                )
                rows.append(row)
                had_failure = True
                if not args.continue_on_error:
                    break
                continue

            status, runtime, error_message = promote_pair(
                source_row, target, policy_variant, args.output_root, args.overwrite
            )
            rows.append(
                promotion_row(
                    source_row,
                    target,
                    policy_variant,
                    args.output_root,
                    status,
                    runtime_seconds=runtime,
                    error_message=error_message,
                )
            )
            if status == "failed":
                had_failure = True
                if not args.continue_on_error:
                    break
        write_batch_manifest(manifest_output, rows, dry_run=False)
        production_manifest_touched = True
        if had_failure and not args.continue_on_error:
            raise SystemExit(1)

    status_counts: dict[str, int] = {}
    for row in rows:
        status = str(row["status"])
        status_counts[status] = status_counts.get(status, 0) + 1
    unique_keys = {(int(row["year"]), int(row["month"]), row["policy_variant"]) for row in rows}

    print("")
    print("Total-return policy-applied candidate promotion")
    print(f"  dry run: {args.dry_run}")
    print(f"  months in range: {len(months):,}")
    print(f"  policy variants: {len(policies):,}")
    print(f"  planned outputs: {len(rows):,}")
    for status in sorted(status_counts):
        print(f"  {status}: {status_counts[status]:,}")
    print(f"  unique year/month/policy_variant keys in this run: {len(unique_keys):,}")
    print(f"  promotion preflight validation: {preflight_status}")
    print(f"  manifest: {manifest_output}")
    print(f"  production manifest touched: {production_manifest_touched}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
