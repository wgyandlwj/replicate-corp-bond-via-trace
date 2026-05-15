#!/usr/bin/env python3
"""Batch runner for monthly TRACE endpoint-pair candidate construction.

Runs scripts/32_construct_monthly_endpoint_pair_candidates.py one current month
at a time. The runner does not construct returns, coupon cash flows, price
returns, price caps, 144A exclusions, grade filters, or a final canonical
endpoint rule.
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

import duckdb


MANIFEST_COLUMNS = [
    "year",
    "month",
    "status",
    "n_pair_rows_total",
    "n_pair_return_ready_rows_total",
    "n_rules",
    "n_last_w5_pairs",
    "n_median_w5_pairs",
    "n_vwap_w5_pairs",
    "n_median_w10_pairs",
    "n_price_valid_positive_pairs",
    "n_price_valid_1_200_pairs",
    "n_price_valid_1_500_pairs",
    "n_price_valid_10_200_pairs",
    "n_price_valid_10_500_pairs",
    "n_either_endpoint_lt_1",
    "n_either_endpoint_lt_10",
    "n_either_endpoint_gt_200",
    "n_either_endpoint_gt_500",
    "n_either_endpoint_gt_1000",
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

    @property
    def year_month(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"

    @property
    def previous(self) -> "MonthTarget":
        if self.month == 1:
            return MonthTarget(self.year - 1, 12)
        return MonthTarget(self.year, self.month - 1)

    @property
    def previous_year_month(self) -> str:
        return self.previous.year_month


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run monthly TRACE endpoint-pair candidate construction by month."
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
        "--endpoint-manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_prices/trace/endpoint_candidates/"
            "_monthly_endpoint_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--constructor-script",
        type=Path,
        default=Path("scripts/32_construct_monthly_endpoint_pair_candidates.py"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/derived/monthly_prices/trace/endpoint_pairs"),
    )
    parser.add_argument(
        "--audit-root",
        type=Path,
        default=Path("data/audit/phase2/monthly_endpoint_pairs_batch"),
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


def qstr(value: str | Path) -> str:
    text = str(value)
    return "'" + text.replace("'", "''") + "'"


def to_int(value: Any) -> int:
    if value is None:
        return 0
    text = str(value).strip()
    if not text:
        return 0
    return int(float(text))


def read_endpoint_manifest(path: Path) -> dict[str, Path]:
    rows: dict[str, Path] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            year = to_int(row.get("year"))
            month = to_int(row.get("month"))
            status = str(row.get("status", "")).strip()
            output_path = str(row.get("output_path", "")).strip()
            if output_path and status != "failed":
                rows[f"{year:04d}-{month:02d}"] = Path(output_path)
    if not rows:
        raise ValueError(f"No endpoint candidate rows found in {path}")
    return rows


def output_path(output_root: Path, target: MonthTarget) -> Path:
    return (
        output_root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"trace_monthly_endpoint_pairs_{target.year:04d}_{target.month:02d}.parquet"
    )


def month_audit_dir(audit_root: Path, target: MonthTarget) -> Path:
    return audit_root / f"year={target.year:04d}" / f"month={target.month:02d}"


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


def summarize_pair_file(target: MonthTarget, status: str, out_path: Path) -> dict[str, Any]:
    row = blank_row(target, status, out_path)
    if not out_path.exists():
        row["error_message"] = f"output_missing: {out_path}"
        return row

    con = duckdb.connect()
    try:
        stats = con.execute(
            f"""
            SELECT
                count(*)::BIGINT AS n_pair_rows_total,
                sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_pair_return_ready_rows_total,
                count(DISTINCT rule_id)::BIGINT AS n_rules,
                sum(CASE WHEN rule_id = 'last_w5'
                    THEN 1 ELSE 0 END)::BIGINT AS n_last_w5_pairs,
                sum(CASE WHEN rule_id = 'median_w5'
                    THEN 1 ELSE 0 END)::BIGINT AS n_median_w5_pairs,
                sum(CASE WHEN rule_id = 'vwap_w5'
                    THEN 1 ELSE 0 END)::BIGINT AS n_vwap_w5_pairs,
                sum(CASE WHEN rule_id = 'median_w10'
                    THEN 1 ELSE 0 END)::BIGINT AS n_median_w10_pairs,
                sum(CASE WHEN coalesce(price_valid_positive_pair_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_positive_pairs,
                sum(CASE WHEN coalesce(price_valid_1_200_pair_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_1_200_pairs,
                sum(CASE WHEN coalesce(price_valid_1_500_pair_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_1_500_pairs,
                sum(CASE WHEN coalesce(price_valid_10_200_pair_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_10_200_pairs,
                sum(CASE WHEN coalesce(price_valid_10_500_pair_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_10_500_pairs,
                sum(CASE WHEN coalesce(either_endpoint_price_flagged_lt_1, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_lt_1,
                sum(CASE WHEN coalesce(either_endpoint_price_flagged_lt_10, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_lt_10,
                sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_200, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_gt_200,
                sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_500, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_gt_500,
                sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_1000, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_gt_1000
            FROM read_parquet({qstr(out_path)})
            """
        ).fetchone()
        columns = [item[0] for item in con.description]
        row.update(dict(zip(columns, stats)))
    except Exception as exc:  # noqa: BLE001 - preserve status and report.
        row["error_message"] = f"summary_failed: {exc}"
    finally:
        con.close()
    return row


def run_constructor(args: argparse.Namespace, target: MonthTarget) -> tuple[int, float, str]:
    command = [
        sys.executable,
        str(args.constructor_script),
        "--manifest",
        str(args.endpoint_manifest),
        "--output-root",
        str(args.output_root),
        "--audit-dir",
        str(month_audit_dir(args.audit_root, target)),
        "--target-month",
        target.year_month,
        "--duckdb-memory-limit",
        str(args.duckdb_memory_limit),
    ]
    if args.overwrite:
        command.append("--overwrite")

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
    normalized_rows = [normalize_manifest_row(row) for row in rows]
    seen: set[tuple[int, int]] = set()
    duplicates: list[str] = []
    for row in normalized_rows:
        key = manifest_key(row)
        if key in seen:
            duplicates.append(f"{key[0]}-{key[1]:02d}")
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
        rows = [normalize_manifest_row(row) for row in csv.DictReader(handle)]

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
        rows.append(
            blank_row(
                target,
                "not_run_after_prior_failure",
                output_path(output_root, target),
            )
        )


def manifest_output_path(args: argparse.Namespace) -> Path:
    if args.manifest_output is not None:
        return args.manifest_output
    filename = (
        "_monthly_endpoint_pairs_dry_run_manifest.csv"
        if args.dry_run
        else "_monthly_endpoint_pairs_manifest.csv"
    )
    return args.output_root / filename


def validate_requested_months(months: list[MonthTarget]) -> None:
    blocked = [month.year_month for month in months if month.year_month == "2002-07"]
    if blocked:
        raise ValueError("Do not create endpoint pairs for 2002-07; no previous endpoint month exists")


def main() -> int:
    args = parse_args()
    manifest_output = manifest_output_path(args)
    if not args.endpoint_manifest.exists():
        raise FileNotFoundError(
            f"Endpoint candidate manifest not found: {args.endpoint_manifest}"
        )
    if not args.constructor_script.exists():
        raise FileNotFoundError(f"Constructor script not found: {args.constructor_script}")

    endpoint_manifest = read_endpoint_manifest(args.endpoint_manifest)
    months = target_months(args)
    validate_requested_months(months)
    rows: list[dict[str, Any]] = []

    for index, target in enumerate(months):
        out_path = output_path(args.output_root, target)
        previous_path = endpoint_manifest.get(target.previous_year_month)
        current_path = endpoint_manifest.get(target.year_month)
        if previous_path is None:
            row = blank_row(target, "failed", out_path)
            row["error_message"] = (
                "No previous-month endpoint manifest input found: "
                f"{target.previous_year_month}"
            )
            rows.append(row)
            if not args.continue_on_error:
                append_not_run_after_failure(rows, months[index + 1 :], args.output_root)
                write_batch_manifest(manifest_output, rows, args.dry_run)
                raise SystemExit(1)
            continue
        if current_path is None:
            row = blank_row(target, "failed", out_path)
            row["error_message"] = "No current-month endpoint manifest input found"
            rows.append(row)
            if not args.continue_on_error:
                append_not_run_after_failure(rows, months[index + 1 :], args.output_root)
                write_batch_manifest(manifest_output, rows, args.dry_run)
                raise SystemExit(1)
            continue
        if not previous_path.exists():
            row = blank_row(target, "failed", out_path)
            row["error_message"] = f"Previous endpoint file missing: {previous_path}"
            rows.append(row)
            if not args.continue_on_error:
                append_not_run_after_failure(rows, months[index + 1 :], args.output_root)
                write_batch_manifest(manifest_output, rows, args.dry_run)
                raise SystemExit(1)
            continue
        if not current_path.exists():
            row = blank_row(target, "failed", out_path)
            row["error_message"] = f"Current endpoint file missing: {current_path}"
            rows.append(row)
            if not args.continue_on_error:
                append_not_run_after_failure(rows, months[index + 1 :], args.output_root)
                write_batch_manifest(manifest_output, rows, args.dry_run)
                raise SystemExit(1)
            continue

        if out_path.exists() and not args.overwrite:
            rows.append(summarize_pair_file(target, "skipped_exists", out_path))
            continue

        if args.dry_run:
            rows.append(blank_row(target, "planned", out_path))
            continue

        returncode, runtime, message = run_constructor(args, target)
        if returncode == 0:
            row = summarize_pair_file(target, "success", out_path)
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
    print("Monthly TRACE endpoint-pair batch summary")
    print(f"  dry run: {args.dry_run}")
    print(f"  months requested: {len(months):,}")
    for status in sorted(status_counts):
        print(f"  {status}: {status_counts[status]:,}")
    print(f"  manifest: {manifest_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
