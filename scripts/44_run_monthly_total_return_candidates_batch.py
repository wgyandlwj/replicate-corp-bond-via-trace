#!/usr/bin/env python3
"""Batch runner for monthly TRACE total-return candidates.

Runs scripts/43_construct_monthly_total_return_candidates.py one current month
at a time. The runner constructs candidate total returns only. It does not
construct excess returns, risk-free adjustments, price caps, row filters, 144A
exclusions, grade filters, or a final canonical endpoint rule.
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
    "n_rows_total",
    "n_pair_return_ready_rows",
    "n_coupon_cash_flow_available",
    "n_total_return_available",
    "n_total_return_deferred",
    "n_total_return_candidate_nonnull",
    "n_last_w5_rows",
    "n_median_w5_rows",
    "n_vwap_w5_rows",
    "n_median_w10_rows",
    "n_total_return_extreme",
    "n_total_return_lt_neg_50",
    "n_total_return_gt_50",
    "n_total_return_gt_100",
    "n_total_return_gt_500",
    "n_price_return_extreme",
    "n_total_extreme_but_price_not_extreme",
    "n_price_extreme_but_total_not_extreme",
    "n_unavailable_rows_with_nonnull_total_return",
    "n_available_rows_with_null_total_return",
    "max_formula_abs_diff",
    "n_formula_diffs_gt_1e_12",
    "n_formula_diffs_gt_1e_10",
    "n_formula_mismatches_approved_tolerance",
    "n_formula_mismatches",
    "n_duplicate_keys",
    "n_price_return_changed",
    "n_coupon_cash_flow_changed",
    "accidental_excess_return_column_present",
    "accidental_risk_free_return_column_present",
    "accidental_scaled_return_column_present",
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run monthly TRACE total-return candidate construction by month."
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
        "--coupon-cash-flow-manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/coupon_cash_flow_candidates/"
            "_monthly_coupon_cash_flow_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--constructor-script",
        type=Path,
        default=Path("scripts/43_construct_monthly_total_return_candidates.py"),
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("data/derived/monthly_returns/trace/coupon_cash_flow_candidates"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/derived/monthly_returns/trace/total_return_candidates"),
    )
    parser.add_argument(
        "--audit-root",
        type=Path,
        default=Path("data/audit/phase2/monthly_total_return_candidates_batch"),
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


def read_coupon_cash_flow_manifest(path: Path) -> dict[str, Path]:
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
        raise ValueError(f"No coupon cash-flow rows found in {path}")
    return rows


def output_path(output_root: Path, target: MonthTarget) -> Path:
    return (
        output_root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"trace_monthly_total_return_candidates_{target.year:04d}_{target.month:02d}.parquet"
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


def summarize_total_return_file(
    target: MonthTarget,
    status: str,
    out_path: Path,
    input_path: Path | None,
) -> dict[str, Any]:
    row = blank_row(target, status, out_path)
    if not out_path.exists():
        row["error_message"] = f"output_missing: {out_path}"
        return row

    con = duckdb.connect()
    try:
        con.execute("SET memory_limit = '12GB'")
        columns = {
            item[0]
            for item in con.execute(
                f"DESCRIBE SELECT * FROM read_parquet({qstr(out_path)})"
            ).fetchall()
        }
        row["accidental_excess_return_column_present"] = "excess_return" in columns
        row["accidental_risk_free_return_column_present"] = "risk_free_return" in columns
        row["accidental_scaled_return_column_present"] = "scaled_return" in columns

        stats = con.execute(
            f"""
            WITH base AS (
                SELECT *
                FROM read_parquet({qstr(out_path)})
            ),
            formula_checks AS (
                SELECT
                    greatest(
                        abs(
                            total_return_candidate
                            - (
                                (end_price - begin_price + coupon_cash_flow_candidate)
                                / nullif(begin_price, 0)
                            )
                        ),
                        abs(total_return_formula_check_diff)
                    ) AS formula_abs_diff,
                    greatest(
                        1e-10,
                        1e-12 * greatest(
                            abs(
                                (end_price - begin_price + coupon_cash_flow_candidate)
                                / nullif(begin_price, 0)
                            ),
                            abs(
                                price_return
                                + coupon_cash_flow_candidate / nullif(begin_price, 0)
                            ),
                            abs(total_return_candidate),
                            1.0
                        )
                    ) AS formula_tolerance
                FROM base
                WHERE coalesce(total_return_available_flag, false)
                  AND total_return_candidate IS NOT NULL
            )
            SELECT
                count(*)::BIGINT AS n_rows_total,
                sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_pair_return_ready_rows,
                sum(CASE WHEN coalesce(coupon_cash_flow_available_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_coupon_cash_flow_available,
                sum(CASE WHEN coalesce(total_return_available_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_total_return_available,
                sum(CASE WHEN coalesce(total_return_deferred_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_total_return_deferred,
                sum(CASE WHEN total_return_candidate IS NOT NULL
                    THEN 1 ELSE 0 END)::BIGINT AS n_total_return_candidate_nonnull,
                sum(CASE WHEN rule_id = 'last_w5'
                    THEN 1 ELSE 0 END)::BIGINT AS n_last_w5_rows,
                sum(CASE WHEN rule_id = 'median_w5'
                    THEN 1 ELSE 0 END)::BIGINT AS n_median_w5_rows,
                sum(CASE WHEN rule_id = 'vwap_w5'
                    THEN 1 ELSE 0 END)::BIGINT AS n_vwap_w5_rows,
                sum(CASE WHEN rule_id = 'median_w10'
                    THEN 1 ELSE 0 END)::BIGINT AS n_median_w10_rows,
                sum(CASE WHEN coalesce(total_return_extreme_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_total_return_extreme,
                sum(CASE WHEN coalesce(total_return_lt_neg_50_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_total_return_lt_neg_50,
                sum(CASE WHEN coalesce(total_return_gt_50_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_total_return_gt_50,
                sum(CASE WHEN coalesce(total_return_gt_100_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_total_return_gt_100,
                sum(CASE WHEN coalesce(total_return_gt_500_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_total_return_gt_500,
                sum(CASE WHEN coalesce(price_return_extreme_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_price_return_extreme,
                sum(CASE
                    WHEN coalesce(total_return_extreme_flag, false)
                     AND NOT coalesce(price_return_extreme_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT
                    AS n_total_extreme_but_price_not_extreme,
                sum(CASE
                    WHEN coalesce(price_return_extreme_flag, false)
                     AND NOT coalesce(total_return_extreme_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT
                    AS n_price_extreme_but_total_not_extreme,
                sum(CASE
                    WHEN NOT coalesce(total_return_available_flag, false)
                     AND total_return_candidate IS NOT NULL
                    THEN 1 ELSE 0 END)::BIGINT
                    AS n_unavailable_rows_with_nonnull_total_return,
                sum(CASE
                    WHEN coalesce(total_return_available_flag, false)
                     AND total_return_candidate IS NULL
                    THEN 1 ELSE 0 END)::BIGINT
                    AS n_available_rows_with_null_total_return,
                coalesce((SELECT max(formula_abs_diff) FROM formula_checks), 0.0)
                    AS max_formula_abs_diff,
                (SELECT count(*)::BIGINT FROM formula_checks
                 WHERE formula_abs_diff > 1e-12)
                    AS n_formula_diffs_gt_1e_12,
                (SELECT count(*)::BIGINT FROM formula_checks
                 WHERE formula_abs_diff > 1e-10)
                    AS n_formula_diffs_gt_1e_10,
                (SELECT count(*)::BIGINT FROM formula_checks
                 WHERE formula_abs_diff > formula_tolerance)
                    AS n_formula_mismatches_approved_tolerance,
                (SELECT count(*)::BIGINT FROM formula_checks
                 WHERE formula_abs_diff > formula_tolerance)
                    AS n_formula_mismatches
            FROM base
            """
        ).fetchone()
        stat_columns = [item[0] for item in con.description]
        row.update(dict(zip(stat_columns, stats)))

        duplicate_keys = con.execute(
            f"""
            SELECT coalesce(sum(n_rows - 1), 0)::BIGINT
            FROM (
                SELECT count(*)::BIGINT AS n_rows
                FROM read_parquet({qstr(out_path)})
                GROUP BY cusip_id, bond_sym_id, year_month, rule_id
                HAVING count(*) > 1
            )
            """
        ).fetchone()[0]
        row["n_duplicate_keys"] = duplicate_keys

        if input_path is None or not input_path.exists():
            row["n_price_return_changed"] = ""
            row["n_coupon_cash_flow_changed"] = ""
            message = f"coupon_cash_flow_input_missing: {input_path}"
            row["error_message"] = (
                message
                if not row["error_message"]
                else f"{row['error_message']} | {message}"
            )
        else:
            changes = con.execute(
                f"""
                WITH output_rows AS (
                    SELECT
                        cusip_id,
                        bond_sym_id,
                        year_month,
                        rule_id,
                        price_return,
                        coupon_cash_flow_candidate
                    FROM read_parquet({qstr(out_path)})
                ),
                input_rows AS (
                    SELECT
                        cusip_id,
                        bond_sym_id,
                        year_month,
                        rule_id,
                        price_return AS input_price_return,
                        coupon_cash_flow_candidate AS input_coupon_cash_flow_candidate
                    FROM read_parquet({qstr(input_path)})
                )
                SELECT
                    sum(CASE
                        WHEN o.price_return IS DISTINCT FROM i.input_price_return
                        THEN 1 ELSE 0 END)::BIGINT AS n_price_return_changed,
                    sum(CASE
                        WHEN o.coupon_cash_flow_candidate
                             IS DISTINCT FROM i.input_coupon_cash_flow_candidate
                        THEN 1 ELSE 0 END)::BIGINT
                        AS n_coupon_cash_flow_changed
                FROM output_rows o
                JOIN input_rows i
                  USING (cusip_id, bond_sym_id, year_month, rule_id)
                """
            ).fetchone()
            row["n_price_return_changed"] = changes[0]
            row["n_coupon_cash_flow_changed"] = changes[1]
    except Exception as exc:  # noqa: BLE001 - preserve status and report.
        row["error_message"] = f"summary_failed: {exc}"
    finally:
        con.close()
    return row


def run_constructor(args: argparse.Namespace, target: MonthTarget) -> tuple[int, float, str]:
    command = [
        sys.executable,
        str(args.constructor_script),
        "--input-root",
        str(args.input_root),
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
        "_monthly_total_return_candidates_dry_run_manifest.csv"
        if args.dry_run
        else "_monthly_total_return_candidates_manifest.csv"
    )
    return args.output_root / filename


def main() -> int:
    args = parse_args()
    manifest_output = manifest_output_path(args)
    if not args.coupon_cash_flow_manifest.exists():
        raise FileNotFoundError(
            f"Coupon cash-flow manifest not found: {args.coupon_cash_flow_manifest}"
        )
    if not args.constructor_script.exists():
        raise FileNotFoundError(f"Constructor script not found: {args.constructor_script}")

    coupon_cash_flow_manifest = read_coupon_cash_flow_manifest(
        args.coupon_cash_flow_manifest
    )
    months = target_months(args)
    rows: list[dict[str, Any]] = []

    for index, target in enumerate(months):
        out_path = output_path(args.output_root, target)
        input_path = coupon_cash_flow_manifest.get(target.year_month)
        if input_path is None:
            row = blank_row(target, "failed", out_path)
            row["error_message"] = "No coupon cash-flow manifest input found"
            rows.append(row)
            if not args.continue_on_error:
                append_not_run_after_failure(rows, months[index + 1 :], args.output_root)
                write_batch_manifest(manifest_output, rows, args.dry_run)
                raise SystemExit(1)
            continue
        if not input_path.exists():
            row = blank_row(target, "failed", out_path)
            row["error_message"] = f"Coupon cash-flow file missing: {input_path}"
            rows.append(row)
            if not args.continue_on_error:
                append_not_run_after_failure(rows, months[index + 1 :], args.output_root)
                write_batch_manifest(manifest_output, rows, args.dry_run)
                raise SystemExit(1)
            continue

        if out_path.exists() and not args.overwrite:
            rows.append(
                summarize_total_return_file(
                    target, "skipped_exists", out_path, input_path
                )
            )
            continue

        if args.dry_run:
            rows.append(blank_row(target, "planned", out_path))
            continue

        returncode, runtime, message = run_constructor(args, target)
        if returncode == 0:
            row = summarize_total_return_file(
                target, "success", out_path, input_path
            )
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
    print("Monthly TRACE total-return candidate batch summary")
    print(f"  dry run: {args.dry_run}")
    print(f"  months requested: {len(months):,}")
    for status in sorted(status_counts):
        print(f"  {status}: {status_counts[status]:,}")
    print(f"  manifest: {manifest_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
