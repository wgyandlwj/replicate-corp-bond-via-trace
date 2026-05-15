#!/usr/bin/env python3
"""Batch audit-only total-return policy-applied candidate panels.

Writes policy-applied total-return candidate panels under the phase-2 audit
folder only. It does not create final analysis-ready return panels, construct
excess returns, subtract risk-free rates, cap or winsorize returns, modify
source files, exclude 144A, filter on grade, or choose a final policy.
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


POLICIES = [
    (
        "baseline_median_w5_10_200",
        """
        rule_id = 'median_w5'
        AND coalesce(total_return_available_flag, false)
        AND coalesce(price_valid_10_200_pair_flag, false)
        """,
    ),
    (
        "baseline_median_w5_10_200_non_extreme",
        """
        rule_id = 'median_w5'
        AND coalesce(total_return_available_flag, false)
        AND coalesce(price_valid_10_200_pair_flag, false)
        AND abs(total_return_candidate) <= 0.5
        """,
    ),
    (
        "baseline_median_w5_1_200",
        """
        rule_id = 'median_w5'
        AND coalesce(total_return_available_flag, false)
        AND coalesce(price_valid_1_200_pair_flag, false)
        """,
    ),
    (
        "robustness_vwap_w5_10_200",
        """
        rule_id = 'vwap_w5'
        AND coalesce(total_return_available_flag, false)
        AND coalesce(price_valid_10_200_pair_flag, false)
        """,
    ),
    (
        "comparison_last_w5_10_200",
        """
        rule_id = 'last_w5'
        AND coalesce(total_return_available_flag, false)
        AND coalesce(price_valid_10_200_pair_flag, false)
        """,
    ),
    (
        "coverage_median_w10_10_200",
        """
        rule_id = 'median_w10'
        AND coalesce(total_return_available_flag, false)
        AND coalesce(price_valid_10_200_pair_flag, false)
        """,
    ),
]
POLICY_ORDER = {name: index for index, (name, _) in enumerate(POLICIES)}
FINAL_PRODUCTION_STATUSES = {
    "success",
    "skipped_exists",
    "failed",
    "not_run_after_prior_failure",
}
MANIFEST_COLUMNS = [
    "year",
    "month",
    "status",
    "policy_variant",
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
    "output_path",
    "runtime_seconds",
    "error_message",
]
OUTPUT_COLUMNS = [
    "cusip_id",
    "bond_sym_id",
    "year_month",
    "policy_variant",
    "rule_id",
    "total_return_candidate",
    "price_return",
    "coupon_return_component",
    "coupon_cash_flow_candidate",
    "begin_price",
    "end_price",
    "begin_endpoint_trade_date",
    "end_endpoint_trade_date",
    "begin_staleness_weekday_business_days",
    "end_staleness_weekday_business_days",
    "price_transition_category",
    "coupon_feasibility_category",
    "begin_cpn_rt",
    "end_cpn_rt",
    "begin_cpn_type_cd",
    "end_cpn_type_cd",
    "begin_grade",
    "end_grade",
    "begin_ind_144a",
    "end_ind_144a",
    "total_return_extreme_flag",
    "total_extreme_but_price_not_extreme",
    "price_extreme_but_total_not_extreme",
    "price_valid_positive_pair_flag",
    "price_valid_1_200_pair_flag",
    "price_valid_1_500_pair_flag",
    "price_valid_10_200_pair_flag",
    "price_valid_10_500_pair_flag",
    "begin_endpoint_price_lt_1",
    "begin_endpoint_price_lt_10",
    "begin_endpoint_price_gt_200",
    "begin_endpoint_price_gt_500",
    "begin_endpoint_price_gt_1000",
    "end_endpoint_price_lt_1",
    "end_endpoint_price_lt_10",
    "end_endpoint_price_gt_200",
    "end_endpoint_price_gt_500",
    "end_endpoint_price_gt_1000",
    "either_endpoint_price_flagged_lt_1",
    "either_endpoint_price_flagged_lt_10",
    "either_endpoint_price_flagged_gt_200",
    "either_endpoint_price_flagged_gt_500",
    "either_endpoint_price_flagged_gt_1000",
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
        description="Run audit-only total-return policy-applied candidate panels."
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
        "--manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/total_return_candidates/"
            "_monthly_total_return_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/audit/phase2/total_return_policy_applied_full"),
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        default=None,
        help=(
            "Manifest output path. Defaults to the canonical audit manifest, "
            "or to a dry-run manifest when --dry-run is supplied."
        ),
    )
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_total_return_policy_applied_batch_duckdb"),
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


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    return value


def manifest_output_path(args: argparse.Namespace) -> Path:
    if args.manifest_output is not None:
        return args.manifest_output
    filename = (
        "_total_return_policy_applied_dry_run_manifest.csv"
        if args.dry_run
        else "_total_return_policy_applied_manifest.csv"
    )
    return args.output_root / filename


def output_path(output_root: Path, target: MonthTarget, policy_variant: str) -> Path:
    return (
        output_root
        / "panels"
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"policy_variant={policy_variant}"
        / f"total_return_policy_applied_{target.year:04d}_{target.month:02d}_{policy_variant}.parquet"
    )


def read_total_return_manifest(path: Path) -> dict[str, Path]:
    rows: dict[str, Path] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            year = to_int(row.get("year"))
            month = to_int(row.get("month"))
            status = str(row.get("status", "")).strip()
            output = str(row.get("output_path", "")).strip()
            if output and status != "failed":
                rows[f"{year:04d}-{month:02d}"] = Path(output)
    if not rows:
        raise ValueError(f"No total-return rows found in {path}")
    return rows


def blank_row(target: MonthTarget, policy_variant: str, status: str) -> dict[str, Any]:
    row = {column: "" for column in MANIFEST_COLUMNS}
    row["year"] = target.year
    row["month"] = f"{target.month:02d}"
    row["status"] = status
    row["policy_variant"] = policy_variant
    row["output_path"] = str(output_path(Path("data/audit/phase2/total_return_policy_applied_full"), target, policy_variant))
    return row


def configured_blank_row(
    output_root: Path, target: MonthTarget, policy_variant: str, status: str
) -> dict[str, Any]:
    row = blank_row(target, policy_variant, status)
    row["output_path"] = str(output_path(output_root, target, policy_variant))
    return row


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
            "Manifest would contain duplicate month-policy keys: "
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
    final_rows: list[dict[str, Any]] = []
    for row in rows:
        key = manifest_key(row)
        if key in seen:
            duplicates.append(f"{key[0]}-{key[1]:02d}/{key[2]}")
        seen.add(key)
        if row["status"] in FINAL_PRODUCTION_STATUSES:
            final_rows.append(row)
    if duplicates:
        raise ValueError(
            "Existing manifest contains duplicate month-policy keys: "
            + ", ".join(sorted(set(duplicates)))
        )
    return final_rows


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


def configure_duckdb(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    args.duckdb_temp_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET memory_limit = {qstr(args.duckdb_memory_limit)}")
    con.execute(f"SET temp_directory = {qstr(args.duckdb_temp_dir)}")
    con.execute("SET preserve_insertion_order = false")


def fetch_one_dict(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    result = con.execute(sql)
    columns = [item[0] for item in result.description]
    rows = [dict(zip(columns, row)) for row in result.fetchall()]
    if len(rows) != 1:
        raise ValueError(f"Expected one row, got {len(rows)} rows for query:\n{sql}")
    return rows[0]


def output_select(policy_variant: str) -> str:
    columns = [
        column if column == "policy_variant" else column for column in OUTPUT_COLUMNS
    ]
    return ",\n                    ".join(columns)


def create_month_table(
    con: duckdb.DuckDBPyConnection, input_path: Path, target: MonthTarget
) -> None:
    con.execute("DROP TABLE IF EXISTS month_returns")
    con.execute(
        f"""
        CREATE TEMP TABLE month_returns AS
        SELECT
            *,
            (
                coalesce(total_return_extreme_flag, false)
                AND NOT coalesce(price_return_extreme_flag, false)
            ) AS total_extreme_but_price_not_extreme,
            (
                coalesce(price_return_extreme_flag, false)
                AND NOT coalesce(total_return_extreme_flag, false)
            ) AS price_extreme_but_total_not_extreme,
            upper(trim(coalesce(begin_ind_144a, ''))) AS begin_144a_norm,
            upper(trim(coalesce(end_ind_144a, ''))) AS end_144a_norm,
            upper(trim(coalesce(end_grade, ''))) AS end_grade_norm
        FROM read_parquet({qstr(input_path)})
        WHERE year_month = {qstr(target.year_month)}
        """
    )


def write_policy_output(
    con: duckdb.DuckDBPyConnection,
    out_path: Path,
    policy_variant: str,
    predicate: str,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"""
        COPY (
            SELECT
                {output_select(policy_variant)}
            FROM (
                SELECT
                    {qstr(policy_variant)} AS policy_variant,
                    *
                FROM month_returns
                WHERE {predicate}
            )
            ORDER BY cusip_id, bond_sym_id
        )
        TO {qstr(out_path)}
        (FORMAT PARQUET)
        """
    )


def summarize_output(
    con: duckdb.DuckDBPyConnection,
    target: MonthTarget,
    policy_variant: str,
    status: str,
    out_path: Path,
    runtime: float | str = "",
    error_message: str = "",
) -> dict[str, Any]:
    row = configured_blank_row(out_path.parents[3].parents[0] if False else Path("data/audit/phase2/total_return_policy_applied_full"), target, policy_variant, status)
    row["output_path"] = str(out_path)
    row["runtime_seconds"] = runtime
    row["error_message"] = error_message
    if not out_path.exists():
        if not row["error_message"]:
            row["error_message"] = f"output_missing: {out_path}"
        return row

    columns = {
        item[0]
        for item in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet({qstr(out_path)})"
        ).fetchall()
    }
    stats = fetch_one_dict(
        con,
        f"""
        WITH base AS (
            SELECT *
            FROM read_parquet({qstr(out_path)})
        ),
        duplicate_counts AS (
            SELECT coalesce(sum(n_rows - 1), 0)::BIGINT AS duplicate_keys
            FROM (
                SELECT count(*)::BIGINT AS n_rows
                FROM base
                GROUP BY cusip_id, bond_sym_id, year_month, policy_variant
                HAVING count(*) > 1
            )
        ),
        policy_checks AS (
            SELECT
                sum(CASE
                    WHEN policy_variant = 'baseline_median_w5_10_200'
                     AND NOT (
                        rule_id = 'median_w5'
                        AND total_return_candidate IS NOT NULL
                        AND coalesce(price_valid_10_200_pair_flag, false)
                     )
                    THEN 1
                    WHEN policy_variant = 'baseline_median_w5_10_200_non_extreme'
                     AND NOT (
                        rule_id = 'median_w5'
                        AND total_return_candidate IS NOT NULL
                        AND coalesce(price_valid_10_200_pair_flag, false)
                        AND abs(total_return_candidate) <= 0.5
                     )
                    THEN 1
                    WHEN policy_variant = 'baseline_median_w5_1_200'
                     AND NOT (
                        rule_id = 'median_w5'
                        AND total_return_candidate IS NOT NULL
                        AND coalesce(price_valid_1_200_pair_flag, false)
                     )
                    THEN 1
                    WHEN policy_variant = 'robustness_vwap_w5_10_200'
                     AND NOT (
                        rule_id = 'vwap_w5'
                        AND total_return_candidate IS NOT NULL
                        AND coalesce(price_valid_10_200_pair_flag, false)
                     )
                    THEN 1
                    WHEN policy_variant = 'comparison_last_w5_10_200'
                     AND NOT (
                        rule_id = 'last_w5'
                        AND total_return_candidate IS NOT NULL
                        AND coalesce(price_valid_10_200_pair_flag, false)
                     )
                    THEN 1
                    WHEN policy_variant = 'coverage_median_w10_10_200'
                     AND NOT (
                        rule_id = 'median_w10'
                        AND total_return_candidate IS NOT NULL
                        AND coalesce(price_valid_10_200_pair_flag, false)
                     )
                    THEN 1
                    ELSE 0
                END)::BIGINT AS policy_violations
            FROM base
        )
        SELECT
            count(*)::BIGINT AS n_rows,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
            sum(CASE WHEN coalesce(total_return_extreme_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_extreme_total_returns,
            sum(CASE WHEN abs(total_return_candidate) > 1.00
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_100pct,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_lt_10, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged_lt10,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_200, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged_gt200,
            sum(CASE
                WHEN upper(trim(coalesce(begin_ind_144a, ''))) = 'Y'
                  OR upper(trim(coalesce(end_ind_144a, ''))) = 'Y'
                THEN 1 ELSE 0 END)::BIGINT AS n_144a_y,
            sum(CASE
                WHEN upper(trim(coalesce(end_grade, ''))) NOT IN ('I', 'H')
                THEN 1 ELSE 0 END)::BIGINT AS n_unknown_grade,
            (SELECT duplicate_keys FROM duplicate_counts) AS duplicate_keys,
            (SELECT policy_violations FROM policy_checks) AS policy_violations
        FROM base
        """
    )
    row.update(stats)
    row["accidental_excess_return_column_present"] = "excess_return" in columns
    row["accidental_risk_free_return_column_present"] = "risk_free_return" in columns
    row["accidental_scaled_return_column_present"] = "scaled_return" in columns
    return row


def append_not_run_after_failure(
    rows: list[dict[str, Any]],
    remaining: list[tuple[MonthTarget, str]],
    output_root: Path,
) -> None:
    for target, policy_variant in remaining:
        rows.append(
            configured_blank_row(
                output_root, target, policy_variant, "not_run_after_prior_failure"
            )
        )


def planned_pairs(months: list[MonthTarget]) -> list[tuple[MonthTarget, str]]:
    return [(target, policy_variant) for target in months for policy_variant, _ in POLICIES]


def main() -> int:
    args = parse_args()
    manifest_output = manifest_output_path(args)
    if not args.manifest.exists():
        raise FileNotFoundError(f"Total-return manifest not found: {args.manifest}")
    total_return_manifest = read_total_return_manifest(args.manifest)
    months = target_months(args)
    pairs = planned_pairs(months)

    rows: list[dict[str, Any]] = []
    if args.dry_run:
        for target, policy_variant in pairs:
            out_path = output_path(args.output_root, target, policy_variant)
            status = "skipped_exists" if out_path.exists() and not args.overwrite else "planned"
            rows.append(configured_blank_row(args.output_root, target, policy_variant, status))
        write_batch_manifest(manifest_output, rows, dry_run=True)
    else:
        con = duckdb.connect()
        configure_duckdb(con, args)
        for pair_index, target in enumerate(months):
            input_path = total_return_manifest.get(target.year_month)
            month_pairs = [(target, policy_variant) for policy_variant, _ in POLICIES]
            if input_path is None or not input_path.exists():
                message = (
                    f"Total-return input missing for {target.year_month}: {input_path}"
                )
                for _, policy_variant in month_pairs:
                    row = configured_blank_row(
                        args.output_root, target, policy_variant, "failed"
                    )
                    row["error_message"] = message
                    rows.append(row)
                if not args.continue_on_error:
                    remaining = pairs[(pair_index + 1) * len(POLICIES) :]
                    append_not_run_after_failure(rows, remaining, args.output_root)
                    write_batch_manifest(manifest_output, rows, dry_run=False)
                    raise SystemExit(1)
                continue

            try:
                create_month_table(con, input_path, target)
                month_failed = False
                for policy_variant, predicate in POLICIES:
                    out_path = output_path(args.output_root, target, policy_variant)
                    if out_path.exists() and not args.overwrite:
                        rows.append(
                            summarize_output(
                                con, target, policy_variant, "skipped_exists", out_path
                            )
                        )
                        continue

                    started = time.perf_counter()
                    try:
                        if out_path.exists() and args.overwrite:
                            out_path.unlink()
                        write_policy_output(con, out_path, policy_variant, predicate)
                        runtime = time.perf_counter() - started
                        rows.append(
                            summarize_output(
                                con,
                                target,
                                policy_variant,
                                "success",
                                out_path,
                                runtime=runtime,
                            )
                        )
                    except Exception as exc:  # noqa: BLE001 - report and continue/stop.
                        runtime = time.perf_counter() - started
                        row = configured_blank_row(
                            args.output_root, target, policy_variant, "failed"
                        )
                        row["runtime_seconds"] = runtime
                        row["error_message"] = str(exc)[-5000:]
                        rows.append(row)
                        month_failed = True
                        if not args.continue_on_error:
                            remaining_pairs = []
                            for remaining_policy, _ in POLICIES[
                                POLICY_ORDER[policy_variant] + 1 :
                            ]:
                                remaining_pairs.append((target, remaining_policy))
                            remaining_pairs.extend(
                                pairs[(pair_index + 1) * len(POLICIES) :]
                            )
                            append_not_run_after_failure(
                                rows, remaining_pairs, args.output_root
                            )
                            write_batch_manifest(manifest_output, rows, dry_run=False)
                            raise SystemExit(1)
                if month_failed and not args.continue_on_error:
                    break
            except Exception as exc:  # noqa: BLE001 - month-level setup failure.
                for _, policy_variant in month_pairs:
                    row = configured_blank_row(
                        args.output_root, target, policy_variant, "failed"
                    )
                    row["error_message"] = str(exc)[-5000:]
                    rows.append(row)
                if not args.continue_on_error:
                    remaining = pairs[(pair_index + 1) * len(POLICIES) :]
                    append_not_run_after_failure(rows, remaining, args.output_root)
                    write_batch_manifest(manifest_output, rows, dry_run=False)
                    raise SystemExit(1)

        write_batch_manifest(manifest_output, rows, dry_run=False)

    status_counts: dict[str, int] = {}
    for row in rows:
        status = str(row["status"])
        status_counts[status] = status_counts.get(status, 0) + 1

    unique_keys = {(int(row["year"]), int(row["month"]), row["policy_variant"]) for row in rows}
    print("")
    print("Total-return policy-applied audit batch")
    print(f"  dry run: {args.dry_run}")
    print(f"  months requested: {len(months):,}")
    print(f"  policy variants: {len(POLICIES):,}")
    print(f"  month-policy outputs requested: {len(rows):,}")
    for status in sorted(status_counts):
        print(f"  {status}: {status_counts[status]:,}")
    print(f"  unique month-policy keys in this run: {len(unique_keys):,}")
    print(f"  manifest: {manifest_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
