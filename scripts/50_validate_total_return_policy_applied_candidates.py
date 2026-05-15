#!/usr/bin/env python3
"""Validate audit-only policy-applied total-return candidate panels.

This script is read-only with respect to policy-applied panel files and source
candidate files. It does not create a final analysis-ready panel, construct
excess returns, subtract risk-free rates, cap or winsorize returns, modify
source files, exclude 144A, filter on grade, or choose a final endpoint rule.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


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
SAMPLE_PERIODS = [
    ("full_available", "2002-08", "2020-09"),
    ("target_2003_08_to_2020_09", "2003-08", "2020-09"),
]
EXPECTED_FULL_COUNTS = {
    "baseline_median_w5_10_200": (1_517_914, 2_391),
    "baseline_median_w5_10_200_non_extreme": (1_515_523, 0),
    "baseline_median_w5_1_200": (1_520_948, 3_449),
    "robustness_vwap_w5_10_200": (1_517_891, 2_399),
    "comparison_last_w5_10_200": (1_517_903, 2_498),
    "coverage_median_w10_10_200": (1_853_041, 3_032),
}
EXPECTED_TARGET_COUNTS = {
    "baseline_median_w5_10_200": (1_450_737, 2_143),
    "baseline_median_w5_10_200_non_extreme": (1_448_594, 0),
    "baseline_median_w5_1_200": (1_453_295, 3_021),
    "robustness_vwap_w5_10_200": (1_450_726, 2_139),
    "comparison_last_w5_10_200": (1_450_737, 2_216),
    "coverage_median_w10_10_200": (1_767_199, 2_702),
}
PERIOD_VALIDATION_COLUMNS = [
    "year_month",
    "policy_variant",
    "manifest_status",
    "file_path",
    "file_exists",
    "file_readable",
    "n_rows",
    "n_unique_cusip_id",
    "n_unique_bond_sym_id",
    "duplicate_keys",
    "policy_violations",
    "accidental_excess_return_column_present",
    "accidental_risk_free_return_column_present",
    "accidental_scaled_return_column_present",
    "n_extreme_total_returns",
    "n_abs_gt_100pct",
    "n_endpoint_price_flagged_lt10",
    "n_endpoint_price_flagged_gt200",
    "n_144a_y",
    "n_unknown_grade",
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
        description="Validate audit-only policy-applied total-return candidates."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/audit/phase2/total_return_policy_applied_full/"
            "_total_return_policy_applied_manifest.csv"
        ),
    )
    parser.add_argument(
        "--total-return-manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/total_return_candidates/"
            "_monthly_total_return_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "data/audit/phase2/total_return_policy_applied_full_validation"
        ),
    )
    parser.add_argument("--start-year", type=int, default=EXPECTED_START_YEAR)
    parser.add_argument("--start-month", type=int, default=EXPECTED_START_MONTH)
    parser.add_argument("--end-year", type=int, default=EXPECTED_END_YEAR)
    parser.add_argument("--end-month", type=int, default=EXPECTED_END_MONTH)
    parser.add_argument("--outlier-sample-size", type=int, default=1000)
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_total_return_policy_applied_validation_duckdb"),
    )
    return parser.parse_args()


def qstr(value: str | Path) -> str:
    text = str(value)
    return "'" + text.replace("'", "''") + "'"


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


def write_dict_report(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: csv_value(row.get(column, "")) for column in columns})
    print(f"Wrote {path}")


def write_text_report(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"Wrote {path}")


def configure_duckdb(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    args.duckdb_temp_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET memory_limit = {qstr(args.duckdb_memory_limit)}")
    con.execute(f"SET temp_directory = {qstr(args.duckdb_temp_dir)}")
    con.execute("SET preserve_insertion_order = false")


def fetch_dicts(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, Any]]:
    result = con.execute(sql)
    columns = [item[0] for item in result.description]
    return [dict(zip(columns, row)) for row in result.fetchall()]


def fetch_one_dict(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    rows = fetch_dicts(con, sql)
    if len(rows) != 1:
        raise ValueError(f"Expected one row, got {len(rows)} rows for query:\n{sql}")
    return rows[0]


def default_output_path(target: MonthTarget, policy_variant: str) -> Path:
    return (
        Path("data/audit/phase2/total_return_policy_applied_full")
        / "panels"
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"policy_variant={policy_variant}"
        / f"total_return_policy_applied_{target.year:04d}_{target.month:02d}_{policy_variant}.parquet"
    )


def read_policy_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            year = to_int(raw.get("year"))
            month = to_int(raw.get("month"))
            validate_month(year, month)
            row = dict(raw)
            row["year"] = year
            row["month"] = month
            row["year_month"] = f"{year:04d}-{month:02d}"
            row["policy_variant"] = str(raw.get("policy_variant", "")).strip()
            row["n_rows"] = to_int(raw.get("n_rows"))
            rows.append(row)
    return rows


def read_month_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            year = to_int(raw.get("year"))
            month = to_int(raw.get("month"))
            if year and month:
                validate_month(year, month)
                rows.append({"year": year, "month": month})
    return rows


def manifest_key(row: dict[str, Any]) -> tuple[int, int, str]:
    return int(row["year"]), int(row["month"]), str(row["policy_variant"])


def expected_keys(months: list[MonthTarget]) -> set[tuple[int, int, str]]:
    return {
        (target.year, target.month, policy_variant)
        for target in months
        for policy_variant in POLICY_VARIANTS
    }


def policy_order_key(row: dict[str, Any]) -> tuple[int, int, int]:
    year_month = str(row["year_month"])
    year, month = year_month.split("-")
    return int(year), int(month), POLICY_ORDER.get(str(row["policy_variant"]), 999)


def policy_violation_sql() -> str:
    return """
        CASE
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
        END
    """


def validate_policy_file(
    con: duckdb.DuckDBPyConnection,
    target: MonthTarget,
    policy_variant: str,
    manifest_row: dict[str, Any] | None,
) -> dict[str, Any]:
    file_path = (
        Path(str(manifest_row.get("output_path")))
        if manifest_row and str(manifest_row.get("output_path", "")).strip()
        else default_output_path(target, policy_variant)
    )
    row: dict[str, Any] = {
        "year_month": target.year_month,
        "policy_variant": policy_variant,
        "manifest_status": manifest_row.get("status", "") if manifest_row else "",
        "file_path": str(file_path),
        "file_exists": file_path.exists(),
        "file_readable": False,
        "n_rows": 0,
        "n_unique_cusip_id": 0,
        "n_unique_bond_sym_id": 0,
        "duplicate_keys": 0,
        "policy_violations": 0,
        "accidental_excess_return_column_present": False,
        "accidental_risk_free_return_column_present": False,
        "accidental_scaled_return_column_present": False,
        "n_extreme_total_returns": 0,
        "n_abs_gt_100pct": 0,
        "n_endpoint_price_flagged_lt10": 0,
        "n_endpoint_price_flagged_gt200": 0,
        "n_144a_y": 0,
        "n_unknown_grade": 0,
    }
    if not file_path.exists():
        return row
    try:
        columns = {
            item[0]
            for item in con.execute(
                f"DESCRIBE SELECT * FROM read_parquet({qstr(file_path)})"
            ).fetchall()
        }
        stats = fetch_one_dict(
            con,
            f"""
            WITH base AS (
                SELECT *
                FROM read_parquet({qstr(file_path)})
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
                SELECT sum({policy_violation_sql()})::BIGINT AS policy_violations
                FROM base
            )
            SELECT
                count(*)::BIGINT AS n_rows,
                count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
                count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
                (SELECT duplicate_keys FROM duplicate_counts) AS duplicate_keys,
                (SELECT policy_violations FROM policy_checks) AS policy_violations,
                sum(CASE WHEN coalesce(total_return_extreme_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_extreme_total_returns,
                sum(CASE WHEN abs(total_return_candidate) > 1.0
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
                    THEN 1 ELSE 0 END)::BIGINT AS n_unknown_grade
            FROM base
            """
        )
        row.update(stats)
        row["file_readable"] = True
        row["accidental_excess_return_column_present"] = "excess_return" in columns
        row["accidental_risk_free_return_column_present"] = "risk_free_return" in columns
        row["accidental_scaled_return_column_present"] = "scaled_return" in columns
    except Exception as exc:  # noqa: BLE001 - report unreadable status downstream.
        row["file_readable"] = False
        row["file_error"] = str(exc)[-1000:]
    return row


def parquet_source(paths: list[Path]) -> str:
    if not paths:
        raise ValueError("No readable policy-applied parquet paths supplied")
    return "read_parquet([" + ", ".join(qstr(path) for path in paths) + "])"


def create_all_policy(con: duckdb.DuckDBPyConnection, paths: list[Path]) -> None:
    con.execute("DROP TABLE IF EXISTS all_policy")
    con.execute(
        f"""
        CREATE TEMP TABLE all_policy AS
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            cast(substr(year_month, 1, 4) AS INTEGER) AS sample_year,
            policy_variant,
            rule_id,
            total_return_candidate,
            price_return,
            coupon_return_component,
            coupon_cash_flow_candidate,
            begin_price,
            end_price,
            begin_endpoint_trade_date,
            end_endpoint_trade_date,
            price_transition_category,
            coupon_feasibility_category,
            begin_cpn_rt,
            end_cpn_rt,
            begin_cpn_type_cd,
            end_cpn_type_cd,
            begin_grade,
            end_grade,
            begin_ind_144a,
            end_ind_144a,
            total_return_extreme_flag,
            total_extreme_but_price_not_extreme,
            price_extreme_but_total_not_extreme,
            price_valid_positive_pair_flag,
            price_valid_1_200_pair_flag,
            price_valid_1_500_pair_flag,
            price_valid_10_200_pair_flag,
            price_valid_10_500_pair_flag,
            begin_endpoint_price_lt_1,
            begin_endpoint_price_lt_10,
            begin_endpoint_price_gt_200,
            begin_endpoint_price_gt_500,
            begin_endpoint_price_gt_1000,
            end_endpoint_price_lt_1,
            end_endpoint_price_lt_10,
            end_endpoint_price_gt_200,
            end_endpoint_price_gt_500,
            end_endpoint_price_gt_1000,
            either_endpoint_price_flagged_lt_1,
            either_endpoint_price_flagged_lt_10,
            either_endpoint_price_flagged_gt_200,
            either_endpoint_price_flagged_gt_500,
            either_endpoint_price_flagged_gt_1000,
            (
                coalesce(either_endpoint_price_flagged_lt_1, false)
                OR coalesce(either_endpoint_price_flagged_lt_10, false)
                OR coalesce(either_endpoint_price_flagged_gt_200, false)
                OR coalesce(either_endpoint_price_flagged_gt_500, false)
                OR coalesce(either_endpoint_price_flagged_gt_1000, false)
            ) AS endpoint_price_flagged,
            (
                upper(trim(coalesce(begin_ind_144a, ''))) = 'Y'
                OR upper(trim(coalesce(end_ind_144a, ''))) = 'Y'
            ) AS is_144a_y,
            (
                upper(trim(coalesce(end_grade, ''))) NOT IN ('I', 'H')
            ) AS is_unknown_grade
        FROM {parquet_source(paths)}
        WHERE policy_variant IN ({", ".join(qstr(policy) for policy in POLICY_VARIANTS)})
        """
    )


def sort_policy_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: POLICY_ORDER.get(row["policy_variant"], 999))


def totals_by_policy(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return sort_policy_rows(
        fetch_dicts(
            con,
            """
            SELECT
                policy_variant,
                count(*)::BIGINT AS n_rows,
                count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
                count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
                count(DISTINCT year_month)::BIGINT AS n_year_months,
                sum(CASE WHEN coalesce(total_return_extreme_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_extreme_total_returns,
                sum(CASE WHEN abs(total_return_candidate) > 1.0
                    THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_100pct,
                sum(CASE WHEN coalesce(either_endpoint_price_flagged_lt_10, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged_lt10,
                sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_200, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged_gt200,
                sum(CASE WHEN is_144a_y THEN 1 ELSE 0 END)::BIGINT AS n_144a_y,
                sum(CASE WHEN is_unknown_grade THEN 1 ELSE 0 END)::BIGINT AS n_unknown_grade,
                min(total_return_candidate) AS min_total_return,
                quantile_cont(total_return_candidate, 0.01) AS p01_total_return,
                quantile_cont(total_return_candidate, 0.05) AS p05_total_return,
                quantile_cont(total_return_candidate, 0.50) AS median_total_return,
                avg(total_return_candidate) AS mean_total_return,
                quantile_cont(total_return_candidate, 0.95) AS p95_total_return,
                quantile_cont(total_return_candidate, 0.99) AS p99_total_return,
                max(total_return_candidate) AS max_total_return,
                stddev_samp(total_return_candidate) AS std_total_return
            FROM all_policy
            GROUP BY policy_variant
            """
        )
    )


def totals_by_sample_period(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    selects: list[str] = []
    for sample_period, start, end in SAMPLE_PERIODS:
        selects.append(
            f"""
            SELECT
                {qstr(sample_period)} AS sample_period,
                policy_variant,
                count(*)::BIGINT AS n_rows,
                count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
                count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
                count(DISTINCT year_month)::BIGINT AS n_year_months,
                sum(CASE WHEN coalesce(total_return_extreme_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_extreme_total_returns,
                sum(CASE WHEN abs(total_return_candidate) > 1.0
                    THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_100pct,
                quantile_cont(total_return_candidate, 0.50) AS median_total_return,
                avg(total_return_candidate) AS mean_total_return,
                quantile_cont(total_return_candidate, 0.01) AS p01_total_return,
                quantile_cont(total_return_candidate, 0.99) AS p99_total_return
            FROM all_policy
            WHERE year_month BETWEEN {qstr(start)} AND {qstr(end)}
            GROUP BY policy_variant
            """
        )
    rows = fetch_dicts(con, "\nUNION ALL\n".join(selects))
    return sorted(
        rows,
        key=lambda row: (
            row["sample_period"],
            POLICY_ORDER.get(row["policy_variant"], 999),
        ),
    )


def by_year(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    rows = fetch_dicts(
        con,
        """
        SELECT
            sample_year AS year,
            policy_variant,
            count(*)::BIGINT AS n_rows,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            sum(CASE WHEN coalesce(total_return_extreme_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_extreme_total_returns,
            sum(CASE WHEN abs(total_return_candidate) > 1.0
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_100pct,
            quantile_cont(total_return_candidate, 0.50) AS median_total_return,
            avg(total_return_candidate) AS mean_total_return,
            quantile_cont(total_return_candidate, 0.01) AS p01_total_return,
            quantile_cont(total_return_candidate, 0.99) AS p99_total_return
        FROM all_policy
        GROUP BY sample_year, policy_variant
        """
    )
    return sorted(
        rows,
        key=lambda row: (row["year"], POLICY_ORDER.get(row["policy_variant"], 999)),
    )


def overlap_validation(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        """
        WITH months AS (
            SELECT DISTINCT year_month FROM all_policy
        ),
        base AS (
            SELECT cusip_id, bond_sym_id, year_month, total_return_extreme_flag
            FROM all_policy
            WHERE policy_variant = 'baseline_median_w5_10_200'
        ),
        non_extreme AS (
            SELECT cusip_id, bond_sym_id, year_month
            FROM all_policy
            WHERE policy_variant = 'baseline_median_w5_10_200_non_extreme'
        ),
        one_200 AS (
            SELECT cusip_id, bond_sym_id, year_month
            FROM all_policy
            WHERE policy_variant = 'baseline_median_w5_1_200'
        ),
        vwap AS (
            SELECT cusip_id, bond_sym_id, year_month
            FROM all_policy
            WHERE policy_variant = 'robustness_vwap_w5_10_200'
        ),
        last_rule AS (
            SELECT cusip_id, bond_sym_id, year_month
            FROM all_policy
            WHERE policy_variant = 'comparison_last_w5_10_200'
        ),
        median_w10 AS (
            SELECT cusip_id, bond_sym_id, year_month
            FROM all_policy
            WHERE policy_variant = 'coverage_median_w10_10_200'
        ),
        base_counts AS (
            SELECT
                year_month,
                count(*)::BIGINT AS baseline_rows,
                sum(CASE WHEN coalesce(total_return_extreme_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS baseline_extremes
            FROM base
            GROUP BY year_month
        ),
        non_counts AS (
            SELECT year_month, count(*)::BIGINT AS non_extreme_rows
            FROM non_extreme
            GROUP BY year_month
        ),
        one_counts AS (
            SELECT year_month, count(*)::BIGINT AS baseline_1_200_rows
            FROM one_200
            GROUP BY year_month
        ),
        vwap_counts AS (
            SELECT year_month, count(*)::BIGINT AS vwap_rows
            FROM vwap
            GROUP BY year_month
        ),
        last_counts AS (
            SELECT year_month, count(*)::BIGINT AS last_rows
            FROM last_rule
            GROUP BY year_month
        ),
        w10_counts AS (
            SELECT year_month, count(*)::BIGINT AS median_w10_rows
            FROM median_w10
            GROUP BY year_month
        ),
        vwap_overlap AS (
            SELECT b.year_month, count(*)::BIGINT AS vwap_overlap_with_baseline
            FROM base b
            INNER JOIN vwap v USING (cusip_id, bond_sym_id, year_month)
            GROUP BY b.year_month
        ),
        last_overlap AS (
            SELECT b.year_month, count(*)::BIGINT AS last_overlap_with_baseline
            FROM base b
            INNER JOIN last_rule l USING (cusip_id, bond_sym_id, year_month)
            GROUP BY b.year_month
        ),
        w10_additional AS (
            SELECT w.year_month, count(*)::BIGINT AS median_w10_additional_rows_beyond_baseline
            FROM median_w10 w
            LEFT JOIN base b USING (cusip_id, bond_sym_id, year_month)
            WHERE b.cusip_id IS NULL
            GROUP BY w.year_month
        )
        SELECT
            m.year_month,
            coalesce(b.baseline_rows, 0) AS baseline_median_w5_10_200_rows,
            coalesce(n.non_extreme_rows, 0)
                AS baseline_median_w5_10_200_non_extreme_rows,
            coalesce(b.baseline_rows, 0) - coalesce(n.non_extreme_rows, 0)
                AS rows_removed_by_non_extreme,
            coalesce(b.baseline_extremes, 0) AS baseline_extremes,
            (
                coalesce(b.baseline_rows, 0) - coalesce(n.non_extreme_rows, 0)
                = coalesce(b.baseline_extremes, 0)
            ) AS rows_removed_by_non_extreme_equals_baseline_extremes,
            coalesce(o.baseline_1_200_rows, 0) AS baseline_median_w5_1_200_rows,
            coalesce(v.vwap_rows, 0) AS robustness_vwap_w5_10_200_rows,
            coalesce(l.last_rows, 0) AS comparison_last_w5_10_200_rows,
            coalesce(w.median_w10_rows, 0) AS coverage_median_w10_10_200_rows,
            coalesce(a.median_w10_additional_rows_beyond_baseline, 0)
                AS median_w10_additional_rows_beyond_baseline,
            coalesce(vo.vwap_overlap_with_baseline, 0) AS vwap_overlap_with_baseline,
            coalesce(lo.last_overlap_with_baseline, 0) AS last_overlap_with_baseline
        FROM months m
        LEFT JOIN base_counts b USING (year_month)
        LEFT JOIN non_counts n USING (year_month)
        LEFT JOIN one_counts o USING (year_month)
        LEFT JOIN vwap_counts v USING (year_month)
        LEFT JOIN last_counts l USING (year_month)
        LEFT JOIN w10_counts w USING (year_month)
        LEFT JOIN w10_additional a USING (year_month)
        LEFT JOIN vwap_overlap vo USING (year_month)
        LEFT JOIN last_overlap lo USING (year_month)
        ORDER BY year_month
        """
    )


def rule_comparison_summary(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    comparisons = [
        (
            "baseline_median_w5_10_200_vs_robustness_vwap_w5_10_200",
            "robustness_vwap_w5_10_200",
        ),
        (
            "baseline_median_w5_10_200_vs_comparison_last_w5_10_200",
            "comparison_last_w5_10_200",
        ),
        (
            "baseline_median_w5_10_200_vs_coverage_median_w10_10_200",
            "coverage_median_w10_10_200",
        ),
    ]
    selects: list[str] = []
    for comparison, other_policy in comparisons:
        selects.append(
            f"""
            SELECT
                {qstr(comparison)} AS comparison,
                count(*)::BIGINT AS n_common_rows,
                quantile_cont(abs_total_return_diff, 0.50)
                    AS p50_abs_total_return_diff,
                quantile_cont(abs_total_return_diff, 0.95)
                    AS p95_abs_total_return_diff,
                quantile_cont(abs_total_return_diff, 0.99)
                    AS p99_abs_total_return_diff,
                max(abs_total_return_diff) AS max_abs_total_return_diff,
                sum(CASE WHEN baseline_extreme AND NOT other_extreme
                    THEN 1 ELSE 0 END)::BIGINT AS n_baseline_extreme_other_not,
                sum(CASE WHEN other_extreme AND NOT baseline_extreme
                    THEN 1 ELSE 0 END)::BIGINT AS n_other_extreme_baseline_not
            FROM (
                SELECT
                    abs(b.total_return_candidate - o.total_return_candidate)
                        AS abs_total_return_diff,
                    coalesce(b.total_return_extreme_flag, false) AS baseline_extreme,
                    coalesce(o.total_return_extreme_flag, false) AS other_extreme
                FROM all_policy b
                INNER JOIN all_policy o
                    ON b.cusip_id = o.cusip_id
                   AND b.bond_sym_id = o.bond_sym_id
                   AND b.year_month = o.year_month
                WHERE b.policy_variant = 'baseline_median_w5_10_200'
                  AND o.policy_variant = {qstr(other_policy)}
            ) joined
            """
        )
    return fetch_dicts(con, "\nUNION ALL\n".join(selects))


def extreme_attribution(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        """
        SELECT
            sample_year AS year,
            year_month,
            coalesce(nullif(price_transition_category, ''), '<blank>')
                AS price_transition_category,
            coalesce(nullif(coupon_feasibility_category, ''), '<blank>')
                AS coupon_feasibility_category,
            coalesce(nullif(begin_grade, ''), '<blank>') AS begin_grade,
            coalesce(nullif(end_grade, ''), '<blank>') AS end_grade,
            coalesce(nullif(begin_cpn_type_cd, ''), '<blank>') AS begin_cpn_type_cd,
            coalesce(nullif(end_cpn_type_cd, ''), '<blank>') AS end_cpn_type_cd,
            coalesce(nullif(begin_ind_144a, ''), '<blank>') AS begin_ind_144a,
            coalesce(nullif(end_ind_144a, ''), '<blank>') AS end_ind_144a,
            coalesce(either_endpoint_price_flagged_lt_1, false)
                AS either_endpoint_price_flagged_lt_1,
            coalesce(either_endpoint_price_flagged_lt_10, false)
                AS either_endpoint_price_flagged_lt_10,
            coalesce(either_endpoint_price_flagged_gt_200, false)
                AS either_endpoint_price_flagged_gt_200,
            coalesce(either_endpoint_price_flagged_gt_500, false)
                AS either_endpoint_price_flagged_gt_500,
            coalesce(either_endpoint_price_flagged_gt_1000, false)
                AS either_endpoint_price_flagged_gt_1000,
            count(*)::BIGINT AS n_rows,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            min(total_return_candidate) AS min_total_return,
            max(total_return_candidate) AS max_total_return
        FROM all_policy
        WHERE policy_variant = 'baseline_median_w5_10_200'
          AND abs(total_return_candidate) > 0.5
        GROUP BY
            sample_year,
            year_month,
            price_transition_category,
            coupon_feasibility_category,
            begin_grade,
            end_grade,
            begin_cpn_type_cd,
            end_cpn_type_cd,
            begin_ind_144a,
            end_ind_144a,
            either_endpoint_price_flagged_lt_1,
            either_endpoint_price_flagged_lt_10,
            either_endpoint_price_flagged_gt_200,
            either_endpoint_price_flagged_gt_500,
            either_endpoint_price_flagged_gt_1000
        ORDER BY n_rows DESC, year_month
        """
    )


def outlier_sample(con: duckdb.DuckDBPyConnection, sample_size: int) -> list[dict[str, Any]]:
    if sample_size <= 0:
        return []
    return fetch_dicts(
        con,
        f"""
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            policy_variant,
            total_return_candidate,
            price_return,
            coupon_return_component,
            coupon_cash_flow_candidate,
            begin_price,
            end_price,
            begin_endpoint_trade_date,
            end_endpoint_trade_date,
            begin_cpn_type_cd,
            end_cpn_type_cd,
            begin_grade,
            end_grade,
            begin_ind_144a,
            end_ind_144a,
            price_transition_category,
            coupon_feasibility_category,
            price_valid_positive_pair_flag,
            price_valid_1_200_pair_flag,
            price_valid_1_500_pair_flag,
            price_valid_10_200_pair_flag,
            price_valid_10_500_pair_flag,
            begin_endpoint_price_lt_1,
            begin_endpoint_price_lt_10,
            begin_endpoint_price_gt_200,
            begin_endpoint_price_gt_500,
            begin_endpoint_price_gt_1000,
            end_endpoint_price_lt_1,
            end_endpoint_price_lt_10,
            end_endpoint_price_gt_200,
            end_endpoint_price_gt_500,
            end_endpoint_price_gt_1000,
            either_endpoint_price_flagged_lt_1,
            either_endpoint_price_flagged_lt_10,
            either_endpoint_price_flagged_gt_200,
            either_endpoint_price_flagged_gt_500,
            either_endpoint_price_flagged_gt_1000
        FROM all_policy
        WHERE policy_variant = 'baseline_median_w5_10_200'
          AND (
                abs(total_return_candidate) > 0.5
             OR abs(total_return_candidate) > 1.0
             OR coalesce(endpoint_price_flagged, false)
             OR coalesce(is_144a_y, false)
             OR coalesce(is_unknown_grade, false)
             OR coalesce(coupon_feasibility_category, '') NOT IN (
                    'stable_fxpv_plain_fixed',
                    'stable_fxzc_zero_coupon'
                )
          )
        ORDER BY
            abs(total_return_candidate) DESC NULLS LAST,
            coalesce(endpoint_price_flagged, false) DESC,
            coalesce(is_144a_y, false) DESC,
            coalesce(is_unknown_grade, false) DESC,
            year_month
        LIMIT {sample_size}
        """
    )


def row_by_policy(rows: list[dict[str, Any]], policy_variant: str) -> dict[str, Any]:
    for row in rows:
        if row["policy_variant"] == policy_variant:
            return row
    return {}


def sample_row(
    rows: list[dict[str, Any]], sample_period: str, policy_variant: str
) -> dict[str, Any]:
    for row in rows:
        if row["sample_period"] == sample_period and row["policy_variant"] == policy_variant:
            return row
    return {}


def expected_count_mismatches(
    totals_policy: list[dict[str, Any]], sample_totals: list[dict[str, Any]]
) -> list[str]:
    messages: list[str] = []
    for policy_variant, (expected_rows, expected_extremes) in EXPECTED_FULL_COUNTS.items():
        row = row_by_policy(totals_policy, policy_variant)
        actual_rows = to_int(row.get("n_rows"))
        actual_extremes = to_int(row.get("n_extreme_total_returns"))
        if actual_rows != expected_rows or actual_extremes != expected_extremes:
            target_suffix = ""
            target_expected = EXPECTED_TARGET_COUNTS.get(policy_variant)
            target_row = sample_row(
                sample_totals, "target_2003_08_to_2020_09", policy_variant
            )
            if target_expected is not None:
                target_rows = to_int(target_row.get("n_rows"))
                target_extremes = to_int(target_row.get("n_extreme_total_returns"))
                if (target_rows, target_extremes) == target_expected:
                    target_suffix = (
                        "; target period matches expected, so the discrepancy "
                        "is isolated to pre-target months 2002-08 through 2003-07"
                    )
            messages.append(
                "full_available "
                + f"{policy_variant}: rows actual={actual_rows:,} "
                + f"expected={expected_rows:,}; extremes actual={actual_extremes:,} "
                + f"expected={expected_extremes:,}"
                + target_suffix
            )
    for policy_variant, (expected_rows, expected_extremes) in EXPECTED_TARGET_COUNTS.items():
        row = sample_row(
            sample_totals, "target_2003_08_to_2020_09", policy_variant
        )
        actual_rows = to_int(row.get("n_rows"))
        actual_extremes = to_int(row.get("n_extreme_total_returns"))
        if actual_rows != expected_rows or actual_extremes != expected_extremes:
            messages.append(
                "target_2003_08_to_2020_09 "
                + f"{policy_variant}: rows actual={actual_rows:,} "
                + f"expected={expected_rows:,}; extremes actual={actual_extremes:,} "
                + f"expected={expected_extremes:,}"
            )
    return messages


def validation_summary_text(
    manifest_validation: dict[str, Any],
    totals_policy: list[dict[str, Any]],
    sample_totals: list[dict[str, Any]],
    overlap_rows: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    count_mismatches: list[str],
) -> str:
    pass_flag = bool(manifest_validation.get("validation_pass"))
    status = (
        "PASS_WITH_WARNINGS"
        if pass_flag and count_mismatches
        else "PASS"
        if pass_flag
        else "WARN/FAIL"
    )
    lines = [
        "Total-return policy-applied candidate validation summary",
        "",
        f"Validation status: {status}",
        f"Total month-policy outputs: {manifest_validation.get('n_manifest_rows', 0):,}",
        f"Readable output files: {manifest_validation.get('n_output_files_readable', 0):,}",
        f"Duplicate manifest keys: {manifest_validation.get('n_duplicate_manifest_keys', 0):,}",
        "",
        "Rows and extremes by policy variant:",
    ]
    for row in totals_policy:
        lines.append(
            "  "
            + f"{row['policy_variant']}: rows={row['n_rows']:,}, "
            + f"extremes={row['n_extreme_total_returns']:,}, "
            + f"abs_gt_100pct={row['n_abs_gt_100pct']:,}"
        )
    lines.extend(["", "Target-period counts:"])
    for policy in POLICY_VARIANTS:
        row = sample_row(sample_totals, "target_2003_08_to_2020_09", policy)
        lines.append(
            "  "
            + f"{policy}: rows={row.get('n_rows', 0):,}, "
            + f"extremes={row.get('n_extreme_total_returns', 0):,}"
        )
    total_removed_failures = sum(
        1
        for row in overlap_rows
        if not row.get("rows_removed_by_non_extreme_equals_baseline_extremes")
    )
    lines.extend(
        [
            "",
            "Baseline vs non-extreme removal check:",
            f"  Month failures: {total_removed_failures:,}",
            "",
            "Rule comparison highlights:",
        ]
    )
    for row in comparisons:
        lines.append(
            "  "
            + f"{row['comparison']}: common={row['n_common_rows']:,}, "
            + f"p95_abs_diff={row['p95_abs_total_return_diff']}, "
            + f"p99_abs_diff={row['p99_abs_total_return_diff']}, "
            + f"max_abs_diff={row['max_abs_total_return_diff']}"
        )
    lines.extend(
        [
            "",
            "Accidental return-column checks:",
            "  excess_return/risk_free_return/scaled_return present: "
            + (
                "False"
                if not any(
                    [
                        manifest_validation.get(
                            "any_accidental_excess_return_column_present"
                        ),
                        manifest_validation.get(
                            "any_accidental_risk_free_return_column_present"
                        ),
                        manifest_validation.get(
                            "any_accidental_scaled_return_column_present"
                        ),
                    ]
                )
                else "True"
            ),
            "",
            "Expected count checks:",
        ]
    )
    if count_mismatches:
        lines.extend(f"  {message}" for message in count_mismatches)
    else:
        lines.append("  Full-sample and target-period expected counts match.")
    lines.extend(
        [
            "",
            "Recommendation:",
            (
                "  The audit-only policy-applied candidate layer is validated. "
                "The next step should still be explicitly approved before any "
                "final analysis-ready panel is created; excess-return construction, "
                "risk-free subtraction, caps/winsorization, 144A filtering, grade "
                "filtering, and final endpoint-rule selection remain out of scope."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(f"Policy-applied audit manifest not found: {args.manifest}")
    if not args.total_return_manifest.exists():
        raise FileNotFoundError(
            f"Total-return candidate manifest not found: {args.total_return_manifest}"
        )

    months = target_months(args)
    if len(months) != EXPECTED_MONTHS:
        raise ValueError(f"Expected {EXPECTED_MONTHS} months, got {len(months)}")

    policy_manifest = read_policy_manifest(args.manifest)
    total_return_manifest_rows = read_month_manifest(args.total_return_manifest)
    total_return_months = {
        (row["year"], row["month"]) for row in total_return_manifest_rows
    }
    expected_month_set = {(target.year, target.month) for target in months}
    missing_total_return_months = sorted(expected_month_set - total_return_months)
    if missing_total_return_months:
        missing = ", ".join(f"{year:04d}-{month:02d}" for year, month in missing_total_return_months)
        raise ValueError(f"Total-return candidate manifest missing months: {missing}")

    manifest_by_key: dict[tuple[int, int, str], dict[str, Any]] = {}
    duplicate_manifest_keys = 0
    for row in policy_manifest:
        key = manifest_key(row)
        if key in manifest_by_key:
            duplicate_manifest_keys += 1
        manifest_by_key[key] = row

    expected_key_set = expected_keys(months)
    manifest_key_set = set(manifest_by_key)
    missing_keys = expected_key_set - manifest_key_set
    unexpected_keys = manifest_key_set - expected_key_set

    con = duckdb.connect()
    configure_duckdb(con, args)
    print("Validating policy-applied files one month-policy output at a time...")
    period_rows: list[dict[str, Any]] = []
    readable_paths: list[Path] = []
    for target in months:
        for policy_variant in POLICY_VARIANTS:
            manifest_row = manifest_by_key.get((target.year, target.month, policy_variant))
            row = validate_policy_file(con, target, policy_variant, manifest_row)
            period_rows.append(row)
            if row["file_readable"]:
                readable_paths.append(Path(row["file_path"]))

    print("Loading readable policy-applied outputs for aggregate reports...")
    create_all_policy(con, readable_paths)
    totals_policy_rows = totals_by_policy(con)
    sample_period_rows = totals_by_sample_period(con)
    by_year_rows = by_year(con)
    overlap_rows = overlap_validation(con)
    comparison_rows = rule_comparison_summary(con)
    attribution_rows = extreme_attribution(con)
    sample_rows = outlier_sample(con, args.outlier_sample_size)

    count_mismatches = expected_count_mismatches(
        totals_policy_rows, sample_period_rows
    )

    status_counts: dict[str, int] = {}
    for row in policy_manifest:
        status = str(row.get("status", "")).strip()
        status_counts[status] = status_counts.get(status, 0) + 1

    any_accidental_excess = any(
        bool(row.get("accidental_excess_return_column_present")) for row in period_rows
    )
    any_accidental_rf = any(
        bool(row.get("accidental_risk_free_return_column_present"))
        for row in period_rows
    )
    any_accidental_scaled = any(
        bool(row.get("accidental_scaled_return_column_present")) for row in period_rows
    )
    total_duplicate_keys = sum(to_int(row.get("duplicate_keys")) for row in period_rows)
    total_policy_violations = sum(
        to_int(row.get("policy_violations")) for row in period_rows
    )
    non_extreme_failures = sum(
        1
        for row in overlap_rows
        if not row.get("rows_removed_by_non_extreme_equals_baseline_extremes")
    )
    validation_pass = (
        len(policy_manifest) == EXPECTED_MONTH_POLICY_OUTPUTS
        and len(manifest_key_set) == EXPECTED_MONTH_POLICY_OUTPUTS
        and duplicate_manifest_keys == 0
        and not missing_keys
        and not unexpected_keys
        and status_counts.get("failed", 0) == 0
        and sum(1 for row in period_rows if row["file_readable"])
        == EXPECTED_MONTH_POLICY_OUTPUTS
        and total_duplicate_keys == 0
        and total_policy_violations == 0
        and not any_accidental_excess
        and not any_accidental_rf
        and not any_accidental_scaled
        and non_extreme_failures == 0
    )
    manifest_validation = {
        "n_manifest_rows": len(policy_manifest),
        "n_unique_year_month_policy_variant_keys": len(manifest_key_set),
        "n_duplicate_manifest_keys": duplicate_manifest_keys,
        "n_expected_months": EXPECTED_MONTHS,
        "n_expected_policy_variants": len(POLICY_VARIANTS),
        "n_expected_month_policy_outputs": EXPECTED_MONTH_POLICY_OUTPUTS,
        "n_missing_month_policy_outputs": len(missing_keys),
        "n_unexpected_month_policy_outputs": len(unexpected_keys),
        "n_success": status_counts.get("success", 0),
        "n_skipped_exists": status_counts.get("skipped_exists", 0)
        + status_counts.get("skipped_existing", 0),
        "n_failed": status_counts.get("failed", 0),
        "n_output_files_readable": sum(1 for row in period_rows if row["file_readable"]),
        "total_output_rows": sum(to_int(row.get("n_rows")) for row in period_rows),
        "validation_pass": validation_pass,
        "any_accidental_excess_return_column_present": any_accidental_excess,
        "any_accidental_risk_free_return_column_present": any_accidental_rf,
        "any_accidental_scaled_return_column_present": any_accidental_scaled,
    }
    summary = validation_summary_text(
        manifest_validation,
        totals_policy_rows,
        sample_period_rows,
        overlap_rows,
        comparison_rows,
        count_mismatches,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_dict_report(
        args.output_dir / "policy_applied_manifest_validation.csv",
        [manifest_validation],
        [
            "n_manifest_rows",
            "n_unique_year_month_policy_variant_keys",
            "n_duplicate_manifest_keys",
            "n_expected_months",
            "n_expected_policy_variants",
            "n_expected_month_policy_outputs",
            "n_missing_month_policy_outputs",
            "n_unexpected_month_policy_outputs",
            "n_success",
            "n_skipped_exists",
            "n_failed",
            "n_output_files_readable",
            "total_output_rows",
            "validation_pass",
        ],
    )
    write_dict_report(
        args.output_dir / "policy_applied_period_validation.csv",
        sorted(period_rows, key=policy_order_key),
        PERIOD_VALIDATION_COLUMNS,
    )
    write_dict_report(
        args.output_dir / "policy_applied_totals_by_policy.csv",
        totals_policy_rows,
        [
            "policy_variant",
            "n_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_year_months",
            "n_extreme_total_returns",
            "n_abs_gt_100pct",
            "n_endpoint_price_flagged_lt10",
            "n_endpoint_price_flagged_gt200",
            "n_144a_y",
            "n_unknown_grade",
            "min_total_return",
            "p01_total_return",
            "p05_total_return",
            "median_total_return",
            "mean_total_return",
            "p95_total_return",
            "p99_total_return",
            "max_total_return",
            "std_total_return",
        ],
    )
    write_dict_report(
        args.output_dir / "policy_applied_totals_by_sample_period.csv",
        sample_period_rows,
        [
            "sample_period",
            "policy_variant",
            "n_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_year_months",
            "n_extreme_total_returns",
            "n_abs_gt_100pct",
            "median_total_return",
            "mean_total_return",
            "p01_total_return",
            "p99_total_return",
        ],
    )
    write_dict_report(
        args.output_dir / "policy_applied_by_year.csv",
        by_year_rows,
        [
            "year",
            "policy_variant",
            "n_rows",
            "n_unique_cusip_id",
            "n_extreme_total_returns",
            "n_abs_gt_100pct",
            "median_total_return",
            "mean_total_return",
            "p01_total_return",
            "p99_total_return",
        ],
    )
    write_dict_report(
        args.output_dir / "policy_applied_overlap_validation.csv",
        overlap_rows,
        [
            "year_month",
            "baseline_median_w5_10_200_rows",
            "baseline_median_w5_10_200_non_extreme_rows",
            "rows_removed_by_non_extreme",
            "baseline_extremes",
            "rows_removed_by_non_extreme_equals_baseline_extremes",
            "baseline_median_w5_1_200_rows",
            "robustness_vwap_w5_10_200_rows",
            "comparison_last_w5_10_200_rows",
            "coverage_median_w10_10_200_rows",
            "median_w10_additional_rows_beyond_baseline",
            "vwap_overlap_with_baseline",
            "last_overlap_with_baseline",
        ],
    )
    write_dict_report(
        args.output_dir / "policy_applied_rule_comparison_summary.csv",
        comparison_rows,
        [
            "comparison",
            "n_common_rows",
            "p50_abs_total_return_diff",
            "p95_abs_total_return_diff",
            "p99_abs_total_return_diff",
            "max_abs_total_return_diff",
            "n_baseline_extreme_other_not",
            "n_other_extreme_baseline_not",
        ],
    )
    write_dict_report(
        args.output_dir / "policy_applied_extreme_attribution.csv",
        attribution_rows,
        [
            "year",
            "year_month",
            "price_transition_category",
            "coupon_feasibility_category",
            "begin_grade",
            "end_grade",
            "begin_cpn_type_cd",
            "end_cpn_type_cd",
            "begin_ind_144a",
            "end_ind_144a",
            "either_endpoint_price_flagged_lt_1",
            "either_endpoint_price_flagged_lt_10",
            "either_endpoint_price_flagged_gt_200",
            "either_endpoint_price_flagged_gt_500",
            "either_endpoint_price_flagged_gt_1000",
            "n_rows",
            "n_unique_cusip_id",
            "min_total_return",
            "max_total_return",
        ],
    )
    write_dict_report(
        args.output_dir / "policy_applied_outlier_sample.csv",
        sample_rows,
        [
            "cusip_id",
            "bond_sym_id",
            "year_month",
            "policy_variant",
            "total_return_candidate",
            "price_return",
            "coupon_return_component",
            "coupon_cash_flow_candidate",
            "begin_price",
            "end_price",
            "begin_endpoint_trade_date",
            "end_endpoint_trade_date",
            "begin_cpn_type_cd",
            "end_cpn_type_cd",
            "begin_grade",
            "end_grade",
            "begin_ind_144a",
            "end_ind_144a",
            "price_transition_category",
            "coupon_feasibility_category",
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
        ],
    )
    write_text_report(
        args.output_dir / "policy_applied_validation_summary.txt",
        summary,
    )

    baseline_full = row_by_policy(
        totals_policy_rows, "baseline_median_w5_10_200"
    )
    baseline_target = sample_row(
        sample_period_rows,
        "target_2003_08_to_2020_09",
        "baseline_median_w5_10_200",
    )
    non_extreme = row_by_policy(
        totals_policy_rows, "baseline_median_w5_10_200_non_extreme"
    )
    print("")
    print("Total-return policy-applied validation")
    print(f"  validation pass: {validation_pass}")
    print(f"  manifest rows: {len(policy_manifest):,}")
    print(f"  unique month-policy keys: {len(manifest_key_set):,}")
    print(f"  output files readable: {manifest_validation['n_output_files_readable']:,}")
    print(f"  total output rows: {manifest_validation['total_output_rows']:,}")
    print(
        "  baseline full rows/extremes: "
        f"{baseline_full.get('n_rows', 0):,}/"
        f"{baseline_full.get('n_extreme_total_returns', 0):,}"
    )
    print(
        "  baseline target rows/extremes: "
        f"{baseline_target.get('n_rows', 0):,}/"
        f"{baseline_target.get('n_extreme_total_returns', 0):,}"
    )
    print(
        "  non-extreme full rows/extremes: "
        f"{non_extreme.get('n_rows', 0):,}/"
        f"{non_extreme.get('n_extreme_total_returns', 0):,}"
    )
    print(f"  duplicate output keys: {total_duplicate_keys:,}")
    print(f"  policy violations: {total_policy_violations:,}")
    print(f"  non-extreme removal check failures: {non_extreme_failures:,}")
    print(f"  expected count mismatches: {len(count_mismatches):,}")
    print(f"  output folder: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
