#!/usr/bin/env python3
"""Construct pilot monthly TRACE total-return candidates.

This script adds first-pass total-return candidate fields to the validated
coupon cash-flow candidate layer. It does not construct excess returns,
risk-free adjustments, price caps, row filters, 144A exclusions, grade filters,
or a final canonical endpoint rule.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


PILOT_MONTHS = ["2002-08", "2007-02", "2009-01", "2013-02", "2020-04"]
RULE_ORDER_SQL = (
    "CASE rule_id "
    "WHEN 'last_w5' THEN 1 "
    "WHEN 'median_w5' THEN 2 "
    "WHEN 'vwap_w5' THEN 3 "
    "WHEN 'median_w10' THEN 4 "
    "ELSE 99 END"
)
FORBIDDEN_COLUMNS = [
    "excess_return",
    "risk_free_return",
    "scaled_return",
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
        description="Construct pilot monthly TRACE total-return candidates."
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
        "--audit-dir",
        type=Path,
        default=Path("data/audit/phase2/monthly_total_return_candidates"),
    )
    parser.add_argument(
        "--target-month",
        action="append",
        default=None,
        help=(
            "Target current month in YYYY-MM form. May be supplied multiple "
            "times. Defaults to the approved total-return pilot months."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_total_return_candidates_duckdb"),
    )
    parser.add_argument("--outlier-sample-size", type=int, default=500)
    return parser.parse_args()


def qstr(value: str | Path) -> str:
    text = str(value)
    return "'" + text.replace("'", "''") + "'"


def parse_target_month(text: str) -> MonthTarget:
    parts = text.split("-")
    if len(parts) != 2:
        raise ValueError(f"Invalid target month {text!r}; expected YYYY-MM")
    year = int(parts[0])
    month = int(parts[1])
    if month < 1 or month > 12:
        raise ValueError(f"Invalid target month {text!r}; month must be 1-12")
    return MonthTarget(year, month)


def target_months(args: argparse.Namespace) -> list[MonthTarget]:
    month_texts = args.target_month or PILOT_MONTHS
    targets = [parse_target_month(text) for text in month_texts]
    deduped = {(target.year, target.month): target for target in targets}
    return [deduped[key] for key in sorted(deduped)]


def input_path(input_root: Path, target: MonthTarget) -> Path:
    return (
        input_root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"trace_monthly_coupon_cash_flow_candidates_{target.year:04d}_{target.month:02d}.parquet"
    )


def output_path(output_root: Path, target: MonthTarget) -> Path:
    return (
        output_root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"trace_monthly_total_return_candidates_{target.year:04d}_{target.month:02d}.parquet"
    )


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


def parquet_source(paths: list[Path]) -> str:
    if not paths:
        raise ValueError("No total-return candidate parquet paths supplied")
    return "read_parquet([" + ", ".join(qstr(path) for path in paths) + "])"


def create_total_return_candidates(
    con: duckdb.DuckDBPyConnection,
    target: MonthTarget,
    coupon_path: Path,
) -> dict[str, Any]:
    con.execute("DROP TABLE IF EXISTS input_coupons")
    con.execute("DROP TABLE IF EXISTS total_return_candidates")
    con.execute(
        f"""
        CREATE TEMP TABLE input_coupons AS
        SELECT *
        FROM read_parquet({qstr(coupon_path)})
        WHERE year_month = {qstr(target.year_month)}
        """
    )
    con.execute(
        """
        CREATE TEMP TABLE total_return_candidates AS
        WITH base AS (
            SELECT
                *,
                (
                    coalesce(coupon_cash_flow_available_flag, false)
                    AND coalesce(pair_return_ready_flag, false)
                ) AS total_return_available_flag
            FROM input_coupons
        ),
        calculated AS (
            SELECT
                *,
                NOT total_return_available_flag AS total_return_deferred_flag,
                CASE
                    WHEN total_return_available_flag THEN ''
                    WHEN NOT coalesce(pair_return_ready_flag, false)
                        THEN 'pair_return_not_ready'
                    WHEN NOT coalesce(coupon_cash_flow_available_flag, false)
                        THEN coalesce(
                            nullif(coupon_cash_flow_deferred_reason, ''),
                            'coupon_cash_flow_unavailable'
                        )
                    ELSE 'total_return_unavailable'
                END AS total_return_deferred_reason,
                CASE
                    WHEN total_return_available_flag
                        THEN coupon_cash_flow_candidate / nullif(begin_price, 0)
                    ELSE NULL
                END AS coupon_return_component,
                CASE
                    WHEN total_return_available_flag
                        THEN (
                            end_price
                            - begin_price
                            + coupon_cash_flow_candidate
                        ) / nullif(begin_price, 0)
                    ELSE NULL
                END AS total_return_candidate
            FROM base
        )
        SELECT
            *,
            CASE
                WHEN total_return_available_flag THEN
                    total_return_candidate
                    - (
                        price_return
                        + coupon_cash_flow_candidate / nullif(begin_price, 0)
                    )
                ELSE NULL
            END AS total_return_formula_check_diff,
            abs(total_return_candidate) AS total_return_abs,
            total_return_candidate < -1.0 AS total_return_lt_neg_100_flag,
            total_return_candidate < -0.5 AS total_return_lt_neg_50_flag,
            total_return_candidate > 0.5 AS total_return_gt_50_flag,
            total_return_candidate > 1.0 AS total_return_gt_100_flag,
            total_return_candidate > 5.0 AS total_return_gt_500_flag,
            (
                total_return_candidate < -0.5
                OR total_return_candidate > 0.5
            ) AS total_return_extreme_flag
        FROM calculated
        """
    )
    return fetch_one_dict(
        con,
        "SELECT count(*)::BIGINT AS input_coupon_cash_flow_rows FROM input_coupons",
    )


def output_columns(con: duckdb.DuckDBPyConnection, table: str = "total_return_candidates") -> list[str]:
    return [row[1] for row in con.execute(f"PRAGMA table_info({table})").fetchall()]


def validate_month(
    con: duckdb.DuckDBPyConnection,
    target: MonthTarget,
    input_rows: int,
    out_path: Path,
) -> dict[str, Any]:
    columns = output_columns(con)
    validation = fetch_one_dict(
        con,
        f"""
        WITH duplicate_keys AS (
            SELECT cusip_id, bond_sym_id, year_month, rule_id
            FROM total_return_candidates
            GROUP BY cusip_id, bond_sym_id, year_month, rule_id
            HAVING count(*) > 1
        ),
        price_changes AS (
            SELECT
                t.cusip_id,
                t.bond_sym_id,
                t.year_month,
                t.rule_id
            FROM total_return_candidates t
            JOIN input_coupons i
              ON i.cusip_id = t.cusip_id
             AND i.bond_sym_id = t.bond_sym_id
             AND i.year_month = t.year_month
             AND i.rule_id = t.rule_id
            WHERE t.price_return IS DISTINCT FROM i.price_return
        ),
        coupon_changes AS (
            SELECT
                t.cusip_id,
                t.bond_sym_id,
                t.year_month,
                t.rule_id
            FROM total_return_candidates t
            JOIN input_coupons i
              ON i.cusip_id = t.cusip_id
             AND i.bond_sym_id = t.bond_sym_id
             AND i.year_month = t.year_month
             AND i.rule_id = t.rule_id
            WHERE t.coupon_cash_flow_candidate
                IS DISTINCT FROM i.coupon_cash_flow_candidate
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
            FROM total_return_candidates
            WHERE coalesce(total_return_available_flag, false)
              AND total_return_candidate IS NOT NULL
        )
        SELECT
            {qstr(target.year_month)} AS year_month,
            {qstr(str(out_path))} AS output_path,
            {input_rows}::BIGINT AS input_coupon_cash_flow_rows,
            count(*)::BIGINT AS output_total_return_rows,
            {input_rows}::BIGINT = count(*)::BIGINT AS row_count_match,
            (SELECT count(*)::BIGINT FROM duplicate_keys) AS duplicate_keys,
            (SELECT count(*)::BIGINT FROM price_changes)
                AS price_return_changed_count,
            (SELECT count(*)::BIGINT FROM coupon_changes)
                AS coupon_cash_flow_changed_count,
            coalesce((SELECT max(formula_abs_diff) FROM formula_checks), 0.0)
                AS max_formula_abs_diff,
            (SELECT count(*)::BIGINT FROM formula_checks
             WHERE formula_abs_diff > 1e-12) AS formula_diffs_gt_1e_12,
            (SELECT count(*)::BIGINT FROM formula_checks
             WHERE formula_abs_diff > 1e-10) AS formula_diffs_gt_1e_10,
            (SELECT count(*)::BIGINT FROM formula_checks
             WHERE formula_abs_diff > formula_tolerance) AS formula_mismatches,
            sum(CASE
                WHEN NOT total_return_available_flag
                 AND total_return_candidate IS NOT NULL
                THEN 1 ELSE 0 END)::BIGINT
                AS unavailable_rows_with_nonnull_total_return,
            sum(CASE
                WHEN total_return_available_flag
                 AND total_return_candidate IS NULL
                THEN 1 ELSE 0 END)::BIGINT
                AS available_rows_with_null_total_return
        FROM total_return_candidates
        """
    )
    validation["accidental_excess_return_column_present"] = "excess_return" in columns
    validation["accidental_risk_free_return_column_present"] = "risk_free_return" in columns
    validation["accidental_scaled_return_column_present"] = "scaled_return" in columns

    problems = {
        "row_count_match": not bool(validation["row_count_match"]),
        "duplicate_keys": to_int(validation["duplicate_keys"]) > 0,
        "price_return_changed_count": to_int(validation["price_return_changed_count"]) > 0,
        "coupon_cash_flow_changed_count": (
            to_int(validation["coupon_cash_flow_changed_count"]) > 0
        ),
        "formula_mismatches": to_int(validation["formula_mismatches"]) > 0,
        "unavailable_rows_with_nonnull_total_return": (
            to_int(validation["unavailable_rows_with_nonnull_total_return"]) > 0
        ),
        "available_rows_with_null_total_return": (
            to_int(validation["available_rows_with_null_total_return"]) > 0
        ),
        "excess_return_present": validation["accidental_excess_return_column_present"],
        "risk_free_return_present": validation["accidental_risk_free_return_column_present"],
        "scaled_return_present": validation["accidental_scaled_return_column_present"],
    }
    if any(problems.values()):
        raise ValueError(
            f"Total-return candidate validation failed for {target.year_month}: {problems}"
        )
    return validation


def write_month_output(con: duckdb.DuckDBPyConnection, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"""
        COPY (
            SELECT *
            FROM total_return_candidates
            ORDER BY year_month, {RULE_ORDER_SQL}, cusip_id, bond_sym_id
        )
        TO {qstr(out_path)}
        (FORMAT PARQUET)
        """
    )


def create_all_total_return_candidates(
    con: duckdb.DuckDBPyConnection, paths: list[Path]
) -> None:
    con.execute("DROP TABLE IF EXISTS all_total_return_candidates")
    con.execute(
        f"""
        CREATE TEMP TABLE all_total_return_candidates AS
        SELECT *
        FROM {parquet_source(paths)}
        """
    )


def summary_rows(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            year_month,
            rule_id,
            count(*)::BIGINT AS n_rows,
            sum(CASE WHEN coalesce(total_return_available_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_total_return_available,
            sum(CASE WHEN total_return_candidate IS NOT NULL
                THEN 1 ELSE 0 END)::BIGINT AS n_total_return_candidate_nonnull,
            sum(CASE WHEN coalesce(total_return_deferred_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_total_return_deferred,
            sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_pair_return_ready_rows,
            sum(CASE WHEN coalesce(coupon_cash_flow_available_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_coupon_cash_flow_available,
            sum(CASE WHEN coalesce(zero_coupon_nonzero_rate_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_zero_coupon_nonzero_rate_flag,
            sum(CASE WHEN coalesce(price_return_extreme_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_return_extreme,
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
            sum(CASE
                WHEN coalesce(total_return_available_flag, false)
                 AND coalesce(price_valid_1_200_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_total_return_available_and_price_valid_1_200,
            sum(CASE
                WHEN coalesce(total_return_available_flag, false)
                 AND coalesce(price_valid_1_500_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_total_return_available_and_price_valid_1_500,
            sum(CASE
                WHEN coalesce(total_return_available_flag, false)
                 AND coalesce(price_valid_10_200_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_total_return_available_and_price_valid_10_200,
            sum(CASE
                WHEN coalesce(total_return_available_flag, false)
                 AND coalesce(price_valid_10_500_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_total_return_available_and_price_valid_10_500
        FROM all_total_return_candidates
        GROUP BY year_month, rule_id
        ORDER BY year_month, {RULE_ORDER_SQL}
        """
    )


def availability_reconciliation_rows(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            year_month,
            rule_id,
            count(*)::BIGINT AS n_rows,
            sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_pair_return_ready,
            sum(CASE WHEN coalesce(coupon_cash_flow_available_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_coupon_cash_flow_available,
            sum(CASE WHEN coalesce(total_return_available_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_total_return_available_flag,
            sum(CASE WHEN total_return_candidate IS NOT NULL
                THEN 1 ELSE 0 END)::BIGINT AS n_total_return_candidate_nonnull,
            sum(CASE WHEN coalesce(total_return_deferred_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_total_return_deferred,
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
            sum(CASE
                WHEN coalesce(coupon_cash_flow_available_flag, false)
                 AND NOT coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_coupon_available_but_pair_not_ready,
            sum(CASE
                WHEN coalesce(pair_return_ready_flag, false)
                 AND NOT coalesce(coupon_cash_flow_available_flag, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_pair_ready_but_coupon_unavailable,
            sum(CASE
                WHEN coalesce(coupon_cash_flow_available_flag, false)
                 AND coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_coupon_and_pair_ready,
            (
                sum(CASE
                    WHEN coalesce(coupon_cash_flow_available_flag, false)
                     AND coalesce(pair_return_ready_flag, false)
                    THEN 1 ELSE 0 END)
                - sum(CASE WHEN coalesce(total_return_available_flag, false)
                    THEN 1 ELSE 0 END)
            )::BIGINT AS n_coupon_and_pair_ready_minus_total_available
        FROM all_total_return_candidates
        GROUP BY year_month, rule_id
        ORDER BY year_month, {RULE_ORDER_SQL}
        """
    )


def distribution_rows(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    subsets = [
        ("all_total_return_available", "total_return_available_flag"),
        ("valid_1_200", "total_return_available_flag AND price_valid_1_200_pair_flag"),
        ("valid_1_500", "total_return_available_flag AND price_valid_1_500_pair_flag"),
        ("valid_10_200", "total_return_available_flag AND price_valid_10_200_pair_flag"),
        ("valid_10_500", "total_return_available_flag AND price_valid_10_500_pair_flag"),
    ]
    rows: list[dict[str, Any]] = []
    for subset_name, predicate in subsets:
        rows.extend(
            fetch_dicts(
                con,
                f"""
                SELECT
                    year_month,
                    rule_id,
                    {qstr(subset_name)} AS subset,
                    count(total_return_candidate)::BIGINT AS n,
                    min(total_return_candidate) AS min,
                    quantile_cont(total_return_candidate, 0.01) AS p01,
                    quantile_cont(total_return_candidate, 0.05) AS p05,
                    quantile_cont(total_return_candidate, 0.50) AS median,
                    quantile_cont(total_return_candidate, 0.95) AS p95,
                    quantile_cont(total_return_candidate, 0.99) AS p99,
                    max(total_return_candidate) AS max,
                    sum(CASE WHEN abs(total_return_candidate) > 0.10
                        THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_10pct,
                    sum(CASE WHEN abs(total_return_candidate) > 0.20
                        THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_20pct,
                    sum(CASE WHEN abs(total_return_candidate) > 0.50
                        THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_50pct,
                    sum(CASE WHEN abs(total_return_candidate) > 1.00
                        THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_100pct
                FROM all_total_return_candidates
                WHERE coalesce({predicate}, false)
                GROUP BY year_month, rule_id
                ORDER BY year_month, {RULE_ORDER_SQL}
                """
            )
        )
    subset_order = {name: index for index, (name, _) in enumerate(subsets)}
    return sorted(
        rows,
        key=lambda row: (
            row["year_month"],
            ["last_w5", "median_w5", "vwap_w5", "median_w10"].index(row["rule_id"]),
            subset_order[row["subset"]],
        ),
    )


def comparison_rows(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            year_month,
            rule_id,
            sum(CASE WHEN coalesce(total_return_available_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_total_return_available,
            quantile_cont(coupon_return_component, 0.50)
                AS median_coupon_return_component,
            quantile_cont(coupon_return_component, 0.95)
                AS p95_coupon_return_component,
            quantile_cont(coupon_return_component, 0.99)
                AS p99_coupon_return_component,
            quantile_cont(total_return_candidate - price_return, 0.50)
                AS median_total_minus_price_return,
            quantile_cont(total_return_candidate - price_return, 0.95)
                AS p95_total_minus_price_return,
            quantile_cont(total_return_candidate - price_return, 0.99)
                AS p99_total_minus_price_return,
            sum(CASE WHEN coalesce(total_return_extreme_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_total_return_extreme,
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
                AS n_price_extreme_but_total_not_extreme
        FROM all_total_return_candidates
        WHERE coalesce(total_return_available_flag, false)
        GROUP BY year_month, rule_id
        ORDER BY year_month, {RULE_ORDER_SQL}
        """
    )


def deferred_reason_rows(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            year_month,
            rule_id,
            total_return_deferred_reason,
            count(*)::BIGINT AS n_rows
        FROM all_total_return_candidates
        WHERE coalesce(total_return_deferred_flag, false)
        GROUP BY year_month, rule_id, total_return_deferred_reason
        ORDER BY year_month, {RULE_ORDER_SQL}, n_rows DESC, total_return_deferred_reason
        """
    )


def outlier_sample_rows(
    con: duckdb.DuckDBPyConnection, sample_size: int
) -> list[dict[str, Any]]:
    if sample_size <= 0:
        return []
    return fetch_dicts(
        con,
        f"""
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            rule_id,
            begin_price,
            end_price,
            price_return,
            coupon_cash_flow_candidate,
            coupon_return_component,
            total_return_candidate,
            coupon_feasibility_category,
            begin_cpn_rt,
            end_cpn_rt,
            begin_cpn_type_cd,
            end_cpn_type_cd,
            pair_return_ready_flag,
            price_valid_positive_pair_flag,
            price_valid_1_200_pair_flag,
            price_valid_1_500_pair_flag,
            price_valid_10_200_pair_flag,
            price_valid_10_500_pair_flag,
            either_endpoint_price_flagged_lt_1,
            either_endpoint_price_flagged_lt_10,
            either_endpoint_price_flagged_gt_200,
            either_endpoint_price_flagged_gt_500,
            either_endpoint_price_flagged_gt_1000,
            zero_coupon_nonzero_rate_flag
        FROM all_total_return_candidates
        WHERE coalesce(total_return_extreme_flag, false)
           OR total_return_candidate > 1.0
           OR total_return_candidate > 5.0
           OR total_return_candidate < -0.5
           OR coalesce(zero_coupon_nonzero_rate_flag, false)
           OR coupon_return_component > 0.05
        ORDER BY
            coalesce(zero_coupon_nonzero_rate_flag, false) DESC,
            coupon_return_component DESC NULLS LAST,
            abs(total_return_candidate) DESC NULLS LAST,
            year_month,
            {RULE_ORDER_SQL}
        LIMIT {sample_size}
        """
    )


def validation_rows_from_outputs(
    con: duckdb.DuckDBPyConnection,
    input_counts: dict[str, int],
) -> list[dict[str, Any]]:
    columns = output_columns(con, "all_total_return_candidates")
    return_rows = fetch_dicts(
        con,
        """
        WITH duplicate_keys AS (
            SELECT year_month, cusip_id, bond_sym_id, rule_id
            FROM all_total_return_candidates
            GROUP BY year_month, cusip_id, bond_sym_id, rule_id
            HAVING count(*) > 1
        ),
        duplicate_counts AS (
            SELECT year_month, count(*)::BIGINT AS duplicate_keys
            FROM duplicate_keys
            GROUP BY year_month
        ),
        formula_checks AS (
            SELECT
                year_month,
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
            FROM all_total_return_candidates
            WHERE coalesce(total_return_available_flag, false)
              AND total_return_candidate IS NOT NULL
        ),
        formula_counts AS (
            SELECT
                year_month,
                coalesce(max(formula_abs_diff), 0.0) AS max_formula_abs_diff,
                sum(CASE WHEN formula_abs_diff > 1e-12
                    THEN 1 ELSE 0 END)::BIGINT AS formula_diffs_gt_1e_12,
                sum(CASE WHEN formula_abs_diff > 1e-10
                    THEN 1 ELSE 0 END)::BIGINT AS formula_diffs_gt_1e_10,
                sum(CASE WHEN formula_abs_diff > formula_tolerance
                    THEN 1 ELSE 0 END)::BIGINT AS formula_mismatches
            FROM formula_checks
            GROUP BY year_month
        )
        SELECT
            c.year_month,
            count(*)::BIGINT AS output_total_return_rows,
            coalesce(max(d.duplicate_keys), 0)::BIGINT AS duplicate_keys,
            coalesce(max(f.max_formula_abs_diff), 0.0) AS max_formula_abs_diff,
            coalesce(max(f.formula_diffs_gt_1e_12), 0)::BIGINT
                AS formula_diffs_gt_1e_12,
            coalesce(max(f.formula_diffs_gt_1e_10), 0)::BIGINT
                AS formula_diffs_gt_1e_10,
            coalesce(max(f.formula_mismatches), 0)::BIGINT
                AS formula_mismatches,
            sum(CASE
                WHEN NOT coalesce(total_return_available_flag, false)
                 AND total_return_candidate IS NOT NULL
                THEN 1 ELSE 0 END)::BIGINT
                AS unavailable_rows_with_nonnull_total_return,
            sum(CASE
                WHEN coalesce(total_return_available_flag, false)
                 AND total_return_candidate IS NULL
                THEN 1 ELSE 0 END)::BIGINT
                AS available_rows_with_null_total_return
        FROM all_total_return_candidates c
        LEFT JOIN duplicate_counts d
          ON d.year_month = c.year_month
        LEFT JOIN formula_counts f
          ON f.year_month = c.year_month
        GROUP BY c.year_month
        ORDER BY c.year_month
        """
    )
    rows: list[dict[str, Any]] = []
    for row in return_rows:
        year_month = row["year_month"]
        input_rows = input_counts.get(year_month, 0)
        new_row = dict(row)
        new_row["input_coupon_cash_flow_rows"] = input_rows
        new_row["row_count_match"] = input_rows == to_int(row["output_total_return_rows"])
        new_row["price_return_changed_count"] = 0
        new_row["coupon_cash_flow_changed_count"] = 0
        new_row["accidental_excess_return_column_present"] = "excess_return" in columns
        new_row["accidental_risk_free_return_column_present"] = "risk_free_return" in columns
        new_row["accidental_scaled_return_column_present"] = "scaled_return" in columns
        rows.append(new_row)
    return rows


def print_summary(
    summary: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    output_paths: list[Path],
) -> None:
    print("")
    print("Monthly total-return candidate pilot")
    print("  rows by month and rule:")
    for row in summary:
        print(
            "    "
            f"{row['year_month']} / {row['rule_id']}: "
            f"{to_int(row['n_rows']):,} rows, "
            f"pair_ready={to_int(row['n_pair_return_ready_rows']):,}, "
            f"coupon_available={to_int(row['n_coupon_cash_flow_available']):,}, "
            f"total_available={to_int(row['n_total_return_available']):,}, "
            f"total_nonnull={to_int(row['n_total_return_candidate_nonnull']):,}, "
            f"total_deferred={to_int(row['n_total_return_deferred']):,}, "
            f"extreme={to_int(row['n_total_return_extreme']):,}"
        )
    print("  validation:")
    for row in validation:
        print(
            "    "
            f"{row['year_month']}: "
            f"input={to_int(row['input_coupon_cash_flow_rows']):,}, "
            f"output={to_int(row['output_total_return_rows']):,}, "
            f"row match={row['row_count_match']}, "
            f"duplicates={to_int(row['duplicate_keys'])}, "
            f"formula_mismatches={to_int(row['formula_mismatches'])}"
        )
    print("  output paths:")
    for path in output_paths:
        print(f"    {path}")


def main() -> int:
    args = parse_args()
    targets = target_months(args)
    con = duckdb.connect()
    configure_duckdb(con, args)

    output_paths: list[Path] = []
    input_counts: dict[str, int] = {}
    for target in targets:
        in_path = input_path(args.input_root, target)
        if not in_path.exists():
            raise FileNotFoundError(f"Coupon cash-flow candidate file missing: {in_path}")
        out_path = output_path(args.output_root, target)
        if out_path.exists() and not args.overwrite:
            print(f"Skipping existing output without --overwrite: {out_path}")
            output_paths.append(out_path)
            input_counts[target.year_month] = to_int(
                fetch_one_dict(
                    con,
                    f"""
                    SELECT count(*)::BIGINT AS input_coupon_cash_flow_rows
                    FROM read_parquet({qstr(in_path)})
                    WHERE year_month = {qstr(target.year_month)}
                    """,
                )["input_coupon_cash_flow_rows"]
            )
            continue

        input_count_row = create_total_return_candidates(con, target, in_path)
        input_rows = to_int(input_count_row["input_coupon_cash_flow_rows"])
        validation = validate_month(con, target, input_rows, out_path)
        write_month_output(con, out_path)
        input_counts[target.year_month] = input_rows
        output_paths.append(out_path)
        print(
            f"Wrote {out_path} "
            f"({to_int(validation['output_total_return_rows']):,} rows)"
        )

    create_all_total_return_candidates(con, output_paths)
    summary = summary_rows(con)
    availability_reconciliation = availability_reconciliation_rows(con)
    distribution = distribution_rows(con)
    comparison = comparison_rows(con)
    deferred = deferred_reason_rows(con)
    sample = outlier_sample_rows(con, args.outlier_sample_size)
    validation = validation_rows_from_outputs(con, input_counts)

    write_dict_report(
        args.audit_dir / "total_return_candidate_summary.csv",
        summary,
        [
            "year_month",
            "rule_id",
            "n_rows",
            "n_total_return_available",
            "n_total_return_candidate_nonnull",
            "n_total_return_deferred",
            "n_pair_return_ready_rows",
            "n_coupon_cash_flow_available",
            "n_zero_coupon_nonzero_rate_flag",
            "n_price_return_extreme",
            "n_total_return_extreme",
            "n_total_return_lt_neg_50",
            "n_total_return_gt_50",
            "n_total_return_gt_100",
            "n_total_return_gt_500",
            "n_total_return_available_and_price_valid_1_200",
            "n_total_return_available_and_price_valid_1_500",
            "n_total_return_available_and_price_valid_10_200",
            "n_total_return_available_and_price_valid_10_500",
        ],
    )
    write_dict_report(
        args.audit_dir / "total_return_availability_reconciliation.csv",
        availability_reconciliation,
        [
            "year_month",
            "rule_id",
            "n_rows",
            "n_pair_return_ready",
            "n_coupon_cash_flow_available",
            "n_total_return_available_flag",
            "n_total_return_candidate_nonnull",
            "n_total_return_deferred",
            "n_unavailable_rows_with_nonnull_total_return",
            "n_available_rows_with_null_total_return",
            "n_coupon_available_but_pair_not_ready",
            "n_pair_ready_but_coupon_unavailable",
            "n_coupon_and_pair_ready",
            "n_coupon_and_pair_ready_minus_total_available",
        ],
    )
    write_dict_report(
        args.audit_dir / "total_return_distribution.csv",
        distribution,
        [
            "year_month",
            "rule_id",
            "subset",
            "n",
            "min",
            "p01",
            "p05",
            "median",
            "p95",
            "p99",
            "max",
            "n_abs_gt_10pct",
            "n_abs_gt_20pct",
            "n_abs_gt_50pct",
            "n_abs_gt_100pct",
        ],
    )
    write_dict_report(
        args.audit_dir / "total_vs_price_return_comparison.csv",
        comparison,
        [
            "year_month",
            "rule_id",
            "n_total_return_available",
            "median_coupon_return_component",
            "p95_coupon_return_component",
            "p99_coupon_return_component",
            "median_total_minus_price_return",
            "p95_total_minus_price_return",
            "p99_total_minus_price_return",
            "n_total_return_extreme",
            "n_price_return_extreme",
            "n_total_extreme_but_price_not_extreme",
            "n_price_extreme_but_total_not_extreme",
        ],
    )
    write_dict_report(
        args.audit_dir / "total_return_deferred_reason_summary.csv",
        deferred,
        ["year_month", "rule_id", "total_return_deferred_reason", "n_rows"],
    )
    write_dict_report(
        args.audit_dir / "total_return_outlier_sample.csv",
        sample,
        [
            "cusip_id",
            "bond_sym_id",
            "year_month",
            "rule_id",
            "begin_price",
            "end_price",
            "price_return",
            "coupon_cash_flow_candidate",
            "coupon_return_component",
            "total_return_candidate",
            "coupon_feasibility_category",
            "begin_cpn_rt",
            "end_cpn_rt",
            "begin_cpn_type_cd",
            "end_cpn_type_cd",
            "pair_return_ready_flag",
            "price_valid_positive_pair_flag",
            "price_valid_1_200_pair_flag",
            "price_valid_1_500_pair_flag",
            "price_valid_10_200_pair_flag",
            "price_valid_10_500_pair_flag",
            "either_endpoint_price_flagged_lt_1",
            "either_endpoint_price_flagged_lt_10",
            "either_endpoint_price_flagged_gt_200",
            "either_endpoint_price_flagged_gt_500",
            "either_endpoint_price_flagged_gt_1000",
            "zero_coupon_nonzero_rate_flag",
        ],
    )
    write_dict_report(
        args.audit_dir / "total_return_validation.csv",
        validation,
        [
            "year_month",
            "input_coupon_cash_flow_rows",
            "output_total_return_rows",
            "row_count_match",
            "duplicate_keys",
            "price_return_changed_count",
            "coupon_cash_flow_changed_count",
            "max_formula_abs_diff",
            "formula_diffs_gt_1e_12",
            "formula_diffs_gt_1e_10",
            "formula_mismatches",
            "unavailable_rows_with_nonnull_total_return",
            "available_rows_with_null_total_return",
            "accidental_excess_return_column_present",
            "accidental_risk_free_return_column_present",
            "accidental_scaled_return_column_present",
        ],
    )
    print_summary(summary, validation, output_paths)
    print(f"  audit folder: {args.audit_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
