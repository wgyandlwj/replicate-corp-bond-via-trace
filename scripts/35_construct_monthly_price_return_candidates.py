#!/usr/bin/env python3
"""Construct monthly TRACE price-only return candidates.

This Stage B pilot script calculates price-only returns from the validated
monthly endpoint-pair candidate layer. It does not construct coupon cash
flows, total returns, excess returns, risk-free adjustments, duration/spread
scaling, price caps, 144A exclusions, grade filters, or a final canonical
endpoint rule.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


PILOT_MONTHS = ["2007-02", "2009-01", "2013-02", "2020-04", "2002-08"]
RULE_ORDER_SQL = (
    "CASE rule_id "
    "WHEN 'last_w5' THEN 1 "
    "WHEN 'median_w5' THEN 2 "
    "WHEN 'vwap_w5' THEN 3 "
    "WHEN 'median_w10' THEN 4 "
    "ELSE 99 END"
)
FORBIDDEN_OUTPUT_COLUMNS = [
    "coupon_cash_flow",
    "total_return",
    "excess_return",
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
        description="Construct pilot monthly TRACE price-only return candidates."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("data/derived/monthly_prices/trace/endpoint_pairs"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/derived/monthly_returns/trace/price_return_candidates"),
    )
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=Path("data/audit/phase2/monthly_price_return_candidates"),
    )
    parser.add_argument(
        "--target-month",
        action="append",
        default=None,
        help=(
            "Target current month in YYYY-MM form. May be supplied multiple "
            "times. Defaults to the approved Stage B pilot months."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_monthly_price_returns_duckdb"),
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
        / f"trace_monthly_endpoint_pairs_{target.year:04d}_{target.month:02d}.parquet"
    )


def output_path(output_root: Path, target: MonthTarget) -> Path:
    return (
        output_root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"trace_monthly_price_return_candidates_{target.year:04d}_{target.month:02d}.parquet"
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
        raise ValueError("No price-return parquet paths supplied")
    return "read_parquet([" + ", ".join(qstr(path) for path in paths) + "])"


def create_return_candidates(
    con: duckdb.DuckDBPyConnection,
    target: MonthTarget,
    pair_path: Path,
) -> dict[str, Any]:
    con.execute("DROP TABLE IF EXISTS input_pairs")
    con.execute("DROP TABLE IF EXISTS return_candidates")
    con.execute(
        f"""
        CREATE TEMP TABLE input_pairs AS
        SELECT *
        FROM read_parquet({qstr(pair_path)})
        WHERE year_month = {qstr(target.year_month)}
        """
    )
    con.execute(
        """
        CREATE TEMP TABLE return_candidates AS
        WITH priced AS (
            SELECT
                *,
                (end_price / begin_price) - 1 AS price_return
            FROM input_pairs
        )
        SELECT
            *,
            abs(price_return) AS abs_price_return,
            price_return < -1 AS price_return_lt_neg_100_flag,
            price_return < -0.5 AS price_return_lt_neg_50_flag,
            price_return > 0.5 AS price_return_gt_50_flag,
            price_return > 1 AS price_return_gt_100_flag,
            price_return > 5 AS price_return_gt_500_flag,
            (
                price_return < -0.5
                OR price_return > 0.5
            ) AS price_return_extreme_flag
            ,
            CASE
                WHEN begin_price < 1 THEN 'lt_1'
                WHEN begin_price < 10 THEN '1_to_10'
                WHEN begin_price < 50 THEN '10_to_50'
                WHEN begin_price < 80 THEN '50_to_80'
                WHEN begin_price < 120 THEN '80_to_120'
                WHEN begin_price <= 200 THEN '120_to_200'
                WHEN begin_price <= 500 THEN '200_to_500'
                WHEN begin_price <= 1000 THEN '500_to_1000'
                WHEN begin_price > 1000 THEN 'gt_1000'
                ELSE NULL
            END AS begin_price_bucket,
            CASE
                WHEN end_price < 1 THEN 'lt_1'
                WHEN end_price < 10 THEN '1_to_10'
                WHEN end_price < 50 THEN '10_to_50'
                WHEN end_price < 80 THEN '50_to_80'
                WHEN end_price < 120 THEN '80_to_120'
                WHEN end_price <= 200 THEN '120_to_200'
                WHEN end_price <= 500 THEN '200_to_500'
                WHEN end_price <= 1000 THEN '500_to_1000'
                WHEN end_price > 1000 THEN 'gt_1000'
                ELSE NULL
            END AS end_price_bucket,
            CASE
                WHEN begin_price < 10 AND end_price >= 10 AND end_price <= 200
                    THEN 'low_begin_to_normal_end'
                WHEN begin_price >= 10 AND begin_price <= 200 AND end_price < 10
                    THEN 'normal_begin_to_low_end'
                WHEN begin_price > 200 AND end_price >= 10 AND end_price <= 200
                    THEN 'high_begin_to_normal_end'
                WHEN begin_price >= 10 AND begin_price <= 200 AND end_price > 200
                    THEN 'normal_begin_to_high_end'
                WHEN begin_price < 10 AND end_price < 10
                    THEN 'low_to_low'
                WHEN begin_price > 200 AND end_price > 200
                    THEN 'high_to_high'
                WHEN begin_price >= 10 AND begin_price <= 200
                 AND end_price >= 10 AND end_price <= 200
                    THEN 'normal_to_normal'
                ELSE 'other'
            END AS price_transition_category,
            abs(price_return) > 0.10 AS abs_price_return_gt_10pct,
            abs(price_return) > 0.20 AS abs_price_return_gt_20pct,
            abs(price_return) > 0.50 AS abs_price_return_gt_50pct,
            abs(price_return) > 1.00 AS abs_price_return_gt_100pct,
            price_return > 5.00 AS price_return_gt_500pct,
            price_return < -0.90 AS price_return_lt_neg_90pct,
            price_return < -0.99 AS price_return_lt_neg_99pct,
            (
                begin_price >= 10 AND begin_price <= 200
                AND end_price >= 10 AND end_price <= 200
            ) AS normal_10_200_pair_flag,
            (
                begin_price >= 10 AND begin_price <= 200
                AND end_price >= 10 AND end_price <= 200
                AND abs(price_return) > 0.50
            ) AS normal_10_200_abs_return_gt_50pct,
            (
                begin_price >= 10 AND begin_price <= 200
                AND end_price >= 10 AND end_price <= 200
                AND abs(price_return) > 1.00
            ) AS normal_10_200_abs_return_gt_100pct,
            (
                begin_price >= 10 AND begin_price <= 500
                AND end_price >= 10 AND end_price <= 500
            ) AS normal_10_500_pair_flag,
            (
                begin_price >= 10 AND begin_price <= 500
                AND end_price >= 10 AND end_price <= 500
                AND abs(price_return) > 0.50
            ) AS normal_10_500_abs_return_gt_50pct,
            (
                begin_price >= 10 AND begin_price <= 500
                AND end_price >= 10 AND end_price <= 500
                AND abs(price_return) > 1.00
            ) AS normal_10_500_abs_return_gt_100pct,
            begin_staleness_weekday_business_days > 5 AS begin_staleness_bd_gt_5,
            end_staleness_weekday_business_days > 5 AS end_staleness_bd_gt_5,
            begin_staleness_calendar_days > 10 AS begin_staleness_calendar_gt_10,
            end_staleness_calendar_days > 10 AS end_staleness_calendar_gt_10,
            (
                begin_staleness_weekday_business_days > 5
                OR end_staleness_weekday_business_days > 5
            ) AS either_endpoint_stale_gt_5bd,
            (
                begin_staleness_calendar_days > 10
                OR end_staleness_calendar_days > 10
            ) AS either_endpoint_stale_gt_10cal,
            rule_id = 'median_w5' AS baseline_rule_flag,
            rule_id IN ('vwap_w5', 'last_w5') AS robustness_rule_flag,
            rule_id = 'median_w10' AS coverage_sensitivity_rule_flag
        FROM priced
        """
    )
    return fetch_one_dict(
        con,
        """
        SELECT
            count(*)::BIGINT AS input_pair_rows
        FROM input_pairs
        """,
    )


def output_columns(con: duckdb.DuckDBPyConnection) -> list[str]:
    return [row[1] for row in con.execute("PRAGMA table_info(return_candidates)").fetchall()]


def validate_month(
    con: duckdb.DuckDBPyConnection,
    target: MonthTarget,
    input_pair_rows: int,
    out_path: Path,
) -> dict[str, Any]:
    columns = output_columns(con)
    forbidden_present = [column for column in FORBIDDEN_OUTPUT_COLUMNS if column in columns]
    validation = fetch_one_dict(
        con,
        f"""
        WITH duplicate_keys AS (
            SELECT cusip_id, bond_sym_id, year_month, rule_id
            FROM return_candidates
            GROUP BY cusip_id, bond_sym_id, year_month, rule_id
            HAVING count(*) > 1
        )
        SELECT
            {qstr(target.year_month)} AS year_month,
            {qstr(str(out_path))} AS output_path,
            {input_pair_rows}::BIGINT AS input_pair_rows,
            count(*)::BIGINT AS output_return_rows,
            {input_pair_rows}::BIGINT = count(*)::BIGINT AS row_count_match,
            (SELECT count(*)::BIGINT FROM duplicate_keys)
                AS duplicate_return_keys,
            sum(CASE
                WHEN abs(price_return - ((end_price / begin_price) - 1)) > 1e-12
                  OR price_return IS NULL
                THEN 1 ELSE 0 END)::BIGINT AS formula_mismatches
        FROM return_candidates
        """
    )
    validation["accidental_coupon_cash_flow_column_present"] = (
        "coupon_cash_flow" in forbidden_present
    )
    validation["accidental_total_return_column_present"] = (
        "total_return" in forbidden_present
    )
    validation["accidental_excess_return_column_present"] = (
        "excess_return" in forbidden_present
    )
    validation["forbidden_columns_present"] = ", ".join(forbidden_present)

    blocking = {
        "row_count_match": not bool(validation["row_count_match"]),
        "duplicate_return_keys": to_int(validation["duplicate_return_keys"]) > 0,
        "formula_mismatches": to_int(validation["formula_mismatches"]) > 0,
        "forbidden_columns_present": bool(forbidden_present),
    }
    if any(blocking.values()):
        raise ValueError(f"Price-return validation failed for {target.year_month}: {blocking}")
    return validation


def write_month_output(
    con: duckdb.DuckDBPyConnection,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"""
        COPY (
            SELECT *
            FROM return_candidates
            ORDER BY year_month, {RULE_ORDER_SQL}, cusip_id, bond_sym_id
        )
        TO {qstr(out_path)}
        (FORMAT PARQUET)
        """
    )


def create_all_returns_table(con: duckdb.DuckDBPyConnection, paths: list[Path]) -> None:
    con.execute("DROP TABLE IF EXISTS all_returns")
    con.execute(
        f"""
        CREATE TEMP TABLE all_returns AS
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
            sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_pair_return_ready_rows,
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
            sum(CASE WHEN coalesce(price_return_extreme_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_return_extreme,
            sum(CASE WHEN coalesce(abs_price_return_gt_10pct, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_price_return_gt_10pct,
            sum(CASE WHEN coalesce(abs_price_return_gt_20pct, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_price_return_gt_20pct,
            sum(CASE WHEN coalesce(abs_price_return_gt_50pct, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_price_return_gt_50pct,
            sum(CASE WHEN coalesce(abs_price_return_gt_100pct, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_price_return_gt_100pct,
            sum(CASE WHEN coalesce(price_return_lt_neg_50_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_return_lt_neg_50,
            sum(CASE WHEN coalesce(price_return_gt_50_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_return_gt_50,
            sum(CASE WHEN coalesce(price_return_gt_100_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_return_gt_100,
            sum(CASE WHEN coalesce(price_return_gt_500_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_return_gt_500,
            sum(CASE WHEN coalesce(price_return_lt_neg_90pct, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_return_lt_neg_90pct,
            sum(CASE WHEN coalesce(price_return_lt_neg_99pct, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_return_lt_neg_99pct,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_lt_1, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged_lt_1,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_lt_10, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged_lt_10,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_200, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged_gt_200,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_500, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged_gt_500,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_1000, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged_gt_1000
        FROM all_returns
        GROUP BY year_month, rule_id
        ORDER BY year_month, {RULE_ORDER_SQL}
        """
    )


def distribution_rows(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    subsets = [
        ("all_positive", "price_valid_positive_pair_flag"),
        ("valid_1_200", "price_valid_1_200_pair_flag"),
        ("valid_1_500", "price_valid_1_500_pair_flag"),
        ("valid_10_200", "price_valid_10_200_pair_flag"),
        ("valid_10_500", "price_valid_10_500_pair_flag"),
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
                    {qstr(subset_name)} AS pair_validity_subset,
                    count(price_return)::BIGINT AS n,
                    min(price_return) AS min,
                    quantile_cont(price_return, 0.01) AS p01,
                    quantile_cont(price_return, 0.05) AS p05,
                    quantile_cont(price_return, 0.50) AS median,
                    quantile_cont(price_return, 0.95) AS p95,
                    quantile_cont(price_return, 0.99) AS p99,
                    max(price_return) AS max,
                    sum(CASE WHEN abs(price_return) > 0.10
                        THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_10pct,
                    sum(CASE WHEN abs(price_return) > 0.20
                        THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_20pct,
                    sum(CASE WHEN abs(price_return) > 0.50
                        THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_50pct,
                    sum(CASE WHEN abs(price_return) > 1.00
                        THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_100pct
                FROM all_returns
                WHERE coalesce({predicate}, false)
                GROUP BY year_month, rule_id
                ORDER BY year_month, {RULE_ORDER_SQL}
                """
            )
        )
    return sorted(
        rows,
        key=lambda row: (
            row["year_month"],
            ["last_w5", "median_w5", "vwap_w5", "median_w10"].index(row["rule_id"]),
            ["all_positive", "valid_1_200", "valid_1_500", "valid_10_200", "valid_10_500"].index(
                row["pair_validity_subset"]
            ),
        ),
    )


def rule_comparison_rows(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    comparisons = [
        ("median_w5_vs_vwap_w5", "median_w5", "vwap_w5"),
        ("median_w5_vs_last_w5", "median_w5", "last_w5"),
        ("median_w5_vs_median_w10", "median_w5", "median_w10"),
    ]
    rows: list[dict[str, Any]] = []
    for comparison, left_rule, right_rule in comparisons:
        rows.extend(
            fetch_dicts(
                con,
                f"""
                WITH left_returns AS (
                    SELECT
                        cusip_id,
                        bond_sym_id,
                        year_month,
                        price_return
                    FROM all_returns
                    WHERE rule_id = {qstr(left_rule)}
                ),
                right_returns AS (
                    SELECT
                        cusip_id,
                        bond_sym_id,
                        year_month,
                        price_return
                    FROM all_returns
                    WHERE rule_id = {qstr(right_rule)}
                ),
                diffs AS (
                    SELECT
                        l.year_month,
                        abs(l.price_return - r.price_return) AS abs_diff
                    FROM left_returns l
                    JOIN right_returns r
                      ON r.cusip_id = l.cusip_id
                     AND r.bond_sym_id = l.bond_sym_id
                     AND r.year_month = l.year_month
                )
                SELECT
                    year_month,
                    {qstr(comparison)} AS comparison,
                    count(*)::BIGINT AS n_common_pairs,
                    quantile_cont(abs_diff, 0.50) AS p50_abs_diff,
                    quantile_cont(abs_diff, 0.95) AS p95_abs_diff,
                    quantile_cont(abs_diff, 0.99) AS p99_abs_diff,
                    max(abs_diff) AS max_abs_diff
                FROM diffs
                GROUP BY year_month
                ORDER BY year_month
                """
            )
        )
    return sorted(rows, key=lambda row: (row["year_month"], row["comparison"]))


def transition_summary_rows(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            year_month,
            rule_id,
            price_transition_category,
            count(*)::BIGINT AS n_rows,
            sum(CASE WHEN coalesce(abs_price_return_gt_10pct, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_10pct,
            sum(CASE WHEN coalesce(abs_price_return_gt_20pct, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_20pct,
            sum(CASE WHEN coalesce(abs_price_return_gt_50pct, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_50pct,
            sum(CASE WHEN coalesce(abs_price_return_gt_100pct, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_100pct,
            max(abs_price_return) AS max_abs_return,
            min(price_return) AS min_return,
            max(price_return) AS max_return
        FROM all_returns
        GROUP BY year_month, rule_id, price_transition_category
        ORDER BY year_month, {RULE_ORDER_SQL}, price_transition_category
        """
    )


def normal_range_extreme_rows(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            year_month,
            rule_id,
            sum(CASE WHEN coalesce(normal_10_200_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_normal_10_200_pairs,
            sum(CASE WHEN coalesce(normal_10_200_abs_return_gt_50pct, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_normal_10_200_abs_gt_50pct,
            sum(CASE WHEN coalesce(normal_10_200_abs_return_gt_100pct, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_normal_10_200_abs_gt_100pct,
            sum(CASE WHEN coalesce(normal_10_500_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_normal_10_500_pairs,
            sum(CASE WHEN coalesce(normal_10_500_abs_return_gt_50pct, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_normal_10_500_abs_gt_50pct,
            sum(CASE WHEN coalesce(normal_10_500_abs_return_gt_100pct, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_normal_10_500_abs_gt_100pct
        FROM all_returns
        GROUP BY year_month, rule_id
        ORDER BY year_month, {RULE_ORDER_SQL}
        """
    )


def extreme_by_staleness_rows(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            year_month,
            rule_id,
            sum(CASE WHEN abs_price_return > 0.50
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_50pct,
            sum(CASE
                WHEN abs_price_return > 0.50
                 AND coalesce(either_endpoint_stale_gt_5bd, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_abs_gt_50pct_with_either_endpoint_stale_gt_5bd,
            sum(CASE
                WHEN abs_price_return > 0.50
                 AND coalesce(either_endpoint_stale_gt_10cal, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_abs_gt_50pct_with_either_endpoint_stale_gt_10cal,
            sum(CASE
                WHEN abs_price_return > 0.50
                 AND NOT coalesce(either_endpoint_stale_gt_5bd, false)
                 AND NOT coalesce(either_endpoint_stale_gt_10cal, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_abs_gt_50pct_not_stale
        FROM all_returns
        GROUP BY year_month, rule_id
        ORDER BY year_month, {RULE_ORDER_SQL}
        """
    )


def extreme_by_coupon_grade_rows(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            year_month,
            rule_id,
            begin_cpn_type_cd,
            end_cpn_type_cd,
            begin_grade,
            end_grade,
            begin_ind_144a,
            end_ind_144a,
            pair_return_ready_flag,
            count(*)::BIGINT AS n_abs_gt_50pct,
            max(abs_price_return) AS max_abs_return,
            min(price_return) AS min_return,
            max(price_return) AS max_return
        FROM all_returns
        WHERE abs_price_return > 0.50
        GROUP BY
            year_month,
            rule_id,
            begin_cpn_type_cd,
            end_cpn_type_cd,
            begin_grade,
            end_grade,
            begin_ind_144a,
            end_ind_144a,
            pair_return_ready_flag
        ORDER BY year_month, {RULE_ORDER_SQL}, n_abs_gt_50pct DESC
        """
    )


def top_extreme_cusips_rows(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        """
        WITH extreme AS (
            SELECT *
            FROM all_returns
            WHERE abs_price_return > 0.50
        ),
        counts AS (
            SELECT
                cusip_id,
                bond_sym_id,
                count(*)::BIGINT AS n_extreme_rows,
                max(abs_price_return) AS max_abs_return,
                min(price_return) AS min_return,
                max(price_return) AS max_return
            FROM extreme
            GROUP BY cusip_id, bond_sym_id
        ),
        months AS (
            SELECT
                cusip_id,
                bond_sym_id,
                string_agg(year_month, ', ' ORDER BY year_month) AS involved_months
            FROM (
                SELECT DISTINCT cusip_id, bond_sym_id, year_month
                FROM extreme
            ) distinct_months
            GROUP BY cusip_id, bond_sym_id
        ),
        rules AS (
            SELECT
                cusip_id,
                bond_sym_id,
                string_agg(rule_id, ', ' ORDER BY rule_id) AS involved_rules
            FROM (
                SELECT DISTINCT cusip_id, bond_sym_id, rule_id
                FROM extreme
            ) distinct_rules
            GROUP BY cusip_id, bond_sym_id
        )
        SELECT
            c.cusip_id,
            c.bond_sym_id,
            c.n_extreme_rows,
            c.max_abs_return,
            c.min_return,
            c.max_return,
            m.involved_months,
            r.involved_rules
        FROM counts c
        LEFT JOIN months m
          ON m.cusip_id = c.cusip_id
         AND m.bond_sym_id = c.bond_sym_id
        LEFT JOIN rules r
          ON r.cusip_id = c.cusip_id
         AND r.bond_sym_id = c.bond_sym_id
        ORDER BY c.n_extreme_rows DESC, c.max_abs_return DESC, c.cusip_id, c.bond_sym_id
        """
    )


def rule_disagreement_extremes_rows(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        """
        WITH pivoted AS (
            SELECT
                cusip_id,
                bond_sym_id,
                year_month,
                max(CASE WHEN rule_id = 'median_w5' THEN price_return END)
                    AS median_w5_price_return,
                max(CASE WHEN rule_id = 'vwap_w5' THEN price_return END)
                    AS vwap_w5_price_return,
                max(CASE WHEN rule_id = 'last_w5' THEN price_return END)
                    AS last_w5_price_return,
                max(CASE WHEN rule_id = 'median_w10' THEN price_return END)
                    AS median_w10_price_return,
                max(CASE WHEN rule_id = 'median_w5' THEN abs_price_return END)
                    AS median_w5_abs_return,
                max(CASE WHEN rule_id = 'vwap_w5' THEN abs_price_return END)
                    AS vwap_w5_abs_return,
                max(CASE WHEN rule_id = 'last_w5' THEN abs_price_return END)
                    AS last_w5_abs_return,
                max(CASE WHEN rule_id = 'median_w10' THEN abs_price_return END)
                    AS median_w10_abs_return
            FROM all_returns
            GROUP BY cusip_id, bond_sym_id, year_month
        ),
        cases AS (
            SELECT 'median_w5_extreme_vwap_w5_not' AS disagreement_case, *
            FROM pivoted
            WHERE median_w5_abs_return > 0.50
              AND vwap_w5_abs_return IS NOT NULL
              AND vwap_w5_abs_return <= 0.50
            UNION ALL
            SELECT 'median_w5_extreme_last_w5_not' AS disagreement_case, *
            FROM pivoted
            WHERE median_w5_abs_return > 0.50
              AND last_w5_abs_return IS NOT NULL
              AND last_w5_abs_return <= 0.50
            UNION ALL
            SELECT 'median_w5_extreme_median_w10_not' AS disagreement_case, *
            FROM pivoted
            WHERE median_w5_abs_return > 0.50
              AND median_w10_abs_return IS NOT NULL
              AND median_w10_abs_return <= 0.50
            UNION ALL
            SELECT 'last_w5_extreme_median_w5_not' AS disagreement_case, *
            FROM pivoted
            WHERE last_w5_abs_return > 0.50
              AND median_w5_abs_return IS NOT NULL
              AND median_w5_abs_return <= 0.50
            UNION ALL
            SELECT 'median_w10_extreme_median_w5_not' AS disagreement_case, *
            FROM pivoted
            WHERE median_w10_abs_return > 0.50
              AND median_w5_abs_return IS NOT NULL
              AND median_w5_abs_return <= 0.50
        )
        SELECT
            disagreement_case,
            cusip_id,
            bond_sym_id,
            year_month,
            median_w5_price_return,
            vwap_w5_price_return,
            last_w5_price_return,
            median_w10_price_return,
            median_w5_abs_return > 0.50 AS median_w5_extreme,
            vwap_w5_abs_return > 0.50 AS vwap_w5_extreme,
            last_w5_abs_return > 0.50 AS last_w5_extreme,
            median_w10_abs_return > 0.50 AS median_w10_extreme
        FROM cases
        ORDER BY disagreement_case, year_month, cusip_id, bond_sym_id
        """
    )


def outlier_sample_rows(
    con: duckdb.DuckDBPyConnection, sample_size: int
) -> list[dict[str, Any]]:
    if sample_size <= 0:
        return []
    per_bucket = max(1, sample_size // 5)
    return fetch_dicts(
        con,
        f"""
        WITH source AS (
            SELECT
                *,
                CASE
                    WHEN price_return > 5 THEN 'return_gt_500pct'
                    WHEN price_return > 1 THEN 'return_gt_100pct'
                    WHEN abs(price_return) > 0.5 THEN 'abs_return_gt_50pct'
                    WHEN price_return < -0.5 THEN 'return_lt_neg_50pct'
                    WHEN either_endpoint_price_flagged_lt_1
                      OR either_endpoint_price_flagged_lt_10
                      OR either_endpoint_price_flagged_gt_200
                      OR either_endpoint_price_flagged_gt_500
                      OR either_endpoint_price_flagged_gt_1000
                    THEN 'endpoint_price_flag'
                    ELSE 'other'
                END AS sample_bucket
            FROM all_returns
            WHERE abs(price_return) > 0.5
               OR price_return > 1
               OR price_return > 5
               OR price_return < -0.5
               OR either_endpoint_price_flagged_lt_1
               OR either_endpoint_price_flagged_lt_10
               OR either_endpoint_price_flagged_gt_200
               OR either_endpoint_price_flagged_gt_500
               OR either_endpoint_price_flagged_gt_1000
        ),
        ranked AS (
            SELECT
                *,
                row_number() OVER (
                    PARTITION BY sample_bucket
                    ORDER BY year_month, {RULE_ORDER_SQL}, abs_price_return DESC,
                             cusip_id, bond_sym_id
                ) AS sample_rank
            FROM source
        )
        SELECT
            sample_bucket,
            cusip_id,
            bond_sym_id,
            year_month,
            rule_id,
            begin_price,
            end_price,
            begin_price_bucket,
            end_price_bucket,
            price_transition_category,
            price_return,
            abs_price_return,
            abs_price_return_gt_10pct,
            abs_price_return_gt_20pct,
            abs_price_return_gt_50pct,
            abs_price_return_gt_100pct,
            price_return_gt_500pct,
            price_return_lt_neg_90pct,
            price_return_lt_neg_99pct,
            begin_endpoint_trade_date,
            end_endpoint_trade_date,
            begin_staleness_weekday_business_days,
            end_staleness_weekday_business_days,
            begin_staleness_bd_gt_5,
            end_staleness_bd_gt_5,
            begin_staleness_calendar_gt_10,
            end_staleness_calendar_gt_10,
            either_endpoint_stale_gt_5bd,
            either_endpoint_stale_gt_10cal,
            begin_cpn_type_cd,
            end_cpn_type_cd,
            begin_grade,
            end_grade,
            begin_ind_144a,
            end_ind_144a,
            pair_return_ready_flag,
            price_valid_positive_pair_flag,
            price_valid_1_200_pair_flag,
            price_valid_1_500_pair_flag,
            price_valid_10_200_pair_flag,
            price_valid_10_500_pair_flag,
            normal_10_200_pair_flag,
            normal_10_200_abs_return_gt_50pct,
            normal_10_200_abs_return_gt_100pct,
            normal_10_500_pair_flag,
            normal_10_500_abs_return_gt_50pct,
            normal_10_500_abs_return_gt_100pct,
            either_endpoint_price_flagged_lt_1,
            either_endpoint_price_flagged_lt_10,
            either_endpoint_price_flagged_gt_200,
            either_endpoint_price_flagged_gt_500,
            either_endpoint_price_flagged_gt_1000,
            baseline_rule_flag,
            robustness_rule_flag,
            coverage_sensitivity_rule_flag
        FROM ranked
        WHERE sample_rank <= {per_bucket}
        ORDER BY sample_bucket, year_month, {RULE_ORDER_SQL}, abs_price_return DESC,
                 cusip_id, bond_sym_id
        LIMIT {sample_size}
        """
    )


def validation_rows_from_outputs(
    con: duckdb.DuckDBPyConnection,
    input_counts: dict[str, int],
) -> list[dict[str, Any]]:
    output_cols = [
        row[1] for row in con.execute("PRAGMA table_info(all_returns)").fetchall()
    ]
    return fetch_dicts(
        con,
        f"""
        WITH duplicate_keys AS (
            SELECT year_month, cusip_id, bond_sym_id, rule_id
            FROM all_returns
            GROUP BY year_month, cusip_id, bond_sym_id, rule_id
            HAVING count(*) > 1
        ),
        duplicate_counts AS (
            SELECT year_month, count(*)::BIGINT AS duplicate_return_keys
            FROM duplicate_keys
            GROUP BY year_month
        ),
        formula_checks AS (
            SELECT
                year_month,
                sum(CASE
                    WHEN abs(price_return - ((end_price / begin_price) - 1)) > 1e-12
                      OR price_return IS NULL
                    THEN 1 ELSE 0 END)::BIGINT AS formula_mismatches
            FROM all_returns
            GROUP BY year_month
        )
        SELECT
            r.year_month,
            count(*)::BIGINT AS output_return_rows,
            coalesce(max(d.duplicate_return_keys), 0)::BIGINT
                AS duplicate_return_keys,
            coalesce(max(f.formula_mismatches), 0)::BIGINT
                AS formula_mismatches
        FROM all_returns r
        LEFT JOIN duplicate_counts d
          ON d.year_month = r.year_month
        LEFT JOIN formula_checks f
          ON f.year_month = r.year_month
        GROUP BY r.year_month
        ORDER BY r.year_month
        """
    )


def add_input_counts_and_forbidden_flags(
    validation: list[dict[str, Any]],
    input_counts: dict[str, int],
    output_cols: list[str],
) -> list[dict[str, Any]]:
    has_coupon_cash_flow = "coupon_cash_flow" in output_cols
    has_total_return = "total_return" in output_cols
    has_excess_return = "excess_return" in output_cols
    rows: list[dict[str, Any]] = []
    for row in validation:
        year_month = row["year_month"]
        input_pair_rows = input_counts.get(year_month, 0)
        output_return_rows = to_int(row.get("output_return_rows"))
        new_row = dict(row)
        new_row["input_pair_rows"] = input_pair_rows
        new_row["row_count_match"] = input_pair_rows == output_return_rows
        new_row["accidental_coupon_cash_flow_column_present"] = has_coupon_cash_flow
        new_row["accidental_total_return_column_present"] = has_total_return
        new_row["accidental_excess_return_column_present"] = has_excess_return
        rows.append(new_row)
    return rows


def print_summary(
    summary: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    output_paths: list[Path],
) -> None:
    print("")
    print("Monthly price-only return candidate pilot")
    print("  rows by month and rule:")
    for row in summary:
        print(
            "    "
            f"{row['year_month']} / {row['rule_id']}: "
            f"{to_int(row['n_rows']):,} rows, "
            f"{to_int(row['n_pair_return_ready_rows']):,} return-ready, "
            f"extreme={to_int(row['n_price_return_extreme']):,}, "
            f"gt100={to_int(row['n_price_return_gt_100']):,}, "
            f"gt500={to_int(row['n_price_return_gt_500']):,}"
        )
    print("  validation:")
    for row in validation:
        print(
            "    "
            f"{row['year_month']}: "
            f"input={to_int(row['input_pair_rows']):,}, "
            f"output={to_int(row['output_return_rows']):,}, "
            f"row match={row['row_count_match']}, "
            f"duplicates={to_int(row['duplicate_return_keys'])}, "
            f"formula mismatches={to_int(row['formula_mismatches'])}"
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
        pair_path = input_path(args.input_root, target)
        if not pair_path.exists():
            raise FileNotFoundError(f"Endpoint-pair file missing: {pair_path}")
        out_path = output_path(args.output_root, target)
        if out_path.exists() and not args.overwrite:
            print(f"Skipping existing output without --overwrite: {out_path}")
            output_paths.append(out_path)
            input_counts[target.year_month] = fetch_one_dict(
                con,
                f"""
                SELECT count(*)::BIGINT AS input_pair_rows
                FROM read_parquet({qstr(pair_path)})
                WHERE year_month = {qstr(target.year_month)}
                """,
            )["input_pair_rows"]
            continue

        input_count_row = create_return_candidates(con, target, pair_path)
        input_pair_rows = to_int(input_count_row["input_pair_rows"])
        validation = validate_month(con, target, input_pair_rows, out_path)
        write_month_output(con, out_path)
        input_counts[target.year_month] = input_pair_rows
        output_paths.append(out_path)
        print(
            f"Wrote {out_path} "
            f"({to_int(validation['output_return_rows']):,} rows)"
        )

    missing_outputs = [path for path in output_paths if not path.exists()]
    if missing_outputs:
        raise FileNotFoundError(
            "Monthly price-return output missing after construction: "
            + ", ".join(str(path) for path in missing_outputs)
        )

    create_all_returns_table(con, output_paths)
    summary = summary_rows(con)
    distribution = distribution_rows(con)
    comparisons = rule_comparison_rows(con)
    transitions = transition_summary_rows(con)
    normal_range_extremes = normal_range_extreme_rows(con)
    staleness_extremes = extreme_by_staleness_rows(con)
    coupon_grade_extremes = extreme_by_coupon_grade_rows(con)
    top_extreme_cusips = top_extreme_cusips_rows(con)
    rule_disagreements = rule_disagreement_extremes_rows(con)
    outliers = outlier_sample_rows(con, args.outlier_sample_size)
    validation = validation_rows_from_outputs(con, input_counts)
    output_cols = [
        row[1] for row in con.execute("PRAGMA table_info(all_returns)").fetchall()
    ]
    validation = add_input_counts_and_forbidden_flags(validation, input_counts, output_cols)

    args.audit_dir.mkdir(parents=True, exist_ok=True)
    write_dict_report(
        args.audit_dir / "price_return_candidate_summary.csv",
        summary,
        [
            "year_month",
            "rule_id",
            "n_rows",
            "n_pair_return_ready_rows",
            "n_price_valid_positive_pairs",
            "n_price_valid_1_200_pairs",
            "n_price_valid_1_500_pairs",
            "n_price_valid_10_200_pairs",
            "n_price_valid_10_500_pairs",
            "n_price_return_extreme",
            "n_abs_price_return_gt_10pct",
            "n_abs_price_return_gt_20pct",
            "n_abs_price_return_gt_50pct",
            "n_abs_price_return_gt_100pct",
            "n_price_return_lt_neg_50",
            "n_price_return_gt_50",
            "n_price_return_gt_100",
            "n_price_return_gt_500",
            "n_price_return_lt_neg_90pct",
            "n_price_return_lt_neg_99pct",
            "n_endpoint_price_flagged_lt_1",
            "n_endpoint_price_flagged_lt_10",
            "n_endpoint_price_flagged_gt_200",
            "n_endpoint_price_flagged_gt_500",
            "n_endpoint_price_flagged_gt_1000",
        ],
    )
    write_dict_report(
        args.audit_dir / "price_return_distribution.csv",
        distribution,
        [
            "year_month",
            "rule_id",
            "pair_validity_subset",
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
        args.audit_dir / "price_return_rule_comparison.csv",
        comparisons,
        [
            "year_month",
            "comparison",
            "n_common_pairs",
            "p50_abs_diff",
            "p95_abs_diff",
            "p99_abs_diff",
            "max_abs_diff",
        ],
    )
    write_dict_report(
        args.audit_dir / "price_return_transition_summary.csv",
        transitions,
        [
            "year_month",
            "rule_id",
            "price_transition_category",
            "n_rows",
            "n_abs_gt_10pct",
            "n_abs_gt_20pct",
            "n_abs_gt_50pct",
            "n_abs_gt_100pct",
            "max_abs_return",
            "min_return",
            "max_return",
        ],
    )
    write_dict_report(
        args.audit_dir / "price_return_normal_range_extreme_summary.csv",
        normal_range_extremes,
        [
            "year_month",
            "rule_id",
            "n_normal_10_200_pairs",
            "n_normal_10_200_abs_gt_50pct",
            "n_normal_10_200_abs_gt_100pct",
            "n_normal_10_500_pairs",
            "n_normal_10_500_abs_gt_50pct",
            "n_normal_10_500_abs_gt_100pct",
        ],
    )
    write_dict_report(
        args.audit_dir / "price_return_extreme_by_staleness.csv",
        staleness_extremes,
        [
            "year_month",
            "rule_id",
            "n_abs_gt_50pct",
            "n_abs_gt_50pct_with_either_endpoint_stale_gt_5bd",
            "n_abs_gt_50pct_with_either_endpoint_stale_gt_10cal",
            "n_abs_gt_50pct_not_stale",
        ],
    )
    write_dict_report(
        args.audit_dir / "price_return_extreme_by_coupon_grade.csv",
        coupon_grade_extremes,
        [
            "year_month",
            "rule_id",
            "begin_cpn_type_cd",
            "end_cpn_type_cd",
            "begin_grade",
            "end_grade",
            "begin_ind_144a",
            "end_ind_144a",
            "pair_return_ready_flag",
            "n_abs_gt_50pct",
            "max_abs_return",
            "min_return",
            "max_return",
        ],
    )
    write_dict_report(
        args.audit_dir / "price_return_top_extreme_cusips.csv",
        top_extreme_cusips,
        [
            "cusip_id",
            "bond_sym_id",
            "n_extreme_rows",
            "max_abs_return",
            "min_return",
            "max_return",
            "involved_months",
            "involved_rules",
        ],
    )
    write_dict_report(
        args.audit_dir / "price_return_rule_disagreement_extremes.csv",
        rule_disagreements,
        [
            "disagreement_case",
            "cusip_id",
            "bond_sym_id",
            "year_month",
            "median_w5_price_return",
            "vwap_w5_price_return",
            "last_w5_price_return",
            "median_w10_price_return",
            "median_w5_extreme",
            "vwap_w5_extreme",
            "last_w5_extreme",
            "median_w10_extreme",
        ],
    )
    write_dict_report(
        args.audit_dir / "price_return_outlier_sample.csv",
        outliers,
        [
            "sample_bucket",
            "cusip_id",
            "bond_sym_id",
            "year_month",
            "rule_id",
            "begin_price",
            "end_price",
            "begin_price_bucket",
            "end_price_bucket",
            "price_transition_category",
            "price_return",
            "abs_price_return",
            "abs_price_return_gt_10pct",
            "abs_price_return_gt_20pct",
            "abs_price_return_gt_50pct",
            "abs_price_return_gt_100pct",
            "price_return_gt_500pct",
            "price_return_lt_neg_90pct",
            "price_return_lt_neg_99pct",
            "begin_endpoint_trade_date",
            "end_endpoint_trade_date",
            "begin_staleness_weekday_business_days",
            "end_staleness_weekday_business_days",
            "begin_staleness_bd_gt_5",
            "end_staleness_bd_gt_5",
            "begin_staleness_calendar_gt_10",
            "end_staleness_calendar_gt_10",
            "either_endpoint_stale_gt_5bd",
            "either_endpoint_stale_gt_10cal",
            "begin_cpn_type_cd",
            "end_cpn_type_cd",
            "begin_grade",
            "end_grade",
            "begin_ind_144a",
            "end_ind_144a",
            "pair_return_ready_flag",
            "price_valid_positive_pair_flag",
            "price_valid_1_200_pair_flag",
            "price_valid_1_500_pair_flag",
            "price_valid_10_200_pair_flag",
            "price_valid_10_500_pair_flag",
            "normal_10_200_pair_flag",
            "normal_10_200_abs_return_gt_50pct",
            "normal_10_200_abs_return_gt_100pct",
            "normal_10_500_pair_flag",
            "normal_10_500_abs_return_gt_50pct",
            "normal_10_500_abs_return_gt_100pct",
            "either_endpoint_price_flagged_lt_1",
            "either_endpoint_price_flagged_lt_10",
            "either_endpoint_price_flagged_gt_200",
            "either_endpoint_price_flagged_gt_500",
            "either_endpoint_price_flagged_gt_1000",
            "baseline_rule_flag",
            "robustness_rule_flag",
            "coverage_sensitivity_rule_flag",
        ],
    )
    write_dict_report(
        args.audit_dir / "price_return_validation.csv",
        validation,
        [
            "year_month",
            "input_pair_rows",
            "output_return_rows",
            "row_count_match",
            "duplicate_return_keys",
            "formula_mismatches",
            "accidental_coupon_cash_flow_column_present",
            "accidental_total_return_column_present",
            "accidental_excess_return_column_present",
        ],
    )

    problems: list[str] = []
    for row in validation:
        if not row["row_count_match"]:
            problems.append(f"{row['year_month']}: row count mismatch")
        if to_int(row["duplicate_return_keys"]):
            problems.append(f"{row['year_month']}: duplicate return keys")
        if to_int(row["formula_mismatches"]):
            problems.append(f"{row['year_month']}: formula mismatches")
        if (
            row["accidental_coupon_cash_flow_column_present"]
            or row["accidental_total_return_column_present"]
            or row["accidental_excess_return_column_present"]
        ):
            problems.append(f"{row['year_month']}: forbidden return column present")
    if problems:
        raise ValueError("Price-return pilot validation failed: " + "; ".join(problems))

    print_summary(summary, validation, output_paths)
    print(f"  audit folder: {args.audit_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
