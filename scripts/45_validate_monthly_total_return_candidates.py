#!/usr/bin/env python3
"""Validate full monthly TRACE total-return candidates.

This script is read-only with respect to total-return candidate parquet files.
It does not construct excess returns, risk-free adjustments, price caps, row
filters, 144A exclusions, grade filters, or a final canonical endpoint rule.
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
EXPECTED_RULES = ["last_w5", "median_w5", "vwap_w5", "median_w10"]
EXPECTED_TOTAL_ROWS = 7_374_898
EXPECTED_TOTAL_AVAILABLE_ROWS = 6_426_080
EXPECTED_TOTAL_DEFERRED_ROWS = 948_818
EXPECTED_RULE_ROWS = {
    "last_w5": 1_738_185,
    "median_w5": 1_738_185,
    "vwap_w5": 1_738_185,
    "median_w10": 2_160_343,
}
EXPECTED_RULE_TOTAL_RETURN_AVAILABLE_ROWS = {
    "last_w5": 1_522_238,
    "median_w5": 1_522_238,
    "vwap_w5": 1_522_238,
    "median_w10": 1_859_366,
}
EXPECTED_RULE_READY_ROWS = {
    "last_w5": 1_675_419,
    "median_w5": 1_675_419,
    "vwap_w5": 1_675_419,
    "median_w10": 2_071_239,
}
EXPECTED_RULE_COUPON_AVAILABLE_ROWS = {
    "last_w5": 1_522_675,
    "median_w5": 1_522_675,
    "vwap_w5": 1_522_675,
    "median_w10": 1_860_297,
}
EXPECTED_RULE_COUPON_AVAILABLE_BUT_PAIR_NOT_READY = {
    "last_w5": 437,
    "median_w5": 437,
    "vwap_w5": 437,
    "median_w10": 931,
}
EXPECTED_TOTAL_COUPON_AVAILABLE_BUT_PAIR_NOT_READY = 2_242
RULE_ORDER_SQL = (
    "CASE rule_id "
    "WHEN 'last_w5' THEN 1 "
    "WHEN 'median_w5' THEN 2 "
    "WHEN 'vwap_w5' THEN 3 "
    "WHEN 'median_w10' THEN 4 "
    "ELSE 99 END"
)
TOTAL_RULE_ORDER_SQL = (
    "CASE t.rule_id "
    "WHEN 'last_w5' THEN 1 "
    "WHEN 'median_w5' THEN 2 "
    "WHEN 'vwap_w5' THEN 3 "
    "WHEN 'median_w10' THEN 4 "
    "ELSE 99 END"
)
DEFERRED_REASONS = [
    "pair_return_not_ready",
    "floating_or_variable_defer",
    "missing_or_unknown_coupon_type",
    "changed_coupon_rate",
    "fixed_special_defer",
    "strip_or_other_defer",
    "changed_coupon_type",
    "suspicious_coupon_rate",
    "coupon_cash_flow_unavailable",
    "other_defer",
    "total_return_unavailable",
]
FORBIDDEN_OUTPUT_COLUMNS = [
    "excess_return",
    "risk_free_return",
    "scaled_return",
]
RULE_MANIFEST_COLUMNS = {
    "last_w5": "n_last_w5_rows",
    "median_w5": "n_median_w5_rows",
    "vwap_w5": "n_vwap_w5_rows",
    "median_w10": "n_median_w10_rows",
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
        description="Validate full monthly TRACE total-return candidates."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/total_return_candidates/"
            "_monthly_total_return_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--coupon-cash-flow-manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/coupon_cash_flow_candidates/"
            "_monthly_coupon_cash_flow_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "data/audit/phase2/monthly_total_return_candidates_full_validation"
        ),
    )
    parser.add_argument("--start-year", type=int, default=EXPECTED_START_YEAR)
    parser.add_argument("--start-month", type=int, default=EXPECTED_START_MONTH)
    parser.add_argument("--end-year", type=int, default=EXPECTED_END_YEAR)
    parser.add_argument("--end-month", type=int, default=EXPECTED_END_MONTH)
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_total_return_validation_duckdb"),
    )
    parser.add_argument("--outlier-sample-size", type=int, default=1000)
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


def default_total_return_path(manifest_path: Path, target: MonthTarget) -> Path:
    root = manifest_path.parent
    return (
        root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"trace_monthly_total_return_candidates_{target.year:04d}_{target.month:02d}.parquet"
    )


def default_coupon_cash_flow_path(manifest_path: Path, target: MonthTarget) -> Path:
    root = manifest_path.parent
    return (
        root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"trace_monthly_coupon_cash_flow_candidates_{target.year:04d}_{target.month:02d}.parquet"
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


def parquet_source(paths: list[Path]) -> str:
    if not paths:
        raise ValueError("No parquet paths supplied")
    return "read_parquet([" + ", ".join(qstr(path) for path in paths) + "])"


def read_manifest(path: Path, numeric_columns: list[str]) -> list[dict[str, Any]]:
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
            for column in numeric_columns:
                row[column] = to_int(raw.get(column))
            rows.append(row)
    return rows


def read_total_return_manifest(path: Path) -> list[dict[str, Any]]:
    return read_manifest(
        path,
        [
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
            "n_formula_diffs_gt_1e_12",
            "n_formula_diffs_gt_1e_10",
            "n_formula_mismatches_approved_tolerance",
            "n_formula_mismatches",
            "n_duplicate_keys",
            "n_price_return_changed",
            "n_coupon_cash_flow_changed",
        ],
    )


def read_coupon_cash_flow_manifest(path: Path) -> list[dict[str, Any]]:
    return read_manifest(
        path,
        [
            "n_rows_total",
            "n_pair_return_ready_rows",
            "n_coupon_cash_flow_available",
            "n_coupon_cash_flow_deferred",
            "n_last_w5_rows",
            "n_median_w5_rows",
            "n_vwap_w5_rows",
            "n_median_w10_rows",
        ],
    )


def manifest_lookup(rows: list[dict[str, Any]]) -> dict[tuple[int, int], dict[str, Any]]:
    return {(row["year"], row["month"]): row for row in rows}


def duplicate_month_count(rows: list[dict[str, Any]]) -> int:
    counts: dict[tuple[int, int], int] = {}
    for row in rows:
        key = row["year"], row["month"]
        counts[key] = counts.get(key, 0) + 1
    return sum(1 for count in counts.values() if count > 1)


def missing_months(
    expected_keys: set[tuple[int, int]], manifest_rows: list[dict[str, Any]]
) -> list[str]:
    seen = {(row["year"], row["month"]) for row in manifest_rows}
    return [f"{year:04d}-{month:02d}" for year, month in sorted(expected_keys - seen)]


def unexpected_months(
    manifest_rows: list[dict[str, Any]], expected_keys: set[tuple[int, int]]
) -> list[str]:
    labels: list[str] = []
    for row in manifest_rows:
        key = row["year"], row["month"]
        if key not in expected_keys:
            labels.append(row["year_month"])
    return sorted(set(labels))


def check_file_readable(path: Path) -> bool:
    if not path.exists():
        return False
    con = duckdb.connect()
    try:
        con.execute(f"SELECT count(*) FROM read_parquet({qstr(path)})").fetchone()
    except Exception:  # noqa: BLE001 - caller records unreadable file.
        return False
    finally:
        con.close()
    return True


def total_return_columns(con: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    return [
        row[0]
        for row in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet({qstr(path)})"
        ).fetchall()
    ]


def create_all_tables(
    con: duckdb.DuckDBPyConnection,
    total_return_paths: list[Path],
    coupon_cash_flow_paths: list[Path],
) -> None:
    con.execute("DROP TABLE IF EXISTS all_total_returns")
    con.execute("DROP TABLE IF EXISTS all_coupons")
    con.execute(
        f"""
        CREATE TEMP TABLE all_total_returns AS
        WITH raw AS (
            SELECT
                cusip_id,
                bond_sym_id,
                year_month,
                previous_year_month,
                rule_id,
                begin_price,
                end_price,
                price_return,
                price_return_extreme_flag,
                coupon_cash_flow_candidate,
                coupon_cash_flow_available_flag,
                coupon_feasibility_category,
                coupon_return_component,
                total_return_candidate,
                total_return_available_flag,
                total_return_deferred_flag,
                total_return_deferred_reason,
                total_return_formula_check_diff,
                total_return_extreme_flag,
                total_return_lt_neg_50_flag,
                total_return_gt_50_flag,
                total_return_gt_100_flag,
                total_return_gt_500_flag,
                pair_return_ready_flag,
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
                begin_cpn_rt,
                end_cpn_rt,
                begin_cpn_type_cd,
                end_cpn_type_cd,
                begin_grade,
                end_grade,
                begin_ind_144a,
                end_ind_144a
            FROM {parquet_source(total_return_paths)}
        ),
        enriched AS (
            SELECT
                *,
                (
                    price_return
                    + coupon_cash_flow_candidate / nullif(begin_price, 0)
                ) AS total_return_expected_from_components,
                (
                    (end_price - begin_price + coupon_cash_flow_candidate)
                    / nullif(begin_price, 0)
                ) AS total_return_expected_from_prices
            FROM raw
        )
        SELECT
            *,
            CASE
                WHEN coalesce(total_return_available_flag, false)
                 AND total_return_candidate IS NOT NULL
                THEN greatest(
                    coalesce(abs(
                        total_return_candidate
                        - total_return_expected_from_components
                    ), 0.0),
                    coalesce(abs(
                        total_return_candidate
                        - total_return_expected_from_prices
                    ), 0.0),
                    coalesce(abs(total_return_formula_check_diff), 0.0)
                )
                ELSE NULL
            END AS formula_abs_diff,
            CASE
                WHEN coalesce(total_return_available_flag, false)
                 AND total_return_candidate IS NOT NULL
                THEN greatest(
                    1e-10,
                    1e-12 * greatest(
                        abs(total_return_expected_from_components),
                        abs(total_return_expected_from_prices),
                        abs(total_return_candidate),
                        1.0
                    )
                )
                ELSE NULL
            END AS formula_tolerance
        FROM enriched
        """
    )
    con.execute(
        f"""
        CREATE TEMP TABLE all_coupons AS
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            rule_id,
            price_return AS coupon_input_price_return,
            coupon_cash_flow_candidate AS coupon_input_coupon_cash_flow_candidate
        FROM {parquet_source(coupon_cash_flow_paths)}
        """
    )


def period_stats(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        WITH duplicate_counts AS (
            SELECT year_month, rule_id, count(*)::BIGINT AS n_duplicate_keys
            FROM (
                SELECT year_month, rule_id, cusip_id, bond_sym_id
                FROM all_total_returns
                GROUP BY year_month, rule_id, cusip_id, bond_sym_id
                HAVING count(*) > 1
            )
            GROUP BY year_month, rule_id
        ),
        coupon_counts AS (
            SELECT year_month, rule_id, count(*)::BIGINT AS coupon_cash_flow_rows
            FROM all_coupons
            GROUP BY year_month, rule_id
        ),
        changed_counts AS (
            SELECT
                t.year_month,
                t.rule_id,
                sum(CASE
                    WHEN t.price_return IS DISTINCT FROM c.coupon_input_price_return
                    THEN 1 ELSE 0 END)::BIGINT AS n_price_return_changed,
                sum(CASE
                    WHEN t.coupon_cash_flow_candidate
                         IS DISTINCT FROM c.coupon_input_coupon_cash_flow_candidate
                    THEN 1 ELSE 0 END)::BIGINT
                    AS n_coupon_cash_flow_candidate_changed
            FROM all_total_returns t
            LEFT JOIN all_coupons c
              USING (cusip_id, bond_sym_id, year_month, rule_id)
            GROUP BY t.year_month, t.rule_id
        )
        SELECT
            t.year_month,
            t.rule_id,
            count(*)::BIGINT AS parquet_rows,
            coalesce(max(cc.coupon_cash_flow_rows), 0)::BIGINT
                AS coupon_cash_flow_rows,
            count(DISTINCT t.cusip_id)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT t.bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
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
            coalesce(max(d.n_duplicate_keys), 0)::BIGINT AS n_duplicate_keys,
            coalesce(max(ch.n_price_return_changed), 0)::BIGINT
                AS n_price_return_changed,
            coalesce(max(ch.n_coupon_cash_flow_candidate_changed), 0)::BIGINT
                AS n_coupon_cash_flow_candidate_changed,
            sum(CASE
                WHEN formula_abs_diff > formula_tolerance
                THEN 1 ELSE 0 END)::BIGINT AS n_formula_mismatches,
            sum(CASE
                WHEN formula_abs_diff > formula_tolerance
                THEN 1 ELSE 0 END)::BIGINT
                AS n_formula_mismatches_approved_tolerance,
            sum(CASE WHEN formula_abs_diff > 1e-12
                THEN 1 ELSE 0 END)::BIGINT AS n_formula_diffs_gt_1e_12,
            sum(CASE WHEN formula_abs_diff > 1e-10
                THEN 1 ELSE 0 END)::BIGINT AS n_formula_diffs_gt_1e_10,
            coalesce(max(formula_abs_diff), 0.0) AS max_formula_abs_diff,
            sum(CASE
                WHEN NOT coalesce(total_return_available_flag, false)
                 AND total_return_candidate IS NOT NULL
                THEN 1 ELSE 0 END)::BIGINT
                AS n_unavailable_rows_with_nonnull_total_return,
            sum(CASE
                WHEN coalesce(total_return_available_flag, false)
                 AND total_return_candidate IS NULL
                THEN 1 ELSE 0 END)::BIGINT
                AS n_available_rows_with_null_total_return
        FROM all_total_returns t
        LEFT JOIN duplicate_counts d
          ON d.year_month = t.year_month
         AND d.rule_id = t.rule_id
        LEFT JOIN coupon_counts cc
          ON cc.year_month = t.year_month
         AND cc.rule_id = t.rule_id
        LEFT JOIN changed_counts ch
          ON ch.year_month = t.year_month
         AND ch.rule_id = t.rule_id
        GROUP BY t.year_month, t.rule_id
        ORDER BY t.year_month, {TOTAL_RULE_ORDER_SQL}
        """
    )


def totals_by_year(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            substring(year_month, 1, 4) AS year,
            rule_id,
            count(*)::BIGINT AS n_rows,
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
                AS n_price_extreme_but_total_not_extreme,
            sum(CASE
                WHEN formula_abs_diff > formula_tolerance
                THEN 1 ELSE 0 END)::BIGINT AS n_formula_mismatches,
            sum(CASE WHEN formula_abs_diff > 1e-12
                THEN 1 ELSE 0 END)::BIGINT AS n_formula_diffs_gt_1e_12,
            sum(CASE WHEN formula_abs_diff > 1e-10
                THEN 1 ELSE 0 END)::BIGINT AS n_formula_diffs_gt_1e_10,
            coalesce(max(formula_abs_diff), 0.0) AS max_formula_abs_diff
        FROM all_total_returns
        GROUP BY 1, rule_id
        ORDER BY 1, {RULE_ORDER_SQL}
        """
    )


def rule_totals(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            rule_id,
            count(*)::BIGINT AS n_rows,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
            sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_pair_return_ready_rows,
            sum(CASE WHEN coalesce(coupon_cash_flow_available_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_coupon_cash_flow_available,
            sum(CASE WHEN coalesce(total_return_available_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_total_return_available,
            sum(CASE WHEN coalesce(total_return_available_flag, false)
                THEN 1 ELSE 0 END)::DOUBLE / nullif(count(*), 0)
                AS total_return_available_share,
            sum(CASE WHEN coalesce(total_return_deferred_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_total_return_deferred,
            sum(CASE WHEN total_return_candidate IS NOT NULL
                THEN 1 ELSE 0 END)::BIGINT AS n_total_return_candidate_nonnull,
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
        FROM all_total_returns
        GROUP BY rule_id
        ORDER BY {RULE_ORDER_SQL}
        """
    )


def distribution_full(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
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
                    substring(year_month, 1, 4) AS year,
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
                FROM all_total_returns
                WHERE coalesce({predicate}, false)
                GROUP BY 1, rule_id
                ORDER BY 1, {RULE_ORDER_SQL}
                """
            )
        )
    subset_order = {name: index for index, (name, _) in enumerate(subsets)}
    return sorted(
        rows,
        key=lambda row: (
            row["year"],
            EXPECTED_RULES.index(row["rule_id"]),
            subset_order[row["subset"]],
        ),
    )


def extreme_by_month(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            year_month,
            rule_id,
            sum(CASE WHEN coalesce(total_return_available_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_total_return_available,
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
            sum(CASE WHEN coalesce(total_return_extreme_flag, false)
                THEN 1 ELSE 0 END)::DOUBLE
                / nullif(
                    sum(CASE WHEN coalesce(total_return_available_flag, false)
                        THEN 1 ELSE 0 END),
                    0
                ) AS share_total_return_extreme
        FROM all_total_returns
        GROUP BY year_month, rule_id
        ORDER BY year_month, {RULE_ORDER_SQL}
        """
    )


def total_vs_price_comparison(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            substring(year_month, 1, 4) AS year,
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
        FROM all_total_returns
        WHERE coalesce(total_return_available_flag, false)
        GROUP BY 1, rule_id
        ORDER BY 1, {RULE_ORDER_SQL}
        """
    )


def deferred_reason_full(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        WITH rule_counts AS (
            SELECT rule_id, count(*)::DOUBLE AS n_rule_rows
            FROM all_total_returns
            GROUP BY rule_id
        )
        SELECT
            t.rule_id,
            t.total_return_deferred_reason,
            count(*)::BIGINT AS n_rows,
            count(*)::DOUBLE / nullif(max(r.n_rule_rows), 0) AS share_of_rule_rows
        FROM all_total_returns t
        JOIN rule_counts r
          ON r.rule_id = t.rule_id
        WHERE coalesce(t.total_return_deferred_flag, false)
        GROUP BY t.rule_id, t.total_return_deferred_reason
        ORDER BY {TOTAL_RULE_ORDER_SQL}, n_rows DESC, total_return_deferred_reason
        """
    )


def deferred_by_month(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    reason_sums = ",\n            ".join(
        f"""sum(CASE WHEN total_return_deferred_reason = {qstr(reason)}
                THEN 1 ELSE 0 END)::BIGINT AS n_{reason}"""
        for reason in DEFERRED_REASONS
    )
    return fetch_dicts(
        con,
        f"""
        SELECT
            year_month,
            rule_id,
            count(*)::BIGINT AS n_rows,
            sum(CASE WHEN coalesce(total_return_deferred_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_total_return_deferred,
            sum(CASE WHEN coalesce(total_return_deferred_flag, false)
                THEN 1 ELSE 0 END)::DOUBLE / nullif(count(*), 0)
                AS deferred_share,
            {reason_sums}
        FROM all_total_returns
        GROUP BY year_month, rule_id
        ORDER BY year_month, {RULE_ORDER_SQL}
        """
    )


def outlier_sample(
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
            total_return_available_flag,
            total_return_deferred_reason,
            coupon_feasibility_category,
            begin_cpn_rt,
            end_cpn_rt,
            begin_cpn_type_cd,
            end_cpn_type_cd,
            pair_return_ready_flag,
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
            formula_abs_diff,
            formula_abs_diff > 1e-12 AS formula_diff_gt_1e_12,
            formula_abs_diff > 1e-10 AS formula_diff_gt_1e_10
        FROM all_total_returns
        WHERE abs(total_return_candidate) > 0.5
           OR total_return_candidate > 1.0
           OR total_return_candidate > 5.0
           OR total_return_candidate < -0.5
           OR (
                coalesce(total_return_extreme_flag, false)
                AND NOT coalesce(price_return_extreme_flag, false)
           )
           OR (
                coalesce(price_return_extreme_flag, false)
                AND NOT coalesce(total_return_extreme_flag, false)
           )
           OR formula_abs_diff > 1e-12
           OR formula_abs_diff > 1e-10
        ORDER BY
            formula_abs_diff DESC NULLS LAST,
            abs(total_return_candidate) DESC NULLS LAST,
            year_month,
            {RULE_ORDER_SQL}
        LIMIT {sample_size}
        """
    )


def manifest_validation_row(
    total_manifest: list[dict[str, Any]],
    coupon_manifest: list[dict[str, Any]],
    expected_keys: set[tuple[int, int]],
    readable_count: int,
    parquet_total_rows: int,
) -> dict[str, Any]:
    n_duplicate_year_months = duplicate_month_count(total_manifest)
    n_missing_months = len(missing_months(expected_keys, total_manifest))
    n_unexpected_months = len(unexpected_months(total_manifest, expected_keys))
    manifest_total_rows = sum(row["n_rows_total"] for row in total_manifest)
    coupon_cash_flow_total_rows = sum(
        row["n_rows_total"]
        for row in coupon_manifest
        if (row["year"], row["month"]) in expected_keys
    )
    return {
        "n_manifest_rows": len(total_manifest),
        "n_unique_year_months": len({(row["year"], row["month"]) for row in total_manifest}),
        "n_duplicate_year_months": n_duplicate_year_months,
        "n_expected_months": len(expected_keys),
        "n_missing_months": n_missing_months,
        "n_unexpected_months": n_unexpected_months,
        "n_success": sum(1 for row in total_manifest if row.get("status") == "success"),
        "n_skipped_exists": sum(
            1 for row in total_manifest if row.get("status") == "skipped_exists"
        ),
        "n_failed": sum(1 for row in total_manifest if row.get("status") == "failed"),
        "n_output_files_readable": readable_count,
        "manifest_total_rows": manifest_total_rows,
        "parquet_total_rows": parquet_total_rows,
        "coupon_cash_flow_total_rows": coupon_cash_flow_total_rows,
        "rows_match_manifest_flag": manifest_total_rows == parquet_total_rows,
        "rows_match_coupon_cash_flow_candidates_flag": (
            coupon_cash_flow_total_rows == parquet_total_rows
        ),
    }


def build_period_validation_rows(
    period_rows: list[dict[str, Any]],
    total_manifest_by_month: dict[tuple[int, int], dict[str, Any]],
    readable_by_month: dict[tuple[int, int], bool],
    total_columns: list[str],
) -> list[dict[str, Any]]:
    forbidden_present = {
        "excess_return": "excess_return" in total_columns,
        "risk_free_return": "risk_free_return" in total_columns,
        "scaled_return": "scaled_return" in total_columns,
    }
    output_rows: list[dict[str, Any]] = []
    for row in period_rows:
        year = int(str(row["year_month"])[:4])
        month = int(str(row["year_month"])[5:7])
        manifest_row = total_manifest_by_month.get((year, month))
        rule_column = RULE_MANIFEST_COLUMNS[row["rule_id"]]
        manifest_rows = (
            manifest_row.get(rule_column, "")
            if manifest_row is not None
            else ""
        )
        file_path = manifest_row.get("output_path", "") if manifest_row else ""
        output = {
            "year_month": row["year_month"],
            "rule_id": row["rule_id"],
            "manifest_status": manifest_row.get("status", "") if manifest_row else "",
            "file_path": file_path,
            "file_exists": Path(file_path).exists() if file_path else False,
            "file_readable": readable_by_month.get((year, month), False),
            "manifest_rows": manifest_rows,
            "parquet_rows": row["parquet_rows"],
            "coupon_cash_flow_rows": row["coupon_cash_flow_rows"],
            "rows_match_manifest": (
                manifest_rows == row["parquet_rows"] if manifest_rows != "" else ""
            ),
            "rows_match_coupon_cash_flow_candidates": (
                row["parquet_rows"] == row["coupon_cash_flow_rows"]
            ),
            "n_unique_cusip_id": row["n_unique_cusip_id"],
            "n_unique_bond_sym_id": row["n_unique_bond_sym_id"],
            "n_pair_return_ready_rows": row["n_pair_return_ready_rows"],
            "n_coupon_cash_flow_available": row["n_coupon_cash_flow_available"],
            "n_total_return_available": row["n_total_return_available"],
            "n_total_return_deferred": row["n_total_return_deferred"],
            "n_total_return_candidate_nonnull": row[
                "n_total_return_candidate_nonnull"
            ],
            "n_coupon_available_but_pair_not_ready": row[
                "n_coupon_available_but_pair_not_ready"
            ],
            "n_pair_ready_but_coupon_unavailable": row[
                "n_pair_ready_but_coupon_unavailable"
            ],
            "n_duplicate_keys": row["n_duplicate_keys"],
            "n_price_return_changed": row["n_price_return_changed"],
            "n_coupon_cash_flow_candidate_changed": row[
                "n_coupon_cash_flow_candidate_changed"
            ],
            "n_formula_mismatches": row["n_formula_mismatches"],
            "n_formula_mismatches_approved_tolerance": row[
                "n_formula_mismatches_approved_tolerance"
            ],
            "n_formula_diffs_gt_1e_12": row["n_formula_diffs_gt_1e_12"],
            "n_formula_diffs_gt_1e_10": row["n_formula_diffs_gt_1e_10"],
            "max_formula_abs_diff": row["max_formula_abs_diff"],
            "n_unavailable_rows_with_nonnull_total_return": row[
                "n_unavailable_rows_with_nonnull_total_return"
            ],
            "n_available_rows_with_null_total_return": row[
                "n_available_rows_with_null_total_return"
            ],
            "accidental_excess_return_column_present": forbidden_present[
                "excess_return"
            ],
            "accidental_risk_free_return_column_present": forbidden_present[
                "risk_free_return"
            ],
            "accidental_scaled_return_column_present": forbidden_present[
                "scaled_return"
            ],
        }
        output_rows.append(output)
    return output_rows


def expected_count_differences(
    manifest_row: dict[str, Any],
    rule_rows: list[dict[str, Any]],
) -> list[str]:
    messages: list[str] = []
    checks = {
        "total rows": (manifest_row["parquet_total_rows"], EXPECTED_TOTAL_ROWS),
        "total-return available rows": (
            sum(row["n_total_return_available"] for row in rule_rows),
            EXPECTED_TOTAL_AVAILABLE_ROWS,
        ),
        "total-return deferred rows": (
            sum(row["n_total_return_deferred"] for row in rule_rows),
            EXPECTED_TOTAL_DEFERRED_ROWS,
        ),
        "coupon available but pair not ready": (
            sum(row["n_coupon_available_but_pair_not_ready"] for row in rule_rows),
            EXPECTED_TOTAL_COUPON_AVAILABLE_BUT_PAIR_NOT_READY,
        ),
    }
    for label, (actual, expected) in checks.items():
        if actual != expected:
            messages.append(f"{label}: actual {actual:,}, expected {expected:,}")

    by_rule = {row["rule_id"]: row for row in rule_rows}
    rule_checks = [
        ("rows", "n_rows", EXPECTED_RULE_ROWS),
        (
            "total-return available rows",
            "n_total_return_available",
            EXPECTED_RULE_TOTAL_RETURN_AVAILABLE_ROWS,
        ),
        ("pair-ready rows", "n_pair_return_ready_rows", EXPECTED_RULE_READY_ROWS),
        (
            "coupon cash-flow available rows",
            "n_coupon_cash_flow_available",
            EXPECTED_RULE_COUPON_AVAILABLE_ROWS,
        ),
        (
            "coupon available but pair not ready",
            "n_coupon_available_but_pair_not_ready",
            EXPECTED_RULE_COUPON_AVAILABLE_BUT_PAIR_NOT_READY,
        ),
    ]
    for label, column, expected_map in rule_checks:
        for rule, expected in expected_map.items():
            actual = by_rule.get(rule, {}).get(column, 0)
            if actual != expected:
                messages.append(
                    f"{rule} {label}: actual {actual:,}, expected {expected:,}"
                )
    return messages


def make_summary_text(
    validation_passed: bool,
    manifest_row: dict[str, Any],
    rule_rows: list[dict[str, Any]],
    deferred_rows: list[dict[str, Any]],
    distribution_rows: list[dict[str, Any]],
    extreme_rows: list[dict[str, Any]],
    period_rows: list[dict[str, Any]],
    expected_differences: list[str],
) -> str:
    total_duplicate_keys = sum(row["n_duplicate_keys"] for row in period_rows)
    total_formula_mismatches = sum(row["n_formula_mismatches"] for row in period_rows)
    total_formula_gt_1e_12 = sum(row["n_formula_diffs_gt_1e_12"] for row in period_rows)
    total_formula_gt_1e_10 = sum(row["n_formula_diffs_gt_1e_10"] for row in period_rows)
    max_formula_abs_diff = max(
        [row["max_formula_abs_diff"] for row in period_rows] or [0.0]
    )
    total_unavailable_nonnull = sum(
        row["n_unavailable_rows_with_nonnull_total_return"] for row in period_rows
    )
    total_available_null = sum(
        row["n_available_rows_with_null_total_return"] for row in period_rows
    )
    total_price_return_changed = sum(
        row["n_price_return_changed"] for row in period_rows
    )
    total_coupon_changed = sum(
        row["n_coupon_cash_flow_candidate_changed"] for row in period_rows
    )
    accidental_excess = any(
        row["accidental_excess_return_column_present"] for row in period_rows
    )
    accidental_rf = any(
        row["accidental_risk_free_return_column_present"] for row in period_rows
    )
    accidental_scaled = any(
        row["accidental_scaled_return_column_present"] for row in period_rows
    )
    median_w5_dist = [
        row
        for row in distribution_rows
        if row["rule_id"] == "median_w5"
        and row["subset"] == "all_total_return_available"
    ]
    median_w5_n = sum(row["n"] for row in median_w5_dist)
    median_w5_min = min((row["min"] for row in median_w5_dist), default="")
    median_w5_max = max((row["max"] for row in median_w5_dist), default="")
    most_extreme_months = sorted(
        extreme_rows,
        key=lambda row: row["n_total_return_extreme"],
        reverse=True,
    )[:10]

    lines = [
        "Monthly total-return candidate validation summary",
        "",
        f"Validation passed: {validation_passed}",
        f"Total months: {manifest_row['n_unique_year_months']}",
        f"Total rows: {manifest_row['parquet_total_rows']:,}",
        "",
        "Rows by rule:",
    ]
    for row in rule_rows:
        lines.append(
            "  "
            + f"{row['rule_id']}: rows={row['n_rows']:,}, "
            + f"pair_ready={row['n_pair_return_ready_rows']:,}, "
            + f"coupon_available={row['n_coupon_cash_flow_available']:,}, "
            + f"total_available={row['n_total_return_available']:,}, "
            + f"deferred={row['n_total_return_deferred']:,}, "
            + f"extreme={row['n_total_return_extreme']:,}"
        )
    lines.extend(
        [
            "",
            "Validation checks:",
            f"  duplicate keys: {total_duplicate_keys:,}",
            f"  formula mismatches under approved tolerance: {total_formula_mismatches:,}",
            f"  formula diffs > 1e-12: {total_formula_gt_1e_12:,}",
            f"  formula diffs > 1e-10: {total_formula_gt_1e_10:,}",
            f"  max formula abs diff: {max_formula_abs_diff}",
            f"  unavailable rows with non-null total_return: {total_unavailable_nonnull:,}",
            f"  available rows with null total_return: {total_available_null:,}",
            f"  price_return changed count: {total_price_return_changed:,}",
            f"  coupon_cash_flow_candidate changed count: {total_coupon_changed:,}",
            f"  accidental excess_return column: {accidental_excess}",
            f"  accidental risk_free_return column: {accidental_rf}",
            f"  accidental scaled_return column: {accidental_scaled}",
            "",
            "Total-return distribution summary:",
            (
                "  median_w5 all available: "
                + f"n={median_w5_n:,}, "
                + f"min={median_w5_min}, "
                + f"max={median_w5_max}"
            ),
            "",
            "Most extreme month/rule rows:",
        ]
    )
    for row in most_extreme_months:
        lines.append(
            "  "
            + f"{row['year_month']} {row['rule_id']}: "
            + f"{row['n_total_return_extreme']:,} extreme total-return candidates"
        )
    lines.extend(["", "Deferred reason totals:"])
    for row in deferred_rows:
        lines.append(
            f"  {row['rule_id']} / {row['total_return_deferred_reason']}: "
            f"{row['n_rows']:,}"
        )
    if expected_differences:
        lines.extend(["", "Expected count differences:"])
        lines.extend(f"  {message}" for message in expected_differences)
    else:
        lines.extend(["", "Expected count checks: all matched."])
    lines.extend(
        [
            "",
            "Recommendation:",
            (
                "  Proceed to read-only excess-return input design only after "
                "approving this validation. The total-return candidate layer is "
                "mechanically consistent with coupon cash-flow candidates, but it "
                "still carries all price, staleness, coupon, 144A, grade, and rule "
                "diagnostic flags and remains a candidate layer."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(f"Total-return manifest not found: {args.manifest}")
    if not args.coupon_cash_flow_manifest.exists():
        raise FileNotFoundError(
            f"Coupon cash-flow manifest not found: {args.coupon_cash_flow_manifest}"
        )

    months = target_months(args)
    expected_keys = {(target.year, target.month) for target in months}
    total_manifest = read_total_return_manifest(args.manifest)
    coupon_manifest = read_coupon_cash_flow_manifest(args.coupon_cash_flow_manifest)
    total_manifest_by_month = manifest_lookup(total_manifest)
    coupon_manifest_by_month = manifest_lookup(coupon_manifest)

    total_return_paths: list[Path] = []
    coupon_cash_flow_paths: list[Path] = []
    readable_by_month: dict[tuple[int, int], bool] = {}
    for target in months:
        total_row = total_manifest_by_month.get((target.year, target.month))
        coupon_row = coupon_manifest_by_month.get((target.year, target.month))
        total_path = (
            Path(total_row["output_path"])
            if total_row and total_row.get("output_path")
            else default_total_return_path(args.manifest, target)
        )
        coupon_path = (
            Path(coupon_row["output_path"])
            if coupon_row and coupon_row.get("output_path")
            else default_coupon_cash_flow_path(args.coupon_cash_flow_manifest, target)
        )
        readable = check_file_readable(total_path)
        readable_by_month[(target.year, target.month)] = readable
        if readable:
            total_return_paths.append(total_path)
        if coupon_path.exists() and check_file_readable(coupon_path):
            coupon_cash_flow_paths.append(coupon_path)

    if not total_return_paths:
        raise ValueError("No readable total-return candidate files found")
    if not coupon_cash_flow_paths:
        raise ValueError("No readable coupon cash-flow candidate files found")

    con = duckdb.connect()
    configure_duckdb(con, args)
    total_columns = total_return_columns(con, total_return_paths[0])
    create_all_tables(con, total_return_paths, coupon_cash_flow_paths)

    period_raw = period_stats(con)
    period_rows = build_period_validation_rows(
        period_raw, total_manifest_by_month, readable_by_month, total_columns
    )
    year_rows = totals_by_year(con)
    rule_rows = rule_totals(con)
    distribution_rows = distribution_full(con)
    extreme_month_rows = extreme_by_month(con)
    comparison_rows = total_vs_price_comparison(con)
    deferred_reason_rows = deferred_reason_full(con)
    deferred_month_rows = deferred_by_month(con)
    sample_rows = outlier_sample(con, args.outlier_sample_size)

    parquet_total_rows = fetch_one_dict(
        con, "SELECT count(*)::BIGINT AS n_rows FROM all_total_returns"
    )["n_rows"]
    manifest_row = manifest_validation_row(
        total_manifest,
        coupon_manifest,
        expected_keys,
        sum(1 for readable in readable_by_month.values() if readable),
        parquet_total_rows,
    )
    expected_differences = expected_count_differences(manifest_row, rule_rows)

    total_duplicate_keys = sum(row["n_duplicate_keys"] for row in period_rows)
    total_price_return_changed = sum(
        row["n_price_return_changed"] for row in period_rows
    )
    total_coupon_changed = sum(
        row["n_coupon_cash_flow_candidate_changed"] for row in period_rows
    )
    total_formula_mismatches = sum(
        row["n_formula_mismatches"] for row in period_rows
    )
    total_unavailable_nonnull = sum(
        row["n_unavailable_rows_with_nonnull_total_return"] for row in period_rows
    )
    total_available_null = sum(
        row["n_available_rows_with_null_total_return"] for row in period_rows
    )
    accidental_forbidden = any(column in total_columns for column in FORBIDDEN_OUTPUT_COLUMNS)
    validation_passed = (
        manifest_row["n_expected_months"] == EXPECTED_MONTHS
        and manifest_row["n_unique_year_months"] >= EXPECTED_MONTHS
        and manifest_row["n_missing_months"] == 0
        and manifest_row["n_duplicate_year_months"] == 0
        and manifest_row["n_output_files_readable"] == EXPECTED_MONTHS
        and manifest_row["rows_match_manifest_flag"]
        and manifest_row["rows_match_coupon_cash_flow_candidates_flag"]
        and total_duplicate_keys == 0
        and total_price_return_changed == 0
        and total_coupon_changed == 0
        and total_formula_mismatches == 0
        and total_unavailable_nonnull == 0
        and total_available_null == 0
        and not accidental_forbidden
        and not expected_differences
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_dict_report(
        args.output_dir / "total_return_manifest_validation.csv",
        [manifest_row],
        [
            "n_manifest_rows",
            "n_unique_year_months",
            "n_duplicate_year_months",
            "n_expected_months",
            "n_missing_months",
            "n_unexpected_months",
            "n_success",
            "n_skipped_exists",
            "n_failed",
            "n_output_files_readable",
            "manifest_total_rows",
            "parquet_total_rows",
            "coupon_cash_flow_total_rows",
            "rows_match_manifest_flag",
            "rows_match_coupon_cash_flow_candidates_flag",
        ],
    )
    write_dict_report(
        args.output_dir / "total_return_period_validation.csv",
        period_rows,
        [
            "year_month",
            "rule_id",
            "manifest_status",
            "file_path",
            "file_exists",
            "file_readable",
            "manifest_rows",
            "parquet_rows",
            "coupon_cash_flow_rows",
            "rows_match_manifest",
            "rows_match_coupon_cash_flow_candidates",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_pair_return_ready_rows",
            "n_coupon_cash_flow_available",
            "n_total_return_available",
            "n_total_return_deferred",
            "n_total_return_candidate_nonnull",
            "n_coupon_available_but_pair_not_ready",
            "n_pair_ready_but_coupon_unavailable",
            "n_duplicate_keys",
            "n_price_return_changed",
            "n_coupon_cash_flow_candidate_changed",
            "n_formula_mismatches",
            "n_formula_mismatches_approved_tolerance",
            "n_formula_diffs_gt_1e_12",
            "n_formula_diffs_gt_1e_10",
            "max_formula_abs_diff",
            "n_unavailable_rows_with_nonnull_total_return",
            "n_available_rows_with_null_total_return",
            "accidental_excess_return_column_present",
            "accidental_risk_free_return_column_present",
            "accidental_scaled_return_column_present",
        ],
    )
    write_dict_report(
        args.output_dir / "total_return_totals_by_year.csv",
        year_rows,
        [
            "year",
            "rule_id",
            "n_rows",
            "n_pair_return_ready_rows",
            "n_coupon_cash_flow_available",
            "n_total_return_available",
            "n_total_return_deferred",
            "n_total_return_candidate_nonnull",
            "n_total_return_extreme",
            "n_price_return_extreme",
            "n_total_extreme_but_price_not_extreme",
            "n_price_extreme_but_total_not_extreme",
            "n_formula_mismatches",
            "n_formula_diffs_gt_1e_12",
            "n_formula_diffs_gt_1e_10",
            "max_formula_abs_diff",
        ],
    )
    write_dict_report(
        args.output_dir / "total_return_rule_totals.csv",
        rule_rows,
        [
            "rule_id",
            "n_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_pair_return_ready_rows",
            "n_coupon_cash_flow_available",
            "n_total_return_available",
            "total_return_available_share",
            "n_total_return_deferred",
            "n_total_return_candidate_nonnull",
            "n_coupon_available_but_pair_not_ready",
            "n_pair_ready_but_coupon_unavailable",
            "n_total_return_extreme",
            "n_price_return_extreme",
            "n_total_extreme_but_price_not_extreme",
            "n_price_extreme_but_total_not_extreme",
        ],
    )
    write_dict_report(
        args.output_dir / "total_return_distribution_full.csv",
        distribution_rows,
        [
            "year",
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
        args.output_dir / "total_return_extreme_by_month.csv",
        extreme_month_rows,
        [
            "year_month",
            "rule_id",
            "n_total_return_available",
            "n_total_return_extreme",
            "n_total_return_lt_neg_50",
            "n_total_return_gt_50",
            "n_total_return_gt_100",
            "n_total_return_gt_500",
            "n_price_return_extreme",
            "n_total_extreme_but_price_not_extreme",
            "n_price_extreme_but_total_not_extreme",
            "share_total_return_extreme",
        ],
    )
    write_dict_report(
        args.output_dir / "total_vs_price_return_comparison_full.csv",
        comparison_rows,
        [
            "year",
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
        args.output_dir / "total_return_deferred_reason_full.csv",
        deferred_reason_rows,
        [
            "rule_id",
            "total_return_deferred_reason",
            "n_rows",
            "share_of_rule_rows",
        ],
    )
    write_dict_report(
        args.output_dir / "total_return_deferred_by_month.csv",
        deferred_month_rows,
        [
            "year_month",
            "rule_id",
            "n_rows",
            "n_total_return_deferred",
            "deferred_share",
            *[f"n_{reason}" for reason in DEFERRED_REASONS],
        ],
    )
    write_dict_report(
        args.output_dir / "total_return_outlier_sample_full.csv",
        sample_rows,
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
            "total_return_available_flag",
            "total_return_deferred_reason",
            "coupon_feasibility_category",
            "begin_cpn_rt",
            "end_cpn_rt",
            "begin_cpn_type_cd",
            "end_cpn_type_cd",
            "pair_return_ready_flag",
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
            "formula_abs_diff",
            "formula_diff_gt_1e_12",
            "formula_diff_gt_1e_10",
        ],
    )
    summary_text = make_summary_text(
        validation_passed,
        manifest_row,
        rule_rows,
        deferred_reason_rows,
        distribution_rows,
        extreme_month_rows,
        period_rows,
        expected_differences,
    )
    write_text_report(
        args.output_dir / "total_return_validation_summary.txt", summary_text
    )

    print("")
    print("Monthly total-return candidate validation")
    print(f"  validation passed: {validation_passed}")
    print(f"  months: {manifest_row['n_unique_year_months']:,}")
    print(f"  rows: {manifest_row['parquet_total_rows']:,}")
    print(
        "  available/deferred: "
        f"{sum(row['n_total_return_available'] for row in rule_rows):,} / "
        f"{sum(row['n_total_return_deferred'] for row in rule_rows):,}"
    )
    print(f"  duplicate keys: {total_duplicate_keys:,}")
    print(f"  formula mismatches under approved tolerance: {total_formula_mismatches:,}")
    print(
        "  strict formula diffs: "
        f">1e-12={sum(row['n_formula_diffs_gt_1e_12'] for row in period_rows):,}, "
        f">1e-10={sum(row['n_formula_diffs_gt_1e_10'] for row in period_rows):,}"
    )
    print(f"  price_return changed: {total_price_return_changed:,}")
    print(f"  coupon cash-flow changed: {total_coupon_changed:,}")
    print(f"  accidental forbidden return columns: {accidental_forbidden}")
    if expected_differences:
        print("  expected count differences:")
        for message in expected_differences:
            print(f"    {message}")
    print(f"  output folder: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
