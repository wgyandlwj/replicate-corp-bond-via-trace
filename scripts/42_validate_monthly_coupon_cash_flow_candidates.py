#!/usr/bin/env python3
"""Validate full monthly TRACE coupon cash-flow candidates.

This script is read-only with respect to coupon cash-flow candidate parquet
files. It does not construct total returns, excess returns, risk-free
adjustments, price caps, row filters, 144A exclusions, grade filters, or a
final canonical endpoint rule.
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
EXPECTED_TOTAL_AVAILABLE_ROWS = 6_428_322
EXPECTED_TOTAL_DEFERRED_ROWS = 946_576
EXPECTED_RULE_ROWS = {
    "last_w5": 1_738_185,
    "median_w5": 1_738_185,
    "vwap_w5": 1_738_185,
    "median_w10": 2_160_343,
}
EXPECTED_RULE_READY_ROWS = {
    "last_w5": 1_675_419,
    "median_w5": 1_675_419,
    "vwap_w5": 1_675_419,
    "median_w10": 2_071_239,
}
EXPECTED_DEFERRED_REASONS = {
    "floating_or_variable_defer": 498_374,
    "missing_or_unknown_coupon_type": 279_901,
    "changed_coupon_rate": 146_783,
    "fixed_special_defer": 8_626,
    "strip_or_other_defer": 7_779,
    "changed_coupon_type": 4_231,
    "suspicious_coupon_rate": 882,
}
EXPECTED_ZERO_COUPON_NONZERO_RATE = 1
RULE_ORDER_SQL = (
    "CASE rule_id "
    "WHEN 'last_w5' THEN 1 "
    "WHEN 'median_w5' THEN 2 "
    "WHEN 'vwap_w5' THEN 3 "
    "WHEN 'median_w10' THEN 4 "
    "ELSE 99 END"
)
COUPON_RULE_ORDER_SQL = (
    "CASE c.rule_id "
    "WHEN 'last_w5' THEN 1 "
    "WHEN 'median_w5' THEN 2 "
    "WHEN 'vwap_w5' THEN 3 "
    "WHEN 'median_w10' THEN 4 "
    "ELSE 99 END"
)
PAIR_RULE_ORDER_SQL = (
    "CASE p.rule_id "
    "WHEN 'last_w5' THEN 1 "
    "WHEN 'median_w5' THEN 2 "
    "WHEN 'vwap_w5' THEN 3 "
    "WHEN 'median_w10' THEN 4 "
    "ELSE 99 END"
)
DEFERRED_REASONS = [
    "floating_or_variable_defer",
    "missing_or_unknown_coupon_type",
    "changed_coupon_rate",
    "fixed_special_defer",
    "strip_or_other_defer",
    "changed_coupon_type",
    "suspicious_coupon_rate",
]
FORBIDDEN_OUTPUT_COLUMNS = [
    "total_return",
    "excess_return",
    "risk_free_return",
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
        description="Validate full monthly TRACE coupon cash-flow candidates."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/coupon_cash_flow_candidates/"
            "_monthly_coupon_cash_flow_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--price-return-manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/price_return_candidates/"
            "_monthly_price_return_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--coupon-type-mapping",
        type=Path,
        default=Path("references/trace_coupon_type_mapping_finra_ca_v5_0.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "data/audit/phase2/coupon_cash_flow_candidates_full_validation"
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
        default=Path("/tmp/trace_phase2_coupon_cash_flow_validation_duckdb"),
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


def default_coupon_path(manifest_path: Path, target: MonthTarget) -> Path:
    root = manifest_path.parent
    return (
        root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"trace_monthly_coupon_cash_flow_candidates_{target.year:04d}_{target.month:02d}.parquet"
    )


def default_price_return_path(manifest_path: Path, target: MonthTarget) -> Path:
    root = manifest_path.parent
    return (
        root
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


def read_coupon_manifest(path: Path) -> list[dict[str, Any]]:
    return read_manifest(
        path,
        [
            "n_rows_total",
            "n_pair_return_ready_rows",
            "n_coupon_cash_flow_available",
            "n_coupon_cash_flow_deferred",
            "n_stable_fxpv_plain_fixed",
            "n_stable_fxzc_zero_coupon",
            "n_fixed_special_defer",
            "n_floating_or_variable_defer",
            "n_strip_or_other_defer",
            "n_missing_or_unknown_coupon_type",
            "n_changed_coupon_type",
            "n_changed_coupon_rate",
            "n_suspicious_coupon_rate",
            "n_zero_coupon_nonzero_rate_flag",
            "n_duplicate_keys",
            "n_price_return_changed",
        ],
    )


def read_price_return_manifest(path: Path) -> list[dict[str, Any]]:
    return read_manifest(
        path,
        [
            "n_price_return_rows_total",
            "n_pair_return_ready_rows_total",
            "n_rules",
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


def create_all_tables(
    con: duckdb.DuckDBPyConnection,
    coupon_paths: list[Path],
    price_return_paths: list[Path],
) -> None:
    con.execute("DROP TABLE IF EXISTS all_coupons")
    con.execute("DROP TABLE IF EXISTS all_price_returns")
    con.execute(
        f"""
        CREATE TEMP TABLE all_coupons AS
        SELECT *
        FROM {parquet_source(coupon_paths)}
        """
    )
    con.execute(
        f"""
        CREATE TEMP TABLE all_price_returns AS
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            rule_id,
            price_return
        FROM {parquet_source(price_return_paths)}
        """
    )


def all_coupon_columns(con: duckdb.DuckDBPyConnection) -> list[str]:
    return [row[1] for row in con.execute("PRAGMA table_info(all_coupons)").fetchall()]


def period_stats(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    reason_sums = ",\n            ".join(
        f"""sum(CASE WHEN coupon_feasibility_category = {qstr(reason)}
                THEN 1 ELSE 0 END)::BIGINT AS n_{reason}"""
        for reason in DEFERRED_REASONS
    )
    return fetch_dicts(
        con,
        f"""
        WITH duplicate_counts AS (
            SELECT year_month, rule_id, count(*)::BIGINT AS n_duplicate_keys
            FROM (
                SELECT year_month, rule_id, cusip_id, bond_sym_id
                FROM all_coupons
                GROUP BY year_month, rule_id, cusip_id, bond_sym_id
                HAVING count(*) > 1
            )
            GROUP BY year_month, rule_id
        ),
        price_counts AS (
            SELECT year_month, rule_id, count(*)::BIGINT AS price_return_rows
            FROM all_price_returns
            GROUP BY year_month, rule_id
        ),
        changed_counts AS (
            SELECT
                c.year_month,
                c.rule_id,
                sum(CASE
                    WHEN c.price_return IS DISTINCT FROM p.price_return
                    THEN 1 ELSE 0 END)::BIGINT AS n_price_return_changed
            FROM all_coupons c
            LEFT JOIN all_price_returns p
              USING (cusip_id, bond_sym_id, year_month, rule_id)
            GROUP BY c.year_month, c.rule_id
        )
        SELECT
            c.year_month,
            c.rule_id,
            count(*)::BIGINT AS parquet_rows,
            coalesce(max(pc.price_return_rows), 0)::BIGINT AS price_return_rows,
            count(DISTINCT c.cusip_id)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT c.bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
            sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_pair_return_ready_rows,
            sum(CASE WHEN coalesce(coupon_cash_flow_available_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_coupon_cash_flow_available,
            sum(CASE WHEN coalesce(coupon_cash_flow_deferred_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_coupon_cash_flow_deferred,
            coalesce(max(d.n_duplicate_keys), 0)::BIGINT AS n_duplicate_keys,
            coalesce(max(cc.n_price_return_changed), 0)::BIGINT
                AS n_price_return_changed,
            sum(CASE WHEN coupon_feasibility_category = 'stable_fxpv_plain_fixed'
                THEN 1 ELSE 0 END)::BIGINT AS n_stable_fxpv_plain_fixed,
            sum(CASE WHEN coupon_feasibility_category = 'stable_fxzc_zero_coupon'
                THEN 1 ELSE 0 END)::BIGINT AS n_stable_fxzc_zero_coupon,
            {reason_sums},
            sum(CASE WHEN coalesce(zero_coupon_nonzero_rate_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_zero_coupon_nonzero_rate_flag
        FROM all_coupons c
        LEFT JOIN duplicate_counts d
          ON d.year_month = c.year_month
         AND d.rule_id = c.rule_id
        LEFT JOIN price_counts pc
          ON pc.year_month = c.year_month
         AND pc.rule_id = c.rule_id
        LEFT JOIN changed_counts cc
          ON cc.year_month = c.year_month
         AND cc.rule_id = c.rule_id
        GROUP BY c.year_month, c.rule_id
        ORDER BY c.year_month, {COUPON_RULE_ORDER_SQL}
        """
    )


def totals_by_year(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    reason_sums = ",\n            ".join(
        f"""sum(CASE WHEN coupon_feasibility_category = {qstr(reason)}
                THEN 1 ELSE 0 END)::BIGINT AS n_{reason}"""
        for reason in DEFERRED_REASONS
    )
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
            sum(CASE WHEN coalesce(coupon_cash_flow_deferred_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_coupon_cash_flow_deferred,
            {reason_sums},
            sum(CASE WHEN coalesce(zero_coupon_nonzero_rate_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_zero_coupon_nonzero_rate_flag
        FROM all_coupons
        GROUP BY 1, rule_id
        ORDER BY 1, {RULE_ORDER_SQL}
        """
    )


def rule_totals(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    reason_sums = ",\n            ".join(
        f"""sum(CASE WHEN coupon_feasibility_category = {qstr(reason)}
                THEN 1 ELSE 0 END)::BIGINT AS n_{reason}"""
        for reason in DEFERRED_REASONS
    )
    return fetch_dicts(
        con,
        f"""
        SELECT
            rule_id,
            count(*)::BIGINT AS n_rows,
            sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_pair_return_ready_rows,
            sum(CASE WHEN coalesce(coupon_cash_flow_available_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_coupon_cash_flow_available,
            sum(CASE WHEN coalesce(coupon_cash_flow_available_flag, false)
                THEN 1 ELSE 0 END)::DOUBLE / nullif(count(*), 0)
                AS coupon_cash_flow_available_share,
            sum(CASE WHEN coalesce(coupon_cash_flow_deferred_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_coupon_cash_flow_deferred,
            {reason_sums},
            sum(CASE WHEN coalesce(zero_coupon_nonzero_rate_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_zero_coupon_nonzero_rate_flag
        FROM all_coupons
        GROUP BY rule_id
        ORDER BY {RULE_ORDER_SQL}
        """
    )


def distribution_full(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    rows = fetch_dicts(
        con,
        f"""
        SELECT
            'year_rule' AS scope,
            substring(year_month, 1, 4) AS year,
            rule_id,
            count(coupon_cash_flow_candidate)::BIGINT AS n,
            min(coupon_cash_flow_candidate) AS min,
            quantile_cont(coupon_cash_flow_candidate, 0.01) AS p01,
            quantile_cont(coupon_cash_flow_candidate, 0.05) AS p05,
            quantile_cont(coupon_cash_flow_candidate, 0.50) AS median,
            quantile_cont(coupon_cash_flow_candidate, 0.95) AS p95,
            quantile_cont(coupon_cash_flow_candidate, 0.99) AS p99,
            max(coupon_cash_flow_candidate) AS max
        FROM all_coupons
        WHERE coupon_cash_flow_candidate IS NOT NULL
        GROUP BY 1, 2, rule_id
        ORDER BY 2, {RULE_ORDER_SQL}
        """
    )
    rows.extend(
        fetch_dicts(
            con,
            """
            SELECT
                'median_w5_overall' AS scope,
                'ALL' AS year,
                'median_w5' AS rule_id,
                count(coupon_cash_flow_candidate)::BIGINT AS n,
                min(coupon_cash_flow_candidate) AS min,
                quantile_cont(coupon_cash_flow_candidate, 0.01) AS p01,
                quantile_cont(coupon_cash_flow_candidate, 0.05) AS p05,
                quantile_cont(coupon_cash_flow_candidate, 0.50) AS median,
                quantile_cont(coupon_cash_flow_candidate, 0.95) AS p95,
                quantile_cont(coupon_cash_flow_candidate, 0.99) AS p99,
                max(coupon_cash_flow_candidate) AS max
            FROM all_coupons
            WHERE coupon_cash_flow_candidate IS NOT NULL
              AND rule_id = 'median_w5'
            """
        )
    )
    return rows


def deferred_reason_full(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        WITH rule_counts AS (
            SELECT rule_id, count(*)::DOUBLE AS n_rule_rows
            FROM all_coupons
            GROUP BY rule_id
        )
        SELECT
            c.rule_id,
            c.coupon_cash_flow_deferred_reason AS deferred_reason,
            count(*)::BIGINT AS n_rows,
            count(*)::DOUBLE / nullif(max(r.n_rule_rows), 0) AS share_of_rule_rows
        FROM all_coupons c
        JOIN rule_counts r
          ON r.rule_id = c.rule_id
        WHERE coalesce(c.coupon_cash_flow_deferred_flag, false)
        GROUP BY c.rule_id, c.coupon_cash_flow_deferred_reason
        ORDER BY {COUPON_RULE_ORDER_SQL}, n_rows DESC
        """
    )


def deferred_by_month(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    reason_sums = ",\n            ".join(
        f"""sum(CASE WHEN coupon_cash_flow_deferred_reason = {qstr(reason)}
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
            sum(CASE WHEN coalesce(coupon_cash_flow_deferred_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_coupon_cash_flow_deferred,
            sum(CASE WHEN coalesce(coupon_cash_flow_deferred_flag, false)
                THEN 1 ELSE 0 END)::DOUBLE / nullif(count(*), 0) AS deferred_share,
            {reason_sums}
        FROM all_coupons
        GROUP BY year_month, rule_id
        ORDER BY year_month, {RULE_ORDER_SQL}
        """
    )


def feasibility_by_coupon_type(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        WITH pair_counts AS (
            SELECT
                rule_id,
                coalesce(nullif(begin_cpn_type_cd, ''), '<blank>') AS begin_cpn_type_cd,
                coalesce(nullif(end_cpn_type_cd, ''), '<blank>') AS end_cpn_type_cd,
                count(*)::BIGINT AS n_rows,
                sum(CASE WHEN coalesce(coupon_cash_flow_available_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_coupon_cash_flow_available,
                sum(CASE WHEN coalesce(coupon_cash_flow_deferred_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_coupon_cash_flow_deferred
            FROM all_coupons
            GROUP BY 1, 2, 3
        ),
        reason_counts AS (
            SELECT
                rule_id,
                coalesce(nullif(begin_cpn_type_cd, ''), '<blank>') AS begin_cpn_type_cd,
                coalesce(nullif(end_cpn_type_cd, ''), '<blank>') AS end_cpn_type_cd,
                coupon_cash_flow_deferred_reason,
                count(*)::BIGINT AS reason_rows,
                row_number() OVER (
                    PARTITION BY rule_id,
                        coalesce(nullif(begin_cpn_type_cd, ''), '<blank>'),
                        coalesce(nullif(end_cpn_type_cd, ''), '<blank>')
                    ORDER BY count(*) DESC, coupon_cash_flow_deferred_reason
                ) AS rn
            FROM all_coupons
            WHERE coalesce(coupon_cash_flow_deferred_flag, false)
            GROUP BY 1, 2, 3, 4
        )
        SELECT
            p.rule_id,
            p.begin_cpn_type_cd,
            p.end_cpn_type_cd,
            p.n_rows,
            p.n_coupon_cash_flow_available,
            p.n_coupon_cash_flow_deferred,
            coalesce(r.coupon_cash_flow_deferred_reason, '') AS dominant_deferred_reason
        FROM pair_counts p
        LEFT JOIN reason_counts r
          ON r.rule_id = p.rule_id
         AND r.begin_cpn_type_cd = p.begin_cpn_type_cd
         AND r.end_cpn_type_cd = p.end_cpn_type_cd
         AND r.rn = 1
        ORDER BY {PAIR_RULE_ORDER_SQL}, p.n_rows DESC
        """
    )


def extreme_interaction(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            rule_id,
            coupon_feasibility_category,
            count(*)::BIGINT AS n_rows,
            sum(CASE WHEN abs(price_return) > 0.50
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_price_return_gt_50pct,
            sum(CASE WHEN abs(price_return) > 1.00
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_price_return_gt_100pct,
            sum(CASE WHEN coalesce(normal_10_200_abs_return_gt_50pct, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_normal_10_200_abs_price_return_gt_50pct,
            sum(CASE
                WHEN coalesce(either_endpoint_price_flagged_lt_1, false)
                  OR coalesce(either_endpoint_price_flagged_lt_10, false)
                  OR coalesce(either_endpoint_price_flagged_gt_200, false)
                  OR coalesce(either_endpoint_price_flagged_gt_500, false)
                  OR coalesce(either_endpoint_price_flagged_gt_1000, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged
        FROM all_coupons
        GROUP BY rule_id, coupon_feasibility_category
        ORDER BY {RULE_ORDER_SQL}, n_rows DESC
        """
    )


def outlier_sample(con: duckdb.DuckDBPyConnection, sample_size: int) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            rule_id,
            begin_cpn_rt,
            end_cpn_rt,
            begin_cpn_type_cd,
            end_cpn_type_cd,
            coupon_feasibility_category,
            coupon_cash_flow_candidate,
            coupon_cash_flow_available_flag,
            coupon_cash_flow_deferred_reason,
            price_return,
            pair_return_ready_flag
        FROM all_coupons
        WHERE coalesce(suspicious_coupon_rate_flag, false)
           OR coalesce(zero_coupon_nonzero_rate_flag, false)
           OR coupon_feasibility_category IN (
                'changed_coupon_type',
                'changed_coupon_rate',
                'missing_or_unknown_coupon_type',
                'fixed_special_defer',
                'floating_or_variable_defer',
                'strip_or_other_defer',
                'suspicious_coupon_rate',
                'other_defer'
           )
           OR coupon_cash_flow_candidate > 1.0
        ORDER BY
            coalesce(suspicious_coupon_rate_flag, false) DESC,
            coalesce(zero_coupon_nonzero_rate_flag, false) DESC,
            coupon_cash_flow_candidate DESC NULLS LAST,
            abs(price_return) DESC NULLS LAST,
            year_month,
            {RULE_ORDER_SQL}
        LIMIT {sample_size}
        """
    )


def manifest_validation_row(
    coupon_manifest: list[dict[str, Any]],
    price_manifest: list[dict[str, Any]],
    expected_keys: set[tuple[int, int]],
    readable_count: int,
    parquet_total_rows: int,
) -> dict[str, Any]:
    n_duplicate_year_months = duplicate_month_count(coupon_manifest)
    n_missing_months = len(missing_months(expected_keys, coupon_manifest))
    n_unexpected_months = len(unexpected_months(coupon_manifest, expected_keys))
    manifest_total_rows = sum(row["n_rows_total"] for row in coupon_manifest)
    price_return_total_rows = sum(
        row["n_price_return_rows_total"]
        for row in price_manifest
        if (row["year"], row["month"]) in expected_keys
    )
    return {
        "n_manifest_rows": len(coupon_manifest),
        "n_unique_year_months": len({(row["year"], row["month"]) for row in coupon_manifest}),
        "n_duplicate_year_months": n_duplicate_year_months,
        "n_expected_months": len(expected_keys),
        "n_missing_months": n_missing_months,
        "n_unexpected_months": n_unexpected_months,
        "n_success": sum(1 for row in coupon_manifest if row.get("status") == "success"),
        "n_skipped_exists": sum(
            1 for row in coupon_manifest if row.get("status") == "skipped_exists"
        ),
        "n_failed": sum(1 for row in coupon_manifest if row.get("status") == "failed"),
        "n_output_files_readable": readable_count,
        "manifest_total_rows": manifest_total_rows,
        "parquet_total_rows": parquet_total_rows,
        "price_return_total_rows": price_return_total_rows,
        "rows_match_manifest_flag": manifest_total_rows == parquet_total_rows,
        "rows_match_price_return_candidates_flag": (
            price_return_total_rows == parquet_total_rows
        ),
    }


def build_period_validation_rows(
    period_rows: list[dict[str, Any]],
    coupon_manifest_by_month: dict[tuple[int, int], dict[str, Any]],
    readable_by_month: dict[tuple[int, int], bool],
    columns: list[str],
) -> list[dict[str, Any]]:
    forbidden_present = {
        "total_return": "total_return" in columns,
        "excess_return": "excess_return" in columns,
        "risk_free_return": "risk_free_return" in columns,
    }
    output_rows: list[dict[str, Any]] = []
    for row in period_rows:
        year = int(str(row["year_month"])[:4])
        month = int(str(row["year_month"])[5:7])
        manifest_row = coupon_manifest_by_month.get((year, month))
        file_path = (
            manifest_row.get("output_path", "")
            if manifest_row is not None
            else ""
        )
        output = {
            "year_month": row["year_month"],
            "rule_id": row["rule_id"],
            "manifest_status": manifest_row.get("status", "") if manifest_row else "",
            "file_path": file_path,
            "file_exists": Path(file_path).exists() if file_path else False,
            "file_readable": readable_by_month.get((year, month), False),
            "manifest_rows": "",
            "parquet_rows": row["parquet_rows"],
            "price_return_rows": row["price_return_rows"],
            "rows_match_manifest": "",
            "rows_match_price_return_candidates": (
                row["parquet_rows"] == row["price_return_rows"]
            ),
            "n_unique_cusip_id": row["n_unique_cusip_id"],
            "n_unique_bond_sym_id": row["n_unique_bond_sym_id"],
            "n_pair_return_ready_rows": row["n_pair_return_ready_rows"],
            "n_coupon_cash_flow_available": row["n_coupon_cash_flow_available"],
            "n_coupon_cash_flow_deferred": row["n_coupon_cash_flow_deferred"],
            "n_duplicate_keys": row["n_duplicate_keys"],
            "n_price_return_changed": row["n_price_return_changed"],
            "accidental_total_return_column_present": forbidden_present["total_return"],
            "accidental_excess_return_column_present": forbidden_present["excess_return"],
            "accidental_risk_free_return_column_present": forbidden_present[
                "risk_free_return"
            ],
            "n_stable_fxpv_plain_fixed": row["n_stable_fxpv_plain_fixed"],
            "n_stable_fxzc_zero_coupon": row["n_stable_fxzc_zero_coupon"],
            "n_fixed_special_defer": row["n_fixed_special_defer"],
            "n_floating_or_variable_defer": row["n_floating_or_variable_defer"],
            "n_strip_or_other_defer": row["n_strip_or_other_defer"],
            "n_missing_or_unknown_coupon_type": row[
                "n_missing_or_unknown_coupon_type"
            ],
            "n_changed_coupon_type": row["n_changed_coupon_type"],
            "n_changed_coupon_rate": row["n_changed_coupon_rate"],
            "n_suspicious_coupon_rate": row["n_suspicious_coupon_rate"],
            "n_zero_coupon_nonzero_rate_flag": row[
                "n_zero_coupon_nonzero_rate_flag"
            ],
        }
        output_rows.append(output)
    return output_rows


def expected_count_differences(
    manifest_row: dict[str, Any],
    rule_rows: list[dict[str, Any]],
    deferred_rows: list[dict[str, Any]],
) -> list[str]:
    messages: list[str] = []
    checks = {
        "total rows": (manifest_row["parquet_total_rows"], EXPECTED_TOTAL_ROWS),
        "coupon cash-flow available rows": (
            sum(row["n_coupon_cash_flow_available"] for row in rule_rows),
            EXPECTED_TOTAL_AVAILABLE_ROWS,
        ),
        "deferred rows": (
            sum(row["n_coupon_cash_flow_deferred"] for row in rule_rows),
            EXPECTED_TOTAL_DEFERRED_ROWS,
        ),
        "zero_coupon_nonzero_rate_flag": (
            sum(row["n_zero_coupon_nonzero_rate_flag"] for row in rule_rows),
            EXPECTED_ZERO_COUPON_NONZERO_RATE,
        ),
    }
    for label, (actual, expected) in checks.items():
        if actual != expected:
            messages.append(f"{label}: actual {actual:,}, expected {expected:,}")

    by_rule = {row["rule_id"]: row for row in rule_rows}
    for rule, expected in EXPECTED_RULE_ROWS.items():
        actual = by_rule.get(rule, {}).get("n_rows", 0)
        if actual != expected:
            messages.append(f"{rule} rows: actual {actual:,}, expected {expected:,}")
    for rule, expected in EXPECTED_RULE_READY_ROWS.items():
        actual = by_rule.get(rule, {}).get("n_pair_return_ready_rows", 0)
        if actual != expected:
            messages.append(
                f"{rule} pair-ready rows: actual {actual:,}, expected {expected:,}"
            )

    reason_totals: dict[str, int] = {}
    for row in deferred_rows:
        reason = row["deferred_reason"]
        if reason in EXPECTED_DEFERRED_REASONS:
            reason_totals[reason] = reason_totals.get(reason, 0) + row["n_rows"]
    for reason, expected in EXPECTED_DEFERRED_REASONS.items():
        actual = reason_totals.get(reason, 0)
        if actual != expected:
            messages.append(f"{reason}: actual {actual:,}, expected {expected:,}")
    return messages


def make_summary_text(
    validation_passed: bool,
    manifest_row: dict[str, Any],
    rule_rows: list[dict[str, Any]],
    deferred_rows: list[dict[str, Any]],
    distribution_rows: list[dict[str, Any]],
    period_rows: list[dict[str, Any]],
    expected_differences: list[str],
) -> str:
    total_duplicate_keys = sum(row["n_duplicate_keys"] for row in period_rows)
    total_price_return_changed = sum(row["n_price_return_changed"] for row in period_rows)
    accidental_total = any(
        row["accidental_total_return_column_present"] for row in period_rows
    )
    accidental_excess = any(
        row["accidental_excess_return_column_present"] for row in period_rows
    )
    accidental_rf = any(
        row["accidental_risk_free_return_column_present"] for row in period_rows
    )
    dist_all = next(
        (
            row
            for row in distribution_rows
            if row["scope"] == "median_w5_overall" and row["rule_id"] == "median_w5"
        ),
        {},
    )

    lines = [
        "Monthly coupon cash-flow candidate validation summary",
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
            + f"available={row['n_coupon_cash_flow_available']:,}, "
            + f"deferred={row['n_coupon_cash_flow_deferred']:,}"
        )
    lines.extend(["", "Deferred reason totals:"])
    for row in deferred_rows:
        lines.append(f"  {row['deferred_reason']}: {row['n_rows']:,}")
    lines.extend(
        [
            "",
            "Validation checks:",
            f"  duplicate keys: {total_duplicate_keys:,}",
            f"  price_return changed count: {total_price_return_changed:,}",
            f"  accidental total_return column: {accidental_total}",
            f"  accidental excess_return column: {accidental_excess}",
            f"  accidental risk_free_return column: {accidental_rf}",
            "",
            "Coupon cash-flow distribution summary:",
            (
                "  median_w5 overall: "
                + f"n={dist_all.get('n', ''):,}, "
                + f"min={dist_all.get('min', '')}, "
                + f"median={dist_all.get('median', '')}, "
                + f"p95={dist_all.get('p95', '')}, "
                + f"p99={dist_all.get('p99', '')}, "
                + f"max={dist_all.get('max', '')}"
                if dist_all
                else "  median_w5 overall: unavailable"
            ),
        ]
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
                "  Proceed to total-return candidate design only after approving this "
                "validation. The coupon cash-flow layer is mechanically consistent "
                "with price-return candidates, but coupon cash flows remain first-pass "
                "approximations and should stay flagged in total-return pilots."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(f"Coupon cash-flow manifest not found: {args.manifest}")
    if not args.price_return_manifest.exists():
        raise FileNotFoundError(
            f"Price-return manifest not found: {args.price_return_manifest}"
        )
    if not args.coupon_type_mapping.exists():
        raise FileNotFoundError(
            f"Coupon type mapping not found: {args.coupon_type_mapping}"
        )

    months = target_months(args)
    expected_keys = {(target.year, target.month) for target in months}
    coupon_manifest = read_coupon_manifest(args.manifest)
    price_manifest = read_price_return_manifest(args.price_return_manifest)
    coupon_manifest_by_month = manifest_lookup(coupon_manifest)
    price_manifest_by_month = manifest_lookup(price_manifest)

    coupon_paths: list[Path] = []
    price_return_paths: list[Path] = []
    readable_by_month: dict[tuple[int, int], bool] = {}
    for target in months:
        coupon_row = coupon_manifest_by_month.get((target.year, target.month))
        price_row = price_manifest_by_month.get((target.year, target.month))
        coupon_path = (
            Path(coupon_row["output_path"])
            if coupon_row and coupon_row.get("output_path")
            else default_coupon_path(args.manifest, target)
        )
        price_path = (
            Path(price_row["output_path"])
            if price_row and price_row.get("output_path")
            else default_price_return_path(args.price_return_manifest, target)
        )
        readable = check_file_readable(coupon_path)
        readable_by_month[(target.year, target.month)] = readable
        if readable:
            coupon_paths.append(coupon_path)
        if price_path.exists() and check_file_readable(price_path):
            price_return_paths.append(price_path)

    con = duckdb.connect()
    configure_duckdb(con, args)
    create_all_tables(con, coupon_paths, price_return_paths)
    coupon_columns = all_coupon_columns(con)

    period_raw = period_stats(con)
    period_rows = build_period_validation_rows(
        period_raw, coupon_manifest_by_month, readable_by_month, coupon_columns
    )
    year_rows = totals_by_year(con)
    rule_rows = rule_totals(con)
    distribution_rows = distribution_full(con)
    deferred_reason_rows = deferred_reason_full(con)
    deferred_month_rows = deferred_by_month(con)
    coupon_type_rows = feasibility_by_coupon_type(con)
    extreme_rows = extreme_interaction(con)
    sample_rows = outlier_sample(con, args.outlier_sample_size)

    parquet_total_rows = fetch_one_dict(
        con, "SELECT count(*)::BIGINT AS n_rows FROM all_coupons"
    )["n_rows"]
    manifest_row = manifest_validation_row(
        coupon_manifest,
        price_manifest,
        expected_keys,
        sum(1 for readable in readable_by_month.values() if readable),
        parquet_total_rows,
    )

    expected_differences = expected_count_differences(
        manifest_row, rule_rows, deferred_reason_rows
    )

    total_duplicate_keys = sum(row["n_duplicate_keys"] for row in period_rows)
    total_price_return_changed = sum(row["n_price_return_changed"] for row in period_rows)
    accidental_forbidden = any(
        column in coupon_columns for column in FORBIDDEN_OUTPUT_COLUMNS
    )
    validation_passed = (
        manifest_row["n_expected_months"] == EXPECTED_MONTHS
        and manifest_row["n_unique_year_months"] >= EXPECTED_MONTHS
        and manifest_row["n_missing_months"] == 0
        and manifest_row["n_duplicate_year_months"] == 0
        and manifest_row["n_output_files_readable"] == EXPECTED_MONTHS
        and manifest_row["rows_match_manifest_flag"]
        and manifest_row["rows_match_price_return_candidates_flag"]
        and total_duplicate_keys == 0
        and total_price_return_changed == 0
        and not accidental_forbidden
        and not expected_differences
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_dict_report(
        args.output_dir / "coupon_cash_flow_manifest_validation.csv",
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
            "price_return_total_rows",
            "rows_match_manifest_flag",
            "rows_match_price_return_candidates_flag",
        ],
    )
    write_dict_report(
        args.output_dir / "coupon_cash_flow_period_validation.csv",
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
            "price_return_rows",
            "rows_match_manifest",
            "rows_match_price_return_candidates",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_pair_return_ready_rows",
            "n_coupon_cash_flow_available",
            "n_coupon_cash_flow_deferred",
            "n_duplicate_keys",
            "n_price_return_changed",
            "accidental_total_return_column_present",
            "accidental_excess_return_column_present",
            "accidental_risk_free_return_column_present",
            "n_stable_fxpv_plain_fixed",
            "n_stable_fxzc_zero_coupon",
            "n_fixed_special_defer",
            "n_floating_or_variable_defer",
            "n_strip_or_other_defer",
            "n_missing_or_unknown_coupon_type",
            "n_changed_coupon_type",
            "n_changed_coupon_rate",
            "n_suspicious_coupon_rate",
            "n_zero_coupon_nonzero_rate_flag",
        ],
    )
    year_columns = [
        "year",
        "rule_id",
        "n_rows",
        "n_pair_return_ready_rows",
        "n_coupon_cash_flow_available",
        "n_coupon_cash_flow_deferred",
        *[f"n_{reason}" for reason in DEFERRED_REASONS],
        "n_zero_coupon_nonzero_rate_flag",
    ]
    write_dict_report(
        args.output_dir / "coupon_cash_flow_totals_by_year.csv",
        year_rows,
        year_columns,
    )
    rule_columns = [
        "rule_id",
        "n_rows",
        "n_pair_return_ready_rows",
        "n_coupon_cash_flow_available",
        "coupon_cash_flow_available_share",
        "n_coupon_cash_flow_deferred",
        *[f"n_{reason}" for reason in DEFERRED_REASONS],
        "n_zero_coupon_nonzero_rate_flag",
    ]
    write_dict_report(
        args.output_dir / "coupon_cash_flow_rule_totals.csv",
        rule_rows,
        rule_columns,
    )
    write_dict_report(
        args.output_dir / "coupon_cash_flow_distribution_full.csv",
        distribution_rows,
        [
            "scope",
            "year",
            "rule_id",
            "n",
            "min",
            "p01",
            "p05",
            "median",
            "p95",
            "p99",
            "max",
        ],
    )
    write_dict_report(
        args.output_dir / "coupon_cash_flow_deferred_reason_full.csv",
        deferred_reason_rows,
        ["rule_id", "deferred_reason", "n_rows", "share_of_rule_rows"],
    )
    write_dict_report(
        args.output_dir / "coupon_cash_flow_deferred_by_month.csv",
        deferred_month_rows,
        [
            "year_month",
            "rule_id",
            "n_rows",
            "n_coupon_cash_flow_deferred",
            "deferred_share",
            *[f"n_{reason}" for reason in DEFERRED_REASONS],
        ],
    )
    write_dict_report(
        args.output_dir / "coupon_cash_flow_feasibility_by_coupon_type.csv",
        coupon_type_rows,
        [
            "rule_id",
            "begin_cpn_type_cd",
            "end_cpn_type_cd",
            "n_rows",
            "n_coupon_cash_flow_available",
            "n_coupon_cash_flow_deferred",
            "dominant_deferred_reason",
        ],
    )
    write_dict_report(
        args.output_dir / "coupon_cash_flow_extreme_price_return_interaction_full.csv",
        extreme_rows,
        [
            "rule_id",
            "coupon_feasibility_category",
            "n_rows",
            "n_abs_price_return_gt_50pct",
            "n_abs_price_return_gt_100pct",
            "n_normal_10_200_abs_price_return_gt_50pct",
            "n_endpoint_price_flagged",
        ],
    )
    write_dict_report(
        args.output_dir / "coupon_cash_flow_outlier_sample_full.csv",
        sample_rows,
        [
            "cusip_id",
            "bond_sym_id",
            "year_month",
            "rule_id",
            "begin_cpn_rt",
            "end_cpn_rt",
            "begin_cpn_type_cd",
            "end_cpn_type_cd",
            "coupon_feasibility_category",
            "coupon_cash_flow_candidate",
            "coupon_cash_flow_available_flag",
            "coupon_cash_flow_deferred_reason",
            "price_return",
            "pair_return_ready_flag",
        ],
    )
    summary_text = make_summary_text(
        validation_passed,
        manifest_row,
        rule_rows,
        deferred_reason_rows,
        distribution_rows,
        period_rows,
        expected_differences,
    )
    write_text_report(
        args.output_dir / "coupon_cash_flow_validation_summary.txt", summary_text
    )

    print("")
    print("Monthly coupon cash-flow candidate validation")
    print(f"  validation passed: {validation_passed}")
    print(f"  months: {manifest_row['n_unique_year_months']:,}")
    print(f"  rows: {manifest_row['parquet_total_rows']:,}")
    print(
        "  available/deferred: "
        f"{sum(row['n_coupon_cash_flow_available'] for row in rule_rows):,} / "
        f"{sum(row['n_coupon_cash_flow_deferred'] for row in rule_rows):,}"
    )
    print(f"  duplicate keys: {total_duplicate_keys:,}")
    print(f"  price_return changed: {total_price_return_changed:,}")
    print(f"  accidental forbidden return columns: {accidental_forbidden}")
    if expected_differences:
        print("  expected count differences:")
        for message in expected_differences:
            print(f"    {message}")
    print(f"  output folder: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
