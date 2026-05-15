#!/usr/bin/env python3
"""Validate the full monthly TRACE endpoint price-candidate layer.

This script is read-only with respect to monthly endpoint candidate parquet
files. It does not construct returns, coupon-adjusted total returns, price
caps, endpoint filters, 144A exclusions, grade filters, or a final canonical
endpoint rule.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


EXPECTED_START_YEAR = 2002
EXPECTED_START_MONTH = 7
EXPECTED_END_YEAR = 2020
EXPECTED_END_MONTH = 9
EXPECTED_MONTHS = 219
EXPECTED_RULES = ["last_w5", "median_w5", "vwap_w5", "median_w10"]
EXPECTED_ENDPOINT_ROWS = {
    "last_w5": 2_321_943,
    "median_w5": 2_321_943,
    "vwap_w5": 2_321_943,
    "median_w10": 2_760_706,
}
EXPECTED_RETURN_READY_ROWS = {
    "last_w5": 2_196_131,
    "median_w5": 2_196_131,
    "vwap_w5": 2_196_131,
    "median_w10": 2_593_997,
}
SAMPLE_PERIODS = [
    ("full_available", "2002-08", "2020-09"),
    ("target_2003_08_to_2020_09", "2003-08", "2020-09"),
]
RULE_ORDER_SQL = (
    "CASE rule_id "
    "WHEN 'last_w5' THEN 1 "
    "WHEN 'median_w5' THEN 2 "
    "WHEN 'vwap_w5' THEN 3 "
    "WHEN 'median_w10' THEN 4 "
    "ELSE 99 END"
)


@dataclass(frozen=True)
class MonthTarget:
    year: int
    month: int

    @property
    def year_month(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"

    @property
    def start_date(self) -> str:
        return f"{self.year:04d}-{self.month:02d}-01"

    @property
    def next_month_date(self) -> str:
        if self.month == 12:
            return f"{self.year + 1:04d}-01-01"
        return f"{self.year:04d}-{self.month + 1:02d}-01"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate full monthly TRACE endpoint candidate parquet layer."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_prices/trace/endpoint_candidates/"
            "_monthly_endpoint_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/monthly_endpoint_candidates_full_validation"),
    )
    parser.add_argument("--start-year", type=int, default=EXPECTED_START_YEAR)
    parser.add_argument("--start-month", type=int, default=EXPECTED_START_MONTH)
    parser.add_argument("--end-year", type=int, default=EXPECTED_END_YEAR)
    parser.add_argument("--end-month", type=int, default=EXPECTED_END_MONTH)
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_monthly_endpoint_validation_duckdb"),
    )
    parser.add_argument("--outlier-sample-size", type=int, default=500)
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


def parquet_source(paths: list[Path]) -> str:
    if not paths:
        raise ValueError("No parquet paths supplied")
    return "read_parquet([" + ", ".join(qstr(path) for path in paths) + "])"


def read_manifest(path: Path) -> list[dict[str, Any]]:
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
            row["n_endpoint_rows_total"] = to_int(raw.get("n_endpoint_rows_total"))
            row["n_return_ready_endpoint_rows_total"] = to_int(
                raw.get("n_return_ready_endpoint_rows_total")
            )
            row["n_median_w5_rows"] = to_int(raw.get("n_median_w5_rows"))
            row["n_vwap_w5_rows"] = to_int(raw.get("n_vwap_w5_rows"))
            row["n_last_w5_rows"] = to_int(raw.get("n_last_w5_rows"))
            row["n_median_w10_rows"] = to_int(raw.get("n_median_w10_rows"))
            rows.append(row)
    return rows


def manifest_lookup(rows: list[dict[str, Any]]) -> dict[tuple[int, int], dict[str, Any]]:
    return {(row["year"], row["month"]): row for row in rows}


def rule_manifest_count(manifest_row: dict[str, Any] | None, rule_id: str) -> Any:
    if manifest_row is None:
        return ""
    mapping = {
        "last_w5": "n_last_w5_rows",
        "median_w5": "n_median_w5_rows",
        "vwap_w5": "n_vwap_w5_rows",
        "median_w10": "n_median_w10_rows",
    }
    return manifest_row.get(mapping[rule_id], "")


def create_month_table(
    con: duckdb.DuckDBPyConnection, path: Path, table_name: str = "month_endpoints"
) -> None:
    con.execute(f"DROP TABLE IF EXISTS {table_name}")
    con.execute(
        f"""
        CREATE TEMP TABLE {table_name} AS
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            try_cast(month_end_date AS DATE) AS month_end_date,
            rule_id,
            price_method,
            try_cast(endpoint_trade_date AS DATE) AS endpoint_trade_date,
            endpoint_price,
            staleness_calendar_days,
            staleness_weekday_business_days,
            median_price,
            vwap_price,
            last_price,
            endpoint_price_lt_1,
            endpoint_price_lt_10,
            endpoint_price_gt_200,
            endpoint_price_gt_500,
            endpoint_price_gt_1000,
            return_ready_flag
        FROM {parquet_source([path])}
        """
    )


def validate_month_file(
    con: duckdb.DuckDBPyConnection,
    target: MonthTarget,
    manifest_row: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    file_path_text = str(manifest_row.get("output_path", "")).strip() if manifest_row else ""
    file_path = Path(file_path_text) if file_path_text else None
    base_rows: list[dict[str, Any]] = []
    for rule_id in EXPECTED_RULES:
        base_rows.append(
            {
                "year_month": target.year_month,
                "rule_id": rule_id,
                "manifest_status": manifest_row.get("status", "") if manifest_row else "",
                "file_path": str(file_path) if file_path is not None else "",
                "file_exists": file_path.exists() if file_path is not None else False,
                "file_readable": False,
                "manifest_endpoint_rows": rule_manifest_count(manifest_row, rule_id),
                "parquet_endpoint_rows": "",
                "rows_match_manifest": "",
                "n_unique_cusip_id": "",
                "n_unique_bond_sym_id": "",
                "n_return_ready_endpoint_rows": "",
                "n_duplicate_endpoint_keys": "",
                "n_endpoint_date_window_violations": "",
                "n_endpoint_after_month_end_violations": "",
                "n_price_method_mismatches": "",
                "staleness_calendar_p50": "",
                "staleness_calendar_p75": "",
                "staleness_calendar_p95": "",
                "staleness_weekday_bd_p50": "",
                "staleness_weekday_bd_p75": "",
                "staleness_weekday_bd_p95": "",
                "n_endpoint_price_lt_1": "",
                "n_endpoint_price_lt_10": "",
                "n_endpoint_price_gt_200": "",
                "n_endpoint_price_gt_500": "",
                "n_endpoint_price_gt_1000": "",
                "error_message": "",
            }
        )
    if file_path is None:
        for row in base_rows:
            row["error_message"] = "file_path_missing"
        return base_rows
    if not file_path.exists():
        for row in base_rows:
            row["error_message"] = "file_missing"
        return base_rows

    try:
        create_month_table(con, file_path)
        stats_rows = fetch_dicts(
            con,
            f"""
            WITH duplicate_keys AS (
                SELECT cusip_id, bond_sym_id, year_month, rule_id
                FROM month_endpoints
                GROUP BY cusip_id, bond_sym_id, year_month, rule_id
                HAVING count(*) > 1
            )
            SELECT
                rule_id,
                count(*)::BIGINT AS parquet_endpoint_rows,
                count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
                count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
                sum(CASE WHEN coalesce(return_ready_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_return_ready_endpoint_rows,
                (
                    SELECT count(*)::BIGINT
                    FROM duplicate_keys d
                    WHERE d.rule_id = month_endpoints.rule_id
                ) AS n_duplicate_endpoint_keys,
                sum(CASE
                    WHEN endpoint_trade_date < DATE {qstr(target.start_date)}
                      OR endpoint_trade_date >= DATE {qstr(target.next_month_date)}
                    THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_date_window_violations,
                sum(CASE WHEN endpoint_trade_date > month_end_date
                    THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_after_month_end_violations,
                sum(CASE
                    WHEN endpoint_price IS DISTINCT FROM
                        CASE price_method
                            WHEN 'median_price' THEN median_price
                            WHEN 'vwap_price' THEN vwap_price
                            WHEN 'last_price' THEN last_price
                            ELSE NULL
                        END
                    THEN 1 ELSE 0 END)::BIGINT AS n_price_method_mismatches,
                quantile_cont(staleness_calendar_days, 0.50)
                    AS staleness_calendar_p50,
                quantile_cont(staleness_calendar_days, 0.75)
                    AS staleness_calendar_p75,
                quantile_cont(staleness_calendar_days, 0.95)
                    AS staleness_calendar_p95,
                quantile_cont(staleness_weekday_business_days, 0.50)
                    AS staleness_weekday_bd_p50,
                quantile_cont(staleness_weekday_business_days, 0.75)
                    AS staleness_weekday_bd_p75,
                quantile_cont(staleness_weekday_business_days, 0.95)
                    AS staleness_weekday_bd_p95,
                sum(CASE WHEN endpoint_price_lt_1 THEN 1 ELSE 0 END)::BIGINT
                    AS n_endpoint_price_lt_1,
                sum(CASE WHEN endpoint_price_lt_10 THEN 1 ELSE 0 END)::BIGINT
                    AS n_endpoint_price_lt_10,
                sum(CASE WHEN endpoint_price_gt_200 THEN 1 ELSE 0 END)::BIGINT
                    AS n_endpoint_price_gt_200,
                sum(CASE WHEN endpoint_price_gt_500 THEN 1 ELSE 0 END)::BIGINT
                    AS n_endpoint_price_gt_500,
                sum(CASE WHEN endpoint_price_gt_1000 THEN 1 ELSE 0 END)::BIGINT
                    AS n_endpoint_price_gt_1000
            FROM month_endpoints
            GROUP BY rule_id
            """
        )
        stats_by_rule = {row["rule_id"]: row for row in stats_rows}
        for row in base_rows:
            row["file_readable"] = True
            stats = stats_by_rule.get(row["rule_id"])
            if stats:
                row.update(stats)
                row["rows_match_manifest"] = (
                    to_int(row["manifest_endpoint_rows"])
                    == to_int(row["parquet_endpoint_rows"])
                )
            else:
                row["parquet_endpoint_rows"] = 0
                row["rows_match_manifest"] = to_int(row["manifest_endpoint_rows"]) == 0
    except Exception as exc:  # noqa: BLE001 - report and continue.
        for row in base_rows:
            row["error_message"] = f"file_unreadable: {exc}"
    finally:
        con.execute("DROP TABLE IF EXISTS month_endpoints")
    return base_rows


def create_all_endpoints(con: duckdb.DuckDBPyConnection, paths: list[Path]) -> None:
    con.execute("DROP TABLE IF EXISTS all_endpoints")
    con.execute(
        f"""
        CREATE TEMP TABLE all_endpoints AS
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            try_cast(month_end_date AS DATE) AS month_end_date,
            rule_id,
            price_method,
            try_cast(endpoint_trade_date AS DATE) AS endpoint_trade_date,
            endpoint_price,
            staleness_calendar_days,
            staleness_weekday_business_days,
            median_price,
            vwap_price,
            last_price,
            endpoint_price_lt_1,
            endpoint_price_lt_10,
            endpoint_price_gt_200,
            endpoint_price_gt_500,
            endpoint_price_gt_1000,
            return_ready_flag,
            cpn_type_cd,
            grade,
            ind_144a,
            master_resolution_method
        FROM {parquet_source(paths)}
        """
    )


def totals_by_year(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            cast(substr(year_month, 1, 4) AS INTEGER) AS year,
            rule_id,
            count(*)::BIGINT AS n_endpoint_rows,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
            sum(CASE WHEN coalesce(return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_return_ready_endpoint_rows,
            sum(CASE WHEN endpoint_price_lt_1 THEN 1 ELSE 0 END)::BIGINT
                AS n_endpoint_price_lt_1,
            sum(CASE WHEN endpoint_price_lt_10 THEN 1 ELSE 0 END)::BIGINT
                AS n_endpoint_price_lt_10,
            sum(CASE WHEN endpoint_price_gt_200 THEN 1 ELSE 0 END)::BIGINT
                AS n_endpoint_price_gt_200,
            sum(CASE WHEN endpoint_price_gt_500 THEN 1 ELSE 0 END)::BIGINT
                AS n_endpoint_price_gt_500,
            sum(CASE WHEN endpoint_price_gt_1000 THEN 1 ELSE 0 END)::BIGINT
                AS n_endpoint_price_gt_1000
        FROM all_endpoints
        GROUP BY year, rule_id
        ORDER BY year, {RULE_ORDER_SQL}
        """
    )


def rule_totals(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            rule_id,
            count(*)::BIGINT AS n_endpoint_rows,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
            sum(CASE WHEN coalesce(return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_return_ready_endpoint_rows,
            sum(CASE WHEN coalesce(return_ready_flag, false)
                THEN 1 ELSE 0 END)::DOUBLE / count(*) AS return_ready_share,
            sum(CASE WHEN endpoint_price_lt_1 THEN 1 ELSE 0 END)::BIGINT
                AS n_endpoint_price_lt_1,
            sum(CASE WHEN endpoint_price_lt_10 THEN 1 ELSE 0 END)::BIGINT
                AS n_endpoint_price_lt_10,
            sum(CASE WHEN endpoint_price_gt_200 THEN 1 ELSE 0 END)::BIGINT
                AS n_endpoint_price_gt_200,
            sum(CASE WHEN endpoint_price_gt_500 THEN 1 ELSE 0 END)::BIGINT
                AS n_endpoint_price_gt_500,
            sum(CASE WHEN endpoint_price_gt_1000 THEN 1 ELSE 0 END)::BIGINT
                AS n_endpoint_price_gt_1000
        FROM all_endpoints
        GROUP BY rule_id
        ORDER BY {RULE_ORDER_SQL}
        """
    )


def price_distribution(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            cast(substr(year_month, 1, 4) AS INTEGER) AS year,
            rule_id,
            count(endpoint_price)::BIGINT AS n,
            min(endpoint_price) AS min,
            quantile_cont(endpoint_price, 0.01) AS p01,
            quantile_cont(endpoint_price, 0.05) AS p05,
            quantile_cont(endpoint_price, 0.50) AS median,
            quantile_cont(endpoint_price, 0.95) AS p95,
            quantile_cont(endpoint_price, 0.99) AS p99,
            max(endpoint_price) AS max,
            sum(CASE WHEN endpoint_price < 1 THEN 1 ELSE 0 END)::BIGINT AS n_lt_1,
            sum(CASE WHEN endpoint_price < 10 THEN 1 ELSE 0 END)::BIGINT AS n_lt_10,
            sum(CASE WHEN endpoint_price > 200 THEN 1 ELSE 0 END)::BIGINT AS n_gt_200,
            sum(CASE WHEN endpoint_price > 500 THEN 1 ELSE 0 END)::BIGINT AS n_gt_500,
            sum(CASE WHEN endpoint_price > 1000 THEN 1 ELSE 0 END)::BIGINT AS n_gt_1000
        FROM all_endpoints
        GROUP BY year, rule_id
        ORDER BY year, {RULE_ORDER_SQL}
        """
    )


def staleness_distribution(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            rule_id,
            staleness_weekday_business_days,
            staleness_calendar_days,
            count(*)::BIGINT AS n_endpoint_rows
        FROM all_endpoints
        GROUP BY rule_id, staleness_weekday_business_days, staleness_calendar_days
        ORDER BY {RULE_ORDER_SQL}, staleness_weekday_business_days, staleness_calendar_days
        """
    )


def pair_coverage(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    sample_values = ", ".join(
        f"({qstr(name)}, {qstr(start)}, {qstr(end)})"
        for name, start, end in SAMPLE_PERIODS
    )
    return fetch_dicts(
        con,
        f"""
        WITH sample_periods(sample_period, start_month, end_month) AS (
            VALUES {sample_values}
        ),
        pairs AS (
            SELECT
                sp.sample_period,
                e.rule_id,
                e.cusip_id,
                e.bond_sym_id,
                b.endpoint_price AS begin_endpoint_price,
                e.endpoint_price AS end_endpoint_price,
                b.return_ready_flag AS begin_return_ready_flag,
                e.return_ready_flag AS end_return_ready_flag,
                b.endpoint_price_lt_1 AS begin_lt_1,
                b.endpoint_price_lt_10 AS begin_lt_10,
                b.endpoint_price_gt_200 AS begin_gt_200,
                b.endpoint_price_gt_500 AS begin_gt_500,
                b.endpoint_price_gt_1000 AS begin_gt_1000,
                e.endpoint_price_lt_1 AS end_lt_1,
                e.endpoint_price_lt_10 AS end_lt_10,
                e.endpoint_price_gt_200 AS end_gt_200,
                e.endpoint_price_gt_500 AS end_gt_500,
                e.endpoint_price_gt_1000 AS end_gt_1000
            FROM sample_periods sp
            JOIN all_endpoints e
              ON e.year_month >= sp.start_month
             AND e.year_month <= sp.end_month
            JOIN all_endpoints b
              ON b.rule_id = e.rule_id
             AND b.cusip_id = e.cusip_id
             AND b.bond_sym_id = e.bond_sym_id
             AND b.year_month = strftime(
                    CAST(
                        strptime(e.year_month || '-01', '%Y-%m-%d')
                        - INTERVAL '1 month' AS DATE
                    ),
                    '%Y-%m'
                )
        )
        SELECT
            rule_id,
            sample_period,
            count(*)::BIGINT AS n_pair_eligible_bond_months,
            sum(CASE
                WHEN coalesce(begin_return_ready_flag, false)
                 AND coalesce(end_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_return_ready_pair_eligible_bond_months,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
            sum(CASE WHEN begin_lt_1 THEN 1 ELSE 0 END)::BIGINT
                AS n_pairs_with_begin_price_lt_1,
            sum(CASE WHEN begin_lt_10 THEN 1 ELSE 0 END)::BIGINT
                AS n_pairs_with_begin_price_lt_10,
            sum(CASE WHEN begin_gt_200 THEN 1 ELSE 0 END)::BIGINT
                AS n_pairs_with_begin_price_gt_200,
            sum(CASE WHEN begin_gt_500 THEN 1 ELSE 0 END)::BIGINT
                AS n_pairs_with_begin_price_gt_500,
            sum(CASE WHEN begin_gt_1000 THEN 1 ELSE 0 END)::BIGINT
                AS n_pairs_with_begin_price_gt_1000,
            sum(CASE WHEN end_lt_1 THEN 1 ELSE 0 END)::BIGINT
                AS n_pairs_with_end_price_lt_1,
            sum(CASE WHEN end_lt_10 THEN 1 ELSE 0 END)::BIGINT
                AS n_pairs_with_end_price_lt_10,
            sum(CASE WHEN end_gt_200 THEN 1 ELSE 0 END)::BIGINT
                AS n_pairs_with_end_price_gt_200,
            sum(CASE WHEN end_gt_500 THEN 1 ELSE 0 END)::BIGINT
                AS n_pairs_with_end_price_gt_500,
            sum(CASE WHEN end_gt_1000 THEN 1 ELSE 0 END)::BIGINT
                AS n_pairs_with_end_price_gt_1000,
            sum(CASE
                WHEN begin_endpoint_price >= 1 AND begin_endpoint_price <= 200
                 AND end_endpoint_price >= 1 AND end_endpoint_price <= 200
                THEN 1 ELSE 0 END)::BIGINT AS n_pairs_valid_1_200,
            sum(CASE
                WHEN begin_endpoint_price >= 1 AND begin_endpoint_price <= 500
                 AND end_endpoint_price >= 1 AND end_endpoint_price <= 500
                THEN 1 ELSE 0 END)::BIGINT AS n_pairs_valid_1_500,
            sum(CASE
                WHEN begin_endpoint_price >= 10 AND begin_endpoint_price <= 200
                 AND end_endpoint_price >= 10 AND end_endpoint_price <= 200
                THEN 1 ELSE 0 END)::BIGINT AS n_pairs_valid_10_200,
            sum(CASE
                WHEN begin_endpoint_price >= 10 AND begin_endpoint_price <= 500
                 AND end_endpoint_price >= 10 AND end_endpoint_price <= 500
                THEN 1 ELSE 0 END)::BIGINT AS n_pairs_valid_10_500
        FROM pairs
        GROUP BY rule_id, sample_period
        ORDER BY {RULE_ORDER_SQL}, sample_period
        """
    )


def pair_coverage_by_month(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        WITH pairs AS (
            SELECT
                e.year_month AS current_year_month,
                e.rule_id,
                b.endpoint_price AS begin_endpoint_price,
                e.endpoint_price AS end_endpoint_price,
                b.return_ready_flag AS begin_return_ready_flag,
                e.return_ready_flag AS end_return_ready_flag,
                b.endpoint_price_lt_1 AS begin_lt_1,
                b.endpoint_price_lt_10 AS begin_lt_10,
                b.endpoint_price_gt_200 AS begin_gt_200,
                b.endpoint_price_gt_500 AS begin_gt_500,
                b.endpoint_price_gt_1000 AS begin_gt_1000,
                e.endpoint_price_lt_1 AS end_lt_1,
                e.endpoint_price_lt_10 AS end_lt_10,
                e.endpoint_price_gt_200 AS end_gt_200,
                e.endpoint_price_gt_500 AS end_gt_500,
                e.endpoint_price_gt_1000 AS end_gt_1000
            FROM all_endpoints e
            JOIN all_endpoints b
              ON b.rule_id = e.rule_id
             AND b.cusip_id = e.cusip_id
             AND b.bond_sym_id = e.bond_sym_id
             AND b.year_month = strftime(
                    CAST(
                        strptime(e.year_month || '-01', '%Y-%m-%d')
                        - INTERVAL '1 month' AS DATE
                    ),
                    '%Y-%m'
                )
        )
        SELECT
            current_year_month,
            rule_id,
            count(*)::BIGINT AS n_pair_eligible,
            sum(CASE
                WHEN coalesce(begin_return_ready_flag, false)
                 AND coalesce(end_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_return_ready_pair_eligible,
            sum(CASE
                WHEN begin_endpoint_price >= 1 AND begin_endpoint_price <= 200
                 AND end_endpoint_price >= 1 AND end_endpoint_price <= 200
                THEN 1 ELSE 0 END)::BIGINT AS n_pairs_valid_1_200,
            sum(CASE
                WHEN begin_endpoint_price >= 1 AND begin_endpoint_price <= 500
                 AND end_endpoint_price >= 1 AND end_endpoint_price <= 500
                THEN 1 ELSE 0 END)::BIGINT AS n_pairs_valid_1_500,
            sum(CASE
                WHEN begin_endpoint_price >= 10 AND begin_endpoint_price <= 200
                 AND end_endpoint_price >= 10 AND end_endpoint_price <= 200
                THEN 1 ELSE 0 END)::BIGINT AS n_pairs_valid_10_200,
            sum(CASE
                WHEN begin_endpoint_price >= 10 AND begin_endpoint_price <= 500
                 AND end_endpoint_price >= 10 AND end_endpoint_price <= 500
                THEN 1 ELSE 0 END)::BIGINT AS n_pairs_valid_10_500,
            sum(CASE WHEN begin_lt_1 THEN 1 ELSE 0 END)::BIGINT
                AS n_pairs_with_begin_price_lt_1,
            sum(CASE WHEN begin_lt_10 THEN 1 ELSE 0 END)::BIGINT
                AS n_pairs_with_begin_price_lt_10,
            sum(CASE WHEN begin_gt_200 THEN 1 ELSE 0 END)::BIGINT
                AS n_pairs_with_begin_price_gt_200,
            sum(CASE WHEN begin_gt_500 THEN 1 ELSE 0 END)::BIGINT
                AS n_pairs_with_begin_price_gt_500,
            sum(CASE WHEN begin_gt_1000 THEN 1 ELSE 0 END)::BIGINT
                AS n_pairs_with_begin_price_gt_1000,
            sum(CASE WHEN end_lt_1 THEN 1 ELSE 0 END)::BIGINT
                AS n_pairs_with_end_price_lt_1,
            sum(CASE WHEN end_lt_10 THEN 1 ELSE 0 END)::BIGINT
                AS n_pairs_with_end_price_lt_10,
            sum(CASE WHEN end_gt_200 THEN 1 ELSE 0 END)::BIGINT
                AS n_pairs_with_end_price_gt_200,
            sum(CASE WHEN end_gt_500 THEN 1 ELSE 0 END)::BIGINT
                AS n_pairs_with_end_price_gt_500,
            sum(CASE WHEN end_gt_1000 THEN 1 ELSE 0 END)::BIGINT
                AS n_pairs_with_end_price_gt_1000
        FROM pairs
        GROUP BY current_year_month, rule_id
        ORDER BY current_year_month, {RULE_ORDER_SQL}
        """
    )


def rule_comparison(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        """
        WITH wide AS (
            SELECT
                cusip_id,
                bond_sym_id,
                year_month,
                max(CASE WHEN rule_id = 'median_w5' THEN endpoint_price END)
                    AS median_w5_price,
                max(CASE WHEN rule_id = 'vwap_w5' THEN endpoint_price END)
                    AS vwap_w5_price,
                max(CASE WHEN rule_id = 'last_w5' THEN endpoint_price END)
                    AS last_w5_price,
                max(CASE WHEN rule_id = 'median_w10' THEN endpoint_price END)
                    AS median_w10_price
            FROM all_endpoints
            GROUP BY cusip_id, bond_sym_id, year_month
        ),
        diffs AS (
            SELECT
                year_month,
                abs(median_w5_price - vwap_w5_price) AS median_w5_vwap_w5_diff,
                abs(median_w5_price - last_w5_price) AS median_w5_last_w5_diff
            FROM wide
            WHERE median_w5_price IS NOT NULL
              AND vwap_w5_price IS NOT NULL
              AND last_w5_price IS NOT NULL
        ),
        diff_stats AS (
            SELECT
                year_month,
                count(*)::BIGINT AS n_common_w5,
                quantile_cont(median_w5_vwap_w5_diff, 0.50)
                    AS median_w5_vwap_w5_p50,
                quantile_cont(median_w5_vwap_w5_diff, 0.95)
                    AS median_w5_vwap_w5_p95,
                quantile_cont(median_w5_vwap_w5_diff, 0.99)
                    AS median_w5_vwap_w5_p99,
                max(median_w5_vwap_w5_diff) AS median_w5_vwap_w5_max,
                quantile_cont(median_w5_last_w5_diff, 0.50)
                    AS median_w5_last_w5_p50,
                quantile_cont(median_w5_last_w5_diff, 0.95)
                    AS median_w5_last_w5_p95,
                quantile_cont(median_w5_last_w5_diff, 0.99)
                    AS median_w5_last_w5_p99,
                max(median_w5_last_w5_diff) AS median_w5_last_w5_max
            FROM diffs
            GROUP BY year_month
        ),
        added AS (
            SELECT w10.*
            FROM all_endpoints w10
            LEFT JOIN all_endpoints w5
              ON w5.cusip_id = w10.cusip_id
             AND w5.bond_sym_id = w10.bond_sym_id
             AND w5.year_month = w10.year_month
             AND w5.rule_id = 'median_w5'
            WHERE w10.rule_id = 'median_w10'
              AND w5.cusip_id IS NULL
        ),
        added_stats AS (
            SELECT
                year_month,
                count(*)::BIGINT AS n_median_w10_added,
                sum(CASE WHEN endpoint_price_lt_1 THEN 1 ELSE 0 END)::BIGINT
                    AS n_median_w10_added_price_lt_1,
                sum(CASE WHEN endpoint_price_lt_10 THEN 1 ELSE 0 END)::BIGINT
                    AS n_median_w10_added_price_lt_10,
                sum(CASE WHEN endpoint_price_gt_200 THEN 1 ELSE 0 END)::BIGINT
                    AS n_median_w10_added_price_gt_200,
                sum(CASE WHEN endpoint_price_gt_500 THEN 1 ELSE 0 END)::BIGINT
                    AS n_median_w10_added_price_gt_500,
                sum(CASE WHEN endpoint_price_gt_1000 THEN 1 ELSE 0 END)::BIGINT
                    AS n_median_w10_added_price_gt_1000
            FROM added
            GROUP BY year_month
        )
        SELECT
            coalesce(d.year_month, a.year_month) AS year_month,
            coalesce(d.n_common_w5, 0) AS n_common_w5,
            d.median_w5_vwap_w5_p50,
            d.median_w5_vwap_w5_p95,
            d.median_w5_vwap_w5_p99,
            d.median_w5_vwap_w5_max,
            d.median_w5_last_w5_p50,
            d.median_w5_last_w5_p95,
            d.median_w5_last_w5_p99,
            d.median_w5_last_w5_max,
            coalesce(a.n_median_w10_added, 0) AS n_median_w10_added,
            coalesce(a.n_median_w10_added_price_lt_1, 0)
                AS n_median_w10_added_price_lt_1,
            coalesce(a.n_median_w10_added_price_lt_10, 0)
                AS n_median_w10_added_price_lt_10,
            coalesce(a.n_median_w10_added_price_gt_200, 0)
                AS n_median_w10_added_price_gt_200,
            coalesce(a.n_median_w10_added_price_gt_500, 0)
                AS n_median_w10_added_price_gt_500,
            coalesce(a.n_median_w10_added_price_gt_1000, 0)
                AS n_median_w10_added_price_gt_1000
        FROM diff_stats d
        FULL OUTER JOIN added_stats a
          ON d.year_month = a.year_month
        ORDER BY year_month
        """
    )


def outlier_sample(con: duckdb.DuckDBPyConnection, sample_size: int) -> list[dict[str, Any]]:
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
                    WHEN endpoint_price > 1000 THEN 'gt_1000'
                    WHEN endpoint_price > 500 THEN 'gt_500'
                    WHEN endpoint_price > 200 THEN 'gt_200'
                    WHEN endpoint_price < 1 THEN 'lt_1'
                    WHEN endpoint_price < 10 THEN 'lt_10'
                    ELSE 'other'
                END AS sample_bucket
            FROM all_endpoints
            WHERE endpoint_price < 1
               OR endpoint_price < 10
               OR endpoint_price > 200
               OR endpoint_price > 500
               OR endpoint_price > 1000
        ),
        ranked AS (
            SELECT
                *,
                row_number() OVER (
                    PARTITION BY sample_bucket
                    ORDER BY year_month, rule_id, endpoint_trade_date,
                             cusip_id, bond_sym_id
                ) AS sample_rank
            FROM source
        )
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            rule_id,
            endpoint_trade_date,
            month_end_date,
            staleness_calendar_days,
            staleness_weekday_business_days,
            endpoint_price,
            return_ready_flag,
            cpn_type_cd,
            grade,
            ind_144a,
            master_resolution_method
        FROM ranked
        WHERE sample_rank <= {per_bucket}
        ORDER BY sample_bucket, year_month, rule_id, endpoint_trade_date,
                 cusip_id, bond_sym_id
        LIMIT {sample_size}
        """
    )


def build_summary_text(
    passed: bool,
    validation_notes: list[str],
    rule_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    period_rows: list[dict[str, Any]],
    manifest_summary: dict[str, Any],
) -> str:
    rule_lookup = {row["rule_id"]: row for row in rule_rows}
    target_pairs = {
        row["rule_id"]: row
        for row in pair_rows
        if row["sample_period"] == "target_2003_08_to_2020_09"
    }
    total_duplicate_keys = sum(to_int(row["n_duplicate_endpoint_keys"]) for row in period_rows)
    total_date_violations = sum(
        to_int(row["n_endpoint_date_window_violations"]) for row in period_rows
    )
    total_after_month_end = sum(
        to_int(row["n_endpoint_after_month_end_violations"]) for row in period_rows
    )
    total_method_mismatches = sum(
        to_int(row["n_price_method_mismatches"]) for row in period_rows
    )
    flag_totals = {
        "lt_1": sum(to_int(row["n_endpoint_price_lt_1"]) for row in rule_rows),
        "lt_10": sum(to_int(row["n_endpoint_price_lt_10"]) for row in rule_rows),
        "gt_200": sum(to_int(row["n_endpoint_price_gt_200"]) for row in rule_rows),
        "gt_500": sum(to_int(row["n_endpoint_price_gt_500"]) for row in rule_rows),
        "gt_1000": sum(to_int(row["n_endpoint_price_gt_1000"]) for row in rule_rows),
    }
    lines = [
        "Monthly TRACE Endpoint Candidate Full Validation",
        "",
        f"Validation passed: {passed}",
        f"Total months: {manifest_summary['n_unique_year_months']:,}",
        "",
        "Endpoint rows by rule:",
    ]
    for rule_id in EXPECTED_RULES:
        row = rule_lookup.get(rule_id, {})
        lines.append(
            f"- {rule_id}: {to_int(row.get('n_endpoint_rows')):,} endpoints; "
            f"{to_int(row.get('n_return_ready_endpoint_rows')):,} return-ready"
        )
    lines.extend(
        [
            "",
            f"Duplicate endpoint keys: {total_duplicate_keys:,}",
            f"Date-window violations: {total_date_violations:,}",
            f"After-month-end violations: {total_after_month_end:,}",
            f"Method mismatches: {total_method_mismatches:,}",
            "",
            "Endpoint price flag totals:",
            f"- endpoint_price_lt_1: {flag_totals['lt_1']:,}",
            f"- endpoint_price_lt_10: {flag_totals['lt_10']:,}",
            f"- endpoint_price_gt_200: {flag_totals['gt_200']:,}",
            f"- endpoint_price_gt_500: {flag_totals['gt_500']:,}",
            f"- endpoint_price_gt_1000: {flag_totals['gt_1000']:,}",
            "",
            "Target-period pair coverage by rule:",
        ]
    )
    for rule_id in EXPECTED_RULES:
        row = target_pairs.get(rule_id, {})
        lines.append(
            f"- {rule_id}: {to_int(row.get('n_pair_eligible_bond_months')):,} pairs; "
            f"{to_int(row.get('n_return_ready_pair_eligible_bond_months')):,} return-ready"
        )
    lines.append("")
    lines.append("Validation notes:")
    if validation_notes:
        lines.extend(f"- {note}" for note in validation_notes)
    else:
        lines.append("- No blocking validation issues found.")
    lines.extend(
        [
            "",
            "Recommended next step: review the validation and rule-comparison",
            "reports, then design a pilot price-change audit before any coupon",
            "or return construction. Keep price flags as flags at this stage.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(f"Monthly endpoint manifest not found: {args.manifest}")

    months = target_months(args)
    expected_keys = {(target.year, target.month) for target in months}
    manifest_rows = read_manifest(args.manifest)
    manifest_keys = [(row["year"], row["month"]) for row in manifest_rows]
    unique_manifest_keys = set(manifest_keys)
    duplicate_manifest_months = len(manifest_keys) - len(unique_manifest_keys)
    missing_months = expected_keys - unique_manifest_keys
    unexpected_months = unique_manifest_keys - expected_keys
    lookup = manifest_lookup(manifest_rows)

    con = duckdb.connect()
    configure_duckdb(con, args)

    period_rows: list[dict[str, Any]] = []
    readable_paths: list[Path] = []
    for target in months:
        manifest_row = lookup.get((target.year, target.month))
        period_rows.extend(validate_month_file(con, target, manifest_row))
        if manifest_row:
            path_text = str(manifest_row.get("output_path", "")).strip()
            path = Path(path_text) if path_text else None
            if path and path.exists():
                readable_paths.append(path)

    manifest_total_endpoint_rows = sum(
        row["n_endpoint_rows_total"]
        for row in manifest_rows
        if (row["year"], row["month"]) in expected_keys
    )
    parquet_total_endpoint_rows = sum(
        to_int(row["parquet_endpoint_rows"]) for row in period_rows
    )
    status_counts: dict[str, int] = {}
    for row in manifest_rows:
        if (row["year"], row["month"]) in expected_keys:
            status = str(row.get("status", ""))
            status_counts[status] = status_counts.get(status, 0) + 1

    manifest_validation_row = {
        "n_manifest_rows": len(manifest_rows),
        "n_unique_year_months": len(unique_manifest_keys),
        "n_duplicate_year_months": duplicate_manifest_months,
        "n_expected_months": len(months),
        "n_missing_months": len(missing_months),
        "n_unexpected_months": len(unexpected_months),
        "n_success": status_counts.get("success", 0),
        "n_skipped_exists": status_counts.get("skipped_exists", 0),
        "n_failed": status_counts.get("failed", 0),
        "n_output_files_readable": len(set(readable_paths)),
        "manifest_total_endpoint_rows": manifest_total_endpoint_rows,
        "parquet_total_endpoint_rows": parquet_total_endpoint_rows,
        "totals_match_flag": manifest_total_endpoint_rows == parquet_total_endpoint_rows,
    }

    create_all_endpoints(con, readable_paths)
    totals_year_rows = totals_by_year(con)
    rule_total_rows = rule_totals(con)
    distribution_rows = price_distribution(con)
    staleness_rows = staleness_distribution(con)
    pair_rows = pair_coverage(con)
    pair_month_rows = pair_coverage_by_month(con)
    comparison_rows = rule_comparison(con)
    sample_rows = outlier_sample(con, args.outlier_sample_size)

    rule_total_lookup = {row["rule_id"]: row for row in rule_total_rows}
    validation_notes: list[str] = []
    if len(unique_manifest_keys) < EXPECTED_MONTHS:
        validation_notes.append(
            f"Manifest has fewer than {EXPECTED_MONTHS} unique year-months."
        )
    if len(months) != EXPECTED_MONTHS:
        validation_notes.append(
            f"Requested validation range has {len(months)} months, expected {EXPECTED_MONTHS}."
        )
    if duplicate_manifest_months:
        validation_notes.append(
            f"Manifest has {duplicate_manifest_months:,} duplicate year-month rows."
        )
    if missing_months:
        validation_notes.append(f"Missing expected months: {len(missing_months):,}.")
    if unexpected_months:
        validation_notes.append(f"Unexpected manifest months: {len(unexpected_months):,}.")
    unreadable = [row for row in period_rows if not row["file_readable"]]
    if unreadable:
        validation_notes.append(f"{len(unreadable):,} month/rule file checks are unreadable.")
    if sum(to_int(row["n_duplicate_endpoint_keys"]) for row in period_rows):
        validation_notes.append("Duplicate endpoint keys found.")
    if sum(to_int(row["n_endpoint_date_window_violations"]) for row in period_rows):
        validation_notes.append("Endpoint date-window violations found.")
    if sum(to_int(row["n_endpoint_after_month_end_violations"]) for row in period_rows):
        validation_notes.append("Endpoint dates after month-end found.")
    if sum(to_int(row["n_price_method_mismatches"]) for row in period_rows):
        validation_notes.append("Endpoint price/method mismatches found.")
    if manifest_total_endpoint_rows != parquet_total_endpoint_rows:
        validation_notes.append("Manifest and parquet total endpoint rows differ.")

    for rule_id in EXPECTED_RULES:
        actual_rows = to_int(rule_total_lookup.get(rule_id, {}).get("n_endpoint_rows"))
        actual_ready = to_int(
            rule_total_lookup.get(rule_id, {}).get("n_return_ready_endpoint_rows")
        )
        if actual_rows != EXPECTED_ENDPOINT_ROWS[rule_id]:
            validation_notes.append(
                f"{rule_id} endpoint rows differ from expected: "
                f"actual {actual_rows:,}, expected {EXPECTED_ENDPOINT_ROWS[rule_id]:,}."
            )
        if actual_ready != EXPECTED_RETURN_READY_ROWS[rule_id]:
            validation_notes.append(
                f"{rule_id} return-ready rows differ from expected: "
                f"actual {actual_ready:,}, expected {EXPECTED_RETURN_READY_ROWS[rule_id]:,}."
            )

    passed = not validation_notes

    output_dir = args.output_dir
    write_dict_report(
        output_dir / "monthly_endpoint_manifest_validation.csv",
        [manifest_validation_row],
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
            "manifest_total_endpoint_rows",
            "parquet_total_endpoint_rows",
            "totals_match_flag",
        ],
    )

    write_dict_report(
        output_dir / "monthly_endpoint_period_validation.csv",
        period_rows,
        [
            "year_month",
            "rule_id",
            "manifest_status",
            "file_path",
            "file_exists",
            "file_readable",
            "manifest_endpoint_rows",
            "parquet_endpoint_rows",
            "rows_match_manifest",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_return_ready_endpoint_rows",
            "n_duplicate_endpoint_keys",
            "n_endpoint_date_window_violations",
            "n_endpoint_after_month_end_violations",
            "n_price_method_mismatches",
            "staleness_calendar_p50",
            "staleness_calendar_p75",
            "staleness_calendar_p95",
            "staleness_weekday_bd_p50",
            "staleness_weekday_bd_p75",
            "staleness_weekday_bd_p95",
            "n_endpoint_price_lt_1",
            "n_endpoint_price_lt_10",
            "n_endpoint_price_gt_200",
            "n_endpoint_price_gt_500",
            "n_endpoint_price_gt_1000",
        ],
    )

    write_dict_report(
        output_dir / "monthly_endpoint_totals_by_year.csv",
        totals_year_rows,
        [
            "year",
            "rule_id",
            "n_endpoint_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_return_ready_endpoint_rows",
            "n_endpoint_price_lt_1",
            "n_endpoint_price_lt_10",
            "n_endpoint_price_gt_200",
            "n_endpoint_price_gt_500",
            "n_endpoint_price_gt_1000",
        ],
    )

    write_dict_report(
        output_dir / "monthly_endpoint_rule_totals.csv",
        rule_total_rows,
        [
            "rule_id",
            "n_endpoint_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_return_ready_endpoint_rows",
            "return_ready_share",
            "n_endpoint_price_lt_1",
            "n_endpoint_price_lt_10",
            "n_endpoint_price_gt_200",
            "n_endpoint_price_gt_500",
            "n_endpoint_price_gt_1000",
        ],
    )

    write_dict_report(
        output_dir / "monthly_endpoint_price_distribution_full.csv",
        distribution_rows,
        [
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
            "n_lt_1",
            "n_lt_10",
            "n_gt_200",
            "n_gt_500",
            "n_gt_1000",
        ],
    )

    write_dict_report(
        output_dir / "monthly_endpoint_staleness_distribution_full.csv",
        staleness_rows,
        [
            "rule_id",
            "staleness_weekday_business_days",
            "staleness_calendar_days",
            "n_endpoint_rows",
        ],
    )

    write_dict_report(
        output_dir / "monthly_endpoint_pair_coverage_full.csv",
        pair_rows,
        [
            "rule_id",
            "sample_period",
            "n_pair_eligible_bond_months",
            "n_return_ready_pair_eligible_bond_months",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_pairs_with_begin_price_lt_1",
            "n_pairs_with_begin_price_lt_10",
            "n_pairs_with_begin_price_gt_200",
            "n_pairs_with_begin_price_gt_500",
            "n_pairs_with_begin_price_gt_1000",
            "n_pairs_with_end_price_lt_1",
            "n_pairs_with_end_price_lt_10",
            "n_pairs_with_end_price_gt_200",
            "n_pairs_with_end_price_gt_500",
            "n_pairs_with_end_price_gt_1000",
            "n_pairs_valid_1_200",
            "n_pairs_valid_1_500",
            "n_pairs_valid_10_200",
            "n_pairs_valid_10_500",
        ],
    )

    write_dict_report(
        output_dir / "monthly_endpoint_pair_coverage_by_month.csv",
        pair_month_rows,
        [
            "current_year_month",
            "rule_id",
            "n_pair_eligible",
            "n_return_ready_pair_eligible",
            "n_pairs_valid_1_200",
            "n_pairs_valid_1_500",
            "n_pairs_valid_10_200",
            "n_pairs_valid_10_500",
            "n_pairs_with_begin_price_lt_1",
            "n_pairs_with_begin_price_lt_10",
            "n_pairs_with_begin_price_gt_200",
            "n_pairs_with_begin_price_gt_500",
            "n_pairs_with_begin_price_gt_1000",
            "n_pairs_with_end_price_lt_1",
            "n_pairs_with_end_price_lt_10",
            "n_pairs_with_end_price_gt_200",
            "n_pairs_with_end_price_gt_500",
            "n_pairs_with_end_price_gt_1000",
        ],
    )

    write_dict_report(
        output_dir / "monthly_endpoint_rule_comparison_full.csv",
        comparison_rows,
        [
            "year_month",
            "n_common_w5",
            "median_w5_vwap_w5_p50",
            "median_w5_vwap_w5_p95",
            "median_w5_vwap_w5_p99",
            "median_w5_vwap_w5_max",
            "median_w5_last_w5_p50",
            "median_w5_last_w5_p95",
            "median_w5_last_w5_p99",
            "median_w5_last_w5_max",
            "n_median_w10_added",
            "n_median_w10_added_price_lt_1",
            "n_median_w10_added_price_lt_10",
            "n_median_w10_added_price_gt_200",
            "n_median_w10_added_price_gt_500",
            "n_median_w10_added_price_gt_1000",
        ],
    )

    write_dict_report(
        output_dir / "monthly_endpoint_outlier_sample_full.csv",
        sample_rows,
        [
            "cusip_id",
            "bond_sym_id",
            "year_month",
            "rule_id",
            "endpoint_trade_date",
            "month_end_date",
            "staleness_calendar_days",
            "staleness_weekday_business_days",
            "endpoint_price",
            "return_ready_flag",
            "cpn_type_cd",
            "grade",
            "ind_144a",
            "master_resolution_method",
        ],
    )

    summary_text = build_summary_text(
        passed,
        validation_notes,
        rule_total_rows,
        pair_rows,
        period_rows,
        manifest_validation_row,
    )
    write_text_report(output_dir / "monthly_endpoint_validation_summary.txt", summary_text)

    print("")
    print("Monthly TRACE endpoint-candidate full validation")
    print(f"  validation passed: {passed}")
    print(f"  manifest months: {len(unique_manifest_keys):,}")
    print(f"  output files readable: {manifest_validation_row['n_output_files_readable']:,}")
    print(f"  total endpoint rows: {parquet_total_endpoint_rows:,}")
    for rule_id in EXPECTED_RULES:
        row = rule_total_lookup.get(rule_id, {})
        print(
            f"  {rule_id}: {to_int(row.get('n_endpoint_rows')):,} endpoints; "
            f"{to_int(row.get('n_return_ready_endpoint_rows')):,} return-ready"
        )
    print(
        "  duplicate endpoint keys: "
        f"{sum(to_int(row['n_duplicate_endpoint_keys']) for row in period_rows):,}"
    )
    print(
        "  date-window violations: "
        f"{sum(to_int(row['n_endpoint_date_window_violations']) for row in period_rows):,}"
    )
    print(
        "  method mismatches: "
        f"{sum(to_int(row['n_price_method_mismatches']) for row in period_rows):,}"
    )
    print(f"  output folder: {output_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
