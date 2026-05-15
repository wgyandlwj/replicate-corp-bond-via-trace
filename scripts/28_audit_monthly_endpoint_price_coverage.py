#!/usr/bin/env python3
"""Audit monthly endpoint price availability from daily TRACE candidates.

This script is a read-only audit. It reads the approved daily price-candidate
panel and writes coverage diagnostics for possible monthly endpoint price
rules. It does not create a production endpoint panel, construct returns, cap
prices, exclude 144A bonds, or filter on grade.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


PRICE_METHODS = ["last_price", "median_price", "vwap_price"]
ENDPOINT_WINDOWS = [
    ("exact_month_end", None),
    ("within_1_weekday_business_day", 1),
    ("within_5_weekday_business_days", 5),
    ("within_10_weekday_business_days", 10),
]
SAMPLE_PERIODS = [
    ("full_available", "2002-08", "2020-09"),
    ("target_2003_08_to_2020_09", "2003-08", "2020-09"),
]
RECOMMENDED_RULES = [
    ("median_price", "within_5_weekday_business_days"),
    ("vwap_price", "within_5_weekday_business_days"),
    ("last_price", "within_5_weekday_business_days"),
    ("median_price", "within_10_weekday_business_days"),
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
        description="Audit monthly endpoint coverage from daily TRACE candidates."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/derived/daily_prices/trace/_daily_price_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/monthly_endpoint_coverage"),
    )
    parser.add_argument("--start-year", type=int, default=2002)
    parser.add_argument("--start-month", type=int, default=7)
    parser.add_argument("--end-year", type=int, default=2020)
    parser.add_argument("--end-month", type=int, default=9)
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_monthly_endpoint_coverage_duckdb"),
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
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["year"] = to_int(row.get("year"))
        row["month"] = to_int(row.get("month"))
        row["year_month"] = f"{row['year']:04d}-{row['month']:02d}"
    return rows


def selected_manifest_paths(
    manifest_rows: list[dict[str, Any]], months: list[MonthTarget]
) -> list[Path]:
    expected = {target.year_month for target in months}
    paths: list[Path] = []
    missing: list[str] = []
    for year_month in sorted(expected):
        rows = [row for row in manifest_rows if row["year_month"] == year_month]
        if not rows:
            missing.append(year_month)
            continue
        path_text = str(rows[0].get("output_path", "")).strip()
        path = Path(path_text)
        if not path.exists():
            raise FileNotFoundError(f"Daily price candidate file missing: {path}")
        paths.append(path)
    if missing:
        raise ValueError(f"Missing manifest months: {', '.join(missing[:10])}")
    return paths


def create_calendar(con: duckdb.DuckDBPyConnection, months: list[MonthTarget]) -> None:
    start_date = f"{months[0].year:04d}-{months[0].month:02d}-01"
    end_year, end_month = months[-1].year, months[-1].month
    if end_month == 12:
        after_end = f"{end_year + 1:04d}-01-01"
    else:
        after_end = f"{end_year:04d}-{end_month + 1:02d}-01"
    con.execute("DROP TABLE IF EXISTS calendar_days")
    con.execute(
        f"""
        CREATE TEMP TABLE calendar_days AS
        WITH days AS (
            SELECT CAST(generate_series AS DATE) AS date_day
            FROM generate_series(
                DATE {qstr(start_date)},
                DATE {qstr(after_end)} - INTERVAL '1 day',
                INTERVAL '1 day'
            )
        )
        SELECT
            date_day,
            (strftime(date_day, '%w') NOT IN ('0', '6')) AS is_weekday,
            sum(CASE WHEN strftime(date_day, '%w') NOT IN ('0', '6')
                THEN 1 ELSE 0 END)
                OVER (ORDER BY date_day ROWS UNBOUNDED PRECEDING)
                AS business_day_index
        FROM days
        """
    )


def create_daily_base(
    con: duckdb.DuckDBPyConnection, paths: list[Path], months: list[MonthTarget]
) -> None:
    start_date = f"{months[0].year:04d}-{months[0].month:02d}-01"
    end_year, end_month = months[-1].year, months[-1].month
    if end_month == 12:
        after_end = f"{end_year + 1:04d}-01-01"
    else:
        after_end = f"{end_year:04d}-{end_month + 1:02d}-01"
    con.execute("DROP TABLE IF EXISTS daily_base")
    con.execute(
        f"""
        CREATE TEMP TABLE daily_base AS
        SELECT
            cusip_id,
            bond_sym_id,
            try_cast(trade_date AS DATE) AS trade_date,
            year_month,
            n_trades,
            last_price,
            median_price,
            vwap_price,
            cpn_type_cd,
            grade,
            ind_144a,
            master_resolution_method,
            return_ready_flag
        FROM {parquet_source(paths)}
        WHERE try_cast(trade_date AS DATE) >= DATE {qstr(start_date)}
          AND try_cast(trade_date AS DATE) < DATE {qstr(after_end)}
        """
    )


def create_endpoint_table(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("DROP TABLE IF EXISTS endpoint_candidates")
    con.execute(
        """
        CREATE TEMP TABLE endpoint_candidates (
            price_method VARCHAR,
            endpoint_window VARCHAR,
            cusip_id VARCHAR,
            bond_sym_id VARCHAR,
            year_month VARCHAR,
            endpoint_trade_date DATE,
            month_end_date DATE,
            staleness_days BIGINT,
            weekday_business_days_to_month_end BIGINT,
            endpoint_price DOUBLE,
            return_ready_flag BOOLEAN,
            cpn_type_cd VARCHAR,
            grade VARCHAR,
            ind_144a VARCHAR,
            master_resolution_method VARCHAR
        )
        """
    )


def insert_endpoint_candidates(
    con: duckdb.DuckDBPyConnection, price_method: str, endpoint_window: str, max_bdays: int | None
) -> None:
    if max_bdays is None:
        condition = "endpoint_trade_date = month_end_date"
    else:
        condition = f"weekday_business_days_to_month_end <= {max_bdays}"
    con.execute(
        f"""
        INSERT INTO endpoint_candidates
        WITH candidates AS (
            SELECT
                {qstr(price_method)} AS price_method,
                {qstr(endpoint_window)} AS endpoint_window,
                d.cusip_id,
                d.bond_sym_id,
                d.year_month,
                d.trade_date AS endpoint_trade_date,
                last_day(d.trade_date) AS month_end_date,
                date_diff('day', d.trade_date, last_day(d.trade_date))::BIGINT
                    AS staleness_days,
                (
                    cm.business_day_index - ct.business_day_index
                )::BIGINT AS weekday_business_days_to_month_end,
                d.{price_method} AS endpoint_price,
                d.return_ready_flag,
                d.cpn_type_cd,
                d.grade,
                d.ind_144a,
                d.master_resolution_method
            FROM daily_base d
            JOIN calendar_days ct
              ON d.trade_date = ct.date_day
            JOIN calendar_days cm
              ON last_day(d.trade_date) = cm.date_day
            WHERE d.{price_method} IS NOT NULL
        ),
        windowed AS (
            SELECT
                *,
                row_number() OVER (
                    PARTITION BY cusip_id, bond_sym_id, year_month
                    ORDER BY endpoint_trade_date DESC
                ) AS rn
            FROM candidates
            WHERE {condition}
        )
        SELECT
            price_method,
            endpoint_window,
            cusip_id,
            bond_sym_id,
            year_month,
            endpoint_trade_date,
            month_end_date,
            staleness_days,
            weekday_business_days_to_month_end,
            endpoint_price,
            return_ready_flag,
            cpn_type_cd,
            grade,
            ind_144a,
            master_resolution_method
        FROM windowed
        WHERE rn = 1
        """
    )


def coverage_by_method_window(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        """
        SELECT
            price_method,
            endpoint_window,
            count(*)::BIGINT AS n_endpoint_bond_months,
            sum(CASE WHEN coalesce(return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_return_ready_endpoint_bond_months,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
            min(staleness_days)::BIGINT AS staleness_min,
            quantile_cont(staleness_days, 0.25) AS staleness_p25,
            quantile_cont(staleness_days, 0.50) AS staleness_p50,
            quantile_cont(staleness_days, 0.75) AS staleness_p75,
            quantile_cont(staleness_days, 0.95) AS staleness_p95,
            max(staleness_days)::BIGINT AS staleness_max,
            sum(CASE WHEN endpoint_price < 1 THEN 1 ELSE 0 END)::BIGINT
                AS n_price_lt_1,
            sum(CASE WHEN endpoint_price < 10 THEN 1 ELSE 0 END)::BIGINT
                AS n_price_lt_10,
            sum(CASE WHEN endpoint_price > 200 THEN 1 ELSE 0 END)::BIGINT
                AS n_price_gt_200,
            sum(CASE WHEN endpoint_price > 500 THEN 1 ELSE 0 END)::BIGINT
                AS n_price_gt_500,
            sum(CASE WHEN endpoint_price > 1000 THEN 1 ELSE 0 END)::BIGINT
                AS n_price_gt_1000,
            sum(CASE WHEN endpoint_price > 0 THEN 1 ELSE 0 END)::BIGINT
                AS n_valid_price_gt_0,
            sum(CASE WHEN endpoint_price >= 1 AND endpoint_price <= 200
                THEN 1 ELSE 0 END)::BIGINT AS n_valid_1_200,
            sum(CASE WHEN endpoint_price >= 1 AND endpoint_price <= 500
                THEN 1 ELSE 0 END)::BIGINT AS n_valid_1_500,
            sum(CASE WHEN endpoint_price >= 10 AND endpoint_price <= 200
                THEN 1 ELSE 0 END)::BIGINT AS n_valid_10_200,
            sum(CASE WHEN endpoint_price >= 10 AND endpoint_price <= 500
                THEN 1 ELSE 0 END)::BIGINT AS n_valid_10_500
        FROM endpoint_candidates
        GROUP BY price_method, endpoint_window
        ORDER BY
            price_method,
            CASE endpoint_window
                WHEN 'exact_month_end' THEN 0
                WHEN 'within_1_weekday_business_day' THEN 1
                WHEN 'within_5_weekday_business_days' THEN 5
                WHEN 'within_10_weekday_business_days' THEN 10
                ELSE 99
            END
        """
    )


def coverage_by_calendar_month(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        """
        SELECT
            year_month,
            price_method,
            endpoint_window,
            count(*)::BIGINT AS n_endpoint_bond_months,
            sum(CASE WHEN coalesce(return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_return_ready_endpoint_bond_months,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            quantile_cont(staleness_days, 0.50) AS staleness_median,
            quantile_cont(staleness_days, 0.95) AS staleness_p95,
            sum(CASE WHEN endpoint_price < 1 THEN 1 ELSE 0 END)::BIGINT
                AS n_price_lt_1,
            sum(CASE WHEN endpoint_price < 10 THEN 1 ELSE 0 END)::BIGINT
                AS n_price_lt_10,
            sum(CASE WHEN endpoint_price > 200 THEN 1 ELSE 0 END)::BIGINT
                AS n_price_gt_200,
            sum(CASE WHEN endpoint_price > 500 THEN 1 ELSE 0 END)::BIGINT
                AS n_price_gt_500,
            sum(CASE WHEN endpoint_price > 1000 THEN 1 ELSE 0 END)::BIGINT
                AS n_price_gt_1000
        FROM endpoint_candidates
        GROUP BY year_month, price_method, endpoint_window
        ORDER BY
            year_month,
            price_method,
            CASE endpoint_window
                WHEN 'exact_month_end' THEN 0
                WHEN 'within_1_weekday_business_day' THEN 1
                WHEN 'within_5_weekday_business_days' THEN 5
                WHEN 'within_10_weekday_business_days' THEN 10
                ELSE 99
            END
        """
    )


def staleness_distribution(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        """
        SELECT
            price_method,
            endpoint_window,
            staleness_days,
            count(*)::BIGINT AS n_endpoint_bond_months
        FROM endpoint_candidates
        GROUP BY price_method, endpoint_window, staleness_days
        ORDER BY price_method, endpoint_window, staleness_days
        """
    )


def endpoint_outlier_sample(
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
                cusip_id,
                bond_sym_id,
                year_month,
                price_method,
                endpoint_window,
                endpoint_trade_date,
                month_end_date,
                staleness_days,
                endpoint_price,
                return_ready_flag,
                cpn_type_cd,
                grade,
                ind_144a,
                master_resolution_method,
                CASE
                    WHEN endpoint_price > 1000 THEN 'gt_1000'
                    WHEN endpoint_price > 500 THEN 'gt_500'
                    WHEN endpoint_price > 200 THEN 'gt_200'
                    WHEN endpoint_price < 1 THEN 'lt_1'
                    WHEN endpoint_price < 10 THEN 'lt_10'
                    ELSE 'other'
                END AS sample_bucket
            FROM endpoint_candidates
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
                    ORDER BY year_month, price_method, endpoint_window,
                             endpoint_trade_date, cusip_id, bond_sym_id
                ) AS sample_rank
            FROM source
        )
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            price_method,
            endpoint_window,
            endpoint_trade_date,
            month_end_date,
            staleness_days,
            endpoint_price,
            return_ready_flag,
            cpn_type_cd,
            grade,
            ind_144a,
            master_resolution_method
        FROM ranked
        WHERE sample_rank <= {per_bucket}
        ORDER BY sample_bucket, year_month, price_method, endpoint_window,
                 endpoint_trade_date, cusip_id, bond_sym_id
        LIMIT {sample_size}
        """
    )


def flag_counts(prefix: str) -> str:
    return (
        f"lt1={{{prefix}_lt_1:,}};lt10={{{prefix}_lt_10:,}};"
        f"gt200={{{prefix}_gt_200:,}};gt500={{{prefix}_gt_500:,}};"
        f"gt1000={{{prefix}_gt_1000:,}}"
    )


def pair_coverage(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    sample_values = ", ".join(
        f"({qstr(name)}, {qstr(start)}, {qstr(end)})"
        for name, start, end in SAMPLE_PERIODS
    )
    rows = fetch_dicts(
        con,
        f"""
        WITH sample_periods(sample_period, start_month, end_month) AS (
            VALUES {sample_values}
        ),
        current_denoms AS (
            SELECT
                sp.sample_period,
                e.price_method,
                e.endpoint_window,
                count(*)::BIGINT AS current_endpoint_count
            FROM sample_periods sp
            JOIN endpoint_candidates e
              ON e.year_month >= sp.start_month
             AND e.year_month <= sp.end_month
            GROUP BY sp.sample_period, e.price_method, e.endpoint_window
        ),
        pairs AS (
            SELECT
                sp.sample_period,
                e.price_method,
                e.endpoint_window,
                e.cusip_id,
                e.bond_sym_id,
                b.endpoint_price AS begin_endpoint_price,
                e.endpoint_price AS end_endpoint_price,
                b.return_ready_flag AS begin_return_ready_flag,
                e.return_ready_flag AS end_return_ready_flag
            FROM sample_periods sp
            JOIN endpoint_candidates e
              ON e.year_month >= sp.start_month
             AND e.year_month <= sp.end_month
            JOIN endpoint_candidates b
              ON b.price_method = e.price_method
             AND b.endpoint_window = e.endpoint_window
             AND b.cusip_id = e.cusip_id
             AND b.bond_sym_id = e.bond_sym_id
             AND b.year_month = strftime(
                    CAST(
                        strptime(e.year_month || '-01', '%Y-%m-%d')
                        - INTERVAL '1 month' AS DATE
                    ),
                    '%Y-%m'
                )
        ),
        pair_counts AS (
            SELECT
                sample_period,
                price_method,
                endpoint_window,
                count(*)::BIGINT AS n_pair_eligible_bond_months,
                sum(CASE
                    WHEN coalesce(begin_return_ready_flag, false)
                     AND coalesce(end_return_ready_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT
                    AS n_return_ready_pair_eligible_bond_months,
                count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
                count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
                sum(CASE
                    WHEN begin_endpoint_price >= 1 AND begin_endpoint_price <= 200
                     AND end_endpoint_price >= 1 AND end_endpoint_price <= 200
                    THEN 1 ELSE 0 END)::BIGINT AS n_valid_1_200_pairs,
                sum(CASE
                    WHEN begin_endpoint_price >= 1 AND begin_endpoint_price <= 500
                     AND end_endpoint_price >= 1 AND end_endpoint_price <= 500
                    THEN 1 ELSE 0 END)::BIGINT AS n_valid_1_500_pairs,
                sum(CASE
                    WHEN begin_endpoint_price >= 10 AND begin_endpoint_price <= 200
                     AND end_endpoint_price >= 10 AND end_endpoint_price <= 200
                    THEN 1 ELSE 0 END)::BIGINT AS n_valid_10_200_pairs,
                sum(CASE
                    WHEN begin_endpoint_price >= 10 AND begin_endpoint_price <= 500
                     AND end_endpoint_price >= 10 AND end_endpoint_price <= 500
                    THEN 1 ELSE 0 END)::BIGINT AS n_valid_10_500_pairs,
                sum(CASE WHEN begin_endpoint_price < 1 THEN 1 ELSE 0 END)::BIGINT
                    AS begin_lt_1,
                sum(CASE WHEN begin_endpoint_price < 10 THEN 1 ELSE 0 END)::BIGINT
                    AS begin_lt_10,
                sum(CASE WHEN begin_endpoint_price > 200 THEN 1 ELSE 0 END)::BIGINT
                    AS begin_gt_200,
                sum(CASE WHEN begin_endpoint_price > 500 THEN 1 ELSE 0 END)::BIGINT
                    AS begin_gt_500,
                sum(CASE WHEN begin_endpoint_price > 1000 THEN 1 ELSE 0 END)::BIGINT
                    AS begin_gt_1000,
                sum(CASE WHEN end_endpoint_price < 1 THEN 1 ELSE 0 END)::BIGINT
                    AS end_lt_1,
                sum(CASE WHEN end_endpoint_price < 10 THEN 1 ELSE 0 END)::BIGINT
                    AS end_lt_10,
                sum(CASE WHEN end_endpoint_price > 200 THEN 1 ELSE 0 END)::BIGINT
                    AS end_gt_200,
                sum(CASE WHEN end_endpoint_price > 500 THEN 1 ELSE 0 END)::BIGINT
                    AS end_gt_500,
                sum(CASE WHEN end_endpoint_price > 1000 THEN 1 ELSE 0 END)::BIGINT
                    AS end_gt_1000
            FROM pairs
            GROUP BY sample_period, price_method, endpoint_window
        )
        SELECT
            cd.sample_period,
            cd.price_method,
            cd.endpoint_window,
            coalesce(pc.n_pair_eligible_bond_months, 0)::BIGINT
                AS n_pair_eligible_bond_months,
            coalesce(pc.n_return_ready_pair_eligible_bond_months, 0)::BIGINT
                AS n_return_ready_pair_eligible_bond_months,
            coalesce(pc.n_unique_cusip_id, 0)::BIGINT AS n_unique_cusip_id,
            coalesce(pc.n_unique_bond_sym_id, 0)::BIGINT AS n_unique_bond_sym_id,
            CASE
                WHEN cd.current_endpoint_count > 0
                THEN coalesce(pc.n_pair_eligible_bond_months, 0)::DOUBLE
                   / cd.current_endpoint_count
                ELSE NULL
            END AS share_current_endpoints_with_previous,
            coalesce(pc.n_valid_1_200_pairs, 0)::BIGINT AS n_valid_1_200_pairs,
            coalesce(pc.n_valid_1_500_pairs, 0)::BIGINT AS n_valid_1_500_pairs,
            coalesce(pc.n_valid_10_200_pairs, 0)::BIGINT AS n_valid_10_200_pairs,
            coalesce(pc.n_valid_10_500_pairs, 0)::BIGINT AS n_valid_10_500_pairs,
            coalesce(pc.begin_lt_1, 0)::BIGINT AS begin_lt_1,
            coalesce(pc.begin_lt_10, 0)::BIGINT AS begin_lt_10,
            coalesce(pc.begin_gt_200, 0)::BIGINT AS begin_gt_200,
            coalesce(pc.begin_gt_500, 0)::BIGINT AS begin_gt_500,
            coalesce(pc.begin_gt_1000, 0)::BIGINT AS begin_gt_1000,
            coalesce(pc.end_lt_1, 0)::BIGINT AS end_lt_1,
            coalesce(pc.end_lt_10, 0)::BIGINT AS end_lt_10,
            coalesce(pc.end_gt_200, 0)::BIGINT AS end_gt_200,
            coalesce(pc.end_gt_500, 0)::BIGINT AS end_gt_500,
            coalesce(pc.end_gt_1000, 0)::BIGINT AS end_gt_1000
        FROM current_denoms cd
        LEFT JOIN pair_counts pc
          ON cd.sample_period = pc.sample_period
         AND cd.price_method = pc.price_method
         AND cd.endpoint_window = pc.endpoint_window
        ORDER BY
            cd.sample_period,
            cd.price_method,
            CASE cd.endpoint_window
                WHEN 'exact_month_end' THEN 0
                WHEN 'within_1_weekday_business_day' THEN 1
                WHEN 'within_5_weekday_business_days' THEN 5
                WHEN 'within_10_weekday_business_days' THEN 10
                ELSE 99
            END
        """
    )
    for row in rows:
        row["begin_endpoint_flag_counts"] = flag_counts("begin").format(**row)
        row["end_endpoint_flag_counts"] = flag_counts("end").format(**row)
    return rows


def build_recommendation(
    coverage_rows: list[dict[str, Any]], pair_rows: list[dict[str, Any]]
) -> str:
    coverage_lookup = {
        (row["price_method"], row["endpoint_window"]): row for row in coverage_rows
    }
    pair_lookup = {
        (row["sample_period"], row["price_method"], row["endpoint_window"]): row
        for row in pair_rows
    }
    lines = [
        "Monthly Endpoint Price Coverage Recommendation",
        "",
        "This is a read-only endpoint coverage audit. No production monthly",
        "endpoint panel, returns, price caps, 144A exclusions, or grade filters",
        "have been applied.",
        "",
        "Business-day approximation:",
        "- Endpoint date is calendar month-end.",
        "- Weekday-business-day windows ignore Saturdays and Sundays only.",
        "- No exchange or TRACE holiday calendar is applied.",
        "",
        "Candidate rules recommended for pilot endpoint construction:",
    ]
    for method, window in RECOMMENDED_RULES:
        coverage = coverage_lookup.get((method, window), {})
        pair = pair_lookup.get(("target_2003_08_to_2020_09", method, window), {})
        lines.append(
            "- "
            f"{method} / {window}: "
            f"endpoints={to_int(coverage.get('n_endpoint_bond_months')):,}, "
            f"target return-ready pairs="
            f"{to_int(pair.get('n_return_ready_pair_eligible_bond_months')):,}, "
            f"valid 1-500 pairs={to_int(pair.get('n_valid_1_500_pairs')):,}"
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "- Exact calendar month-end is useful as a benchmark but is expected",
            "  to be sparse when month-end falls on a weekend or when bonds do",
            "  not trade that day.",
            "- Five weekday-business-day windows provide a practical first",
            "  endpoint candidate set while keeping staleness controlled.",
            "- Ten weekday-business-day windows should be tested as a coverage",
            "  sensitivity, not chosen as final canonical policy yet.",
            "- Low/high endpoint prices remain validation flags. They should be",
            "  examined during pilot endpoint construction, not silently capped",
            "  here.",
            "- The target final paper sample is much smaller later because",
            "  returns, excess returns, characteristics, and additional filters",
            "  still need to be applied. Do not force endpoint coverage to match",
            "  the paper at this stage.",
            "",
            "Recommended next step:",
            "Construct a small pilot monthly endpoint panel for the candidate",
            "rules above, then audit endpoint-to-endpoint price changes before",
            "any coupon-adjusted return construction.",
            "",
        ]
    )
    return "\n".join(lines)


def print_terminal_summary(
    coverage_rows: list[dict[str, Any]], pair_rows: list[dict[str, Any]]
) -> None:
    print("")
    print("Monthly endpoint coverage audit")
    print("  endpoint coverage by method/window:")
    for row in coverage_rows:
        print(
            "    "
            f"{row['price_method']} / {row['endpoint_window']}: "
            f"{to_int(row['n_endpoint_bond_months']):,} endpoints, "
            f"{to_int(row['n_return_ready_endpoint_bond_months']):,} return-ready"
        )
    print("  target-period return-ready pair counts:")
    for row in pair_rows:
        if row["sample_period"] != "target_2003_08_to_2020_09":
            continue
        print(
            "    "
            f"{row['price_method']} / {row['endpoint_window']}: "
            f"{to_int(row['n_return_ready_pair_eligible_bond_months']):,} "
            "return-ready pairs"
        )
    worst = sorted(
        coverage_rows,
        key=lambda row: (
            -to_int(row["n_price_lt_10"]) - to_int(row["n_price_gt_200"]),
            row["price_method"],
            row["endpoint_window"],
        ),
    )[:5]
    print("  worst endpoint price-flag combinations:")
    for row in worst:
        print(
            "    "
            f"{row['price_method']} / {row['endpoint_window']}: "
            f"lt10={to_int(row['n_price_lt_10']):,}, "
            f"gt200={to_int(row['n_price_gt_200']):,}, "
            f"gt500={to_int(row['n_price_gt_500']):,}, "
            f"gt1000={to_int(row['n_price_gt_1000']):,}"
        )
    print("  next pilot rules:")
    for method, window in RECOMMENDED_RULES:
        print(f"    {method} / {window}")


def main() -> int:
    args = parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(f"Daily price manifest not found: {args.manifest}")

    months = target_months(args)
    manifest_rows = read_manifest(args.manifest)
    paths = selected_manifest_paths(manifest_rows, months)

    con = duckdb.connect()
    configure_duckdb(con, args)
    create_calendar(con, months)
    create_daily_base(con, paths, months)
    create_endpoint_table(con)
    for price_method in PRICE_METHODS:
        for endpoint_window, max_bdays in ENDPOINT_WINDOWS:
            insert_endpoint_candidates(con, price_method, endpoint_window, max_bdays)

    coverage_rows = coverage_by_method_window(con)
    calendar_rows = coverage_by_calendar_month(con)
    pair_rows = pair_coverage(con)
    staleness_rows = staleness_distribution(con)
    sample_rows = endpoint_outlier_sample(con, args.outlier_sample_size)
    recommendation_text = build_recommendation(coverage_rows, pair_rows)

    output_dir = args.output_dir
    write_dict_report(
        output_dir / "monthly_endpoint_coverage_by_method_window.csv",
        coverage_rows,
        [
            "price_method",
            "endpoint_window",
            "n_endpoint_bond_months",
            "n_return_ready_endpoint_bond_months",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "staleness_min",
            "staleness_p25",
            "staleness_p50",
            "staleness_p75",
            "staleness_p95",
            "staleness_max",
            "n_price_lt_1",
            "n_price_lt_10",
            "n_price_gt_200",
            "n_price_gt_500",
            "n_price_gt_1000",
            "n_valid_price_gt_0",
            "n_valid_1_200",
            "n_valid_1_500",
            "n_valid_10_200",
            "n_valid_10_500",
        ],
    )
    write_dict_report(
        output_dir / "monthly_endpoint_coverage_by_calendar_month.csv",
        calendar_rows,
        [
            "year_month",
            "price_method",
            "endpoint_window",
            "n_endpoint_bond_months",
            "n_return_ready_endpoint_bond_months",
            "n_unique_cusip_id",
            "staleness_median",
            "staleness_p95",
            "n_price_lt_1",
            "n_price_lt_10",
            "n_price_gt_200",
            "n_price_gt_500",
            "n_price_gt_1000",
        ],
    )
    write_dict_report(
        output_dir / "monthly_endpoint_pair_coverage.csv",
        pair_rows,
        [
            "price_method",
            "endpoint_window",
            "sample_period",
            "n_pair_eligible_bond_months",
            "n_return_ready_pair_eligible_bond_months",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "share_current_endpoints_with_previous",
            "n_valid_1_200_pairs",
            "n_valid_1_500_pairs",
            "n_valid_10_200_pairs",
            "n_valid_10_500_pairs",
            "begin_endpoint_flag_counts",
            "end_endpoint_flag_counts",
        ],
    )
    write_dict_report(
        output_dir / "monthly_endpoint_staleness_distribution.csv",
        staleness_rows,
        [
            "price_method",
            "endpoint_window",
            "staleness_days",
            "n_endpoint_bond_months",
        ],
    )
    write_dict_report(
        output_dir / "monthly_endpoint_outlier_sample.csv",
        sample_rows,
        [
            "cusip_id",
            "bond_sym_id",
            "year_month",
            "price_method",
            "endpoint_window",
            "endpoint_trade_date",
            "month_end_date",
            "staleness_days",
            "endpoint_price",
            "return_ready_flag",
            "cpn_type_cd",
            "grade",
            "ind_144a",
            "master_resolution_method",
        ],
    )
    write_text_report(output_dir / "monthly_endpoint_recommendation.txt", recommendation_text)

    print_terminal_summary(coverage_rows, pair_rows)
    print(f"  output folder: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
