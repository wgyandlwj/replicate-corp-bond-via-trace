#!/usr/bin/env python3
"""Validate the full monthly TRACE endpoint-pair candidate layer.

This script is read-only with respect to endpoint-pair parquet files. It does
not construct price returns, coupon cash flows, total returns, excess returns,
price caps, pair filters, 144A exclusions, grade filters, or a final canonical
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
EXPECTED_START_MONTH = 8
EXPECTED_END_YEAR = 2020
EXPECTED_END_MONTH = 9
EXPECTED_MONTHS = 218
EXPECTED_RULES = ["last_w5", "median_w5", "vwap_w5", "median_w10"]
EXPECTED_TARGET_RETURN_READY = {
    "last_w5": 1_605_614,
    "median_w5": 1_605_614,
    "vwap_w5": 1_605_614,
    "median_w10": 1_981_475,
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
RULE_MANIFEST_COLUMNS = {
    "last_w5": "n_last_w5_pairs",
    "median_w5": "n_median_w5_pairs",
    "vwap_w5": "n_vwap_w5_pairs",
    "median_w10": "n_median_w10_pairs",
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
        description="Validate full monthly TRACE endpoint-pair candidate layer."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_prices/trace/endpoint_pairs/"
            "_monthly_endpoint_pairs_manifest.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/monthly_endpoint_pairs_full_validation"),
    )
    parser.add_argument("--start-year", type=int, default=EXPECTED_START_YEAR)
    parser.add_argument("--start-month", type=int, default=EXPECTED_START_MONTH)
    parser.add_argument("--end-year", type=int, default=EXPECTED_END_YEAR)
    parser.add_argument("--end-month", type=int, default=EXPECTED_END_MONTH)
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_monthly_endpoint_pair_validation_duckdb"),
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


def previous_year_month(year_month: str) -> str:
    year = int(year_month[:4])
    month = int(year_month[5:7])
    if month == 1:
        return f"{year - 1:04d}-12"
    return f"{year:04d}-{month - 1:02d}"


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
        raise ValueError("No endpoint-pair parquet paths supplied")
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
            for column in [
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
            ]:
                row[column] = to_int(raw.get(column))
            rows.append(row)
    return rows


def manifest_lookup(rows: list[dict[str, Any]]) -> dict[tuple[int, int], dict[str, Any]]:
    return {(row["year"], row["month"]): row for row in rows}


def duplicate_month_count(rows: list[dict[str, Any]]) -> int:
    counts: dict[tuple[int, int], int] = {}
    for row in rows:
        key = row["year"], row["month"]
        counts[key] = counts.get(key, 0) + 1
    return sum(1 for count in counts.values() if count > 1)


def unexpected_months(
    manifest_rows: list[dict[str, Any]], expected_keys: set[tuple[int, int]]
) -> list[str]:
    labels: list[str] = []
    for row in manifest_rows:
        key = row["year"], row["month"]
        if key not in expected_keys:
            labels.append(row["year_month"])
    return sorted(set(labels))


def forbidden_return_columns(columns: list[str]) -> list[str]:
    forbidden: list[str] = []
    for column in columns:
        lower = column.lower()
        if "return_ready" in lower:
            continue
        if (
            "price_return" in lower
            or "total_return" in lower
            or "excess_return" in lower
            or "coupon_return" in lower
            or "coupon_cash_flow" in lower
            or lower.endswith("_ret")
            or lower == "ret"
        ):
            forbidden.append(column)
    return forbidden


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


def create_all_pairs(con: duckdb.DuckDBPyConnection, paths: list[Path]) -> None:
    con.execute("DROP TABLE IF EXISTS all_pairs")
    con.execute(
        f"""
        CREATE TEMP TABLE all_pairs AS
        SELECT *
        FROM {parquet_source(paths)}
        """
    )


def all_pair_columns(con: duckdb.DuckDBPyConnection) -> list[str]:
    return [row[1] for row in con.execute("PRAGMA table_info(all_pairs)").fetchall()]


def period_stats(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        WITH duplicate_counts AS (
            SELECT year_month, rule_id, count(*)::BIGINT AS n_duplicate_pair_keys
            FROM (
                SELECT year_month, rule_id, cusip_id, bond_sym_id
                FROM all_pairs
                GROUP BY year_month, rule_id, cusip_id, bond_sym_id
                HAVING count(*) > 1
            )
            GROUP BY year_month, rule_id
        )
        SELECT
            p.year_month,
            p.rule_id,
            count(*)::BIGINT AS parquet_pair_rows,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
            sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_pair_return_ready_rows,
            coalesce(max(d.n_duplicate_pair_keys), 0)::BIGINT
                AS n_duplicate_pair_keys,
            sum(CASE
                WHEN previous_year_month <> strftime(
                    CAST(
                        strptime(p.year_month || '-01', '%Y-%m-%d')
                        - INTERVAL '1 month' AS DATE
                    ),
                    '%Y-%m'
                )
                THEN 1 ELSE 0 END)::BIGINT AS n_bad_previous_month_links,
            sum(CASE
                WHEN begin_endpoint_trade_date IS NULL
                  OR begin_month_end_date IS NULL
                  OR begin_price IS NULL
                  OR begin_cpn_rt IS NULL
                  OR begin_cpn_type_cd IS NULL
                  OR begin_mtrty_dt IS NULL
                THEN 1 ELSE 0 END)::BIGINT AS n_missing_begin_endpoint_fields,
            sum(CASE
                WHEN end_endpoint_trade_date IS NULL
                  OR end_month_end_date IS NULL
                  OR end_price IS NULL
                  OR end_cpn_rt IS NULL
                  OR end_cpn_type_cd IS NULL
                  OR end_mtrty_dt IS NULL
                THEN 1 ELSE 0 END)::BIGINT AS n_missing_end_endpoint_fields,
            quantile_cont(begin_staleness_calendar_days, 0.50)
                AS begin_staleness_calendar_p50,
            quantile_cont(begin_staleness_calendar_days, 0.95)
                AS begin_staleness_calendar_p95,
            quantile_cont(end_staleness_calendar_days, 0.50)
                AS end_staleness_calendar_p50,
            quantile_cont(end_staleness_calendar_days, 0.95)
                AS end_staleness_calendar_p95,
            quantile_cont(begin_staleness_weekday_business_days, 0.50)
                AS begin_staleness_bd_p50,
            quantile_cont(begin_staleness_weekday_business_days, 0.95)
                AS begin_staleness_bd_p95,
            quantile_cont(end_staleness_weekday_business_days, 0.50)
                AS end_staleness_bd_p50,
            quantile_cont(end_staleness_weekday_business_days, 0.95)
                AS end_staleness_bd_p95,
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
        FROM all_pairs p
        LEFT JOIN duplicate_counts d
          ON d.year_month = p.year_month
         AND d.rule_id = p.rule_id
        GROUP BY p.year_month, p.rule_id
        ORDER BY
            p.year_month,
            CASE p.rule_id
                WHEN 'last_w5' THEN 1
                WHEN 'median_w5' THEN 2
                WHEN 'vwap_w5' THEN 3
                WHEN 'median_w10' THEN 4
                ELSE 99
            END
        """
    )


def totals_by_year(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            substring(year_month, 1, 4) AS year,
            rule_id,
            count(*)::BIGINT AS n_pair_rows,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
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
        FROM all_pairs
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
            count(*)::BIGINT AS n_pair_rows,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
            sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_pair_return_ready_rows,
            sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::DOUBLE / nullif(count(*), 0)
                AS return_ready_share,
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
        FROM all_pairs
        GROUP BY rule_id
        ORDER BY {RULE_ORDER_SQL}
        """
    )


def target_period_coverage(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sample_period, start_month, end_month in SAMPLE_PERIODS:
        rows.extend(
            fetch_dicts(
                con,
                f"""
                SELECT
                    {qstr(sample_period)} AS sample_period,
                    rule_id,
                    count(*)::BIGINT AS n_pair_rows,
                    sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                        THEN 1 ELSE 0 END)::BIGINT AS n_pair_return_ready_rows,
                    count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
                    count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
                    sum(CASE WHEN coalesce(price_valid_positive_pair_flag, false)
                        THEN 1 ELSE 0 END)::BIGINT
                        AS n_price_valid_positive_pairs,
                    sum(CASE WHEN coalesce(price_valid_1_200_pair_flag, false)
                        THEN 1 ELSE 0 END)::BIGINT
                        AS n_price_valid_1_200_pairs,
                    sum(CASE WHEN coalesce(price_valid_1_500_pair_flag, false)
                        THEN 1 ELSE 0 END)::BIGINT
                        AS n_price_valid_1_500_pairs,
                    sum(CASE WHEN coalesce(price_valid_10_200_pair_flag, false)
                        THEN 1 ELSE 0 END)::BIGINT
                        AS n_price_valid_10_200_pairs,
                    sum(CASE WHEN coalesce(price_valid_10_500_pair_flag, false)
                        THEN 1 ELSE 0 END)::BIGINT
                        AS n_price_valid_10_500_pairs
                FROM all_pairs
                WHERE year_month BETWEEN {qstr(start_month)} AND {qstr(end_month)}
                GROUP BY rule_id
                ORDER BY {RULE_ORDER_SQL}
                """
            )
        )
    return rows


def price_flags_by_month(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            year_month,
            rule_id,
            count(*)::BIGINT AS n_pair_rows,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_lt_1, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_lt_1,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_lt_10, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_lt_10,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_200, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_gt_200,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_500, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_gt_500,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_1000, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_gt_1000,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_lt_10, false)
                THEN 1 ELSE 0 END)::DOUBLE / nullif(count(*), 0)
                AS share_either_endpoint_lt_10,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_200, false)
                THEN 1 ELSE 0 END)::DOUBLE / nullif(count(*), 0)
                AS share_either_endpoint_gt_200
        FROM all_pairs
        GROUP BY year_month, rule_id
        ORDER BY year_month, {RULE_ORDER_SQL}
        """
    )


def staleness_distribution(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            rule_id,
            begin_staleness_weekday_business_days,
            end_staleness_weekday_business_days,
            begin_staleness_calendar_days,
            end_staleness_calendar_days,
            count(*)::BIGINT AS n_pair_rows
        FROM all_pairs
        GROUP BY
            rule_id,
            begin_staleness_weekday_business_days,
            end_staleness_weekday_business_days,
            begin_staleness_calendar_days,
            end_staleness_calendar_days
        ORDER BY {RULE_ORDER_SQL},
                 begin_staleness_weekday_business_days,
                 end_staleness_weekday_business_days,
                 begin_staleness_calendar_days,
                 end_staleness_calendar_days
        """
    )


def field_stability(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            rule_id,
            count(*)::BIGINT AS n_pair_rows,
            sum(CASE WHEN coalesce(coupon_fields_stable_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_coupon_fields_stable,
            sum(CASE WHEN NOT coalesce(coupon_fields_stable_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_coupon_fields_changed,
            sum(CASE WHEN coalesce(maturity_stable_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_maturity_stable,
            sum(CASE WHEN NOT coalesce(maturity_stable_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_maturity_changed,
            sum(CASE WHEN coalesce(begin_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_begin_return_ready,
            sum(CASE WHEN coalesce(end_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_end_return_ready,
            sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_pair_return_ready
        FROM all_pairs
        GROUP BY rule_id
        ORDER BY {RULE_ORDER_SQL}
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
                    WHEN either_endpoint_price_flagged_gt_1000 THEN 'gt_1000'
                    WHEN either_endpoint_price_flagged_gt_500 THEN 'gt_500'
                    WHEN either_endpoint_price_flagged_gt_200 THEN 'gt_200'
                    WHEN either_endpoint_price_flagged_lt_1 THEN 'lt_1'
                    WHEN either_endpoint_price_flagged_lt_10 THEN 'lt_10'
                    ELSE 'other'
                END AS sample_bucket
            FROM all_pairs
            WHERE either_endpoint_price_flagged_lt_1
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
                    ORDER BY year_month, {RULE_ORDER_SQL}, cusip_id, bond_sym_id
                ) AS sample_rank
            FROM source
        )
        SELECT
            sample_bucket,
            cusip_id,
            bond_sym_id,
            year_month,
            previous_year_month,
            rule_id,
            begin_endpoint_trade_date,
            end_endpoint_trade_date,
            begin_price,
            end_price,
            begin_staleness_weekday_business_days,
            end_staleness_weekday_business_days,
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
            price_valid_10_500_pair_flag
        FROM ranked
        WHERE sample_rank <= {per_bucket}
        ORDER BY sample_bucket, year_month, {RULE_ORDER_SQL}, cusip_id, bond_sym_id
        LIMIT {sample_size}
        """
    )


def build_period_validation_rows(
    expected: list[MonthTarget],
    manifest_by_key: dict[tuple[int, int], dict[str, Any]],
    file_status_by_month: dict[str, dict[str, Any]],
    stats_by_month_rule: dict[tuple[str, str], dict[str, Any]],
    accidental_return_columns: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for target in expected:
        manifest_row = manifest_by_key.get((target.year, target.month), {})
        file_status = file_status_by_month.get(target.year_month, {})
        for rule_id in EXPECTED_RULES:
            stats = stats_by_month_rule.get((target.year_month, rule_id), {})
            manifest_pair_rows = to_int(
                manifest_row.get(RULE_MANIFEST_COLUMNS[rule_id])
            )
            parquet_pair_rows = to_int(stats.get("parquet_pair_rows"))
            rows.append(
                {
                    "year_month": target.year_month,
                    "rule_id": rule_id,
                    "manifest_status": manifest_row.get("status", ""),
                    "file_path": file_status.get("file_path", ""),
                    "file_exists": file_status.get("file_exists", False),
                    "file_readable": file_status.get("file_readable", False),
                    "manifest_pair_rows": manifest_pair_rows,
                    "parquet_pair_rows": parquet_pair_rows,
                    "rows_match_manifest": (
                        manifest_pair_rows == parquet_pair_rows
                        if file_status.get("file_readable", False)
                        else False
                    ),
                    "n_unique_cusip_id": to_int(stats.get("n_unique_cusip_id")),
                    "n_unique_bond_sym_id": to_int(stats.get("n_unique_bond_sym_id")),
                    "n_pair_return_ready_rows": to_int(
                        stats.get("n_pair_return_ready_rows")
                    ),
                    "n_duplicate_pair_keys": to_int(
                        stats.get("n_duplicate_pair_keys")
                    ),
                    "n_bad_previous_month_links": to_int(
                        stats.get("n_bad_previous_month_links")
                    ),
                    "n_missing_begin_endpoint_fields": to_int(
                        stats.get("n_missing_begin_endpoint_fields")
                    ),
                    "n_missing_end_endpoint_fields": to_int(
                        stats.get("n_missing_end_endpoint_fields")
                    ),
                    "n_accidental_return_columns": len(accidental_return_columns),
                    "begin_staleness_calendar_p50": stats.get(
                        "begin_staleness_calendar_p50"
                    ),
                    "begin_staleness_calendar_p95": stats.get(
                        "begin_staleness_calendar_p95"
                    ),
                    "end_staleness_calendar_p50": stats.get(
                        "end_staleness_calendar_p50"
                    ),
                    "end_staleness_calendar_p95": stats.get(
                        "end_staleness_calendar_p95"
                    ),
                    "begin_staleness_bd_p50": stats.get("begin_staleness_bd_p50"),
                    "begin_staleness_bd_p95": stats.get("begin_staleness_bd_p95"),
                    "end_staleness_bd_p50": stats.get("end_staleness_bd_p50"),
                    "end_staleness_bd_p95": stats.get("end_staleness_bd_p95"),
                    "n_price_valid_positive_pairs": to_int(
                        stats.get("n_price_valid_positive_pairs")
                    ),
                    "n_price_valid_1_200_pairs": to_int(
                        stats.get("n_price_valid_1_200_pairs")
                    ),
                    "n_price_valid_1_500_pairs": to_int(
                        stats.get("n_price_valid_1_500_pairs")
                    ),
                    "n_price_valid_10_200_pairs": to_int(
                        stats.get("n_price_valid_10_200_pairs")
                    ),
                    "n_price_valid_10_500_pairs": to_int(
                        stats.get("n_price_valid_10_500_pairs")
                    ),
                    "n_either_endpoint_lt_1": to_int(
                        stats.get("n_either_endpoint_lt_1")
                    ),
                    "n_either_endpoint_lt_10": to_int(
                        stats.get("n_either_endpoint_lt_10")
                    ),
                    "n_either_endpoint_gt_200": to_int(
                        stats.get("n_either_endpoint_gt_200")
                    ),
                    "n_either_endpoint_gt_500": to_int(
                        stats.get("n_either_endpoint_gt_500")
                    ),
                    "n_either_endpoint_gt_1000": to_int(
                        stats.get("n_either_endpoint_gt_1000")
                    ),
                }
            )
    return rows


def target_return_ready_mismatch_notes(
    coverage_rows: list[dict[str, Any]]
) -> list[str]:
    notes: list[str] = []
    for row in coverage_rows:
        if row["sample_period"] != "target_2003_08_to_2020_09":
            continue
        rule_id = row["rule_id"]
        expected = EXPECTED_TARGET_RETURN_READY.get(rule_id)
        actual = to_int(row.get("n_pair_return_ready_rows"))
        if expected is not None and actual != expected:
            notes.append(
                f"Target-period return-ready pair mismatch for {rule_id}: "
                f"actual {actual:,}, expected {expected:,}"
            )
    return notes


def summarize_rule_counts(rule_rows: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for row in rule_rows:
        lines.append(
            f"- {row['rule_id']}: {to_int(row['n_pair_rows']):,} pairs; "
            f"{to_int(row['n_pair_return_ready_rows']):,} return-ready"
        )
    return lines


def summary_text(
    validation_passed: bool,
    manifest_validation: dict[str, Any],
    rule_rows: list[dict[str, Any]],
    coverage_rows: list[dict[str, Any]],
    field_rows: list[dict[str, Any]],
    validation_notes: list[str],
) -> str:
    total_duplicate_keys = sum(
        to_int(row.get("n_duplicate_pair_keys", 0))
        for row in manifest_validation.get("period_rows", [])
    )
    total_bad_links = sum(
        to_int(row.get("n_bad_previous_month_links", 0))
        for row in manifest_validation.get("period_rows", [])
    )
    total_missing_begin = sum(
        to_int(row.get("n_missing_begin_endpoint_fields", 0))
        for row in manifest_validation.get("period_rows", [])
    )
    total_missing_end = sum(
        to_int(row.get("n_missing_end_endpoint_fields", 0))
        for row in manifest_validation.get("period_rows", [])
    )
    accidental_return_columns = max(
        [to_int(row.get("n_accidental_return_columns", 0))
         for row in manifest_validation.get("period_rows", [])]
        or [0]
    )

    flag_totals = {
        "lt_1": sum(to_int(row.get("n_either_endpoint_lt_1")) for row in rule_rows),
        "lt_10": sum(to_int(row.get("n_either_endpoint_lt_10")) for row in rule_rows),
        "gt_200": sum(to_int(row.get("n_either_endpoint_gt_200")) for row in rule_rows),
        "gt_500": sum(to_int(row.get("n_either_endpoint_gt_500")) for row in rule_rows),
        "gt_1000": sum(to_int(row.get("n_either_endpoint_gt_1000")) for row in rule_rows),
    }
    valid_totals = {
        "positive": sum(to_int(row.get("n_price_valid_positive_pairs")) for row in rule_rows),
        "1_200": sum(to_int(row.get("n_price_valid_1_200_pairs")) for row in rule_rows),
        "1_500": sum(to_int(row.get("n_price_valid_1_500_pairs")) for row in rule_rows),
        "10_200": sum(to_int(row.get("n_price_valid_10_200_pairs")) for row in rule_rows),
        "10_500": sum(to_int(row.get("n_price_valid_10_500_pairs")) for row in rule_rows),
    }

    lines = [
        "Monthly TRACE Endpoint-Pair Candidate Full Validation",
        "",
        f"Validation passed: {validation_passed}",
        f"Total pair months: {manifest_validation['n_unique_year_months']}",
        "",
        "Pair rows by rule:",
        *summarize_rule_counts(rule_rows),
        "",
        f"Duplicate pair keys: {total_duplicate_keys:,}",
        f"Bad previous-month links: {total_bad_links:,}",
        f"Missing begin endpoint fields: {total_missing_begin:,}",
        f"Missing end endpoint fields: {total_missing_end:,}",
        f"Accidental return columns: {accidental_return_columns:,}",
        "",
        "Price-validity pair counts:",
        f"- positive: {valid_totals['positive']:,}",
        f"- 1 <= price <= 200: {valid_totals['1_200']:,}",
        f"- 1 <= price <= 500: {valid_totals['1_500']:,}",
        f"- 10 <= price <= 200: {valid_totals['10_200']:,}",
        f"- 10 <= price <= 500: {valid_totals['10_500']:,}",
        "",
        "Endpoint price flag totals:",
        f"- either endpoint price < 1: {flag_totals['lt_1']:,}",
        f"- either endpoint price < 10: {flag_totals['lt_10']:,}",
        f"- either endpoint price > 200: {flag_totals['gt_200']:,}",
        f"- either endpoint price > 500: {flag_totals['gt_500']:,}",
        f"- either endpoint price > 1000: {flag_totals['gt_1000']:,}",
        "",
        "Coupon and maturity field stability by rule:",
    ]
    for row in field_rows:
        lines.append(
            f"- {row['rule_id']}: coupon stable "
            f"{to_int(row['n_coupon_fields_stable']):,} / "
            f"{to_int(row['n_pair_rows']):,}; maturity stable "
            f"{to_int(row['n_maturity_stable']):,} / "
            f"{to_int(row['n_pair_rows']):,}"
        )
    lines.extend(["", "Target-period pair coverage by rule:"])
    for row in coverage_rows:
        if row["sample_period"] != "target_2003_08_to_2020_09":
            continue
        lines.append(
            f"- {row['rule_id']}: {to_int(row['n_pair_rows']):,} pairs; "
            f"{to_int(row['n_pair_return_ready_rows']):,} return-ready"
        )

    lines.extend(["", "Validation notes:"])
    if validation_notes:
        lines.extend(f"- {note}" for note in validation_notes)
    else:
        lines.append("- No blocking validation issues found.")
    lines.extend(
        [
            "",
            "Recommended next step: review the pair validation reports, then",
            "design a read-only price-only return candidate pilot. Keep price",
            "flags as flags and do not add coupon cash flows until the price-only",
            "return candidate layer has been validated.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(f"Endpoint-pair manifest not found: {args.manifest}")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    expected = target_months(args)
    expected_keys = {(target.year, target.month) for target in expected}
    manifest_rows = read_manifest(args.manifest)
    by_key = manifest_lookup(manifest_rows)
    missing = [
        target.year_month for target in expected if (target.year, target.month) not in by_key
    ]
    unexpected = unexpected_months(manifest_rows, expected_keys)
    duplicate_months = duplicate_month_count(manifest_rows)

    file_status_by_month: dict[str, dict[str, Any]] = {}
    readable_paths: list[Path] = []
    for target in expected:
        manifest_row = by_key.get((target.year, target.month), {})
        file_path = Path(str(manifest_row.get("output_path", "")))
        exists = bool(str(file_path)) and file_path.exists()
        readable = check_file_readable(file_path) if exists else False
        file_status_by_month[target.year_month] = {
            "file_path": str(file_path) if str(file_path) else "",
            "file_exists": exists,
            "file_readable": readable,
        }
        if readable:
            readable_paths.append(file_path)

    con = duckdb.connect()
    configure_duckdb(con, args)
    create_all_pairs(con, readable_paths)
    accidental_return_columns = forbidden_return_columns(all_pair_columns(con))

    stats_by_month_rule = {
        (row["year_month"], row["rule_id"]): row for row in period_stats(con)
    }
    period_rows = build_period_validation_rows(
        expected,
        by_key,
        file_status_by_month,
        stats_by_month_rule,
        accidental_return_columns,
    )
    parquet_total_pair_rows = sum(to_int(row["parquet_pair_rows"]) for row in period_rows)
    manifest_total_pair_rows = sum(
        to_int(row.get("n_pair_rows_total"))
        for row in manifest_rows
        if (row["year"], row["month"]) in expected_keys
    )

    status_counts: dict[str, int] = {}
    for row in manifest_rows:
        if (row["year"], row["month"]) not in expected_keys:
            continue
        status = str(row.get("status", ""))
        status_counts[status] = status_counts.get(status, 0) + 1

    manifest_validation = {
        "n_manifest_rows": len(manifest_rows),
        "n_unique_year_months": len({(row["year"], row["month"]) for row in manifest_rows}),
        "n_duplicate_year_months": duplicate_months,
        "n_expected_months": len(expected),
        "n_missing_months": len(missing),
        "n_unexpected_months": len(unexpected),
        "n_success": status_counts.get("success", 0),
        "n_skipped_exists": status_counts.get("skipped_exists", 0),
        "n_failed": status_counts.get("failed", 0),
        "n_output_files_readable": len(readable_paths),
        "manifest_total_pair_rows": manifest_total_pair_rows,
        "parquet_total_pair_rows": parquet_total_pair_rows,
        "totals_match_flag": manifest_total_pair_rows == parquet_total_pair_rows,
        "period_rows": period_rows,
    }

    year_rows = totals_by_year(con)
    rule_rows = rule_totals(con)
    coverage_rows = target_period_coverage(con)
    flag_rows = price_flags_by_month(con)
    stale_rows = staleness_distribution(con)
    stability_rows = field_stability(con)
    sample_rows = outlier_sample(con, args.outlier_sample_size)

    validation_notes: list[str] = []
    if len(expected) < EXPECTED_MONTHS:
        validation_notes.append(
            f"Expected {EXPECTED_MONTHS} months but requested {len(expected)}"
        )
    if len(readable_paths) < len(expected):
        validation_notes.append(
            f"Only {len(readable_paths):,} of {len(expected):,} endpoint-pair files are readable"
        )
    if duplicate_months:
        validation_notes.append(f"Manifest has {duplicate_months:,} duplicate year-months")
    if missing:
        validation_notes.append("Missing expected months: " + ", ".join(missing[:20]))
    if unexpected:
        validation_notes.append("Unexpected manifest months: " + ", ".join(unexpected[:20]))
    if manifest_total_pair_rows != parquet_total_pair_rows:
        validation_notes.append(
            "Manifest total pair rows do not match parquet total pair rows: "
            f"{manifest_total_pair_rows:,} vs {parquet_total_pair_rows:,}"
        )

    total_duplicate_keys = sum(to_int(row["n_duplicate_pair_keys"]) for row in period_rows)
    total_bad_links = sum(to_int(row["n_bad_previous_month_links"]) for row in period_rows)
    total_missing_begin = sum(
        to_int(row["n_missing_begin_endpoint_fields"]) for row in period_rows
    )
    total_missing_end = sum(
        to_int(row["n_missing_end_endpoint_fields"]) for row in period_rows
    )
    if total_duplicate_keys:
        validation_notes.append(f"Duplicate pair keys found: {total_duplicate_keys:,}")
    if total_bad_links:
        validation_notes.append(f"Bad previous-month links found: {total_bad_links:,}")
    if total_missing_begin:
        validation_notes.append(
            f"Missing begin endpoint fields found: {total_missing_begin:,}"
        )
    if total_missing_end:
        validation_notes.append(
            f"Missing end endpoint fields found: {total_missing_end:,}"
        )
    if accidental_return_columns:
        validation_notes.append(
            "Accidental return columns present: " + ", ".join(accidental_return_columns)
        )
    validation_notes.extend(target_return_ready_mismatch_notes(coverage_rows))

    validation_passed = not validation_notes

    write_dict_report(
        output_dir / "monthly_endpoint_pair_manifest_validation.csv",
        [manifest_validation],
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
            "manifest_total_pair_rows",
            "parquet_total_pair_rows",
            "totals_match_flag",
        ],
    )
    write_dict_report(
        output_dir / "monthly_endpoint_pair_period_validation.csv",
        period_rows,
        [
            "year_month",
            "rule_id",
            "manifest_status",
            "file_path",
            "file_exists",
            "file_readable",
            "manifest_pair_rows",
            "parquet_pair_rows",
            "rows_match_manifest",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_pair_return_ready_rows",
            "n_duplicate_pair_keys",
            "n_bad_previous_month_links",
            "n_missing_begin_endpoint_fields",
            "n_missing_end_endpoint_fields",
            "n_accidental_return_columns",
            "begin_staleness_calendar_p50",
            "begin_staleness_calendar_p95",
            "end_staleness_calendar_p50",
            "end_staleness_calendar_p95",
            "begin_staleness_bd_p50",
            "begin_staleness_bd_p95",
            "end_staleness_bd_p50",
            "end_staleness_bd_p95",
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
        ],
    )
    write_dict_report(
        output_dir / "monthly_endpoint_pair_totals_by_year.csv",
        year_rows,
        [
            "year",
            "rule_id",
            "n_pair_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_pair_return_ready_rows",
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
        ],
    )
    write_dict_report(
        output_dir / "monthly_endpoint_pair_rule_totals.csv",
        rule_rows,
        [
            "rule_id",
            "n_pair_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_pair_return_ready_rows",
            "return_ready_share",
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
        ],
    )
    write_dict_report(
        output_dir / "monthly_endpoint_pair_target_period_coverage.csv",
        coverage_rows,
        [
            "sample_period",
            "rule_id",
            "n_pair_rows",
            "n_pair_return_ready_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_price_valid_positive_pairs",
            "n_price_valid_1_200_pairs",
            "n_price_valid_1_500_pairs",
            "n_price_valid_10_200_pairs",
            "n_price_valid_10_500_pairs",
        ],
    )
    write_dict_report(
        output_dir / "monthly_endpoint_pair_price_flag_by_month.csv",
        flag_rows,
        [
            "year_month",
            "rule_id",
            "n_pair_rows",
            "n_either_endpoint_lt_1",
            "n_either_endpoint_lt_10",
            "n_either_endpoint_gt_200",
            "n_either_endpoint_gt_500",
            "n_either_endpoint_gt_1000",
            "share_either_endpoint_lt_10",
            "share_either_endpoint_gt_200",
        ],
    )
    write_dict_report(
        output_dir / "monthly_endpoint_pair_staleness_distribution.csv",
        stale_rows,
        [
            "rule_id",
            "begin_staleness_weekday_business_days",
            "end_staleness_weekday_business_days",
            "begin_staleness_calendar_days",
            "end_staleness_calendar_days",
            "n_pair_rows",
        ],
    )
    write_dict_report(
        output_dir / "monthly_endpoint_pair_field_stability.csv",
        stability_rows,
        [
            "rule_id",
            "n_pair_rows",
            "n_coupon_fields_stable",
            "n_coupon_fields_changed",
            "n_maturity_stable",
            "n_maturity_changed",
            "n_begin_return_ready",
            "n_end_return_ready",
            "n_pair_return_ready",
        ],
    )
    write_dict_report(
        output_dir / "monthly_endpoint_pair_outlier_sample_full.csv",
        sample_rows,
        [
            "sample_bucket",
            "cusip_id",
            "bond_sym_id",
            "year_month",
            "previous_year_month",
            "rule_id",
            "begin_endpoint_trade_date",
            "end_endpoint_trade_date",
            "begin_price",
            "end_price",
            "begin_staleness_weekday_business_days",
            "end_staleness_weekday_business_days",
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
        ],
    )

    manifest_validation_for_summary = dict(manifest_validation)
    manifest_validation_for_summary["period_rows"] = period_rows
    write_text_report(
        output_dir / "monthly_endpoint_pair_validation_summary.txt",
        summary_text(
            validation_passed,
            manifest_validation_for_summary,
            rule_rows,
            coverage_rows,
            stability_rows,
            validation_notes,
        ),
    )

    print("")
    print("Monthly TRACE endpoint-pair full validation")
    print(f"  validation passed: {validation_passed}")
    print(f"  manifest months: {manifest_validation['n_unique_year_months']:,}")
    print(f"  output files readable: {manifest_validation['n_output_files_readable']:,}")
    print(f"  total pair rows: {parquet_total_pair_rows:,}")
    for row in rule_rows:
        print(
            "  "
            f"{row['rule_id']}: {to_int(row['n_pair_rows']):,} pairs; "
            f"{to_int(row['n_pair_return_ready_rows']):,} return-ready"
        )
    print(f"  duplicate pair keys: {total_duplicate_keys:,}")
    print(f"  bad previous-month links: {total_bad_links:,}")
    print(f"  accidental return columns: {len(accidental_return_columns):,}")
    print(f"  output folder: {output_dir}")

    return 0 if validation_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
