#!/usr/bin/env python3
"""Construct monthly TRACE endpoint pair candidates.

This Stage A script builds adjacent monthly endpoint pairs only. It does not
calculate price returns, total returns, coupon cash flows, excess returns, price
caps, 144A exclusions, grade filters, or a final canonical endpoint rule.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


PILOT_MONTHS = ["2007-02", "2013-02", "2009-01", "2020-04"]
RULES = ["last_w5", "median_w5", "vwap_w5", "median_w10"]
OUTPUT_COLUMNS = [
    "cusip_id",
    "bond_sym_id",
    "year_month",
    "previous_year_month",
    "rule_id",
    "price_method",
    "endpoint_window",
    "begin_endpoint_trade_date",
    "begin_month_end_date",
    "begin_price",
    "begin_staleness_calendar_days",
    "begin_staleness_weekday_business_days",
    "begin_n_trades",
    "begin_total_volume",
    "begin_min_price",
    "begin_max_price",
    "begin_mean_price",
    "begin_median_price",
    "begin_vwap_price",
    "begin_last_price",
    "begin_any_price_lt_1",
    "begin_any_price_lt_10",
    "begin_any_price_gt_200",
    "begin_any_price_gt_500",
    "begin_any_price_gt_1000",
    "begin_endpoint_price_lt_1",
    "begin_endpoint_price_lt_10",
    "begin_endpoint_price_gt_200",
    "begin_endpoint_price_gt_500",
    "begin_endpoint_price_gt_1000",
    "end_endpoint_trade_date",
    "end_month_end_date",
    "end_price",
    "end_staleness_calendar_days",
    "end_staleness_weekday_business_days",
    "end_n_trades",
    "end_total_volume",
    "end_min_price",
    "end_max_price",
    "end_mean_price",
    "end_median_price",
    "end_vwap_price",
    "end_last_price",
    "end_any_price_lt_1",
    "end_any_price_lt_10",
    "end_any_price_gt_200",
    "end_any_price_gt_500",
    "end_any_price_gt_1000",
    "end_endpoint_price_lt_1",
    "end_endpoint_price_lt_10",
    "end_endpoint_price_gt_200",
    "end_endpoint_price_gt_500",
    "end_endpoint_price_gt_1000",
    "begin_cpn_rt",
    "end_cpn_rt",
    "begin_cpn_type_cd",
    "end_cpn_type_cd",
    "begin_mtrty_dt",
    "end_mtrty_dt",
    "begin_ind_144a",
    "end_ind_144a",
    "begin_grade",
    "end_grade",
    "begin_master_resolution_method",
    "end_master_resolution_method",
    "begin_grade_conflict_flag",
    "end_grade_conflict_flag",
    "begin_sym_cd_conflict_flag",
    "end_sym_cd_conflict_flag",
    "begin_return_ready_flag",
    "end_return_ready_flag",
    "begin_valid_coupon_rate",
    "end_valid_coupon_rate",
    "begin_valid_coupon_type",
    "end_valid_coupon_type",
    "pair_return_ready_flag",
    "coupon_fields_stable_flag",
    "maturity_stable_flag",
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
    def previous(self) -> "MonthTarget":
        if self.month == 1:
            return MonthTarget(self.year - 1, 12)
        return MonthTarget(self.year, self.month - 1)

    @property
    def previous_year_month(self) -> str:
        return self.previous.year_month

    @property
    def output_path(self) -> Path:
        return (
            Path("data/derived/monthly_prices/trace/endpoint_pairs")
            / f"year={self.year:04d}"
            / f"month={self.month:02d}"
            / f"trace_monthly_endpoint_pairs_{self.year:04d}_{self.month:02d}.parquet"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Construct pilot monthly TRACE endpoint pair candidates."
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
        "--output-root",
        type=Path,
        default=Path("data/derived/monthly_prices/trace/endpoint_pairs"),
    )
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=Path("data/audit/phase2/monthly_endpoint_pairs"),
    )
    parser.add_argument(
        "--target-month",
        action="append",
        default=None,
        help=(
            "Current month in YYYY-MM form. May be supplied multiple times. "
            "Defaults to the approved Stage A pilot months."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_monthly_endpoint_pairs_duckdb"),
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


def output_path(output_root: Path, target: MonthTarget) -> Path:
    return (
        output_root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"trace_monthly_endpoint_pairs_{target.year:04d}_{target.month:02d}.parquet"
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


def read_manifest(path: Path) -> dict[str, Path]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    lookup: dict[str, Path] = {}
    for row in rows:
        year = to_int(row.get("year"))
        month = to_int(row.get("month"))
        year_month = f"{year:04d}-{month:02d}"
        output_path_text = str(row.get("output_path", "")).strip()
        status = str(row.get("status", "")).strip()
        if output_path_text and status != "failed":
            lookup[year_month] = Path(output_path_text)
    return lookup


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


def rule_list_sql() -> str:
    return ", ".join(qstr(rule) for rule in RULES)


def construct_month(
    con: duckdb.DuckDBPyConnection,
    target: MonthTarget,
    previous_path: Path,
    current_path: Path,
    out_path: Path,
) -> dict[str, Any]:
    con.execute("DROP TABLE IF EXISTS begin_endpoints")
    con.execute("DROP TABLE IF EXISTS end_endpoints")
    con.execute("DROP TABLE IF EXISTS endpoint_pairs_work")
    con.execute(
        f"""
        CREATE TEMP TABLE begin_endpoints AS
        SELECT *
        FROM read_parquet({qstr(previous_path)})
        WHERE year_month = {qstr(target.previous_year_month)}
          AND rule_id IN ({rule_list_sql()})
        """
    )
    con.execute(
        f"""
        CREATE TEMP TABLE end_endpoints AS
        SELECT *
        FROM read_parquet({qstr(current_path)})
        WHERE year_month = {qstr(target.year_month)}
          AND rule_id IN ({rule_list_sql()})
        """
    )
    con.execute(
        f"""
        CREATE TEMP TABLE endpoint_pairs_work AS
        SELECT
            e.cusip_id,
            e.bond_sym_id,
            e.year_month,
            b.year_month AS previous_year_month,
            b.year_month AS begin_source_year_month,
            e.year_month AS end_source_year_month,
            e.rule_id,
            e.price_method,
            e.endpoint_window,

            b.endpoint_trade_date AS begin_endpoint_trade_date,
            b.month_end_date AS begin_month_end_date,
            b.endpoint_price AS begin_price,
            b.staleness_calendar_days AS begin_staleness_calendar_days,
            b.staleness_weekday_business_days
                AS begin_staleness_weekday_business_days,
            b.n_trades AS begin_n_trades,
            b.total_volume AS begin_total_volume,
            b.min_price AS begin_min_price,
            b.max_price AS begin_max_price,
            b.mean_price AS begin_mean_price,
            b.median_price AS begin_median_price,
            b.vwap_price AS begin_vwap_price,
            b.last_price AS begin_last_price,
            b.any_price_lt_1 AS begin_any_price_lt_1,
            b.any_price_lt_10 AS begin_any_price_lt_10,
            b.any_price_gt_200 AS begin_any_price_gt_200,
            b.any_price_gt_500 AS begin_any_price_gt_500,
            b.any_price_gt_1000 AS begin_any_price_gt_1000,
            b.endpoint_price_lt_1 AS begin_endpoint_price_lt_1,
            b.endpoint_price_lt_10 AS begin_endpoint_price_lt_10,
            b.endpoint_price_gt_200 AS begin_endpoint_price_gt_200,
            b.endpoint_price_gt_500 AS begin_endpoint_price_gt_500,
            b.endpoint_price_gt_1000 AS begin_endpoint_price_gt_1000,

            e.endpoint_trade_date AS end_endpoint_trade_date,
            e.month_end_date AS end_month_end_date,
            e.endpoint_price AS end_price,
            e.staleness_calendar_days AS end_staleness_calendar_days,
            e.staleness_weekday_business_days AS end_staleness_weekday_business_days,
            e.n_trades AS end_n_trades,
            e.total_volume AS end_total_volume,
            e.min_price AS end_min_price,
            e.max_price AS end_max_price,
            e.mean_price AS end_mean_price,
            e.median_price AS end_median_price,
            e.vwap_price AS end_vwap_price,
            e.last_price AS end_last_price,
            e.any_price_lt_1 AS end_any_price_lt_1,
            e.any_price_lt_10 AS end_any_price_lt_10,
            e.any_price_gt_200 AS end_any_price_gt_200,
            e.any_price_gt_500 AS end_any_price_gt_500,
            e.any_price_gt_1000 AS end_any_price_gt_1000,
            e.endpoint_price_lt_1 AS end_endpoint_price_lt_1,
            e.endpoint_price_lt_10 AS end_endpoint_price_lt_10,
            e.endpoint_price_gt_200 AS end_endpoint_price_gt_200,
            e.endpoint_price_gt_500 AS end_endpoint_price_gt_500,
            e.endpoint_price_gt_1000 AS end_endpoint_price_gt_1000,

            b.cpn_rt AS begin_cpn_rt,
            e.cpn_rt AS end_cpn_rt,
            b.cpn_type_cd AS begin_cpn_type_cd,
            e.cpn_type_cd AS end_cpn_type_cd,
            b.mtrty_dt AS begin_mtrty_dt,
            e.mtrty_dt AS end_mtrty_dt,
            b.ind_144a AS begin_ind_144a,
            e.ind_144a AS end_ind_144a,
            b.grade AS begin_grade,
            e.grade AS end_grade,
            b.master_resolution_method AS begin_master_resolution_method,
            e.master_resolution_method AS end_master_resolution_method,
            b.grade_conflict_flag AS begin_grade_conflict_flag,
            e.grade_conflict_flag AS end_grade_conflict_flag,
            b.sym_cd_conflict_flag AS begin_sym_cd_conflict_flag,
            e.sym_cd_conflict_flag AS end_sym_cd_conflict_flag,
            b.return_ready_flag AS begin_return_ready_flag,
            e.return_ready_flag AS end_return_ready_flag,
            b.valid_coupon_rate AS begin_valid_coupon_rate,
            e.valid_coupon_rate AS end_valid_coupon_rate,
            b.valid_coupon_type AS begin_valid_coupon_type,
            e.valid_coupon_type AS end_valid_coupon_type,

            coalesce(b.return_ready_flag, false)
              AND coalesce(e.return_ready_flag, false)
                AS pair_return_ready_flag,
            b.cpn_rt IS NOT DISTINCT FROM e.cpn_rt
              AND b.cpn_type_cd IS NOT DISTINCT FROM e.cpn_type_cd
                AS coupon_fields_stable_flag,
            b.mtrty_dt IS NOT DISTINCT FROM e.mtrty_dt AS maturity_stable_flag,
            coalesce(b.endpoint_price > 0, false)
              AND coalesce(e.endpoint_price > 0, false)
                AS price_valid_positive_pair_flag,
            coalesce(b.endpoint_price >= 1 AND b.endpoint_price <= 200, false)
              AND coalesce(e.endpoint_price >= 1 AND e.endpoint_price <= 200, false)
                AS price_valid_1_200_pair_flag,
            coalesce(b.endpoint_price >= 1 AND b.endpoint_price <= 500, false)
              AND coalesce(e.endpoint_price >= 1 AND e.endpoint_price <= 500, false)
                AS price_valid_1_500_pair_flag,
            coalesce(b.endpoint_price >= 10 AND b.endpoint_price <= 200, false)
              AND coalesce(e.endpoint_price >= 10 AND e.endpoint_price <= 200, false)
                AS price_valid_10_200_pair_flag,
            coalesce(b.endpoint_price >= 10 AND b.endpoint_price <= 500, false)
              AND coalesce(e.endpoint_price >= 10 AND e.endpoint_price <= 500, false)
                AS price_valid_10_500_pair_flag,
            coalesce(b.endpoint_price_lt_1, false)
              OR coalesce(e.endpoint_price_lt_1, false)
                AS either_endpoint_price_flagged_lt_1,
            coalesce(b.endpoint_price_lt_10, false)
              OR coalesce(e.endpoint_price_lt_10, false)
                AS either_endpoint_price_flagged_lt_10,
            coalesce(b.endpoint_price_gt_200, false)
              OR coalesce(e.endpoint_price_gt_200, false)
                AS either_endpoint_price_flagged_gt_200,
            coalesce(b.endpoint_price_gt_500, false)
              OR coalesce(e.endpoint_price_gt_500, false)
                AS either_endpoint_price_flagged_gt_500,
            coalesce(b.endpoint_price_gt_1000, false)
              OR coalesce(e.endpoint_price_gt_1000, false)
                AS either_endpoint_price_flagged_gt_1000
        FROM end_endpoints e
        JOIN begin_endpoints b
          ON b.cusip_id = e.cusip_id
         AND b.bond_sym_id = e.bond_sym_id
         AND b.rule_id = e.rule_id
         AND b.year_month = {qstr(target.previous_year_month)}
        """
    )

    accidental_return_columns = forbidden_return_columns(OUTPUT_COLUMNS)
    validation = fetch_one_dict(
        con,
        f"""
        WITH duplicate_keys AS (
            SELECT cusip_id, bond_sym_id, year_month, rule_id
            FROM endpoint_pairs_work
            GROUP BY cusip_id, bond_sym_id, year_month, rule_id
            HAVING count(*) > 1
        )
        SELECT
            {qstr(target.year_month)} AS year_month,
            count(*)::BIGINT AS n_pair_rows,
            (SELECT count(*)::BIGINT FROM duplicate_keys) AS n_duplicate_pair_keys,
            sum(CASE
                WHEN previous_year_month <> {qstr(target.previous_year_month)}
                  OR begin_source_year_month <> {qstr(target.previous_year_month)}
                  OR end_source_year_month <> {qstr(target.year_month)}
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
                THEN 1 ELSE 0 END)::BIGINT AS n_missing_end_endpoint_fields
        FROM endpoint_pairs_work
        """
    )
    validation["n_return_columns_accidentally_present"] = len(accidental_return_columns)
    validation["return_columns_accidentally_present"] = ", ".join(accidental_return_columns)
    validation["output_path"] = str(out_path)

    blocking = [
        "n_duplicate_pair_keys",
        "n_bad_previous_month_links",
        "n_return_columns_accidentally_present",
    ]
    problems = {key: to_int(validation[key]) for key in blocking}
    if any(problems.values()):
        raise ValueError(f"Endpoint-pair validation failed for {target.year_month}: {problems}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    columns_sql = ", ".join(OUTPUT_COLUMNS)
    con.execute(
        f"""
        COPY (
            SELECT {columns_sql}
            FROM endpoint_pairs_work
            ORDER BY year_month, {RULE_ORDER_SQL}, cusip_id, bond_sym_id
        )
        TO {qstr(out_path)}
        (FORMAT PARQUET)
        """
    )
    return validation


def parquet_source(paths: list[Path]) -> str:
    if not paths:
        raise ValueError("No endpoint pair parquet paths supplied")
    return "read_parquet([" + ", ".join(qstr(path) for path in paths) + "])"


def create_all_pairs_table(con: duckdb.DuckDBPyConnection, paths: list[Path]) -> None:
    con.execute("DROP TABLE IF EXISTS all_pairs")
    con.execute(
        f"""
        CREATE TEMP TABLE all_pairs AS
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
            count(*)::BIGINT AS n_pair_rows,
            sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_pair_return_ready_rows,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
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
                THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_gt_1000,
            quantile_cont(begin_staleness_weekday_business_days, 0.50)
                AS begin_staleness_p50,
            quantile_cont(begin_staleness_weekday_business_days, 0.95)
                AS begin_staleness_p95,
            quantile_cont(end_staleness_weekday_business_days, 0.50)
                AS end_staleness_p50,
            quantile_cont(end_staleness_weekday_business_days, 0.95)
                AS end_staleness_p95
        FROM all_pairs
        GROUP BY year_month, rule_id
        ORDER BY year_month, {RULE_ORDER_SQL}
        """
    )


def validation_rows_from_outputs(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    accidental_return_columns = forbidden_return_columns(OUTPUT_COLUMNS)
    return fetch_dicts(
        con,
        f"""
        WITH duplicate_keys AS (
            SELECT year_month, rule_id, cusip_id, bond_sym_id
            FROM all_pairs
            GROUP BY year_month, rule_id, cusip_id, bond_sym_id
            HAVING count(*) > 1
        ),
        duplicate_counts AS (
            SELECT year_month, count(*)::BIGINT AS n_duplicate_pair_keys
            FROM duplicate_keys
            GROUP BY year_month
        )
        SELECT
            p.year_month,
            count(*)::BIGINT AS n_pair_rows,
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
            {len(accidental_return_columns)}::BIGINT
                AS n_return_columns_accidentally_present,
            {qstr(', '.join(accidental_return_columns))}
                AS return_columns_accidentally_present
        FROM all_pairs p
        LEFT JOIN duplicate_counts d
          ON d.year_month = p.year_month
        GROUP BY p.year_month
        ORDER BY p.year_month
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
            price_method,
            endpoint_window,
            begin_endpoint_trade_date,
            end_endpoint_trade_date,
            begin_month_end_date,
            end_month_end_date,
            begin_price,
            end_price,
            begin_staleness_calendar_days,
            end_staleness_calendar_days,
            begin_staleness_weekday_business_days,
            end_staleness_weekday_business_days,
            begin_endpoint_price_lt_1,
            end_endpoint_price_lt_1,
            begin_endpoint_price_lt_10,
            end_endpoint_price_lt_10,
            begin_endpoint_price_gt_200,
            end_endpoint_price_gt_200,
            begin_endpoint_price_gt_500,
            end_endpoint_price_gt_500,
            begin_endpoint_price_gt_1000,
            end_endpoint_price_gt_1000,
            begin_cpn_type_cd,
            end_cpn_type_cd,
            begin_grade,
            end_grade,
            begin_ind_144a,
            end_ind_144a,
            begin_master_resolution_method,
            end_master_resolution_method,
            pair_return_ready_flag,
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


def rule_comparison_rows(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        """
        SELECT
            year_month,
            sum(CASE WHEN rule_id = 'last_w5' THEN 1 ELSE 0 END)::BIGINT
                AS last_w5_pair_rows,
            sum(CASE WHEN rule_id = 'median_w5' THEN 1 ELSE 0 END)::BIGINT
                AS median_w5_pair_rows,
            sum(CASE WHEN rule_id = 'vwap_w5' THEN 1 ELSE 0 END)::BIGINT
                AS vwap_w5_pair_rows,
            sum(CASE WHEN rule_id = 'median_w10' THEN 1 ELSE 0 END)::BIGINT
                AS median_w10_pair_rows,
            sum(CASE WHEN rule_id = 'last_w5' AND pair_return_ready_flag
                THEN 1 ELSE 0 END)::BIGINT AS last_w5_return_ready_pair_rows,
            sum(CASE WHEN rule_id = 'median_w5' AND pair_return_ready_flag
                THEN 1 ELSE 0 END)::BIGINT AS median_w5_return_ready_pair_rows,
            sum(CASE WHEN rule_id = 'vwap_w5' AND pair_return_ready_flag
                THEN 1 ELSE 0 END)::BIGINT AS vwap_w5_return_ready_pair_rows,
            sum(CASE WHEN rule_id = 'median_w10' AND pair_return_ready_flag
                THEN 1 ELSE 0 END)::BIGINT AS median_w10_return_ready_pair_rows
        FROM all_pairs
        GROUP BY year_month
        ORDER BY year_month
        """
    )


def print_summary(
    summary: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    output_paths: list[Path],
) -> None:
    print("")
    print("Monthly endpoint pair candidate pilot")
    print("  pair rows by month and rule:")
    for row in summary:
        print(
            "    "
            f"{row['year_month']} / {row['rule_id']}: "
            f"{to_int(row['n_pair_rows']):,} pairs, "
            f"{to_int(row['n_pair_return_ready_rows']):,} return-ready, "
            f"valid 1-200={to_int(row['n_price_valid_1_200_pairs']):,}, "
            f"valid 10-200={to_int(row['n_price_valid_10_200_pairs']):,}, "
            f"flags lt10={to_int(row['n_either_endpoint_lt_10']):,}, "
            f"gt200={to_int(row['n_either_endpoint_gt_200']):,}, "
            f"begin/end staleness p50="
            f"{row['begin_staleness_p50']}/{row['end_staleness_p50']}"
        )
    print("  validation:")
    for row in validation:
        print(
            "    "
            f"{row['year_month']}: "
            f"duplicate keys={to_int(row['n_duplicate_pair_keys'])}, "
            f"bad links={to_int(row['n_bad_previous_month_links'])}, "
            f"missing begin fields={to_int(row['n_missing_begin_endpoint_fields'])}, "
            f"missing end fields={to_int(row['n_missing_end_endpoint_fields'])}, "
            "return columns accidentally present="
            f"{to_int(row['n_return_columns_accidentally_present'])}"
        )
    print("  output paths:")
    for path in output_paths:
        print(f"    {path}")


def main() -> int:
    args = parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(f"Monthly endpoint manifest not found: {args.manifest}")

    targets = target_months(args)
    manifest_lookup = read_manifest(args.manifest)
    con = duckdb.connect()
    configure_duckdb(con, args)

    output_paths: list[Path] = []
    output_path_by_month: dict[str, Path] = {}
    construct_validation_rows: list[dict[str, Any]] = []
    for target in targets:
        previous_path = manifest_lookup.get(target.previous_year_month)
        current_path = manifest_lookup.get(target.year_month)
        if previous_path is None:
            raise ValueError(
                "Monthly endpoint manifest has no previous-month row for "
                f"{target.year_month}: {target.previous_year_month}"
            )
        if current_path is None:
            raise ValueError(
                f"Monthly endpoint manifest has no row for {target.year_month}"
            )
        if not previous_path.exists():
            raise FileNotFoundError(f"Previous endpoint file missing: {previous_path}")
        if not current_path.exists():
            raise FileNotFoundError(f"Current endpoint file missing: {current_path}")

        out_path = output_path(args.output_root, target)
        output_path_by_month[target.year_month] = out_path
        if out_path.exists() and not args.overwrite:
            print(f"Skipping existing output without --overwrite: {out_path}")
        else:
            construct_validation_rows.append(
                construct_month(con, target, previous_path, current_path, out_path)
            )
        output_paths.append(out_path)

    missing_outputs = [path for path in output_paths if not path.exists()]
    if missing_outputs:
        raise FileNotFoundError(
            "Monthly endpoint pair output missing after construction: "
            + ", ".join(str(path) for path in missing_outputs)
        )

    create_all_pairs_table(con, output_paths)
    summary = summary_rows(con)
    output_validation = validation_rows_from_outputs(con)
    outliers = outlier_sample_rows(con, args.outlier_sample_size)
    rule_comparison = rule_comparison_rows(con)

    validation_by_month = {row["year_month"]: row for row in output_validation}
    for row in construct_validation_rows:
        month = row["year_month"]
        if month in validation_by_month:
            validation_by_month[month]["output_path"] = row["output_path"]
    for month, path in output_path_by_month.items():
        if month in validation_by_month:
            validation_by_month[month]["output_path"] = str(path)
    validation = [validation_by_month[key] for key in sorted(validation_by_month)]

    args.audit_dir.mkdir(parents=True, exist_ok=True)
    write_dict_report(
        args.audit_dir / "endpoint_pair_candidate_summary.csv",
        summary,
        [
            "year_month",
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
            "n_either_endpoint_lt_1",
            "n_either_endpoint_lt_10",
            "n_either_endpoint_gt_200",
            "n_either_endpoint_gt_500",
            "n_either_endpoint_gt_1000",
            "begin_staleness_p50",
            "begin_staleness_p95",
            "end_staleness_p50",
            "end_staleness_p95",
        ],
    )
    write_dict_report(
        args.audit_dir / "endpoint_pair_candidate_validation.csv",
        validation,
        [
            "year_month",
            "output_path",
            "n_pair_rows",
            "n_duplicate_pair_keys",
            "n_bad_previous_month_links",
            "n_missing_begin_endpoint_fields",
            "n_missing_end_endpoint_fields",
            "n_return_columns_accidentally_present",
            "return_columns_accidentally_present",
        ],
    )
    write_dict_report(
        args.audit_dir / "endpoint_pair_candidate_outlier_sample.csv",
        outliers,
        [
            "sample_bucket",
            "cusip_id",
            "bond_sym_id",
            "year_month",
            "previous_year_month",
            "rule_id",
            "price_method",
            "endpoint_window",
            "begin_endpoint_trade_date",
            "end_endpoint_trade_date",
            "begin_month_end_date",
            "end_month_end_date",
            "begin_price",
            "end_price",
            "begin_staleness_calendar_days",
            "end_staleness_calendar_days",
            "begin_staleness_weekday_business_days",
            "end_staleness_weekday_business_days",
            "begin_endpoint_price_lt_1",
            "end_endpoint_price_lt_1",
            "begin_endpoint_price_lt_10",
            "end_endpoint_price_lt_10",
            "begin_endpoint_price_gt_200",
            "end_endpoint_price_gt_200",
            "begin_endpoint_price_gt_500",
            "end_endpoint_price_gt_500",
            "begin_endpoint_price_gt_1000",
            "end_endpoint_price_gt_1000",
            "begin_cpn_type_cd",
            "end_cpn_type_cd",
            "begin_grade",
            "end_grade",
            "begin_ind_144a",
            "end_ind_144a",
            "begin_master_resolution_method",
            "end_master_resolution_method",
            "pair_return_ready_flag",
            "price_valid_1_200_pair_flag",
            "price_valid_1_500_pair_flag",
            "price_valid_10_200_pair_flag",
            "price_valid_10_500_pair_flag",
        ],
    )
    write_dict_report(
        args.audit_dir / "endpoint_pair_candidate_rule_comparison.csv",
        rule_comparison,
        [
            "year_month",
            "last_w5_pair_rows",
            "median_w5_pair_rows",
            "vwap_w5_pair_rows",
            "median_w10_pair_rows",
            "last_w5_return_ready_pair_rows",
            "median_w5_return_ready_pair_rows",
            "vwap_w5_return_ready_pair_rows",
            "median_w10_return_ready_pair_rows",
        ],
    )

    print_summary(summary, validation, output_paths)
    print(f"  audit folder: {args.audit_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
