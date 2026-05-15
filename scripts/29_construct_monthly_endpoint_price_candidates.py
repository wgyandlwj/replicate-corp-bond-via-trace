#!/usr/bin/env python3
"""Construct pilot monthly TRACE endpoint price candidates.

This script constructs pilot endpoint candidate panels only. It does not
construct returns, coupon-adjusted total returns, price caps, 144A exclusions,
grade filters, or a final canonical endpoint rule.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


PILOT_MONTHS = ["2007-01", "2007-02", "2013-01", "2013-02"]
RULES = [
    {
        "rule_id": "median_w5",
        "price_method": "median_price",
        "endpoint_window": "within_5_weekday_business_days",
        "max_weekday_business_days": 5,
    },
    {
        "rule_id": "vwap_w5",
        "price_method": "vwap_price",
        "endpoint_window": "within_5_weekday_business_days",
        "max_weekday_business_days": 5,
    },
    {
        "rule_id": "last_w5",
        "price_method": "last_price",
        "endpoint_window": "within_5_weekday_business_days",
        "max_weekday_business_days": 5,
    },
    {
        "rule_id": "median_w10",
        "price_method": "median_price",
        "endpoint_window": "within_10_weekday_business_days",
        "max_weekday_business_days": 10,
    },
]
OUTPUT_COLUMNS = [
    "cusip_id",
    "bond_sym_id",
    "year_month",
    "month_end_date",
    "rule_id",
    "price_method",
    "endpoint_window",
    "endpoint_trade_date",
    "endpoint_price",
    "staleness_calendar_days",
    "staleness_weekday_business_days",
    "n_trades",
    "total_volume",
    "min_price",
    "max_price",
    "mean_price",
    "median_price",
    "vwap_price",
    "last_price",
    "any_price_lt_1",
    "any_price_lt_10",
    "any_price_gt_200",
    "any_price_gt_500",
    "any_price_gt_1000",
    "endpoint_price_lt_1",
    "endpoint_price_lt_10",
    "endpoint_price_gt_200",
    "endpoint_price_gt_500",
    "endpoint_price_gt_1000",
    "return_ready_flag",
    "valid_coupon_rate",
    "valid_coupon_type",
    "cpn_rt",
    "cpn_type_cd",
    "mtrty_dt",
    "ind_144a",
    "grade",
    "master_resolution_method",
    "grade_conflict_flag",
    "sym_cd_conflict_flag",
]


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

    @property
    def output_path(self) -> Path:
        return (
            Path("data/derived/monthly_prices/trace/endpoint_candidates")
            / f"year={self.year:04d}"
            / f"month={self.month:02d}"
            / f"trace_monthly_endpoint_candidates_{self.year:04d}_{self.month:02d}.parquet"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Construct pilot monthly TRACE endpoint candidate panels."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/derived/daily_prices/trace/_daily_price_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/derived/monthly_prices/trace/endpoint_candidates"),
    )
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=Path("data/audit/phase2/monthly_endpoint_candidates"),
    )
    parser.add_argument(
        "--target-month",
        action="append",
        default=None,
        help=(
            "Target month in YYYY-MM form. May be supplied multiple times. "
            "Defaults to the approved four-month pilot."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_monthly_endpoint_candidates_duckdb"),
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


def previous_month_label(year_month: str) -> str:
    target = parse_target_month(year_month)
    if target.month == 1:
        return f"{target.year - 1:04d}-12"
    return f"{target.year:04d}-{target.month - 1:02d}"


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
        output_path = str(row.get("output_path", "")).strip()
        if output_path:
            lookup[year_month] = Path(output_path)
    return lookup


def output_path(output_root: Path, target: MonthTarget) -> Path:
    return (
        output_root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"trace_monthly_endpoint_candidates_{target.year:04d}_{target.month:02d}.parquet"
    )


def create_calendar(con: duckdb.DuckDBPyConnection, target: MonthTarget) -> None:
    con.execute("DROP TABLE IF EXISTS calendar_days")
    con.execute(
        f"""
        CREATE TEMP TABLE calendar_days AS
        WITH days AS (
            SELECT CAST(generate_series AS DATE) AS date_day
            FROM generate_series(
                DATE {qstr(target.start_date)},
                DATE {qstr(target.next_month_date)} - INTERVAL '1 day',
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


def rule_values_sql() -> str:
    values = []
    for rule in RULES:
        values.append(
            "("
            + ", ".join(
                [
                    qstr(rule["rule_id"]),
                    qstr(rule["price_method"]),
                    qstr(rule["endpoint_window"]),
                    str(rule["max_weekday_business_days"]),
                ]
            )
            + ")"
        )
    return ", ".join(values)


def construct_month(
    con: duckdb.DuckDBPyConnection,
    target: MonthTarget,
    daily_path: Path,
    out_path: Path,
) -> dict[str, Any]:
    create_calendar(con, target)
    con.execute("DROP TABLE IF EXISTS daily_source")
    con.execute("DROP TABLE IF EXISTS endpoint_candidates")
    con.execute(
        f"""
        CREATE TEMP TABLE daily_source AS
        SELECT
            cusip_id,
            bond_sym_id,
            try_cast(trade_date AS DATE) AS trade_date,
            year_month,
            n_trades,
            total_volume,
            min_price,
            max_price,
            mean_price,
            median_price,
            vwap_price,
            last_price,
            any_price_lt_1,
            any_price_lt_10,
            any_price_gt_200,
            any_price_gt_500,
            any_price_gt_1000,
            return_ready_flag,
            valid_coupon_rate,
            valid_coupon_type,
            cpn_rt,
            cpn_type_cd,
            mtrty_dt,
            ind_144a,
            grade,
            master_resolution_method,
            grade_conflict_flag,
            sym_cd_conflict_flag
        FROM read_parquet({qstr(daily_path)})
        WHERE year_month = {qstr(target.year_month)}
          AND try_cast(trade_date AS DATE) >= DATE {qstr(target.start_date)}
          AND try_cast(trade_date AS DATE) < DATE {qstr(target.next_month_date)}
        """
    )
    con.execute(
        f"""
        CREATE TEMP TABLE endpoint_candidates AS
        WITH rules(rule_id, price_method, endpoint_window, max_weekday_business_days)
        AS (
            VALUES {rule_values_sql()}
        ),
        candidates AS (
            SELECT
                d.*,
                r.rule_id,
                r.price_method,
                r.endpoint_window,
                r.max_weekday_business_days,
                last_day(d.trade_date) AS month_end_date,
                CASE r.price_method
                    WHEN 'median_price' THEN d.median_price
                    WHEN 'vwap_price' THEN d.vwap_price
                    WHEN 'last_price' THEN d.last_price
                    ELSE NULL
                END AS endpoint_price,
                date_diff('day', d.trade_date, last_day(d.trade_date))::BIGINT
                    AS staleness_calendar_days,
                (
                    cm.business_day_index - ct.business_day_index
                )::BIGINT AS staleness_weekday_business_days
            FROM daily_source d
            CROSS JOIN rules r
            JOIN calendar_days ct
              ON d.trade_date = ct.date_day
            JOIN calendar_days cm
              ON last_day(d.trade_date) = cm.date_day
        ),
        windowed AS (
            SELECT
                *,
                row_number() OVER (
                    PARTITION BY cusip_id, bond_sym_id, year_month, rule_id
                    ORDER BY trade_date DESC
                ) AS rn
            FROM candidates
            WHERE endpoint_price IS NOT NULL
              AND trade_date <= month_end_date
              AND staleness_weekday_business_days <= max_weekday_business_days
        )
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            month_end_date,
            rule_id,
            price_method,
            endpoint_window,
            trade_date AS endpoint_trade_date,
            endpoint_price,
            staleness_calendar_days,
            staleness_weekday_business_days,
            n_trades,
            total_volume,
            min_price,
            max_price,
            mean_price,
            median_price,
            vwap_price,
            last_price,
            any_price_lt_1,
            any_price_lt_10,
            any_price_gt_200,
            any_price_gt_500,
            any_price_gt_1000,
            endpoint_price < 1 AS endpoint_price_lt_1,
            endpoint_price < 10 AS endpoint_price_lt_10,
            endpoint_price > 200 AS endpoint_price_gt_200,
            endpoint_price > 500 AS endpoint_price_gt_500,
            endpoint_price > 1000 AS endpoint_price_gt_1000,
            return_ready_flag,
            valid_coupon_rate,
            valid_coupon_type,
            cpn_rt,
            cpn_type_cd,
            mtrty_dt,
            ind_144a,
            grade,
            master_resolution_method,
            grade_conflict_flag,
            sym_cd_conflict_flag
        FROM windowed
        WHERE rn = 1
        """
    )

    validation = fetch_one_dict(
        con,
        f"""
        WITH duplicate_keys AS (
            SELECT cusip_id, bond_sym_id, year_month, rule_id
            FROM endpoint_candidates
            GROUP BY cusip_id, bond_sym_id, year_month, rule_id
            HAVING count(*) > 1
        )
        SELECT
            count(*)::BIGINT AS n_endpoint_rows,
            (SELECT count(*)::BIGINT FROM duplicate_keys) AS n_duplicate_keys,
            sum(CASE
                WHEN endpoint_trade_date < DATE {qstr(target.start_date)}
                  OR endpoint_trade_date >= DATE {qstr(target.next_month_date)}
                THEN 1 ELSE 0 END)::BIGINT AS n_trade_date_window_violations,
            sum(CASE WHEN endpoint_trade_date > month_end_date
                THEN 1 ELSE 0 END)::BIGINT AS n_after_month_end_violations,
            sum(CASE
                WHEN price_method = 'median_price' AND endpoint_price <> median_price
                  OR price_method = 'vwap_price' AND endpoint_price <> vwap_price
                  OR price_method = 'last_price' AND endpoint_price <> last_price
                THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_mismatch
        FROM endpoint_candidates
        """
    )
    problems = {
        key: to_int(validation[key])
        for key in [
            "n_duplicate_keys",
            "n_trade_date_window_violations",
            "n_after_month_end_violations",
            "n_endpoint_price_mismatch",
        ]
    }
    if any(problems.values()):
        raise ValueError(f"Endpoint validation failed for {target.year_month}: {problems}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    columns_sql = ", ".join(OUTPUT_COLUMNS)
    con.execute(
        f"""
        COPY (
            SELECT {columns_sql}
            FROM endpoint_candidates
            ORDER BY year_month, rule_id, cusip_id, bond_sym_id
        )
        TO {qstr(out_path)}
        (FORMAT PARQUET)
        """
    )
    validation["year_month"] = target.year_month
    validation["output_path"] = str(out_path)
    return validation


def parquet_source(paths: list[Path]) -> str:
    if not paths:
        raise ValueError("No endpoint parquet paths supplied")
    return "read_parquet([" + ", ".join(qstr(path) for path in paths) + "])"


def create_all_endpoints_table(con: duckdb.DuckDBPyConnection, paths: list[Path]) -> None:
    con.execute("DROP TABLE IF EXISTS all_endpoints")
    con.execute(
        f"""
        CREATE TEMP TABLE all_endpoints AS
        SELECT *
        FROM {parquet_source(paths)}
        """
    )


def summary_rows(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        """
        SELECT
            year_month,
            rule_id,
            count(*)::BIGINT AS n_endpoint_rows,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
            sum(CASE WHEN coalesce(return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS return_ready_endpoint_rows,
            quantile_cont(staleness_calendar_days, 0.50) AS staleness_p50,
            quantile_cont(staleness_calendar_days, 0.75) AS staleness_p75,
            quantile_cont(staleness_calendar_days, 0.95) AS staleness_p95,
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
        GROUP BY year_month, rule_id
        ORDER BY year_month, rule_id
        """
    )


def price_distribution_rows(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        """
        SELECT
            year_month,
            rule_id,
            count(endpoint_price)::BIGINT AS n,
            min(endpoint_price) AS min,
            quantile_cont(endpoint_price, 0.01) AS p01,
            quantile_cont(endpoint_price, 0.05) AS p05,
            quantile_cont(endpoint_price, 0.50) AS median,
            quantile_cont(endpoint_price, 0.95) AS p95,
            quantile_cont(endpoint_price, 0.99) AS p99,
            max(endpoint_price) AS max
        FROM all_endpoints
        GROUP BY year_month, rule_id
        ORDER BY year_month, rule_id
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
            price_method,
            endpoint_window,
            endpoint_trade_date,
            month_end_date,
            staleness_calendar_days,
            staleness_weekday_business_days,
            endpoint_price,
            min_price,
            max_price,
            median_price,
            vwap_price,
            last_price,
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


def pair_preview_rows(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        """
        WITH pairs AS (
            SELECT
                e.year_month AS current_year_month,
                e.rule_id,
                b.endpoint_price_lt_1
                  OR b.endpoint_price_lt_10
                  OR b.endpoint_price_gt_200
                  OR b.endpoint_price_gt_500
                  OR b.endpoint_price_gt_1000
                    AS begin_price_flag,
                e.endpoint_price_lt_1
                  OR e.endpoint_price_lt_10
                  OR e.endpoint_price_gt_200
                  OR e.endpoint_price_gt_500
                  OR e.endpoint_price_gt_1000
                    AS end_price_flag,
                coalesce(b.return_ready_flag, false)
                  AND coalesce(e.return_ready_flag, false)
                    AS return_ready_pair_flag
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
            sum(CASE WHEN return_ready_pair_flag THEN 1 ELSE 0 END)::BIGINT
                AS n_return_ready_pair_eligible,
            sum(CASE WHEN begin_price_flag THEN 1 ELSE 0 END)::BIGINT
                AS n_pairs_with_begin_price_flag,
            sum(CASE WHEN end_price_flag THEN 1 ELSE 0 END)::BIGINT
                AS n_pairs_with_end_price_flag
        FROM pairs
        GROUP BY current_year_month, rule_id
        ORDER BY current_year_month, rule_id
        """
    )


def print_summary(
    summary: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    output_paths: list[Path],
) -> None:
    print("")
    print("Monthly endpoint candidate pilot")
    print("  endpoint rows by month and rule:")
    for row in summary:
        print(
            "    "
            f"{row['year_month']} / {row['rule_id']}: "
            f"{to_int(row['n_endpoint_rows']):,} endpoints, "
            f"{to_int(row['return_ready_endpoint_rows']):,} return-ready, "
            f"staleness p50/p75/p95="
            f"{row['staleness_p50']}/{row['staleness_p75']}/{row['staleness_p95']}, "
            f"flags lt10={to_int(row['n_endpoint_price_lt_10']):,}, "
            f"gt200={to_int(row['n_endpoint_price_gt_200']):,}"
        )
    print("  adjacent pair preview:")
    for row in pairs:
        print(
            "    "
            f"{row['current_year_month']} / {row['rule_id']}: "
            f"{to_int(row['n_pair_eligible']):,} pairs, "
            f"{to_int(row['n_return_ready_pair_eligible']):,} return-ready pairs"
        )
    print("  output paths:")
    for path in output_paths:
        print(f"    {path}")


def main() -> int:
    args = parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(f"Daily price manifest not found: {args.manifest}")

    targets = target_months(args)
    manifest_lookup = read_manifest(args.manifest)
    con = duckdb.connect()
    configure_duckdb(con, args)

    output_paths: list[Path] = []
    validation_rows: list[dict[str, Any]] = []
    for target in targets:
        daily_path = manifest_lookup.get(target.year_month)
        if daily_path is None:
            raise ValueError(f"Daily price manifest has no row for {target.year_month}")
        if not daily_path.exists():
            raise FileNotFoundError(f"Daily price candidate file missing: {daily_path}")
        out_path = output_path(args.output_root, target)
        if out_path.exists() and not args.overwrite:
            print(f"Skipping existing output without --overwrite: {out_path}")
        else:
            validation_rows.append(construct_month(con, target, daily_path, out_path))
        output_paths.append(out_path)

    missing_outputs = [path for path in output_paths if not path.exists()]
    if missing_outputs:
        raise FileNotFoundError(
            "Monthly endpoint output missing after construction: "
            + ", ".join(str(path) for path in missing_outputs)
        )

    create_all_endpoints_table(con, output_paths)
    summary = summary_rows(con)
    distribution = price_distribution_rows(con)
    outliers = outlier_sample_rows(con, args.outlier_sample_size)
    pairs = pair_preview_rows(con)

    args.audit_dir.mkdir(parents=True, exist_ok=True)
    write_dict_report(
        args.audit_dir / "monthly_endpoint_candidate_summary.csv",
        summary,
        [
            "year_month",
            "rule_id",
            "n_endpoint_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "return_ready_endpoint_rows",
            "staleness_p50",
            "staleness_p75",
            "staleness_p95",
            "n_endpoint_price_lt_1",
            "n_endpoint_price_lt_10",
            "n_endpoint_price_gt_200",
            "n_endpoint_price_gt_500",
            "n_endpoint_price_gt_1000",
        ],
    )
    write_dict_report(
        args.audit_dir / "monthly_endpoint_candidate_price_distribution.csv",
        distribution,
        ["year_month", "rule_id", "n", "min", "p01", "p05", "median", "p95", "p99", "max"],
    )
    write_dict_report(
        args.audit_dir / "monthly_endpoint_candidate_outlier_sample.csv",
        outliers,
        [
            "cusip_id",
            "bond_sym_id",
            "year_month",
            "rule_id",
            "price_method",
            "endpoint_window",
            "endpoint_trade_date",
            "month_end_date",
            "staleness_calendar_days",
            "staleness_weekday_business_days",
            "endpoint_price",
            "min_price",
            "max_price",
            "median_price",
            "vwap_price",
            "last_price",
            "return_ready_flag",
            "cpn_type_cd",
            "grade",
            "ind_144a",
            "master_resolution_method",
        ],
    )
    write_dict_report(
        args.audit_dir / "monthly_endpoint_candidate_pair_preview.csv",
        pairs,
        [
            "current_year_month",
            "rule_id",
            "n_pair_eligible",
            "n_return_ready_pair_eligible",
            "n_pairs_with_begin_price_flag",
            "n_pairs_with_end_price_flag",
        ],
    )

    if validation_rows:
        write_dict_report(
            args.audit_dir / "monthly_endpoint_candidate_validation.csv",
            validation_rows,
            [
                "year_month",
                "output_path",
                "n_endpoint_rows",
                "n_duplicate_keys",
                "n_trade_date_window_violations",
                "n_after_month_end_violations",
                "n_endpoint_price_mismatch",
            ],
        )

    print_summary(summary, pairs, output_paths)
    print(f"  audit folder: {args.audit_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
