#!/usr/bin/env python3
"""Validate the full daily TRACE price-candidate layer.

This script is read-only with respect to the derived daily price-candidate
parquet files. It does not construct monthly endpoint prices, returns, price
caps, grade filters, or 144A exclusions. It only reads the production manifest
and daily parquet files, then writes validation/audit reports.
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
EXPECTED_TOTAL_DAILY_ROWS = 26_229_202
EXPECTED_RETURN_READY_ROWS = 25_264_905
EXPECTED_ANY_PRICE_LT_1 = 15_247
EXPECTED_ANY_PRICE_LT_10 = 61_577
EXPECTED_ANY_PRICE_GT_200 = 1_911
EXPECTED_ANY_PRICE_GT_500 = 978
EXPECTED_ANY_PRICE_GT_1000 = 527

PRICE_METHODS = ["last_price", "median_price", "vwap_price", "mean_price"]
COMPARISONS = [
    ("abs_last_median", "abs(last_price - median_price)"),
    ("abs_last_vwap", "abs(last_price - vwap_price)"),
    ("abs_median_vwap", "abs(median_price - vwap_price)"),
]
SAFE_RESOLUTION_METHODS = [
    "unique_asof_match",
    "unique_symbol_tiebreak",
    "multi_match_economically_identical_excluding_grade_sym",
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate full daily TRACE price-candidate parquet layer."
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
        default=Path("data/audit/phase2/daily_price_candidates_full_validation"),
    )
    parser.add_argument("--start-year", type=int, default=EXPECTED_START_YEAR)
    parser.add_argument("--start-month", type=int, default=EXPECTED_START_MONTH)
    parser.add_argument("--end-year", type=int, default=EXPECTED_END_YEAR)
    parser.add_argument("--end-month", type=int, default=EXPECTED_END_MONTH)
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_daily_price_validation_duckdb"),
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
            row["daily_price_rows"] = to_int(raw.get("daily_price_rows"))
            row["return_ready_daily_rows"] = to_int(
                raw.get("return_ready_daily_rows")
            )
            row["any_price_lt_1"] = to_int(raw.get("any_price_lt_1"))
            row["any_price_lt_10"] = to_int(raw.get("any_price_lt_10"))
            row["any_price_gt_200"] = to_int(raw.get("any_price_gt_200"))
            row["any_price_gt_500"] = to_int(raw.get("any_price_gt_500"))
            row["any_price_gt_1000"] = to_int(raw.get("any_price_gt_1000"))
            rows.append(row)
    return rows


def manifest_lookup(rows: list[dict[str, Any]]) -> dict[tuple[int, int], dict[str, Any]]:
    lookup: dict[tuple[int, int], dict[str, Any]] = {}
    for row in rows:
        lookup[(row["year"], row["month"])] = row
    return lookup


def create_month_table(
    con: duckdb.DuckDBPyConnection, path: Path, table_name: str = "month_daily"
) -> None:
    con.execute(f"DROP TABLE IF EXISTS {table_name}")
    con.execute(
        f"""
        CREATE TEMP TABLE {table_name} AS
        SELECT
            cusip_id,
            bond_sym_id,
            try_cast(trade_date AS DATE) AS trade_date,
            year_month,
            n_trades,
            min_price,
            max_price,
            mean_price,
            median_price,
            vwap_price,
            last_price,
            cpn_type_cd,
            grade,
            ind_144a,
            cnvrb_fl,
            master_resolution_method,
            grade_conflict_flag,
            sym_cd_conflict_flag,
            valid_coupon_rate,
            valid_coupon_type,
            return_ready_flag,
            any_price_lt_1,
            any_price_lt_10,
            any_price_gt_200,
            any_price_gt_500,
            any_price_gt_1000
        FROM {parquet_source([path])}
        """
    )


def create_year_table(
    con: duckdb.DuckDBPyConnection, paths: list[Path], table_name: str = "year_daily"
) -> None:
    con.execute(f"DROP TABLE IF EXISTS {table_name}")
    con.execute(
        f"""
        CREATE TEMP TABLE {table_name} AS
        SELECT
            cusip_id,
            bond_sym_id,
            try_cast(trade_date AS DATE) AS trade_date,
            year_month,
            n_trades,
            min_price,
            max_price,
            mean_price,
            median_price,
            vwap_price,
            last_price,
            cpn_type_cd,
            grade,
            ind_144a,
            cnvrb_fl,
            master_resolution_method,
            grade_conflict_flag,
            sym_cd_conflict_flag,
            valid_coupon_rate,
            valid_coupon_type,
            return_ready_flag,
            any_price_lt_1,
            any_price_lt_10,
            any_price_gt_200,
            any_price_gt_500,
            any_price_gt_1000
        FROM {parquet_source(paths)}
        """
    )


def validate_month_file(
    con: duckdb.DuckDBPyConnection,
    target: MonthTarget,
    manifest_row: dict[str, Any] | None,
) -> dict[str, Any]:
    file_path_text = str(manifest_row.get("output_path", "")).strip() if manifest_row else ""
    file_path = Path(file_path_text) if file_path_text else None
    row: dict[str, Any] = {
        "year_month": target.year_month,
        "manifest_status": manifest_row.get("status", "") if manifest_row else "",
        "file_path": str(file_path) if file_path is not None else "",
        "file_exists": file_path.exists() if file_path is not None else False,
        "file_readable": False,
        "manifest_daily_price_rows": manifest_row.get("daily_price_rows", "")
        if manifest_row
        else "",
        "parquet_daily_price_rows": "",
        "rows_match_manifest": False,
        "min_trade_date": "",
        "max_trade_date": "",
        "date_window_violation_count": "",
        "n_duplicate_daily_keys": "",
        "n_unique_cusip_id": "",
        "n_unique_bond_sym_id": "",
        "n_trade_dates": "",
        "return_ready_daily_rows": "",
        "any_price_lt_1": "",
        "any_price_lt_10": "",
        "any_price_gt_200": "",
        "any_price_gt_500": "",
        "any_price_gt_1000": "",
        "valid_coupon_rate_rows": "",
        "valid_coupon_type_rows": "",
        "error_message": "",
    }

    if not row["file_exists"]:
        row["error_message"] = "file_missing"
        return row

    try:
        if file_path is None:
            row["error_message"] = "file_path_missing"
            return row
        create_month_table(con, file_path)
        stats = fetch_one_dict(
            con,
            f"""
            SELECT
                count(*)::BIGINT AS parquet_daily_price_rows,
                min(trade_date) AS min_trade_date,
                max(trade_date) AS max_trade_date,
                sum(CASE
                    WHEN trade_date < DATE {qstr(target.start_date)}
                      OR trade_date >= DATE {qstr(target.next_month_date)}
                    THEN 1 ELSE 0 END)::BIGINT AS date_window_violation_count,
                count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
                count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
                count(DISTINCT trade_date)::BIGINT AS n_trade_dates,
                sum(CASE WHEN coalesce(return_ready_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS return_ready_daily_rows,
                sum(CASE WHEN coalesce(valid_coupon_rate, false)
                    THEN 1 ELSE 0 END)::BIGINT AS valid_coupon_rate_rows,
                sum(CASE WHEN coalesce(valid_coupon_type, false)
                    THEN 1 ELSE 0 END)::BIGINT AS valid_coupon_type_rows,
                sum(CASE WHEN coalesce(any_price_lt_1, false)
                    THEN 1 ELSE 0 END)::BIGINT AS any_price_lt_1,
                sum(CASE WHEN coalesce(any_price_lt_10, false)
                    THEN 1 ELSE 0 END)::BIGINT AS any_price_lt_10,
                sum(CASE WHEN coalesce(any_price_gt_200, false)
                    THEN 1 ELSE 0 END)::BIGINT AS any_price_gt_200,
                sum(CASE WHEN coalesce(any_price_gt_500, false)
                    THEN 1 ELSE 0 END)::BIGINT AS any_price_gt_500,
                sum(CASE WHEN coalesce(any_price_gt_1000, false)
                    THEN 1 ELSE 0 END)::BIGINT AS any_price_gt_1000
            FROM month_daily
            """
        )
        duplicate_stats = fetch_one_dict(
            con,
            """
            SELECT count(*)::BIGINT AS n_duplicate_daily_keys
            FROM (
                SELECT cusip_id, bond_sym_id, trade_date
                FROM month_daily
                GROUP BY cusip_id, bond_sym_id, trade_date
                HAVING count(*) > 1
            )
            """
        )
        row.update(stats)
        row.update(duplicate_stats)
        row["file_readable"] = True
        row["rows_match_manifest"] = (
            to_int(row["manifest_daily_price_rows"])
            == to_int(row["parquet_daily_price_rows"])
        )
    except Exception as exc:  # noqa: BLE001 - report and continue validation.
        row["error_message"] = f"file_unreadable: {exc}"
    finally:
        con.execute("DROP TABLE IF EXISTS month_daily")
    return row


def method_distribution(con: duckdb.DuckDBPyConnection, year: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for method in PRICE_METHODS:
        stats = fetch_one_dict(
            con,
            f"""
            SELECT
                {year}::INTEGER AS year,
                {qstr(method)} AS price_method,
                count({method})::BIGINT AS n,
                min({method}) AS min,
                quantile_cont({method}, 0.01) AS p01,
                quantile_cont({method}, 0.05) AS p05,
                quantile_cont({method}, 0.50) AS median,
                quantile_cont({method}, 0.95) AS p95,
                quantile_cont({method}, 0.99) AS p99,
                max({method}) AS max,
                sum(CASE WHEN {method} < 1 THEN 1 ELSE 0 END)::BIGINT AS n_lt_1,
                sum(CASE WHEN {method} < 10 THEN 1 ELSE 0 END)::BIGINT AS n_lt_10,
                sum(CASE WHEN {method} > 200 THEN 1 ELSE 0 END)::BIGINT AS n_gt_200,
                sum(CASE WHEN {method} > 500 THEN 1 ELSE 0 END)::BIGINT AS n_gt_500,
                sum(CASE WHEN {method} > 1000 THEN 1 ELSE 0 END)::BIGINT AS n_gt_1000
            FROM year_daily
            """
        )
        rows.append(stats)
    return rows


def method_comparison(con: duckdb.DuckDBPyConnection, year: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for comparison, expression in COMPARISONS:
        stats = fetch_one_dict(
            con,
            f"""
            WITH diffs AS (
                SELECT {expression} AS diff
                FROM year_daily
                WHERE {expression} IS NOT NULL
            )
            SELECT
                {year}::INTEGER AS year,
                {qstr(comparison)} AS comparison,
                count(diff)::BIGINT AS n,
                quantile_cont(diff, 0.50) AS p50,
                quantile_cont(diff, 0.95) AS p95,
                quantile_cont(diff, 0.99) AS p99,
                max(diff) AS max
            FROM diffs
            """
        )
        rows.append(stats)
    return rows


def year_totals(con: duckdb.DuckDBPyConnection, year: int) -> dict[str, Any]:
    row = fetch_one_dict(
        con,
        f"""
        SELECT
            {year}::INTEGER AS year,
            count(*)::BIGINT AS n_daily_price_rows,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
            count(DISTINCT trade_date)::BIGINT AS n_trade_dates,
            count(DISTINCT year_month)::BIGINT AS n_year_months,
            sum(CASE WHEN coalesce(return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS return_ready_daily_rows,
            sum(CASE WHEN coalesce(any_price_lt_1, false)
                THEN 1 ELSE 0 END)::BIGINT AS any_price_lt_1,
            sum(CASE WHEN coalesce(any_price_lt_10, false)
                THEN 1 ELSE 0 END)::BIGINT AS any_price_lt_10,
            sum(CASE WHEN coalesce(any_price_gt_200, false)
                THEN 1 ELSE 0 END)::BIGINT AS any_price_gt_200,
            sum(CASE WHEN coalesce(any_price_gt_500, false)
                THEN 1 ELSE 0 END)::BIGINT AS any_price_gt_500,
            sum(CASE WHEN coalesce(any_price_gt_1000, false)
                THEN 1 ELSE 0 END)::BIGINT AS any_price_gt_1000
        FROM year_daily
        """
    )
    return row


def sanitize_column(value: Any) -> str:
    text = str(value if value is not None else "NULL")
    chars = [ch.lower() if ch.isalnum() else "_" for ch in text]
    compact = "_".join(part for part in "".join(chars).split("_") if part)
    return compact or "blank"


def normalized_value_expr(field: str) -> str:
    return (
        f"CASE WHEN {field} IS NULL THEN '<NULL>' "
        f"WHEN CAST({field} AS VARCHAR) = '' THEN '<BLANK>' "
        f"ELSE CAST({field} AS VARCHAR) END"
    )


def master_flags_by_year(
    con: duckdb.DuckDBPyConnection, year: int
) -> tuple[dict[str, Any], set[str]]:
    row = fetch_one_dict(
        con,
        f"""
        SELECT
            {year}::INTEGER AS year,
            count(*)::BIGINT AS n_daily_price_rows,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            sum(CASE WHEN coalesce(grade_conflict_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS grade_conflict_flag_count,
            sum(CASE WHEN coalesce(sym_cd_conflict_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS sym_cd_conflict_flag_count,
            sum(CASE WHEN ind_144a = 'Y' THEN 1 ELSE 0 END)::BIGINT
                AS ind_144a_y_count,
            sum(CASE WHEN cnvrb_fl = 'Y' THEN 1 ELSE 0 END)::BIGINT
                AS cnvrb_fl_y_count
        FROM year_daily
        """
    )

    dynamic_columns: set[str] = set()
    method_counts = fetch_dicts(
        con,
        f"""
        SELECT {normalized_value_expr('master_resolution_method')} AS value,
               count(*)::BIGINT AS n
        FROM year_daily
        GROUP BY 1
        """
    )
    for item in method_counts:
        column = "master_resolution_method__" + sanitize_column(item["value"])
        row[column] = item["n"]
        dynamic_columns.add(column)
    for method in SAFE_RESOLUTION_METHODS:
        column = "master_resolution_method__" + sanitize_column(method)
        row.setdefault(column, 0)
        dynamic_columns.add(column)

    grade_counts = fetch_dicts(
        con,
        f"""
        SELECT {normalized_value_expr('grade')} AS value,
               count(*)::BIGINT AS n
        FROM year_daily
        GROUP BY 1
        """
    )
    for item in grade_counts:
        column = "grade__" + sanitize_column(item["value"])
        row[column] = item["n"]
        dynamic_columns.add(column)
    return row, dynamic_columns


def outlier_sample(
    con: duckdb.DuckDBPyConnection,
    readable_paths: list[Path],
    sample_size: int,
) -> list[dict[str, Any]]:
    if not readable_paths or sample_size <= 0:
        return []
    per_bucket = max(1, sample_size // 5)
    return fetch_dicts(
        con,
        f"""
        WITH source AS (
            SELECT
                year_month,
                cusip_id,
                bond_sym_id,
                trade_date,
                n_trades,
                min_price,
                max_price,
                last_price,
                median_price,
                vwap_price,
                cpn_type_cd,
                grade,
                ind_144a,
                master_resolution_method,
                return_ready_flag,
                CASE
                    WHEN coalesce(any_price_gt_1000, false) THEN 'gt_1000'
                    WHEN coalesce(any_price_gt_500, false) THEN 'gt_500'
                    WHEN coalesce(any_price_gt_200, false) THEN 'gt_200'
                    WHEN coalesce(any_price_lt_1, false) THEN 'lt_1'
                    WHEN coalesce(any_price_lt_10, false) THEN 'lt_10'
                    ELSE 'other'
                END AS sample_bucket
            FROM {parquet_source(readable_paths)}
            WHERE coalesce(any_price_lt_1, false)
               OR coalesce(any_price_lt_10, false)
               OR coalesce(any_price_gt_200, false)
               OR coalesce(any_price_gt_500, false)
               OR coalesce(any_price_gt_1000, false)
        ),
        ranked AS (
            SELECT
                *,
                row_number() OVER (
                    PARTITION BY sample_bucket
                    ORDER BY year_month, trade_date, cusip_id, bond_sym_id
                ) AS sample_rank
            FROM source
        )
        SELECT
            year_month,
            cusip_id,
            bond_sym_id,
            trade_date,
            n_trades,
            min_price,
            max_price,
            last_price,
            median_price,
            vwap_price,
            cpn_type_cd,
            grade,
            ind_144a,
            master_resolution_method,
            return_ready_flag
        FROM ranked
        WHERE sample_rank <= {per_bucket}
        ORDER BY sample_bucket, year_month, trade_date, cusip_id, bond_sym_id
        LIMIT {sample_size}
        """
    )


def output_path(row: dict[str, Any] | None) -> Path | None:
    if row is None:
        return None
    path = str(row.get("output_path", "")).strip()
    if not path:
        return None
    return Path(path)


def build_summary_text(
    passed: bool,
    validation_notes: list[str],
    manifest_summary: dict[str, Any],
    period_rows: list[dict[str, Any]],
    outlier_rows: list[dict[str, Any]],
) -> str:
    total_duplicate_keys = sum(to_int(row["n_duplicate_daily_keys"]) for row in period_rows)
    date_violations = sum(
        to_int(row["date_window_violation_count"]) for row in period_rows
    )
    top_lt_10 = sorted(
        ((row["year_month"], to_int(row["any_price_lt_10"])) for row in outlier_rows),
        key=lambda item: (-item[1], item[0]),
    )[:5]
    top_gt_200 = sorted(
        ((row["year_month"], to_int(row["any_price_gt_200"])) for row in outlier_rows),
        key=lambda item: (-item[1], item[0]),
    )[:5]
    recommendation = (
        "Proceed to monthly endpoint price design with explicit endpoint outlier "
        "validation; do not silently cap daily prices."
        if passed
        else "Resolve validation failures before monthly endpoint price design."
    )

    lines = [
        "Daily TRACE Price-Candidate Full Validation",
        "",
        f"Validation passed: {passed}",
        f"Total daily rows: {manifest_summary['parquet_total_daily_rows']:,}",
        f"Total return-ready daily rows: {manifest_summary['total_return_ready_daily_rows']:,}",
        f"Total months: {manifest_summary['n_unique_year_months']:,}",
        f"Duplicate daily key count: {total_duplicate_keys:,}",
        f"Date-window violations: {date_violations:,}",
        "",
        "Low/high price flags:",
        f"- any_price_lt_1: {manifest_summary['total_any_price_lt_1']:,}",
        f"- any_price_lt_10: {manifest_summary['total_any_price_lt_10']:,}",
        f"- any_price_gt_200: {manifest_summary['total_any_price_gt_200']:,}",
        f"- any_price_gt_500: {manifest_summary['total_any_price_gt_500']:,}",
        f"- any_price_gt_1000: {manifest_summary['total_any_price_gt_1000']:,}",
        "",
        "Most problematic months by count:",
        "- any_price_lt_10: "
        + ", ".join(f"{month} ({count:,})" for month, count in top_lt_10),
        "- any_price_gt_200: "
        + ", ".join(f"{month} ({count:,})" for month, count in top_gt_200),
        "",
        "Validation notes:",
    ]
    if validation_notes:
        lines.extend(f"- {note}" for note in validation_notes)
    else:
        lines.append("- No blocking validation issues found.")
    lines.extend(["", f"Recommendation: {recommendation}", ""])
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(f"Daily price manifest not found: {args.manifest}")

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
    readable_paths_by_year: dict[int, list[Path]] = {}
    readable_paths_all: list[Path] = []
    for target in months:
        row = validate_month_file(con, target, lookup.get((target.year, target.month)))
        period_rows.append(row)
        if row["file_readable"]:
            path = Path(str(row["file_path"]))
            readable_paths_by_year.setdefault(target.year, []).append(path)
            readable_paths_all.append(path)

    manifest_total_daily_rows = sum(
        row["daily_price_rows"]
        for row in manifest_rows
        if (row["year"], row["month"]) in expected_keys
    )
    parquet_total_daily_rows = sum(
        to_int(row["parquet_daily_price_rows"]) for row in period_rows
    )
    total_return_ready = sum(to_int(row["return_ready_daily_rows"]) for row in period_rows)
    total_any_price_lt_1 = sum(to_int(row["any_price_lt_1"]) for row in period_rows)
    total_any_price_lt_10 = sum(to_int(row["any_price_lt_10"]) for row in period_rows)
    total_any_price_gt_200 = sum(to_int(row["any_price_gt_200"]) for row in period_rows)
    total_any_price_gt_500 = sum(to_int(row["any_price_gt_500"]) for row in period_rows)
    total_any_price_gt_1000 = sum(to_int(row["any_price_gt_1000"]) for row in period_rows)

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
        "n_output_files_readable": sum(1 for row in period_rows if row["file_readable"]),
        "manifest_total_daily_rows": manifest_total_daily_rows,
        "parquet_total_daily_rows": parquet_total_daily_rows,
        "totals_match_flag": (
            manifest_total_daily_rows
            == parquet_total_daily_rows
            == EXPECTED_TOTAL_DAILY_ROWS
        ),
        "total_return_ready_daily_rows": total_return_ready,
        "total_any_price_lt_1": total_any_price_lt_1,
        "total_any_price_lt_10": total_any_price_lt_10,
        "total_any_price_gt_200": total_any_price_gt_200,
        "total_any_price_gt_500": total_any_price_gt_500,
        "total_any_price_gt_1000": total_any_price_gt_1000,
    }

    totals_by_year_rows: list[dict[str, Any]] = []
    distribution_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    master_flag_rows: list[dict[str, Any]] = []
    master_dynamic_columns: set[str] = set()

    for year in sorted(readable_paths_by_year):
        create_year_table(con, readable_paths_by_year[year])
        totals_by_year_rows.append(year_totals(con, year))
        distribution_rows.extend(method_distribution(con, year))
        comparison_rows.extend(method_comparison(con, year))
        master_row, dynamic_columns = master_flags_by_year(con, year)
        master_flag_rows.append(master_row)
        master_dynamic_columns.update(dynamic_columns)
        con.execute("DROP TABLE IF EXISTS year_daily")

    outlier_count_rows: list[dict[str, Any]] = []
    return_ready_rows: list[dict[str, Any]] = []
    for row in period_rows:
        n_rows = to_int(row["parquet_daily_price_rows"])
        outlier_count_rows.append(
            {
                "year_month": row["year_month"],
                "n_daily_price_rows": n_rows,
                "any_price_lt_1": to_int(row["any_price_lt_1"]),
                "any_price_lt_10": to_int(row["any_price_lt_10"]),
                "any_price_gt_200": to_int(row["any_price_gt_200"]),
                "any_price_gt_500": to_int(row["any_price_gt_500"]),
                "any_price_gt_1000": to_int(row["any_price_gt_1000"]),
                "share_lt_1": to_int(row["any_price_lt_1"]) / n_rows
                if n_rows
                else "",
                "share_lt_10": to_int(row["any_price_lt_10"]) / n_rows
                if n_rows
                else "",
                "share_gt_200": to_int(row["any_price_gt_200"]) / n_rows
                if n_rows
                else "",
                "share_gt_500": to_int(row["any_price_gt_500"]) / n_rows
                if n_rows
                else "",
                "share_gt_1000": to_int(row["any_price_gt_1000"]) / n_rows
                if n_rows
                else "",
            }
        )
        valid_rate = to_int(row["valid_coupon_rate_rows"])
        valid_type = to_int(row["valid_coupon_type_rows"])
        return_ready_rows.append(
            {
                "year_month": row["year_month"],
                "n_daily_price_rows": n_rows,
                "return_ready_daily_rows": to_int(row["return_ready_daily_rows"]),
                "return_ready_share": to_int(row["return_ready_daily_rows"]) / n_rows
                if n_rows
                else "",
                "valid_coupon_rate_rows": valid_rate,
                "valid_coupon_type_rows": valid_type,
                "invalid_coupon_rate_rows": n_rows - valid_rate,
                "invalid_coupon_type_rows": n_rows - valid_type,
            }
        )

    sample_rows = outlier_sample(con, readable_paths_all, args.outlier_sample_size)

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
    if sum(to_int(row["n_duplicate_daily_keys"]) for row in period_rows):
        validation_notes.append("Duplicate daily keys found.")
    if sum(to_int(row["date_window_violation_count"]) for row in period_rows):
        validation_notes.append("Date-window violations found.")
    if parquet_total_daily_rows != EXPECTED_TOTAL_DAILY_ROWS:
        validation_notes.append(
            "Parquet total daily rows do not match expected "
            f"{EXPECTED_TOTAL_DAILY_ROWS:,}."
        )
    if manifest_total_daily_rows != parquet_total_daily_rows:
        validation_notes.append("Manifest and parquet total daily rows differ.")
    if total_return_ready != EXPECTED_RETURN_READY_ROWS:
        validation_notes.append("Return-ready row total differs from expected production total.")
    if total_any_price_lt_1 != EXPECTED_ANY_PRICE_LT_1:
        validation_notes.append("any_price_lt_1 total differs from expected production total.")
    if total_any_price_lt_10 != EXPECTED_ANY_PRICE_LT_10:
        validation_notes.append("any_price_lt_10 total differs from expected production total.")
    if total_any_price_gt_200 != EXPECTED_ANY_PRICE_GT_200:
        validation_notes.append("any_price_gt_200 total differs from expected production total.")
    if total_any_price_gt_500 != EXPECTED_ANY_PRICE_GT_500:
        validation_notes.append("any_price_gt_500 total differs from expected production total.")
    if total_any_price_gt_1000 != EXPECTED_ANY_PRICE_GT_1000:
        validation_notes.append("any_price_gt_1000 total differs from expected production total.")
    unreadable = [row for row in period_rows if not row["file_readable"]]
    if unreadable:
        validation_notes.append(f"{len(unreadable):,} expected output files are unreadable.")

    passed = not validation_notes
    manifest_validation_row["validation_passed"] = passed

    output_dir = args.output_dir
    write_dict_report(
        output_dir / "daily_price_manifest_validation.csv",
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
            "manifest_total_daily_rows",
            "parquet_total_daily_rows",
            "totals_match_flag",
        ],
    )

    write_dict_report(
        output_dir / "daily_price_period_validation.csv",
        period_rows,
        [
            "year_month",
            "manifest_status",
            "file_path",
            "file_exists",
            "file_readable",
            "manifest_daily_price_rows",
            "parquet_daily_price_rows",
            "rows_match_manifest",
            "min_trade_date",
            "max_trade_date",
            "date_window_violation_count",
            "n_duplicate_daily_keys",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_trade_dates",
            "return_ready_daily_rows",
            "any_price_lt_1",
            "any_price_lt_10",
            "any_price_gt_200",
            "any_price_gt_500",
            "any_price_gt_1000",
        ],
    )

    write_dict_report(
        output_dir / "daily_price_totals_by_year.csv",
        totals_by_year_rows,
        [
            "year",
            "n_daily_price_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_trade_dates",
            "n_year_months",
            "return_ready_daily_rows",
            "any_price_lt_1",
            "any_price_lt_10",
            "any_price_gt_200",
            "any_price_gt_500",
            "any_price_gt_1000",
        ],
    )

    write_dict_report(
        output_dir / "daily_price_method_distribution_full.csv",
        distribution_rows,
        [
            "year",
            "price_method",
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
        output_dir / "daily_price_method_comparison_full.csv",
        comparison_rows,
        ["year", "comparison", "n", "p50", "p95", "p99", "max"],
    )

    write_dict_report(
        output_dir / "daily_price_outlier_counts_by_month.csv",
        outlier_count_rows,
        [
            "year_month",
            "n_daily_price_rows",
            "any_price_lt_1",
            "any_price_lt_10",
            "any_price_gt_200",
            "any_price_gt_500",
            "any_price_gt_1000",
            "share_lt_1",
            "share_lt_10",
            "share_gt_200",
            "share_gt_500",
            "share_gt_1000",
        ],
    )

    write_dict_report(
        output_dir / "daily_price_outlier_sample_full.csv",
        sample_rows,
        [
            "year_month",
            "cusip_id",
            "bond_sym_id",
            "trade_date",
            "n_trades",
            "min_price",
            "max_price",
            "last_price",
            "median_price",
            "vwap_price",
            "cpn_type_cd",
            "grade",
            "ind_144a",
            "master_resolution_method",
            "return_ready_flag",
        ],
    )

    write_dict_report(
        output_dir / "daily_price_return_ready_by_month.csv",
        return_ready_rows,
        [
            "year_month",
            "n_daily_price_rows",
            "return_ready_daily_rows",
            "return_ready_share",
            "valid_coupon_rate_rows",
            "valid_coupon_type_rows",
            "invalid_coupon_rate_rows",
            "invalid_coupon_type_rows",
        ],
    )

    master_columns = [
        "year",
        "n_daily_price_rows",
        "n_unique_cusip_id",
        "grade_conflict_flag_count",
        "sym_cd_conflict_flag_count",
        "ind_144a_y_count",
        "cnvrb_fl_y_count",
    ] + sorted(master_dynamic_columns)
    for row in master_flag_rows:
        for column in master_dynamic_columns:
            row.setdefault(column, 0)
    write_dict_report(
        output_dir / "daily_price_master_flags_by_year.csv",
        master_flag_rows,
        master_columns,
    )

    summary_text = build_summary_text(
        passed,
        validation_notes,
        manifest_validation_row,
        period_rows,
        outlier_count_rows,
    )
    write_text_report(output_dir / "daily_price_validation_summary.txt", summary_text)

    print("")
    print("Daily TRACE price-candidate full validation")
    print(f"  validation passed: {passed}")
    print(f"  manifest months: {len(unique_manifest_keys):,}")
    print(f"  output files readable: {manifest_validation_row['n_output_files_readable']:,}")
    print(f"  total daily rows: {parquet_total_daily_rows:,}")
    print(f"  return-ready daily rows: {total_return_ready:,}")
    print(
        "  price flags: "
        f"lt1={total_any_price_lt_1:,}, "
        f"lt10={total_any_price_lt_10:,}, "
        f"gt200={total_any_price_gt_200:,}, "
        f"gt500={total_any_price_gt_500:,}, "
        f"gt1000={total_any_price_gt_1000:,}"
    )
    print(
        "  duplicate daily keys: "
        f"{sum(to_int(row['n_duplicate_daily_keys']) for row in period_rows):,}"
    )
    print(
        "  date-window violations: "
        f"{sum(to_int(row['date_window_violation_count']) for row in period_rows):,}"
    )
    print(f"  output folder: {output_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
