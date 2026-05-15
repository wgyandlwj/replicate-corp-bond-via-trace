#!/usr/bin/env python3
"""Validate and normalize Cboe VIX index input.

This script validates only the Cboe VIX index file and writes a normalized
daily VIX input plus audit reports. It does not link to TRACE, construct VIX
beta, construct distance-to-default, create a final panel, drop production
rows, construct scaled returns, cap/winsorize, or apply final filters.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import duckdb


EXPECTED_START = "2001-01-01"
EXPECTED_FIRST_TRADING_DATE = "2001-01-02"
EXPECTED_END = "2020-12-31"

FIELD_CANDIDATES = {
    "date": ["date", "dt", "caldt", "trading_date"],
    "vix_close": ["vix", "vix_close", "close", "vixclose", "vix close"],
    "vix_open": ["vixo", "vix_open", "open", "vixopen", "vix open"],
    "vix_high": ["vixh", "vix_high", "high", "vixhigh", "vix high"],
    "vix_low": ["vixl", "vix_low", "low", "vixlow", "vix low"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Cboe VIX input.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/inputs/cboe/cboe_vix_indexes_2001_2020.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/derived/monthly_returns/inputs/cboe/cboe_vix_validated.parquet"),
    )
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=Path("data/audit/phase2/cboe_vix_validation"),
    )
    parser.add_argument("--duckdb-memory-limit", default="4GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_cboe_vix_validation_duckdb"),
    )
    return parser.parse_args()


def qstr(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def qident(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    return value


def to_int(value: Any) -> int:
    if value is None:
        return 0
    text = str(value).strip()
    if not text:
        return 0
    return int(float(text))


def connect(args: argparse.Namespace) -> duckdb.DuckDBPyConnection:
    args.duckdb_temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = {qstr(args.duckdb_memory_limit)}")
    con.execute(f"SET temp_directory = {qstr(args.duckdb_temp_dir)}")
    con.execute("SET preserve_insertion_order = false")
    return con


def fetch_one(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    result = con.execute(sql)
    columns = [item[0] for item in result.description]
    rows = [dict(zip(columns, row)) for row in result.fetchall()]
    if len(rows) != 1:
        raise ValueError(f"Expected one row, got {len(rows)} for query:\n{sql}")
    return rows[0]


def write_query_report(con: duckdb.DuckDBPyConnection, path: Path, sql: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({sql}) TO {qstr(path)} (HEADER, DELIMITER ',')")
    print(f"Wrote {path}")


def write_dict_report(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: csv_value(row.get(column, "")) for column in columns})
    print(f"Wrote {path}")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"Wrote {path}")


def detect_columns(con: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    rows = con.execute(
        f"""
        DESCRIBE SELECT *
        FROM read_csv_auto({qstr(path)}, all_varchar=true, filename=true)
        LIMIT 0
        """
    ).fetchall()
    return [row[0] for row in rows]


def normalized_name(name: str) -> str:
    return name.lower().replace("_", "").replace(" ", "").replace("-", "")


def build_mapping(columns: list[str]) -> dict[str, str | None]:
    by_normalized = {normalized_name(column): column for column in columns}
    mapping: dict[str, str | None] = {}
    for field, candidates in FIELD_CANDIDATES.items():
        mapped = None
        for candidate in candidates:
            key = normalized_name(candidate)
            if key in by_normalized:
                mapped = by_normalized[key]
                break
        mapping[field] = mapped
    return mapping


def mapped_double(mapping: dict[str, str | None], field: str) -> str:
    column = mapping.get(field)
    if column is None:
        return "CAST(NULL AS DOUBLE)"
    return f"TRY_CAST(NULLIF(TRIM({qident(column)}), '') AS DOUBLE)"


def mapped_raw(mapping: dict[str, str | None], field: str) -> str:
    column = mapping.get(field)
    if column is None:
        return "CAST(NULL AS VARCHAR)"
    return qident(column)


def mapped_date(mapping: dict[str, str | None]) -> str:
    column = mapping.get("date")
    if column is None:
        return "CAST(NULL AS DATE)"
    quoted = qident(column)
    return f"""
        COALESCE(
            TRY_CAST({quoted} AS DATE),
            TRY_STRPTIME({quoted}, '%m/%d/%Y'),
            TRY_STRPTIME({quoted}, '%Y%m%d')
        )
    """


def create_normalized_table(
    con: duckdb.DuckDBPyConnection,
    path: Path,
    mapping: dict[str, str | None],
) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE raw_vix AS
        SELECT
            row_number() OVER () AS source_row_number,
            *
        FROM read_csv_auto({qstr(path)}, all_varchar=true, filename=true)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE vix_parsed_all AS
        SELECT
            source_row_number,
            {mapped_date(mapping)} AS date,
            strftime({mapped_date(mapping)}, '%Y-%m') AS year_month,
            {mapped_double(mapping, 'vix_open')} AS vix_open,
            {mapped_double(mapping, 'vix_high')} AS vix_high,
            {mapped_double(mapping, 'vix_low')} AS vix_low,
            {mapped_double(mapping, 'vix_close')} AS vix_level,
            {mapped_raw(mapping, 'vix_close')} AS vix_close_raw,
            filename AS source_file
        FROM raw_vix
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE vix_raw_validation AS
        WITH lagged AS (
            SELECT
                *,
                lag(vix_level) OVER (ORDER BY date, source_row_number) AS lag_vix_level
            FROM vix_parsed_all
        )
        SELECT
            source_row_number,
            date,
            year_month,
            vix_open,
            vix_high,
            vix_low,
            vix_level,
            vix_level - lag_vix_level AS vix_change,
            CASE
                WHEN lag_vix_level > 0 THEN vix_level / lag_vix_level - 1
                ELSE NULL
            END AS vix_pct_change,
            CASE
                WHEN lag_vix_level > 0 AND vix_level > 0 THEN ln(vix_level / lag_vix_level)
                ELSE NULL
            END AS vix_log_change,
            vix_close_raw,
            source_file,
            'cboe_vix' AS source,
            TRUE AS vix_level_is_index_level_flag
        FROM lagged
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE vix_resolved_daily AS
        WITH ranked AS (
            SELECT
                *,
                COUNT(*) OVER (PARTITION BY date) AS raw_rows_for_date,
                row_number() OVER (
                    PARTITION BY date
                    ORDER BY
                        (CASE WHEN vix_open IS NOT NULL THEN 1 ELSE 0 END
                       + CASE WHEN vix_high IS NOT NULL THEN 1 ELSE 0 END
                       + CASE WHEN vix_low IS NOT NULL THEN 1 ELSE 0 END
                       + CASE WHEN vix_level IS NOT NULL THEN 1 ELSE 0 END) DESC,
                        source_row_number
                ) AS rn
            FROM vix_parsed_all
            WHERE date IS NOT NULL
              AND vix_level IS NOT NULL
        )
        SELECT *
        FROM ranked
        WHERE rn = 1
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE vix_normalized AS
        WITH lagged AS (
            SELECT
                *,
                lag(vix_level) OVER (ORDER BY date) AS lag_vix_level
            FROM vix_resolved_daily
        )
        SELECT
            date,
            year_month,
            vix_open,
            vix_high,
            vix_low,
            vix_level,
            vix_level - lag_vix_level AS vix_change,
            CASE
                WHEN lag_vix_level > 0 THEN vix_level / lag_vix_level - 1
                ELSE NULL
            END AS vix_pct_change,
            CASE
                WHEN lag_vix_level > 0 AND vix_level > 0 THEN ln(vix_level / lag_vix_level)
                ELSE NULL
            END AS vix_log_change,
            source_file,
            'cboe_vix' AS source,
            TRUE AS vix_level_is_index_level_flag,
            raw_rows_for_date > 1 AS duplicate_date_resolved_flag,
            source_row_number AS chosen_source_row_number
        FROM lagged
        """
    )


def validation_metrics(
    con: duckdb.DuckDBPyConnection,
    path: Path,
    mapping: dict[str, str | None],
) -> dict[str, Any]:
    return fetch_one(
        con,
        f"""
        WITH raw_duplicate_dates AS (
            SELECT date, COUNT(*) AS n_rows
            FROM vix_parsed_all
            WHERE date IS NOT NULL
            GROUP BY date
            HAVING COUNT(*) > 1
        ),
        normalized_duplicate_dates AS (
            SELECT date, COUNT(*) AS n_rows
            FROM vix_normalized
            WHERE date IS NOT NULL
            GROUP BY date
            HAVING COUNT(*) > 1
        ),
        expected_weekdays AS (
            SELECT CAST(expected_date AS DATE) AS expected_date
            FROM generate_series(
                DATE {qstr(EXPECTED_START)},
                DATE {qstr(EXPECTED_END)},
                INTERVAL 1 DAY
            ) AS t(expected_date)
            WHERE dayofweek(expected_date) BETWEEN 1 AND 5
        ),
        missing_weekdays AS (
            SELECT e.expected_date
            FROM expected_weekdays e
            LEFT JOIN vix_normalized v
                ON e.expected_date = v.date
            WHERE v.date IS NULL
        ),
        large_changes AS (
            SELECT *
            FROM vix_normalized
            WHERE abs(vix_change) > 10
               OR abs(vix_pct_change) > 0.50
        )
        SELECT
            {qstr(path)} AS input_path,
            TRUE AS file_exists,
            COUNT(*) AS n_rows,
            COUNT(date) AS n_parseable_dates,
            COUNT(*) - COUNT(date) AS n_bad_dates,
            COUNT(vix_level) AS n_vix_level_numeric,
            COUNT(*) - COUNT(vix_level) AS n_missing_vix_level,
            COUNT(vix_open) AS n_vix_open_numeric,
            COUNT(vix_high) AS n_vix_high_numeric,
            COUNT(vix_low) AS n_vix_low_numeric,
            MIN(date) AS first_date,
            MAX(date) AS last_date,
            COUNT(DISTINCT date) AS n_unique_dates,
            (SELECT COUNT(*) FROM normalized_duplicate_dates) AS n_duplicate_date_groups,
            (SELECT COALESCE(SUM(n_rows - 1), 0) FROM normalized_duplicate_dates) AS n_duplicate_date_extra_rows,
            (SELECT COUNT(*) FROM missing_weekdays) AS n_missing_weekdays,
            (SELECT COUNT(*) FROM large_changes) AS n_large_daily_changes,
            MIN(vix_level) AS min_vix_level,
            quantile_cont(vix_level, 0.50) AS median_vix_level,
            MAX(vix_level) AS max_vix_level,
            MIN(vix_pct_change) AS min_vix_pct_change,
            MAX(vix_pct_change) AS max_vix_pct_change,
            (SELECT COUNT(*) FROM vix_parsed_all) AS raw_rows,
            (SELECT COUNT(*) - COUNT(date) FROM vix_parsed_all) AS raw_bad_date_rows,
            (SELECT COUNT(*) - COUNT(vix_level) FROM vix_parsed_all) AS raw_missing_vix_level_rows,
            (SELECT COUNT(*) FROM raw_duplicate_dates) AS raw_duplicate_date_groups,
            (SELECT COALESCE(SUM(n_rows - 1), 0) FROM raw_duplicate_dates) AS raw_duplicate_date_extra_rows,
            (SELECT COUNT(*) FROM normalized_duplicate_dates) AS normalized_duplicate_date_groups,
            (SELECT COUNT(*) FROM vix_normalized WHERE duplicate_date_resolved_flag) AS n_duplicate_dates_resolved,
            {mapping.get('date') is not None} AS date_field_present,
            {mapping.get('vix_close') is not None} AS vix_close_field_present,
            {mapping.get('vix_open') is not None} AS vix_open_field_present,
            {mapping.get('vix_high') is not None} AS vix_high_field_present,
            {mapping.get('vix_low') is not None} AS vix_low_field_present
        FROM vix_normalized
        """
    )


def validation_pass(metrics: dict[str, Any]) -> bool:
    first_date = str(metrics.get("first_date") or "")[:10]
    last_date = str(metrics.get("last_date") or "")[:10]
    return all(
        [
            bool(metrics.get("file_exists")),
            bool(metrics.get("date_field_present")),
            bool(metrics.get("vix_close_field_present")),
            to_int(metrics.get("n_rows")) > 0,
            to_int(metrics.get("n_bad_dates")) == 0,
            to_int(metrics.get("n_missing_vix_level")) == 0,
            to_int(metrics.get("normalized_duplicate_date_groups")) == 0,
            first_date <= EXPECTED_FIRST_TRADING_DATE,
            last_date >= EXPECTED_END,
            float(metrics.get("min_vix_level") or 0.0) > 0.0,
            float(metrics.get("median_vix_level") or 0.0) > 5.0,
            float(metrics.get("max_vix_level") or 0.0) > 10.0,
        ]
    )


def write_normalized_output(
    con: duckdb.DuckDBPyConnection,
    output_path: Path,
    passed: bool,
) -> None:
    if not passed:
        print("Validation did not pass; normalized VIX output was not written.")
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"""
        COPY (
            SELECT
                date,
                year_month,
                vix_open,
                vix_high,
                vix_low,
                vix_level,
                vix_change,
                vix_pct_change,
                vix_log_change,
                source_file,
                source,
                vix_level_is_index_level_flag
            FROM vix_normalized
            ORDER BY date
        )
        TO {qstr(output_path)}
        (FORMAT PARQUET)
        """
    )
    print(f"Wrote {output_path}")


def write_reports(
    con: duckdb.DuckDBPyConnection,
    args: argparse.Namespace,
    mapping: dict[str, str | None],
    metrics: dict[str, Any],
    passed: bool,
) -> None:
    manifest_row = dict(metrics)
    manifest_row.update(
        {
            "expected_start": EXPECTED_START,
            "expected_end": EXPECTED_END,
            "mapped_date_column": mapping.get("date") or "",
            "mapped_vix_close_column": mapping.get("vix_close") or "",
            "mapped_vix_open_column": mapping.get("vix_open") or "",
            "mapped_vix_high_column": mapping.get("vix_high") or "",
            "mapped_vix_low_column": mapping.get("vix_low") or "",
            "normalized_output_path": str(args.output),
            "validation_status": "PASS" if passed else "FAIL",
        }
    )
    write_dict_report(
        args.audit_dir / "cboe_vix_input_manifest.csv",
        [manifest_row],
        [
            "input_path",
            "file_exists",
            "n_rows",
            "n_parseable_dates",
            "n_bad_dates",
            "n_vix_level_numeric",
            "n_missing_vix_level",
            "n_vix_open_numeric",
            "n_vix_high_numeric",
            "n_vix_low_numeric",
            "first_date",
            "last_date",
            "expected_start",
            "expected_end",
            "n_unique_dates",
            "n_duplicate_date_groups",
            "n_duplicate_date_extra_rows",
            "n_missing_weekdays",
            "n_large_daily_changes",
            "raw_rows",
            "raw_bad_date_rows",
            "raw_missing_vix_level_rows",
            "raw_duplicate_date_groups",
            "raw_duplicate_date_extra_rows",
            "normalized_duplicate_date_groups",
            "n_duplicate_dates_resolved",
            "date_field_present",
            "vix_close_field_present",
            "vix_open_field_present",
            "vix_high_field_present",
            "vix_low_field_present",
            "mapped_date_column",
            "mapped_vix_close_column",
            "mapped_vix_open_column",
            "mapped_vix_high_column",
            "mapped_vix_low_column",
            "normalized_output_path",
            "validation_status",
        ],
    )
    write_query_report(
        con,
        args.audit_dir / "cboe_vix_daily_validation.csv",
        """
        WITH duplicate_dates AS (
            SELECT date, COUNT(*) AS n_rows
            FROM vix_parsed_all
            WHERE date IS NOT NULL
            GROUP BY date
            HAVING COUNT(*) > 1
        )
        SELECT
            v.source_row_number,
            v.date,
            v.year_month,
            v.vix_open,
            v.vix_high,
            v.vix_low,
            v.vix_level,
            v.vix_change,
            v.vix_pct_change,
            v.vix_log_change,
            v.vix_close_raw,
            v.date IS NOT NULL AS parseable_date_flag,
            v.vix_level IS NULL AS missing_vix_level_flag,
            d.n_rows IS NOT NULL AS duplicate_date_flag,
            (abs(v.vix_change) > 10 OR abs(v.vix_pct_change) > 0.50) AS large_daily_change_flag,
            CASE
                WHEN v.date IS NULL THEN 'date_not_parseable'
                WHEN v.vix_level IS NULL THEN 'missing_or_nonnumeric_vix_close'
                WHEN d.n_rows IS NOT NULL THEN 'duplicate_date'
                WHEN abs(v.vix_change) > 10 THEN 'absolute_vix_change_gt_10'
                WHEN abs(v.vix_pct_change) > 0.50 THEN 'vix_pct_change_abs_gt_50pct'
                ELSE ''
            END AS warning_reason
        FROM vix_raw_validation v
        LEFT JOIN duplicate_dates d USING (date)
        ORDER BY v.date, v.source_row_number
        """,
    )
    write_query_report(
        con,
        args.audit_dir / "cboe_vix_normalized_validation.csv",
        """
        SELECT
            date,
            year_month,
            vix_open,
            vix_high,
            vix_low,
            vix_level,
            vix_change,
            vix_pct_change,
            vix_log_change,
            duplicate_date_resolved_flag,
            chosen_source_row_number,
            source_file
        FROM vix_normalized
        ORDER BY date
        """,
    )
    write_query_report(
        con,
        args.audit_dir / "cboe_vix_missing_dates.csv",
        """
        WITH expected_weekdays AS (
            SELECT CAST(expected_date AS DATE) AS expected_date
            FROM generate_series(
                DATE '2001-01-01',
                DATE '2020-12-31',
                INTERVAL 1 DAY
            ) AS t(expected_date)
            WHERE dayofweek(expected_date) BETWEEN 1 AND 5
        )
        SELECT
            e.expected_date AS missing_weekday_date,
            strftime(e.expected_date, '%Y-%m') AS year_month,
            'weekday_missing_from_input_likely_market_holiday_or_data_gap' AS note
        FROM expected_weekdays e
        LEFT JOIN vix_normalized v
            ON e.expected_date = v.date
        WHERE v.date IS NULL
        ORDER BY e.expected_date
        """,
    )
    write_query_report(
        con,
        args.audit_dir / "cboe_vix_distribution.csv",
        """
        SELECT
            field_name,
            n,
            missing,
            min,
            p01,
            p05,
            median,
            mean,
            p95,
            p99,
            max,
            std,
            n_abs_gt_10,
            n_abs_gt_25,
            n_abs_gt_50
        FROM (
            SELECT
                'vix_level' AS field_name,
                COUNT(vix_level) AS n,
                COUNT(*) - COUNT(vix_level) AS missing,
                MIN(vix_level) AS min,
                quantile_cont(vix_level, 0.01) AS p01,
                quantile_cont(vix_level, 0.05) AS p05,
                quantile_cont(vix_level, 0.50) AS median,
                AVG(vix_level) AS mean,
                quantile_cont(vix_level, 0.95) AS p95,
                quantile_cont(vix_level, 0.99) AS p99,
                MAX(vix_level) AS max,
                stddev_samp(vix_level) AS std,
                SUM(CASE WHEN abs(vix_level) > 10 THEN 1 ELSE 0 END) AS n_abs_gt_10,
                SUM(CASE WHEN abs(vix_level) > 25 THEN 1 ELSE 0 END) AS n_abs_gt_25,
                SUM(CASE WHEN abs(vix_level) > 50 THEN 1 ELSE 0 END) AS n_abs_gt_50
            FROM vix_normalized
            UNION ALL
            SELECT
                'vix_change' AS field_name,
                COUNT(vix_change) AS n,
                COUNT(*) - COUNT(vix_change) AS missing,
                MIN(vix_change) AS min,
                quantile_cont(vix_change, 0.01) AS p01,
                quantile_cont(vix_change, 0.05) AS p05,
                quantile_cont(vix_change, 0.50) AS median,
                AVG(vix_change) AS mean,
                quantile_cont(vix_change, 0.95) AS p95,
                quantile_cont(vix_change, 0.99) AS p99,
                MAX(vix_change) AS max,
                stddev_samp(vix_change) AS std,
                SUM(CASE WHEN abs(vix_change) > 10 THEN 1 ELSE 0 END) AS n_abs_gt_10,
                SUM(CASE WHEN abs(vix_change) > 25 THEN 1 ELSE 0 END) AS n_abs_gt_25,
                SUM(CASE WHEN abs(vix_change) > 50 THEN 1 ELSE 0 END) AS n_abs_gt_50
            FROM vix_normalized
            UNION ALL
            SELECT
                'vix_pct_change' AS field_name,
                COUNT(vix_pct_change) AS n,
                COUNT(*) - COUNT(vix_pct_change) AS missing,
                MIN(vix_pct_change) AS min,
                quantile_cont(vix_pct_change, 0.01) AS p01,
                quantile_cont(vix_pct_change, 0.05) AS p05,
                quantile_cont(vix_pct_change, 0.50) AS median,
                AVG(vix_pct_change) AS mean,
                quantile_cont(vix_pct_change, 0.95) AS p95,
                quantile_cont(vix_pct_change, 0.99) AS p99,
                MAX(vix_pct_change) AS max,
                stddev_samp(vix_pct_change) AS std,
                SUM(CASE WHEN abs(vix_pct_change) > 0.10 THEN 1 ELSE 0 END) AS n_abs_gt_10,
                SUM(CASE WHEN abs(vix_pct_change) > 0.25 THEN 1 ELSE 0 END) AS n_abs_gt_25,
                SUM(CASE WHEN abs(vix_pct_change) > 0.50 THEN 1 ELSE 0 END) AS n_abs_gt_50
            FROM vix_normalized
            UNION ALL
            SELECT
                'vix_log_change' AS field_name,
                COUNT(vix_log_change) AS n,
                COUNT(*) - COUNT(vix_log_change) AS missing,
                MIN(vix_log_change) AS min,
                quantile_cont(vix_log_change, 0.01) AS p01,
                quantile_cont(vix_log_change, 0.05) AS p05,
                quantile_cont(vix_log_change, 0.50) AS median,
                AVG(vix_log_change) AS mean,
                quantile_cont(vix_log_change, 0.95) AS p95,
                quantile_cont(vix_log_change, 0.99) AS p99,
                MAX(vix_log_change) AS max,
                stddev_samp(vix_log_change) AS std,
                SUM(CASE WHEN abs(vix_log_change) > 0.10 THEN 1 ELSE 0 END) AS n_abs_gt_10,
                SUM(CASE WHEN abs(vix_log_change) > 0.25 THEN 1 ELSE 0 END) AS n_abs_gt_25,
                SUM(CASE WHEN abs(vix_log_change) > 0.50 THEN 1 ELSE 0 END) AS n_abs_gt_50
            FROM vix_normalized
        )
        ORDER BY field_name
        """,
    )
    write_query_report(
        con,
        args.audit_dir / "cboe_vix_large_daily_changes.csv",
        """
        SELECT
            date,
            year_month,
            vix_level,
            vix_change,
            vix_pct_change,
            vix_log_change,
            CASE
                WHEN abs(vix_change) > 10 AND abs(vix_pct_change) > 0.50 THEN 'abs_change_gt_10_and_pct_change_gt_50pct'
                WHEN abs(vix_change) > 10 THEN 'absolute_vix_change_gt_10'
                WHEN abs(vix_pct_change) > 0.50 THEN 'vix_pct_change_abs_gt_50pct'
                ELSE ''
            END AS warning_reason
        FROM vix_normalized
        WHERE abs(vix_change) > 10
           OR abs(vix_pct_change) > 0.50
        ORDER BY date
        """,
    )
    summary = f"""Cboe VIX Input Validation Summary

Validation status: {'PASS' if passed else 'FAIL'}

Input path: {args.input}
Normalized output: {args.output if passed else 'not written because validation failed'}

Rows: {to_int(metrics['n_rows']):,}
Date coverage: {metrics.get('first_date')} through {metrics.get('last_date')}
Expected coverage: {EXPECTED_START} through {EXPECTED_END}
Parseable date rows: {to_int(metrics['n_parseable_dates']):,}
Bad date rows: {to_int(metrics['n_bad_dates']):,}
Numeric VIX close rows: {to_int(metrics['n_vix_level_numeric']):,}
Missing/non-numeric VIX close rows: {to_int(metrics['n_missing_vix_level']):,}
Raw rows: {to_int(metrics['raw_rows']):,}
Raw missing/non-numeric VIX close rows reported: {to_int(metrics['raw_missing_vix_level_rows']):,}
Raw duplicate date groups reported: {to_int(metrics['raw_duplicate_date_groups']):,}
Duplicate dates resolved in normalized output: {to_int(metrics['n_duplicate_dates_resolved']):,}
Normalized duplicate date groups: {to_int(metrics['normalized_duplicate_date_groups']):,}
Missing weekdays reported: {to_int(metrics['n_missing_weekdays']):,}
Large daily VIX-change rows: {to_int(metrics['n_large_daily_changes']):,}

VIX level diagnostics:
- Minimum level: {metrics.get('min_vix_level')}
- Median level: {metrics.get('median_vix_level')}
- Maximum level: {metrics.get('max_vix_level')}
- Interpretation: VIX is an index level, not a return.

Constructed normalized candidate fields:
- vix_level = VIX close
- vix_change = vix_level - lag(vix_level)
- vix_pct_change = vix_level / lag(vix_level) - 1
- vix_log_change = log(vix_level / lag(vix_level))

Notes:
- Raw duplicate dates and raw rows with missing VIX close are reported. The
  normalized output keeps one row per valid VIX date, choosing a deterministic
  source row for duplicate dates and excluding rows without numeric VIX close.
- Missing weekdays are reported for audit; they include exchange holidays and possible data gaps.
- No TRACE linkage, VIX beta, distance-to-default, final panel, production row drops, scaled returns, caps, winsorization, or final filters were constructed.
"""
    write_text(args.audit_dir / "cboe_vix_validation_summary.txt", summary)


def main() -> None:
    args = parse_args()
    args.audit_dir.mkdir(parents=True, exist_ok=True)
    if not args.input.exists():
        rows = [
            {
                "input_path": str(args.input),
                "file_exists": False,
                "validation_status": "FAIL",
            }
        ]
        write_dict_report(
            args.audit_dir / "cboe_vix_input_manifest.csv",
            rows,
            ["input_path", "file_exists", "validation_status"],
        )
        raise FileNotFoundError(f"Cboe VIX input not found: {args.input}")
    con = connect(args)
    columns = detect_columns(con, args.input)
    mapping = build_mapping(columns)
    create_normalized_table(con, args.input, mapping)
    metrics = validation_metrics(con, args.input, mapping)
    passed = validation_pass(metrics)
    write_normalized_output(con, args.output, passed)
    write_reports(con, args, mapping, metrics, passed)
    print("\nCboe VIX validation summary")
    print(f"Validation status: {'PASS' if passed else 'FAIL'}")
    print(f"Input path: {args.input}")
    print(f"Rows: {to_int(metrics['n_rows']):,}")
    print(f"Coverage: {metrics.get('first_date')} through {metrics.get('last_date')}")
    print(f"Duplicate date groups: {to_int(metrics['n_duplicate_date_groups']):,}")
    print(f"Missing/non-numeric VIX close rows: {to_int(metrics['n_missing_vix_level']):,}")
    print(f"Missing weekdays reported: {to_int(metrics['n_missing_weekdays']):,}")
    print(f"Large daily VIX-change rows: {to_int(metrics['n_large_daily_changes']):,}")
    print("VIX level diagnostic: index level, not a return.")
    if passed:
        print(f"Normalized output: {args.output}")
    print(f"Audit reports: {args.audit_dir}")


if __name__ == "__main__":
    main()
