#!/usr/bin/env python3
"""Validate and normalize CRSP Treasury inputs for future excess returns.

This read-only validator checks CRSP Monthly Riskfree Series (tfz_mth_rf) and
CRSP Fixed Term Treasury Indexes (tfz_ft) before any excess-return construction.
It writes audit reports and, only when required validation checks pass, writes
normalized Treasury input layers for later separately approved work.

It does not construct excess returns, subtract risk-free or Treasury returns
from bond returns, construct scaled returns, modify return candidate files,
apply caps or winsorization, drop rows, exclude 144A, filter on grade, choose a
final endpoint rule, or create a final single-policy panel.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


EXPECTED_START = "2002-07"
EXPECTED_END = "2020-09"
RETURN_SAMPLE_START = "2002-08"
TARGET_SAMPLE_START = "2003-08"

RF_SERIES = {
    2000001: "1-month risk-free",
    2000002: "3-month risk-free",
}

FIXED_TERM_SERIES = {
    2000003: "1Y",
    2000004: "2Y",
    2000005: "5Y",
    2000006: "7Y",
    2000007: "10Y",
    2000008: "20Y",
    2000009: "30Y",
}

RF_REQUIRED_COLUMNS = [
    "KYTREASNOX",
    "MCALDT",
    "TIDXFAM",
    "TTERMTYPE",
    "TTERMLBL",
    "TMBIDYTM",
    "TMASKYTM",
    "TMYTM",
    "TMDURATN",
]

FT_REQUIRED_COLUMNS = [
    "KYTREASNOX",
    "MCALDT",
    "TIDXFAM",
    "TTERMTYPE",
    "TTERMLBL",
    "TMYEARSTM",
    "TMDURATN",
    "TMRETADJ",
    "TMYTM",
    "TMBID",
    "TMASK",
    "TMNOMPRC",
    "TMACCINT",
]

RF_NUMERIC_COLUMNS = ["TMBIDYTM", "TMASKYTM", "TMYTM", "TMDURATN"]
FT_NUMERIC_COLUMNS = [
    "TMYEARSTM",
    "TMDURATN",
    "TMRETADJ",
    "TMYTM",
    "TMBID",
    "TMASK",
    "TMNOMPRC",
    "TMACCINT",
]

RF_RETURN_LOW_WARN = -0.01
RF_RETURN_HIGH_WARN = 0.05
RF_MONTHLY_JUMP_WARN = 0.01
FT_RETURN_LOW_WARN = -0.20
FT_RETURN_HIGH_WARN = 0.20
FT_MONTHLY_JUMP_WARN = 0.20

REPORTS = {
    "manifest": "crsp_treasury_input_manifest.csv",
    "rf_validation": "crsp_risk_free_series_validation.csv",
    "ft_validation": "crsp_fixed_term_series_validation.csv",
    "rf_distribution": "crsp_risk_free_conversion_distribution.csv",
    "ft_distribution": "crsp_fixed_term_return_distribution.csv",
    "ft_coverage": "crsp_fixed_term_tenor_coverage.csv",
    "summary": "crsp_treasury_input_validation_summary.txt",
}


@dataclass(frozen=True)
class ValidationResults:
    status: str
    required_checks_pass: bool
    rf_warning_rows: int
    ft_warning_rows: int
    rf_missing_rows: int
    ft_missing_rows: int
    rf_duplicate_rows: int
    ft_duplicate_rows: int
    rf_unexpected_series: list[int]
    ft_unexpected_series: list[int]
    missing_rf_columns: list[str]
    missing_ft_columns: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate and normalize CRSP Treasury inputs."
    )
    parser.add_argument("--risk-free-input", type=Path)
    parser.add_argument("--fixed-term-input", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/crsp_treasury_input_validation"),
    )
    parser.add_argument(
        "--risk-free-output",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/risk_free/"
            "monthly_crsp_risk_free_returns_validated.csv"
        ),
    )
    parser.add_argument(
        "--fixed-term-output",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/risk_free/"
            "monthly_crsp_fixed_term_treasury_returns_validated.csv"
        ),
    )
    parser.add_argument("--duckdb-memory-limit", default="8GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_crsp_treasury_validation_duckdb"),
    )
    return parser.parse_args()


def sql_quote(path: Path | str) -> str:
    return str(path).replace("'", "''")


def connect(args: argparse.Namespace) -> duckdb.DuckDBPyConnection:
    args.duckdb_temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{args.duckdb_memory_limit}'")
    con.execute(f"SET temp_directory='{sql_quote(args.duckdb_temp_dir)}'")
    return con


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    return value


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: csv_value(row.get(column)) for column in columns})


def copy_query_to_csv(con: duckdb.DuckDBPyConnection, query: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({query}) TO '{sql_quote(path)}' (HEADER, DELIMITER ',')")


def describe_columns(con: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    if not path or not path.exists():
        return []
    try:
        rows = con.execute(
            f"DESCRIBE SELECT * FROM read_csv_auto('{sql_quote(path)}', ignore_errors=true)"
        ).fetchall()
    except Exception:
        return []
    return [str(row[0]).upper() for row in rows]


def missing_columns(columns: list[str], required: list[str]) -> list[str]:
    available = {column.upper() for column in columns}
    return [column for column in required if column.upper() not in available]


def candidate_paths(kind: str) -> list[Path]:
    if kind == "risk_free":
        names = [
            "crsp_treasures.csv",
            "crsp_treasuries.csv",
            "tfz_mth_rf.csv",
            "monthly_riskfree.csv",
            "monthly_risk_free.csv",
        ]
    else:
        names = [
            "fixed_term_indexes.csv",
            "fixed_term_indices.csv",
            "tfz_ft.csv",
            "crsp_fixed_term_indexes.csv",
        ]
    roots = [Path("data"), Path("data/inputs/risk_free")]
    paths: list[Path] = []
    for root in roots:
        for name in names:
            paths.append(root / name)
    keywords = (
        ["crsp", "treas", "risk", "tfz", "rf"]
        if kind == "risk_free"
        else ["fixed", "term", "tfz", "treas", "index"]
    )
    for path in Path("data").rglob("*.csv"):
        lower = str(path).lower()
        if any(keyword in lower for keyword in keywords):
            paths.append(path)
    seen: set[str] = set()
    unique_paths: list[Path] = []
    for path in paths:
        text = str(path)
        if text not in seen:
            unique_paths.append(path)
            seen.add(text)
    return unique_paths


def find_input_file(
    con: duckdb.DuckDBPyConnection,
    explicit: Path | None,
    kind: str,
    required_columns: list[str],
    expected_series: set[int],
) -> Path | None:
    candidates = [explicit] if explicit else candidate_paths(kind)
    for candidate in candidates:
        if candidate is None or not candidate.exists():
            continue
        columns = describe_columns(con, candidate)
        if missing_columns(columns, required_columns):
            continue
        try:
            series = {
                int(row[0])
                for row in con.execute(
                    "SELECT DISTINCT CAST(KYTREASNOX AS BIGINT) "
                    f"FROM read_csv_auto('{sql_quote(candidate)}', ignore_errors=true)"
                ).fetchall()
                if row[0] is not None
            }
        except Exception:
            continue
        if expected_series.issubset(series):
            return candidate
    return None


def month_sequence(start: str, end: str) -> list[str]:
    start_year, start_month = [int(part) for part in start.split("-")]
    end_year, end_month = [int(part) for part in end.split("-")]
    months: list[str] = []
    year, month = start_year, start_month
    while (year, month) <= (end_year, end_month):
        months.append(f"{year:04d}-{month:02d}")
        if month == 12:
            year += 1
            month = 1
        else:
            month += 1
    return months


def create_expected_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("CREATE OR REPLACE TEMP TABLE expected_rf(year_month VARCHAR, kytreasnox BIGINT, expected_series_label VARCHAR)")
    con.execute("DELETE FROM expected_rf")
    rf_rows = [
        (year_month, kytreasnox, label)
        for year_month in month_sequence(EXPECTED_START, EXPECTED_END)
        for kytreasnox, label in RF_SERIES.items()
    ]
    con.executemany("INSERT INTO expected_rf VALUES (?, ?, ?)", rf_rows)

    con.execute("CREATE OR REPLACE TEMP TABLE expected_ft(year_month VARCHAR, kytreasnox BIGINT, treasury_tenor VARCHAR)")
    con.execute("DELETE FROM expected_ft")
    ft_rows = [
        (year_month, kytreasnox, tenor)
        for year_month in month_sequence(EXPECTED_START, EXPECTED_END)
        for kytreasnox, tenor in FIXED_TERM_SERIES.items()
    ]
    con.executemany("INSERT INTO expected_ft VALUES (?, ?, ?)", ft_rows)


def create_input_views(
    con: duckdb.DuckDBPyConnection,
    risk_free_path: Path | None,
    fixed_term_path: Path | None,
) -> None:
    if risk_free_path is not None:
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW rf_raw AS
            SELECT
                TRY_CAST(KYTREASNOX AS BIGINT) AS kytreasnox,
                TRY_CAST(MCALDT AS DATE) AS mcaldt,
                strftime(TRY_CAST(MCALDT AS DATE), '%Y-%m') AS year_month,
                CAST(TIDXFAM AS VARCHAR) AS tidxfam,
                TRY_CAST(TTERMTYPE AS BIGINT) AS ttermtype,
                CAST(TTERMLBL AS VARCHAR) AS ttermlbl,
                TRY_CAST(TMBIDYTM AS DOUBLE) AS tmbidytm,
                TRY_CAST(TMASKYTM AS DOUBLE) AS tmaskytm,
                TRY_CAST(TMYTM AS DOUBLE) AS tmytm,
                TRY_CAST(TMDURATN AS DOUBLE) AS tmduratn
            FROM read_csv_auto('{sql_quote(risk_free_path)}', ignore_errors=true)
            """
        )
    else:
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE rf_raw(
                kytreasnox BIGINT,
                mcaldt DATE,
                year_month VARCHAR,
                tidxfam VARCHAR,
                ttermtype BIGINT,
                ttermlbl VARCHAR,
                tmbidytm DOUBLE,
                tmaskytm DOUBLE,
                tmytm DOUBLE,
                tmduratn DOUBLE
            )
            """
        )
    if fixed_term_path is not None:
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW ft_raw AS
            SELECT
                TRY_CAST(KYTREASNOX AS BIGINT) AS kytreasnox,
                TRY_CAST(MCALDT AS DATE) AS mcaldt,
                strftime(TRY_CAST(MCALDT AS DATE), '%Y-%m') AS year_month,
                CAST(TIDXFAM AS VARCHAR) AS tidxfam,
                TRY_CAST(TTERMTYPE AS BIGINT) AS ttermtype,
                CAST(TTERMLBL AS VARCHAR) AS ttermlbl,
                TRY_CAST(TMYEARSTM AS DOUBLE) AS tmyearstm,
                TRY_CAST(TMDURATN AS DOUBLE) AS tmduratn,
                TRY_CAST(TMRETADJ AS DOUBLE) AS tmretadj,
                TRY_CAST(TMYTM AS DOUBLE) AS tmytm,
                TRY_CAST(TMBID AS DOUBLE) AS tmbid,
                TRY_CAST(TMASK AS DOUBLE) AS tmask,
                TRY_CAST(TMNOMPRC AS DOUBLE) AS tmnomprc,
                TRY_CAST(TMACCINT AS DOUBLE) AS tmaccint
            FROM read_csv_auto('{sql_quote(fixed_term_path)}', ignore_errors=true)
            """
        )
    else:
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE ft_raw(
                kytreasnox BIGINT,
                mcaldt DATE,
                year_month VARCHAR,
                tidxfam VARCHAR,
                ttermtype BIGINT,
                ttermlbl VARCHAR,
                tmyearstm DOUBLE,
                tmduratn DOUBLE,
                tmretadj DOUBLE,
                tmytm DOUBLE,
                tmbid DOUBLE,
                tmask DOUBLE,
                tmnomprc DOUBLE,
                tmaccint DOUBLE
            )
            """
        )


def create_validation_views(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW rf_filtered AS
        SELECT
            *,
            exp(tmytm / 100.0 / 12.0) - 1.0 AS monthly_return_1over12,
            exp(tmytm / 100.0 * 30.0 / 365.0) - 1.0 AS monthly_return_30d,
            exp(tmytm / 100.0 * tmduratn / 365.0) - 1.0 AS monthly_return_duration
        FROM rf_raw
        WHERE kytreasnox IN ({', '.join(str(key) for key in RF_SERIES)})
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW rf_agg AS
        SELECT
            year_month,
            kytreasnox,
            COUNT(*) AS n_rows,
            MIN(mcaldt) AS mcaldt,
            ANY_VALUE(ttermlbl) AS ttermlbl,
            AVG(tmbidytm) AS tmbidytm,
            AVG(tmaskytm) AS tmaskytm,
            AVG(tmytm) AS tmytm,
            AVG(tmduratn) AS tmduratn,
            AVG(monthly_return_1over12) AS monthly_return_1over12,
            AVG(monthly_return_30d) AS monthly_return_30d,
            AVG(monthly_return_duration) AS monthly_return_duration,
            SUM(CASE WHEN mcaldt IS NULL OR tmbidytm IS NULL OR tmaskytm IS NULL OR tmytm IS NULL OR tmduratn IS NULL THEN 1 ELSE 0 END)
                AS n_parse_missing
        FROM rf_filtered
        GROUP BY year_month, kytreasnox
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW rf_with_lag AS
        SELECT
            *,
            LAG(monthly_return_duration) OVER (PARTITION BY kytreasnox ORDER BY year_month)
                AS prev_monthly_return_duration
        FROM rf_agg
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW rf_validation AS
        SELECT
            e.year_month,
            e.kytreasnox,
            e.expected_series_label,
            (r.n_rows IS NOT NULL) AS row_exists,
            r.mcaldt,
            r.tmytm,
            r.tmbidytm,
            r.tmaskytm,
            r.tmduratn,
            (r.n_rows IS NOT NULL AND r.n_parse_missing = 0) AS parseable_flag,
            (r.n_rows IS NULL OR r.n_parse_missing > 0 OR r.tmytm IS NULL) AS missing_flag,
            COALESCE(r.n_rows, 0) > 1 AS duplicate_flag,
            (
                r.monthly_return_1over12 < {RF_RETURN_LOW_WARN}
                OR r.monthly_return_1over12 > {RF_RETURN_HIGH_WARN}
                OR r.monthly_return_30d < {RF_RETURN_LOW_WARN}
                OR r.monthly_return_30d > {RF_RETURN_HIGH_WARN}
                OR r.monthly_return_duration < {RF_RETURN_LOW_WARN}
                OR r.monthly_return_duration > {RF_RETURN_HIGH_WARN}
                OR ABS(r.monthly_return_duration - r.prev_monthly_return_duration) > {RF_MONTHLY_JUMP_WARN}
            ) AS warning_flag,
            concat_ws(
                '; ',
                CASE WHEN r.n_rows IS NULL THEN 'missing expected row' END,
                CASE WHEN COALESCE(r.n_rows, 0) > 1 THEN 'duplicate year_month + KYTREASNOX rows' END,
                CASE WHEN r.n_parse_missing > 0 THEN 'date or numeric field not parseable/missing' END,
                CASE WHEN r.tmytm IS NULL THEN 'missing TMYTM' END,
                CASE WHEN r.monthly_return_1over12 < {RF_RETURN_LOW_WARN} OR r.monthly_return_1over12 > {RF_RETURN_HIGH_WARN} THEN '1over12 monthly return outside warning bounds' END,
                CASE WHEN r.monthly_return_30d < {RF_RETURN_LOW_WARN} OR r.monthly_return_30d > {RF_RETURN_HIGH_WARN} THEN '30d monthly return outside warning bounds' END,
                CASE WHEN r.monthly_return_duration < {RF_RETURN_LOW_WARN} OR r.monthly_return_duration > {RF_RETURN_HIGH_WARN} THEN 'duration monthly return outside warning bounds' END,
                CASE WHEN ABS(r.monthly_return_duration - r.prev_monthly_return_duration) > {RF_MONTHLY_JUMP_WARN} THEN 'large month-to-month duration-return jump' END
            ) AS warning_reason
        FROM expected_rf e
        LEFT JOIN rf_with_lag r
            ON e.year_month = r.year_month
            AND e.kytreasnox = r.kytreasnox
        ORDER BY e.year_month, e.kytreasnox
        """
    )

    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW ft_filtered AS
        SELECT
            *,
            CASE kytreasnox
                {' '.join(f"WHEN {key} THEN '{tenor}'" for key, tenor in FIXED_TERM_SERIES.items())}
            END AS treasury_tenor,
            tmretadj / 100.0 AS treasury_monthly_return
        FROM ft_raw
        WHERE kytreasnox IN ({', '.join(str(key) for key in FIXED_TERM_SERIES)})
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW ft_agg AS
        SELECT
            year_month,
            kytreasnox,
            treasury_tenor,
            COUNT(*) AS n_rows,
            MIN(mcaldt) AS mcaldt,
            ANY_VALUE(ttermlbl) AS ttermlbl,
            AVG(tmretadj) AS tmretadj,
            AVG(treasury_monthly_return) AS treasury_monthly_return,
            AVG(tmytm) AS tmytm,
            AVG(tmyearstm) AS tmyearstm,
            AVG(tmduratn) AS tmduratn,
            AVG(tmnomprc) AS tmnomprc,
            AVG(tmbid) AS tmbid,
            AVG(tmask) AS tmask,
            AVG(tmaccint) AS tmaccint,
            SUM(CASE WHEN mcaldt IS NULL OR tmyearstm IS NULL OR tmduratn IS NULL OR tmretadj IS NULL OR tmytm IS NULL OR tmbid IS NULL OR tmask IS NULL OR tmnomprc IS NULL OR tmaccint IS NULL THEN 1 ELSE 0 END)
                AS n_parse_missing
        FROM ft_filtered
        GROUP BY year_month, kytreasnox, treasury_tenor
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW ft_with_lag AS
        SELECT
            *,
            LAG(treasury_monthly_return) OVER (PARTITION BY kytreasnox ORDER BY year_month)
                AS prev_treasury_monthly_return
        FROM ft_agg
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW ft_validation AS
        SELECT
            e.year_month,
            e.kytreasnox,
            e.treasury_tenor,
            (f.n_rows IS NOT NULL) AS row_exists,
            f.mcaldt,
            f.tmretadj,
            f.treasury_monthly_return,
            f.tmytm,
            f.tmyearstm,
            f.tmduratn,
            f.tmnomprc,
            (f.n_rows IS NOT NULL AND f.n_parse_missing = 0) AS parseable_flag,
            (f.n_rows IS NULL OR f.n_parse_missing > 0 OR f.tmretadj IS NULL) AS missing_flag,
            COALESCE(f.n_rows, 0) > 1 AS duplicate_flag,
            (
                f.treasury_monthly_return < {FT_RETURN_LOW_WARN}
                OR f.treasury_monthly_return > {FT_RETURN_HIGH_WARN}
                OR ABS(f.treasury_monthly_return - f.prev_treasury_monthly_return) > {FT_MONTHLY_JUMP_WARN}
            ) AS warning_flag,
            concat_ws(
                '; ',
                CASE WHEN f.n_rows IS NULL THEN 'missing expected row' END,
                CASE WHEN COALESCE(f.n_rows, 0) > 1 THEN 'duplicate year_month + KYTREASNOX rows' END,
                CASE WHEN f.n_parse_missing > 0 THEN 'date or numeric field not parseable/missing' END,
                CASE WHEN f.tmretadj IS NULL THEN 'missing TMRETADJ' END,
                CASE WHEN f.treasury_monthly_return < {FT_RETURN_LOW_WARN} OR f.treasury_monthly_return > {FT_RETURN_HIGH_WARN} THEN 'Treasury monthly return outside warning bounds' END,
                CASE WHEN ABS(f.treasury_monthly_return - f.prev_treasury_monthly_return) > {FT_MONTHLY_JUMP_WARN} THEN 'large month-to-month Treasury return jump' END
            ) AS warning_reason
        FROM expected_ft e
        LEFT JOIN ft_with_lag f
            ON e.year_month = f.year_month
            AND e.kytreasnox = f.kytreasnox
        ORDER BY e.year_month, e.kytreasnox
        """
    )


def distinct_series(con: duckdb.DuckDBPyConnection, view_name: str) -> list[int]:
    rows = con.execute(
        f"SELECT DISTINCT kytreasnox FROM {view_name} WHERE kytreasnox IS NOT NULL ORDER BY 1"
    ).fetchall()
    return [int(row[0]) for row in rows]


def range_summary(con: duckdb.DuckDBPyConnection, view_name: str) -> tuple[str, str, int]:
    row = con.execute(
        f"SELECT MIN(year_month), MAX(year_month), COUNT(*) FROM {view_name}"
    ).fetchone()
    return (
        str(row[0]) if row and row[0] is not None else "",
        str(row[1]) if row and row[1] is not None else "",
        int(row[2]) if row and row[2] is not None else 0,
    )


def period_complete(
    con: duckdb.DuckDBPyConnection,
    validation_view: str,
    start: str,
    end: str,
) -> bool:
    missing = con.execute(
        f"""
        SELECT COUNT(*)
        FROM {validation_view}
        WHERE year_month BETWEEN '{start}' AND '{end}'
          AND (row_exists = false OR missing_flag = true OR duplicate_flag = true)
        """
    ).fetchone()[0]
    return int(missing) == 0


def collect_validation_results(
    con: duckdb.DuckDBPyConnection,
    risk_free_path: Path | None,
    fixed_term_path: Path | None,
    missing_rf_cols: list[str],
    missing_ft_cols: list[str],
) -> ValidationResults:
    rf_series = distinct_series(con, "rf_raw")
    ft_series = distinct_series(con, "ft_raw")
    rf_unexpected = sorted(set(rf_series) - set(RF_SERIES))
    ft_unexpected = sorted(set(ft_series) - set(FIXED_TERM_SERIES))
    rf_warning = int(con.execute("SELECT COUNT(*) FROM rf_validation WHERE warning_flag").fetchone()[0])
    ft_warning = int(con.execute("SELECT COUNT(*) FROM ft_validation WHERE warning_flag").fetchone()[0])
    rf_missing = int(con.execute("SELECT COUNT(*) FROM rf_validation WHERE missing_flag").fetchone()[0])
    ft_missing = int(con.execute("SELECT COUNT(*) FROM ft_validation WHERE missing_flag").fetchone()[0])
    rf_duplicates = int(con.execute("SELECT COUNT(*) FROM rf_validation WHERE duplicate_flag").fetchone()[0])
    ft_duplicates = int(con.execute("SELECT COUNT(*) FROM ft_validation WHERE duplicate_flag").fetchone()[0])
    required_checks_pass = all(
        [
            risk_free_path is not None and risk_free_path.exists(),
            fixed_term_path is not None and fixed_term_path.exists(),
            not missing_rf_cols,
            not missing_ft_cols,
            set(RF_SERIES).issubset(set(rf_series)),
            set(FIXED_TERM_SERIES).issubset(set(ft_series)),
            rf_missing == 0,
            ft_missing == 0,
            rf_duplicates == 0,
            ft_duplicates == 0,
            period_complete(con, "rf_validation", EXPECTED_START, EXPECTED_END),
            period_complete(con, "ft_validation", EXPECTED_START, EXPECTED_END),
            period_complete(con, "rf_validation", RETURN_SAMPLE_START, EXPECTED_END),
            period_complete(con, "ft_validation", RETURN_SAMPLE_START, EXPECTED_END),
            period_complete(con, "rf_validation", TARGET_SAMPLE_START, EXPECTED_END),
            period_complete(con, "ft_validation", TARGET_SAMPLE_START, EXPECTED_END),
        ]
    )
    status = "PASS" if required_checks_pass else "FAIL"
    return ValidationResults(
        status=status,
        required_checks_pass=required_checks_pass,
        rf_warning_rows=rf_warning,
        ft_warning_rows=ft_warning,
        rf_missing_rows=rf_missing,
        ft_missing_rows=ft_missing,
        rf_duplicate_rows=rf_duplicates,
        ft_duplicate_rows=ft_duplicates,
        rf_unexpected_series=rf_unexpected,
        ft_unexpected_series=ft_unexpected,
        missing_rf_columns=missing_rf_cols,
        missing_ft_columns=missing_ft_cols,
    )


def write_manifest_report(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    risk_free_path: Path | None,
    fixed_term_path: Path | None,
    results: ValidationResults,
) -> None:
    rf_first, rf_last, rf_rows = range_summary(con, "rf_raw")
    ft_first, ft_last, ft_rows = range_summary(con, "ft_raw")
    rows = [
        {
            "risk_free_input_path": str(risk_free_path) if risk_free_path else "",
            "fixed_term_input_path": str(fixed_term_path) if fixed_term_path else "",
            "risk_free_file_exists": risk_free_path is not None and risk_free_path.exists(),
            "fixed_term_file_exists": fixed_term_path is not None and fixed_term_path.exists(),
            "risk_free_rows": rf_rows,
            "fixed_term_rows": ft_rows,
            "risk_free_unique_series": len(distinct_series(con, "rf_raw")),
            "fixed_term_unique_series": len(distinct_series(con, "ft_raw")),
            "risk_free_first_month": rf_first,
            "risk_free_last_month": rf_last,
            "fixed_term_first_month": ft_first,
            "fixed_term_last_month": ft_last,
            "validation_status": results.status,
        }
    ]
    write_csv(
        output_dir / REPORTS["manifest"],
        rows,
        [
            "risk_free_input_path",
            "fixed_term_input_path",
            "risk_free_file_exists",
            "fixed_term_file_exists",
            "risk_free_rows",
            "fixed_term_rows",
            "risk_free_unique_series",
            "fixed_term_unique_series",
            "risk_free_first_month",
            "risk_free_last_month",
            "fixed_term_first_month",
            "fixed_term_last_month",
            "validation_status",
        ],
    )


def write_validation_reports(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    copy_query_to_csv(
        con,
        """
        SELECT
            year_month,
            kytreasnox,
            expected_series_label,
            row_exists,
            mcaldt,
            tmytm,
            tmbidytm,
            tmaskytm,
            tmduratn,
            parseable_flag,
            missing_flag,
            duplicate_flag,
            warning_flag,
            warning_reason
        FROM rf_validation
        ORDER BY year_month, kytreasnox
        """,
        output_dir / REPORTS["rf_validation"],
    )
    copy_query_to_csv(
        con,
        """
        SELECT
            year_month,
            kytreasnox,
            treasury_tenor,
            row_exists,
            mcaldt,
            tmretadj,
            treasury_monthly_return,
            tmytm,
            tmyearstm,
            tmduratn,
            tmnomprc,
            parseable_flag,
            missing_flag,
            duplicate_flag,
            warning_flag,
            warning_reason
        FROM ft_validation
        ORDER BY year_month, kytreasnox
        """,
        output_dir / REPORTS["ft_validation"],
    )


def write_distribution_reports(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    copy_query_to_csv(
        con,
        """
        WITH long_rf AS (
            SELECT kytreasnox, CASE kytreasnox WHEN 2000001 THEN '1-month risk-free' WHEN 2000002 THEN '3-month risk-free' END AS expected_series_label,
                   'monthly_return_1over12' AS conversion_method,
                   monthly_return_1over12 AS value
            FROM rf_filtered
            UNION ALL
            SELECT kytreasnox, CASE kytreasnox WHEN 2000001 THEN '1-month risk-free' WHEN 2000002 THEN '3-month risk-free' END,
                   'monthly_return_30d',
                   monthly_return_30d
            FROM rf_filtered
            UNION ALL
            SELECT kytreasnox, CASE kytreasnox WHEN 2000001 THEN '1-month risk-free' WHEN 2000002 THEN '3-month risk-free' END,
                   'monthly_return_duration',
                   monthly_return_duration
            FROM rf_filtered
        )
        SELECT
            kytreasnox,
            expected_series_label,
            conversion_method,
            COUNT(value) AS n,
            MIN(value) AS min,
            quantile_cont(value, 0.01) AS p01,
            quantile_cont(value, 0.05) AS p05,
            quantile_cont(value, 0.50) AS median,
            AVG(value) AS mean,
            quantile_cont(value, 0.95) AS p95,
            quantile_cont(value, 0.99) AS p99,
            MAX(value) AS max,
            STDDEV_SAMP(value) AS std,
            SUM(CASE WHEN value < 0 THEN 1 ELSE 0 END) AS n_negative,
            SUM(CASE WHEN value > 0.01 THEN 1 ELSE 0 END) AS n_gt_1pct_monthly,
            SUM(CASE WHEN value > 0.05 THEN 1 ELSE 0 END) AS n_gt_5pct_monthly,
            SUM(CASE WHEN value IS NULL THEN 1 ELSE 0 END) AS n_missing
        FROM long_rf
        GROUP BY kytreasnox, expected_series_label, conversion_method
        ORDER BY kytreasnox, conversion_method
        """,
        output_dir / REPORTS["rf_distribution"],
    )
    copy_query_to_csv(
        con,
        """
        SELECT
            treasury_tenor,
            COUNT(treasury_monthly_return) AS n,
            MIN(treasury_monthly_return) AS min,
            quantile_cont(treasury_monthly_return, 0.01) AS p01,
            quantile_cont(treasury_monthly_return, 0.05) AS p05,
            quantile_cont(treasury_monthly_return, 0.50) AS median,
            AVG(treasury_monthly_return) AS mean,
            quantile_cont(treasury_monthly_return, 0.95) AS p95,
            quantile_cont(treasury_monthly_return, 0.99) AS p99,
            MAX(treasury_monthly_return) AS max,
            STDDEV_SAMP(treasury_monthly_return) AS std,
            SUM(CASE WHEN treasury_monthly_return < 0 THEN 1 ELSE 0 END) AS n_negative,
            SUM(CASE WHEN treasury_monthly_return < -0.20 THEN 1 ELSE 0 END) AS n_lt_neg_20pct,
            SUM(CASE WHEN treasury_monthly_return > 0.20 THEN 1 ELSE 0 END) AS n_gt_20pct,
            SUM(CASE WHEN treasury_monthly_return IS NULL THEN 1 ELSE 0 END) AS n_missing
        FROM ft_filtered
        GROUP BY treasury_tenor
        ORDER BY CASE treasury_tenor
            WHEN '1Y' THEN 1 WHEN '2Y' THEN 2 WHEN '5Y' THEN 5 WHEN '7Y' THEN 7
            WHEN '10Y' THEN 10 WHEN '20Y' THEN 20 WHEN '30Y' THEN 30 ELSE 999 END
        """,
        output_dir / REPORTS["ft_distribution"],
    )
    copy_query_to_csv(
        con,
        """
        WITH coverage AS (
            SELECT
                e.treasury_tenor,
                COUNT(CASE WHEN f.row_exists THEN 1 END) AS n_months,
                MIN(CASE WHEN f.row_exists THEN e.year_month END) AS first_year_month,
                MAX(CASE WHEN f.row_exists THEN e.year_month END) AS last_year_month,
                string_agg(CASE WHEN NOT f.row_exists THEN e.year_month END, '; ' ORDER BY e.year_month)
                    AS missing_months,
                string_agg(CASE WHEN f.duplicate_flag THEN e.year_month END, '; ' ORDER BY e.year_month)
                    AS duplicate_months,
                quantile_cont(f.tmyearstm, 0.5) AS median_tmyearstm,
                quantile_cont(f.tmduratn, 0.5) AS median_tmduratn
            FROM expected_ft e
            LEFT JOIN ft_validation f
                ON e.year_month = f.year_month
                AND e.kytreasnox = f.kytreasnox
            GROUP BY e.treasury_tenor
        )
        SELECT
            treasury_tenor,
            n_months,
            first_year_month,
            last_year_month,
            COALESCE(missing_months, '') AS missing_months,
            COALESCE(duplicate_months, '') AS duplicate_months,
            median_tmyearstm,
            median_tmduratn
        FROM coverage
        ORDER BY CASE treasury_tenor
            WHEN '1Y' THEN 1 WHEN '2Y' THEN 2 WHEN '5Y' THEN 5 WHEN '7Y' THEN 7
            WHEN '10Y' THEN 10 WHEN '20Y' THEN 20 WHEN '30Y' THEN 30 ELSE 999 END
        """,
        output_dir / REPORTS["ft_coverage"],
    )


def write_normalized_outputs(
    con: duckdb.DuckDBPyConnection,
    risk_free_output: Path,
    fixed_term_output: Path,
) -> None:
    copy_query_to_csv(
        con,
        """
        WITH rf1m AS (
            SELECT * FROM rf_filtered WHERE kytreasnox = 2000001
        ),
        rf3m AS (
            SELECT * FROM rf_filtered WHERE kytreasnox = 2000002
        )
        SELECT
            rf1m.year_month,
            rf1m.mcaldt AS rf1m_mcaldt,
            rf1m.tmytm AS rf1m_tmytm,
            rf1m.tmduratn AS rf1m_tmduratn,
            rf1m.monthly_return_1over12 AS rf1m_monthly_return_1over12,
            rf1m.monthly_return_30d AS rf1m_monthly_return_30d,
            rf1m.monthly_return_duration AS rf1m_monthly_return_duration,
            rf3m.mcaldt AS rf3m_mcaldt,
            rf3m.tmytm AS rf3m_tmytm,
            rf3m.tmduratn AS rf3m_tmduratn,
            rf3m.monthly_return_1over12 AS rf3m_monthly_return_1over12,
            rf3m.monthly_return_30d AS rf3m_monthly_return_30d,
            rf3m.monthly_return_duration AS rf3m_monthly_return_duration,
            'CRSP_TFZ_MTH_RF' AS source
        FROM rf1m
        INNER JOIN rf3m
            ON rf1m.year_month = rf3m.year_month
        ORDER BY rf1m.year_month
        """,
        risk_free_output,
    )
    copy_query_to_csv(
        con,
        """
        SELECT
            year_month,
            kytreasnox,
            treasury_tenor,
            mcaldt,
            ttermlbl,
            tmyearstm,
            tmduratn,
            tmretadj AS tmretadj_raw,
            treasury_monthly_return,
            tmytm,
            tmnomprc,
            tmaccint,
            'CRSP_TFZ_FT' AS source
        FROM ft_filtered
        ORDER BY year_month, kytreasnox
        """,
        fixed_term_output,
    )


def missing_months_summary(con: duckdb.DuckDBPyConnection, view_name: str) -> str:
    rows = con.execute(
        f"""
        SELECT kytreasnox, string_agg(year_month, '; ' ORDER BY year_month)
        FROM {view_name}
        WHERE missing_flag
        GROUP BY kytreasnox
        ORDER BY kytreasnox
        """
    ).fetchall()
    if not rows:
        return "none"
    return " | ".join(f"{row[0]}: {row[1]}" for row in rows)


def duplicate_months_summary(con: duckdb.DuckDBPyConnection, view_name: str) -> str:
    rows = con.execute(
        f"""
        SELECT kytreasnox, string_agg(year_month, '; ' ORDER BY year_month)
        FROM {view_name}
        WHERE duplicate_flag
        GROUP BY kytreasnox
        ORDER BY kytreasnox
        """
    ).fetchall()
    if not rows:
        return "none"
    return " | ".join(f"{row[0]}: {row[1]}" for row in rows)


def write_summary(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    risk_free_path: Path | None,
    fixed_term_path: Path | None,
    risk_free_output: Path,
    fixed_term_output: Path,
    results: ValidationResults,
    normalized_written: bool,
) -> None:
    rf_first, rf_last, rf_rows = range_summary(con, "rf_raw")
    ft_first, ft_last, ft_rows = range_summary(con, "ft_raw")
    rf_series = ", ".join(str(value) for value in distinct_series(con, "rf_raw"))
    ft_series = ", ".join(str(value) for value in distinct_series(con, "ft_raw"))
    text = f"""CRSP Treasury Input Validation Summary

Validation status: {results.status}

Detected files:
- risk-free input: {risk_free_path if risk_free_path else '<missing>'}
- fixed-term input: {fixed_term_path if fixed_term_path else '<missing>'}

Risk-free series:
- rows: {rf_rows}
- series present: {rf_series}
- month range: {rf_first} through {rf_last}
- missing rows/fields: {results.rf_missing_rows}
- duplicate year_month + KYTREASNOX rows: {results.rf_duplicate_rows}
- warning rows: {results.rf_warning_rows}
- missing months: {missing_months_summary(con, 'rf_validation')}
- duplicate months: {duplicate_months_summary(con, 'rf_validation')}

Fixed-term Treasury series:
- rows: {ft_rows}
- series present: {ft_series}
- month range: {ft_first} through {ft_last}
- missing rows/fields: {results.ft_missing_rows}
- duplicate year_month + KYTREASNOX rows: {results.ft_duplicate_rows}
- warning rows: {results.ft_warning_rows}
- missing months: {missing_months_summary(con, 'ft_validation')}
- duplicate months: {duplicate_months_summary(con, 'ft_validation')}

Suspicious value warning rules:
- risk-free converted monthly returns outside [{RF_RETURN_LOW_WARN}, {RF_RETURN_HIGH_WARN}] or duration-conversion month-to-month jump above {RF_MONTHLY_JUMP_WARN}
- fixed-term Treasury monthly returns outside [{FT_RETURN_LOW_WARN}, {FT_RETURN_HIGH_WARN}] or month-to-month jump above {FT_MONTHLY_JUMP_WARN}

Recommended simple risk-free candidate:
- likely `rf1m_monthly_return_duration`, with `rf1m_monthly_return_30d` retained as a robustness/convention check.

Recommended Treasury hedge proxy input:
- `treasury_monthly_return` by fixed-term tenor from CRSP TFZ fixed-term indexes.

Normalized outputs written: {'True' if normalized_written else 'False'}
- risk-free normalized output: {risk_free_output if normalized_written else '<not written>'}
- fixed-term normalized output: {fixed_term_output if normalized_written else '<not written>'}

No excess returns, Treasury-subtracted returns, scaled returns, caps, winsorization, row drops, 144A filters, grade filters, final endpoint-rule choices, or final single-policy panels were constructed.
"""
    (output_dir / REPORTS["summary"]).write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    con = connect(args)
    risk_free_path = find_input_file(
        con,
        args.risk_free_input,
        "risk_free",
        RF_REQUIRED_COLUMNS,
        set(RF_SERIES),
    )
    fixed_term_path = find_input_file(
        con,
        args.fixed_term_input,
        "fixed_term",
        FT_REQUIRED_COLUMNS,
        set(FIXED_TERM_SERIES),
    )

    rf_columns = describe_columns(con, risk_free_path) if risk_free_path else []
    ft_columns = describe_columns(con, fixed_term_path) if fixed_term_path else []
    missing_rf_cols = missing_columns(rf_columns, RF_REQUIRED_COLUMNS)
    missing_ft_cols = missing_columns(ft_columns, FT_REQUIRED_COLUMNS)

    create_expected_tables(con)
    create_input_views(con, risk_free_path, fixed_term_path)
    create_validation_views(con)

    results = collect_validation_results(
        con,
        risk_free_path,
        fixed_term_path,
        missing_rf_cols,
        missing_ft_cols,
    )
    write_manifest_report(con, args.output_dir, risk_free_path, fixed_term_path, results)
    write_validation_reports(con, args.output_dir)
    write_distribution_reports(con, args.output_dir)

    normalized_written = False
    if results.required_checks_pass:
        write_normalized_outputs(con, args.risk_free_output, args.fixed_term_output)
        normalized_written = True

    write_summary(
        con,
        args.output_dir,
        risk_free_path,
        fixed_term_path,
        args.risk_free_output,
        args.fixed_term_output,
        results,
        normalized_written,
    )

    print("CRSP Treasury input validation complete.")
    print(f"Validation status: {results.status}")
    print(f"Risk-free input: {risk_free_path if risk_free_path else '<missing>'}")
    print(f"Fixed-term input: {fixed_term_path if fixed_term_path else '<missing>'}")
    print(f"Risk-free warning rows: {results.rf_warning_rows}")
    print(f"Fixed-term warning rows: {results.ft_warning_rows}")
    print(f"Normalized outputs written: {'True' if normalized_written else 'False'}")
    print(f"Audit output folder: {args.output_dir}")
    print("No excess returns were constructed.")


if __name__ == "__main__":
    main()
