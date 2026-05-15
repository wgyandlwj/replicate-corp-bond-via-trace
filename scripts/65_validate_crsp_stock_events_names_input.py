#!/usr/bin/env python3
"""Validate and normalize CRSP Stock Events / Historical Descriptive input.

This script validates only the CRSP Stock Events / Historical Descriptive
Information input and writes audit reports plus a normalized input file when
structural validation passes. It does not link CRSP stock data to TRACE returns,
create a final panel, drop production rows, construct scaled returns, cap, or
winsorize returns.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import duckdb


REQUIRED_COLUMNS = ["PERMNO"]
OPTIONAL_COLUMN_GROUPS = {
    "permco": ["PERMCO"],
    "event_start_date": ["DATE", "NAMEDT", "NAMESTDT"],
    "event_end_date": ["NAMEENDT"],
    "cusip": ["CUSIP"],
    "ncusip": ["NCUSIP"],
    "ticker": ["TICKER", "HTICK"],
    "trading_symbol": ["TSYMBOL", "HTSYMBOL"],
    "company_name": ["COMNAM", "HCOMNAM"],
    "share_code": ["SHRCD", "HSHRCD"],
    "exchange_code": ["EXCHCD", "HEXCD"],
    "sic": ["SICCD", "HSICCD"],
    "naics": ["NAICS", "HNAICS"],
    "primary_exchange": ["PRIMEXCH", "HPRIMEXC"],
}
TARGET_START = "2003-08"
TARGET_END = "2020-09"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate CRSP Stock Events / Historical Descriptive input."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/inputs/crsp_stock/crsp_stock_events_historical_descriptive.csv"),
    )
    parser.add_argument(
        "--monthly-stock",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/"
            "crsp_monthly_stock_validated.csv"
        ),
    )
    parser.add_argument(
        "--stock-header",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/"
            "crsp_stock_header_validated.csv"
        ),
    )
    parser.add_argument(
        "--bond-crsp-link",
        type=Path,
        default=Path(
            "data/inputs/firm_linkage/bond_crsp_link_target_baseline_normalized.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/crsp_stock_events_names_validation"),
    )
    parser.add_argument(
        "--normalized-output",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/"
            "crsp_stock_events_names_validated.csv"
        ),
    )
    parser.add_argument("--duckdb-memory-limit", default="8GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_crsp_stock_events_names_validation_duckdb"),
    )
    return parser.parse_args()


def qstr(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def qident(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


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
    if isinstance(value, bool):
        return "True" if value else "False"
    return value


def configure_duckdb(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    args.duckdb_temp_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET memory_limit = {qstr(args.duckdb_memory_limit)}")
    con.execute(f"SET temp_directory = {qstr(args.duckdb_temp_dir)}")
    con.execute("SET preserve_insertion_order = false")


def write_dict_report(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: csv_value(row.get(column, "")) for column in columns})
    print(f"Wrote {path}")


def write_query_report(con: duckdb.DuckDBPyConnection, path: Path, sql: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({sql}) TO {qstr(path)} (HEADER, DELIMITER ',')")
    print(f"Wrote {path}")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"Wrote {path}")


def fetch_one(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    result = con.execute(sql)
    columns = [item[0] for item in result.description]
    rows = [dict(zip(columns, row)) for row in result.fetchall()]
    if len(rows) != 1:
        raise ValueError(f"Expected one row, got {len(rows)} for query:\n{sql}")
    return rows[0]


def csv_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        return next(csv.reader(handle), [])


def header_lookup(header: list[str]) -> dict[str, str]:
    return {column.upper(): column for column in header}


def find_column(columns: dict[str, str], candidates: list[str]) -> str | None:
    for candidate in candidates:
        if candidate.upper() in columns:
            return columns[candidate.upper()]
    return None


def raw_text_expr(columns: dict[str, str], candidates: list[str], sql_type: str = "VARCHAR") -> str:
    column = find_column(columns, candidates)
    if column is None:
        return f"CAST(NULL AS {sql_type})"
    return f"NULLIF(TRIM(CAST({qident(column)} AS VARCHAR)), '')"


def upper_text_expr(columns: dict[str, str], candidates: list[str]) -> str:
    return f"UPPER({raw_text_expr(columns, candidates)})"


def int_expr(columns: dict[str, str], candidates: list[str]) -> str:
    return f"TRY_CAST({raw_text_expr(columns, candidates)} AS BIGINT)"


def date_expr(columns: dict[str, str], candidates: list[str]) -> str:
    return f"TRY_CAST({raw_text_expr(columns, candidates)} AS DATE)"


def parseable_expr(columns: dict[str, str], candidates: list[str], target_type: str) -> str:
    column = find_column(columns, candidates)
    if column is None:
        return "CAST(NULL AS BOOLEAN)"
    raw_expr = raw_text_expr(columns, candidates)
    return f"({raw_expr} IS NULL OR TRY_CAST({raw_expr} AS {target_type}) IS NOT NULL)"


def create_views(
    con: duckdb.DuckDBPyConnection,
    input_path: Path,
    monthly_stock_path: Path,
    stock_header_path: Path,
    bond_crsp_link_path: Path | None,
    columns: dict[str, str],
) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW raw_events AS
        SELECT
            row_number() OVER () AS source_row_number,
            *
        FROM read_csv_auto({qstr(input_path)}, all_varchar=true)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW normalized_events AS
        SELECT
            source_row_number,
            {int_expr(columns, ['PERMNO'])} AS permno,
            {int_expr(columns, ['PERMCO'])} AS permco,
            {int_expr(columns, ['ISSUNO'])} AS issuno,
            {date_expr(columns, ['DATE', 'NAMEDT', 'NAMESTDT'])} AS name_start_date,
            {date_expr(columns, ['NAMEENDT'])} AS name_end_date,
            strftime({date_expr(columns, ['DATE', 'NAMEDT', 'NAMESTDT'])}, '%Y-%m') AS name_start_year_month,
            strftime({date_expr(columns, ['NAMEENDT'])}, '%Y-%m') AS name_end_year_month,
            {upper_text_expr(columns, ['CUSIP'])} AS cusip,
            {upper_text_expr(columns, ['NCUSIP'])} AS ncusip,
            {upper_text_expr(columns, ['TICKER', 'HTICK'])} AS ticker,
            {upper_text_expr(columns, ['TSYMBOL', 'HTSYMBOL'])} AS trading_symbol,
            {raw_text_expr(columns, ['COMNAM', 'HCOMNAM'])} AS company_name,
            {int_expr(columns, ['SHRCD', 'HSHRCD'])} AS share_code,
            {int_expr(columns, ['EXCHCD', 'HEXCD'])} AS exchange_code,
            {int_expr(columns, ['HEXCD'])} AS header_exchange_code,
            {int_expr(columns, ['SICCD'])} AS sic_code,
            {int_expr(columns, ['HSICCD'])} AS header_sic_code,
            {int_expr(columns, ['HSICMG'])} AS header_sic_major_group,
            {int_expr(columns, ['HSICIG'])} AS header_sic_industry_group,
            {int_expr(columns, ['NAICS', 'HNAICS'])} AS naics,
            {raw_text_expr(columns, ['PRIMEXCH', 'HPRIMEXC'])} AS primary_exchange,
            {raw_text_expr(columns, ['TRDSTAT', 'HTRDSTAT'])} AS trading_status,
            {raw_text_expr(columns, ['SECSTAT', 'HSECSTAT'])} AS security_status,
            {raw_text_expr(columns, ['SHRCLS'])} AS share_class,
            {parseable_expr(columns, ['PERMNO'], 'BIGINT')} AS permno_parseable_flag,
            {parseable_expr(columns, ['PERMCO'], 'BIGINT')} AS permco_parseable_flag,
            {parseable_expr(columns, ['DATE', 'NAMEDT', 'NAMESTDT'], 'DATE')} AS name_start_date_parseable_flag,
            {parseable_expr(columns, ['NAMEENDT'], 'DATE')} AS name_end_date_parseable_flag,
            {raw_text_expr(columns, ['PERMNO'])} AS raw_permno,
            {raw_text_expr(columns, ['PERMCO'])} AS raw_permco,
            {raw_text_expr(columns, ['DATE', 'NAMEDT', 'NAMESTDT'])} AS raw_name_start_date,
            {raw_text_expr(columns, ['NAMEENDT'])} AS raw_name_end_date
        FROM raw_events
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW monthly_stock AS
        SELECT
            TRY_CAST(permno AS BIGINT) AS permno,
            TRY_CAST(permco AS BIGINT) AS permco,
            year_month,
            TRY_CAST(crsp_month_end_date AS DATE) AS crsp_month_end_date,
            UPPER(TRIM(cusip)) AS monthly_cusip,
            UPPER(TRIM(ncusip)) AS monthly_ncusip,
            UPPER(TRIM(ticker)) AS monthly_ticker,
            TRIM(comnam) AS monthly_company_name,
            TRY_CAST(shrcd AS BIGINT) AS monthly_share_code,
            TRY_CAST(exchcd AS BIGINT) AS monthly_exchange_code,
            TRY_CAST(siccd AS BIGINT) AS monthly_sic_code
        FROM read_csv_auto({qstr(monthly_stock_path)}, all_varchar=true)
        WHERE TRY_CAST(permno AS BIGINT) IS NOT NULL
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW stock_header AS
        SELECT
            TRY_CAST(permno AS BIGINT) AS permno,
            TRY_CAST(permco AS BIGINT) AS permco,
            UPPER(TRIM(header_cusip)) AS header_cusip,
            UPPER(TRIM(header_ticker)) AS header_ticker,
            UPPER(TRIM(header_trading_symbol)) AS header_trading_symbol,
            TRIM(header_company_name) AS header_company_name,
            TRY_CAST(header_share_code AS BIGINT) AS header_share_code,
            TRY_CAST(header_exchange_code AS BIGINT) AS header_exchange_code,
            TRY_CAST(header_sic_code AS BIGINT) AS header_sic_code,
            TRY_CAST(begdat AS DATE) AS header_begdat,
            TRY_CAST(enddat AS DATE) AS header_enddat
        FROM read_csv_auto({qstr(stock_header_path)}, all_varchar=true)
        WHERE TRY_CAST(permno AS BIGINT) IS NOT NULL
        """
    )
    if bond_crsp_link_path is not None and bond_crsp_link_path.exists():
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW bond_crsp_link AS
            SELECT
                TRY_CAST(permno AS BIGINT) AS permno,
                TRY_CAST(permco AS BIGINT) AS permco,
                UPPER(TRIM(cusip)) AS bond_cusip,
                TRY_CAST(link_startdt AS DATE) AS link_startdt,
                TRY_CAST(link_enddt AS DATE) AS link_enddt,
                strftime(TRY_CAST(link_startdt AS DATE), '%Y-%m') AS first_link_month,
                strftime(TRY_CAST(link_enddt AS DATE), '%Y-%m') AS last_link_month
            FROM read_csv_auto({qstr(bond_crsp_link_path)}, all_varchar=true)
            WHERE TRY_CAST(permno AS BIGINT) IS NOT NULL
            """
        )
    else:
        con.execute(
            """
            CREATE OR REPLACE TEMP VIEW bond_crsp_link AS
            SELECT
                CAST(NULL AS BIGINT) AS permno,
                CAST(NULL AS BIGINT) AS permco,
                CAST(NULL AS VARCHAR) AS bond_cusip,
                CAST(NULL AS DATE) AS link_startdt,
                CAST(NULL AS DATE) AS link_enddt,
                CAST(NULL AS VARCHAR) AS first_link_month,
                CAST(NULL AS VARCHAR) AS last_link_month
            WHERE FALSE
            """
        )


def write_normalized_output(con: duckdb.DuckDBPyConnection, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"""
        COPY (
            SELECT
                permno,
                permco,
                issuno,
                name_start_date,
                name_end_date,
                name_start_year_month,
                name_end_year_month,
                cusip,
                ncusip,
                ticker,
                trading_symbol,
                company_name,
                share_code,
                exchange_code,
                header_exchange_code,
                sic_code,
                header_sic_code,
                header_sic_major_group,
                header_sic_industry_group,
                naics,
                primary_exchange,
                trading_status,
                security_status,
                share_class,
                source_row_number
            FROM normalized_events
            ORDER BY permno, name_start_date, name_end_date, ncusip, cusip, source_row_number
        ) TO {qstr(path)} (HEADER, DELIMITER ',')
        """
    )
    print(f"Wrote {path}")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.input.exists():
        raise FileNotFoundError(f"CRSP Stock Events input not found: {args.input}")
    if not args.monthly_stock.exists():
        raise FileNotFoundError(f"CRSP monthly stock validated input not found: {args.monthly_stock}")
    if not args.stock_header.exists():
        raise FileNotFoundError(f"CRSP stock header validated input not found: {args.stock_header}")
    bond_crsp_link_available = args.bond_crsp_link.exists()

    header = csv_header(args.input)
    columns = header_lookup(header)
    missing_required = [
        column for column in REQUIRED_COLUMNS if find_column(columns, [column]) is None
    ]
    optional_present = [
        group
        for group, candidates in OPTIONAL_COLUMN_GROUPS.items()
        if find_column(columns, candidates) is not None
    ]
    optional_missing = [
        group
        for group, candidates in OPTIONAL_COLUMN_GROUPS.items()
        if find_column(columns, candidates) is None
    ]
    permco_present = find_column(columns, ["PERMCO"]) is not None

    con = duckdb.connect()
    configure_duckdb(con, args)
    create_views(
        con,
        args.input,
        args.monthly_stock,
        args.stock_header,
        args.bond_crsp_link if bond_crsp_link_available else None,
        columns,
    )

    manifest = fetch_one(
        con,
        """
        WITH stats AS (
            SELECT
                COUNT(*) AS n_event_rows,
                COUNT(DISTINCT permno) AS n_unique_event_permno,
                COUNT(DISTINCT permco) AS n_unique_event_permco,
                MIN(name_start_date) AS first_event_start_date,
                MAX(name_end_date) AS last_event_end_date,
                SUM(CASE WHEN permno IS NULL THEN 1 ELSE 0 END) AS n_bad_permno,
                SUM(CASE WHEN raw_permco IS NOT NULL AND permco IS NULL THEN 1 ELSE 0 END) AS n_bad_permco,
                SUM(CASE WHEN raw_name_start_date IS NOT NULL AND name_start_date IS NULL THEN 1 ELSE 0 END) AS n_bad_start_date,
                SUM(CASE WHEN raw_name_end_date IS NOT NULL AND name_end_date IS NULL THEN 1 ELSE 0 END) AS n_bad_end_date,
                SUM(CASE WHEN name_start_date IS NOT NULL AND name_end_date IS NOT NULL AND name_end_date < name_start_date THEN 1 ELSE 0 END) AS n_end_before_start,
                SUM(CASE WHEN cusip IS NOT NULL AND cusip <> '' THEN 1 ELSE 0 END) AS n_rows_with_cusip,
                SUM(CASE WHEN ncusip IS NOT NULL AND ncusip <> '' THEN 1 ELSE 0 END) AS n_rows_with_ncusip,
                SUM(CASE WHEN ticker IS NOT NULL AND ticker <> '' THEN 1 ELSE 0 END) AS n_rows_with_ticker,
                SUM(CASE WHEN company_name IS NOT NULL AND company_name <> '' THEN 1 ELSE 0 END) AS n_rows_with_company_name,
                SUM(CASE WHEN share_code IS NOT NULL THEN 1 ELSE 0 END) AS n_rows_with_share_code,
                SUM(CASE WHEN exchange_code IS NOT NULL THEN 1 ELSE 0 END) AS n_rows_with_exchange_code,
                SUM(CASE WHEN sic_code IS NOT NULL OR header_sic_code IS NOT NULL THEN 1 ELSE 0 END) AS n_rows_with_sic
            FROM normalized_events
        ),
        dup AS (
            SELECT
                COUNT(*) AS n_duplicate_permno_window_groups,
                COALESCE(SUM(n_rows - 1), 0)::BIGINT AS n_duplicate_permno_window_extra_rows
            FROM (
                SELECT permno, name_start_date, name_end_date, COUNT(*) AS n_rows
                FROM normalized_events
                WHERE permno IS NOT NULL
                GROUP BY 1, 2, 3
                HAVING COUNT(*) > 1
            )
        ),
        overlap_stats AS (
            SELECT COUNT(DISTINCT a.source_row_number) AS n_rows_with_overlapping_windows
            FROM normalized_events a
            JOIN normalized_events b
                ON a.permno = b.permno
                AND a.source_row_number <> b.source_row_number
                AND COALESCE(a.name_start_date, DATE '1900-01-01') <= COALESCE(b.name_end_date, DATE '9999-12-31')
                AND COALESCE(b.name_start_date, DATE '1900-01-01') <= COALESCE(a.name_end_date, DATE '9999-12-31')
            WHERE a.permno IS NOT NULL
        ),
        link_permnos AS (
            SELECT COUNT(DISTINCT permno) AS n_link_permno FROM bond_crsp_link
        ),
        link_events AS (
            SELECT
                COUNT(DISTINCT l.permno) FILTER (WHERE e.permno IS NOT NULL) AS n_link_permno_in_events,
                COUNT(DISTINCT l.permno) FILTER (WHERE e.permno IS NULL) AS n_link_permno_missing_events
            FROM (SELECT DISTINCT permno FROM bond_crsp_link) l
            LEFT JOIN normalized_events e ON l.permno = e.permno
        ),
        monthly_permnos AS (
            SELECT COUNT(DISTINCT permno) AS n_monthly_stock_permno FROM monthly_stock
        ),
        monthly_events AS (
            SELECT
                COUNT(DISTINCT m.permno) FILTER (WHERE e.permno IS NOT NULL) AS n_monthly_permno_in_events,
                COUNT(DISTINCT m.permno) FILTER (WHERE e.permno IS NULL) AS n_monthly_permno_missing_events
            FROM (SELECT DISTINCT permno FROM monthly_stock) m
            LEFT JOIN normalized_events e ON m.permno = e.permno
        ),
        header_permnos AS (
            SELECT COUNT(DISTINCT permno) AS n_header_permno FROM stock_header
        ),
        header_events AS (
            SELECT
                COUNT(DISTINCT h.permno) FILTER (WHERE e.permno IS NOT NULL) AS n_header_permno_in_events,
                COUNT(DISTINCT h.permno) FILTER (WHERE e.permno IS NULL) AS n_header_permno_missing_events
            FROM (SELECT DISTINCT permno FROM stock_header) h
            LEFT JOIN normalized_events e ON h.permno = e.permno
        )
        SELECT *
        FROM stats, dup, overlap_stats, link_permnos, link_events,
             monthly_permnos, monthly_events, header_permnos, header_events
        """
    )

    mismatch_stats = fetch_one(
        con,
        """
        WITH event_permno AS (SELECT DISTINCT permno FROM normalized_events),
        monthly_permno AS (SELECT DISTINCT permno FROM monthly_stock),
        header_permno AS (SELECT DISTINCT permno FROM stock_header),
        event_permco AS (
            SELECT DISTINCT permno, permco FROM normalized_events
            WHERE permno IS NOT NULL AND permco IS NOT NULL
        ),
        monthly_permco AS (
            SELECT DISTINCT permno, permco FROM monthly_stock
            WHERE permno IS NOT NULL AND permco IS NOT NULL
        ),
        header_permco AS (
            SELECT DISTINCT permno, permco FROM stock_header
            WHERE permno IS NOT NULL AND permco IS NOT NULL
        ),
        event_ids AS (
            SELECT DISTINCT permno, ncusip AS id_value FROM normalized_events
            WHERE permno IS NOT NULL AND ncusip IS NOT NULL AND ncusip <> ''
            UNION
            SELECT DISTINCT permno, cusip FROM normalized_events
            WHERE permno IS NOT NULL AND cusip IS NOT NULL AND cusip <> ''
        ),
        monthly_ids AS (
            SELECT DISTINCT permno, monthly_ncusip AS id_value FROM monthly_stock
            WHERE permno IS NOT NULL AND monthly_ncusip IS NOT NULL AND monthly_ncusip <> ''
            UNION
            SELECT DISTINCT permno, monthly_cusip FROM monthly_stock
            WHERE permno IS NOT NULL AND monthly_cusip IS NOT NULL AND monthly_cusip <> ''
        ),
        header_ids AS (
            SELECT DISTINCT permno, header_cusip AS id_value FROM stock_header
            WHERE permno IS NOT NULL AND header_cusip IS NOT NULL AND header_cusip <> ''
        ),
        event_tickers AS (
            SELECT DISTINCT permno, ticker AS ticker_value FROM normalized_events
            WHERE permno IS NOT NULL AND ticker IS NOT NULL AND ticker <> ''
            UNION
            SELECT DISTINCT permno, trading_symbol FROM normalized_events
            WHERE permno IS NOT NULL AND trading_symbol IS NOT NULL AND trading_symbol <> ''
        ),
        monthly_tickers AS (
            SELECT DISTINCT permno, monthly_ticker AS ticker_value FROM monthly_stock
            WHERE permno IS NOT NULL AND monthly_ticker IS NOT NULL AND monthly_ticker <> ''
        ),
        header_tickers AS (
            SELECT DISTINCT permno, header_ticker AS ticker_value FROM stock_header
            WHERE permno IS NOT NULL AND header_ticker IS NOT NULL AND header_ticker <> ''
            UNION
            SELECT DISTINCT permno, header_trading_symbol FROM stock_header
            WHERE permno IS NOT NULL AND header_trading_symbol IS NOT NULL AND header_trading_symbol <> ''
        ),
        permnos AS (
            SELECT permno FROM event_permno
            UNION SELECT permno FROM monthly_permno
            UNION SELECT permno FROM header_permno
        ),
        flags AS (
            SELECT
                p.permno,
                EXISTS (SELECT 1 FROM event_permco e WHERE e.permno = p.permno) AS has_event_permco,
                EXISTS (SELECT 1 FROM monthly_permco m WHERE m.permno = p.permno) AS has_monthly_permco,
                EXISTS (SELECT 1 FROM header_permco h WHERE h.permno = p.permno) AS has_header_permco,
                EXISTS (
                    SELECT 1
                    FROM event_permco e
                    JOIN monthly_permco m ON e.permno = m.permno AND e.permco = m.permco
                    WHERE e.permno = p.permno
                ) AS event_monthly_permco_overlap,
                EXISTS (
                    SELECT 1
                    FROM event_permco e
                    JOIN header_permco h ON e.permno = h.permno AND e.permco = h.permco
                    WHERE e.permno = p.permno
                ) AS event_header_permco_overlap,
                EXISTS (SELECT 1 FROM event_ids e WHERE e.permno = p.permno) AS has_event_id,
                EXISTS (SELECT 1 FROM monthly_ids m WHERE m.permno = p.permno) AS has_monthly_id,
                EXISTS (SELECT 1 FROM header_ids h WHERE h.permno = p.permno) AS has_header_id,
                EXISTS (
                    SELECT 1
                    FROM event_ids e
                    JOIN monthly_ids m ON e.permno = m.permno AND e.id_value = m.id_value
                    WHERE e.permno = p.permno
                ) AS event_monthly_id_overlap,
                EXISTS (
                    SELECT 1
                    FROM event_ids e
                    JOIN header_ids h ON e.permno = h.permno AND e.id_value = h.id_value
                    WHERE e.permno = p.permno
                ) AS event_header_id_overlap,
                EXISTS (SELECT 1 FROM event_tickers e WHERE e.permno = p.permno) AS has_event_ticker,
                EXISTS (SELECT 1 FROM monthly_tickers m WHERE m.permno = p.permno) AS has_monthly_ticker,
                EXISTS (SELECT 1 FROM header_tickers h WHERE h.permno = p.permno) AS has_header_ticker,
                EXISTS (
                    SELECT 1
                    FROM event_tickers e
                    JOIN monthly_tickers m
                        ON e.permno = m.permno AND e.ticker_value = m.ticker_value
                    WHERE e.permno = p.permno
                ) AS event_monthly_ticker_overlap,
                EXISTS (
                    SELECT 1
                    FROM event_tickers e
                    JOIN header_tickers h
                        ON e.permno = h.permno AND e.ticker_value = h.ticker_value
                    WHERE e.permno = p.permno
                ) AS event_header_ticker_overlap
            FROM permnos p
        )
        SELECT
            SUM(CASE WHEN has_event_permco AND has_monthly_permco AND NOT event_monthly_permco_overlap THEN 1 ELSE 0 END) AS n_event_monthly_permco_mismatch_permno,
            SUM(CASE WHEN has_event_permco AND has_header_permco AND NOT event_header_permco_overlap THEN 1 ELSE 0 END) AS n_event_header_permco_mismatch_permno,
            SUM(CASE WHEN has_event_id AND has_monthly_id AND NOT event_monthly_id_overlap THEN 1 ELSE 0 END) AS n_event_monthly_identifier_mismatch_permno,
            SUM(CASE WHEN has_event_id AND has_header_id AND NOT event_header_id_overlap THEN 1 ELSE 0 END) AS n_event_header_identifier_mismatch_permno,
            SUM(CASE WHEN has_event_ticker AND has_monthly_ticker AND NOT event_monthly_ticker_overlap THEN 1 ELSE 0 END) AS n_event_monthly_ticker_mismatch_permno,
            SUM(CASE WHEN has_event_ticker AND has_header_ticker AND NOT event_header_ticker_overlap THEN 1 ELSE 0 END) AS n_event_header_ticker_mismatch_permno
        FROM flags
        """
    )

    structural_pass = (
        not missing_required
        and to_int(manifest["n_bad_permno"]) == 0
        and (not permco_present or to_int(manifest["n_bad_permco"]) == 0)
        and to_int(manifest["n_bad_start_date"]) == 0
        and to_int(manifest["n_bad_end_date"]) == 0
        and to_int(manifest["n_end_before_start"]) == 0
    )
    validation_status = "PASS" if structural_pass else "FAIL"
    if structural_pass:
        write_normalized_output(con, args.normalized_output)

    write_dict_report(
        args.output_dir / "crsp_stock_events_names_input_manifest.csv",
        [
            {
                "events_input_path": str(args.input),
                "monthly_stock_input_path": str(args.monthly_stock),
                "stock_header_input_path": str(args.stock_header),
                "bond_crsp_link_input_path": str(args.bond_crsp_link),
                "events_file_exists": args.input.exists(),
                "monthly_stock_file_exists": args.monthly_stock.exists(),
                "stock_header_file_exists": args.stock_header.exists(),
                "bond_crsp_link_file_exists": bond_crsp_link_available,
                "required_columns_present": not missing_required,
                "missing_required_columns": "|".join(missing_required),
                "optional_column_groups_present": "|".join(optional_present),
                "optional_column_groups_missing": "|".join(optional_missing),
                "n_event_rows": manifest["n_event_rows"],
                "n_unique_event_permno": manifest["n_unique_event_permno"],
                "n_unique_event_permco": manifest["n_unique_event_permco"],
                "first_event_start_date": manifest["first_event_start_date"],
                "last_event_end_date": manifest["last_event_end_date"],
                "n_bad_permno": manifest["n_bad_permno"],
                "n_bad_permco": manifest["n_bad_permco"],
                "n_bad_start_date": manifest["n_bad_start_date"],
                "n_bad_end_date": manifest["n_bad_end_date"],
                "n_end_before_start": manifest["n_end_before_start"],
                "n_duplicate_permno_window_groups": manifest[
                    "n_duplicate_permno_window_groups"
                ],
                "n_duplicate_permno_window_extra_rows": manifest[
                    "n_duplicate_permno_window_extra_rows"
                ],
                "n_rows_with_overlapping_windows": manifest[
                    "n_rows_with_overlapping_windows"
                ],
                "n_rows_with_cusip": manifest["n_rows_with_cusip"],
                "n_rows_with_ncusip": manifest["n_rows_with_ncusip"],
                "n_rows_with_ticker": manifest["n_rows_with_ticker"],
                "n_rows_with_company_name": manifest["n_rows_with_company_name"],
                "n_rows_with_share_code": manifest["n_rows_with_share_code"],
                "n_rows_with_exchange_code": manifest["n_rows_with_exchange_code"],
                "n_rows_with_sic": manifest["n_rows_with_sic"],
                "n_link_permno": manifest["n_link_permno"],
                "n_link_permno_in_events": manifest["n_link_permno_in_events"],
                "n_link_permno_missing_events": manifest["n_link_permno_missing_events"],
                "n_monthly_stock_permno": manifest["n_monthly_stock_permno"],
                "n_monthly_permno_in_events": manifest["n_monthly_permno_in_events"],
                "n_monthly_permno_missing_events": manifest[
                    "n_monthly_permno_missing_events"
                ],
                "n_header_permno": manifest["n_header_permno"],
                "n_header_permno_in_events": manifest["n_header_permno_in_events"],
                "n_header_permno_missing_events": manifest[
                    "n_header_permno_missing_events"
                ],
                "n_event_monthly_permco_mismatch_permno": mismatch_stats[
                    "n_event_monthly_permco_mismatch_permno"
                ],
                "n_event_header_permco_mismatch_permno": mismatch_stats[
                    "n_event_header_permco_mismatch_permno"
                ],
                "n_event_monthly_identifier_mismatch_permno": mismatch_stats[
                    "n_event_monthly_identifier_mismatch_permno"
                ],
                "n_event_header_identifier_mismatch_permno": mismatch_stats[
                    "n_event_header_identifier_mismatch_permno"
                ],
                "n_event_monthly_ticker_mismatch_permno": mismatch_stats[
                    "n_event_monthly_ticker_mismatch_permno"
                ],
                "n_event_header_ticker_mismatch_permno": mismatch_stats[
                    "n_event_header_ticker_mismatch_permno"
                ],
                "validation_status": validation_status,
                "normalized_output_path": str(args.normalized_output) if structural_pass else "",
            }
        ],
        [
            "events_input_path",
            "monthly_stock_input_path",
            "stock_header_input_path",
            "bond_crsp_link_input_path",
            "events_file_exists",
            "monthly_stock_file_exists",
            "stock_header_file_exists",
            "bond_crsp_link_file_exists",
            "required_columns_present",
            "missing_required_columns",
            "optional_column_groups_present",
            "optional_column_groups_missing",
            "n_event_rows",
            "n_unique_event_permno",
            "n_unique_event_permco",
            "first_event_start_date",
            "last_event_end_date",
            "n_bad_permno",
            "n_bad_permco",
            "n_bad_start_date",
            "n_bad_end_date",
            "n_end_before_start",
            "n_duplicate_permno_window_groups",
            "n_duplicate_permno_window_extra_rows",
            "n_rows_with_overlapping_windows",
            "n_rows_with_cusip",
            "n_rows_with_ncusip",
            "n_rows_with_ticker",
            "n_rows_with_company_name",
            "n_rows_with_share_code",
            "n_rows_with_exchange_code",
            "n_rows_with_sic",
            "n_link_permno",
            "n_link_permno_in_events",
            "n_link_permno_missing_events",
            "n_monthly_stock_permno",
            "n_monthly_permno_in_events",
            "n_monthly_permno_missing_events",
            "n_header_permno",
            "n_header_permno_in_events",
            "n_header_permno_missing_events",
            "n_event_monthly_permco_mismatch_permno",
            "n_event_header_permco_mismatch_permno",
            "n_event_monthly_identifier_mismatch_permno",
            "n_event_header_identifier_mismatch_permno",
            "n_event_monthly_ticker_mismatch_permno",
            "n_event_header_ticker_mismatch_permno",
            "validation_status",
            "normalized_output_path",
        ],
    )

    write_query_report(
        con,
        args.output_dir / "crsp_stock_events_names_row_validation.csv",
        """
        WITH duplicate_windows AS (
            SELECT permno, name_start_date, name_end_date, COUNT(*) AS n_duplicate_window_rows
            FROM normalized_events
            WHERE permno IS NOT NULL
            GROUP BY 1, 2, 3
            HAVING COUNT(*) > 1
        ),
        overlap_counts AS (
            SELECT
                a.source_row_number,
                COUNT(*) AS n_overlapping_rows
            FROM normalized_events a
            JOIN normalized_events b
                ON a.permno = b.permno
                AND a.source_row_number <> b.source_row_number
                AND COALESCE(a.name_start_date, DATE '1900-01-01') <= COALESCE(b.name_end_date, DATE '9999-12-31')
                AND COALESCE(b.name_start_date, DATE '1900-01-01') <= COALESCE(a.name_end_date, DATE '9999-12-31')
            WHERE a.permno IS NOT NULL
            GROUP BY a.source_row_number
        )
        SELECT
            e.source_row_number,
            e.raw_permno,
            e.raw_permco,
            e.permno,
            e.permco,
            e.name_start_date,
            e.name_end_date,
            e.ncusip,
            e.cusip,
            e.ticker,
            e.trading_symbol,
            e.company_name,
            e.share_code,
            e.exchange_code,
            e.sic_code,
            e.header_sic_code,
            e.naics,
            e.permno IS NULL AS bad_permno_flag,
            e.raw_permco IS NOT NULL AND e.permco IS NULL AS bad_permco_flag,
            e.raw_name_start_date IS NOT NULL AND e.name_start_date IS NULL AS bad_start_date_flag,
            e.raw_name_end_date IS NOT NULL AND e.name_end_date IS NULL AS bad_end_date_flag,
            e.name_start_date IS NOT NULL
                AND e.name_end_date IS NOT NULL
                AND e.name_end_date < e.name_start_date AS end_before_start_flag,
            COALESCE(d.n_duplicate_window_rows, 0) AS n_duplicate_window_rows,
            COALESCE(o.n_overlapping_rows, 0) AS n_overlapping_rows,
            CONCAT_WS(
                '|',
                CASE WHEN e.permno IS NULL THEN 'bad_permno' END,
                CASE WHEN e.raw_permco IS NOT NULL AND e.permco IS NULL THEN 'bad_permco' END,
                CASE WHEN e.raw_name_start_date IS NOT NULL AND e.name_start_date IS NULL THEN 'bad_start_date' END,
                CASE WHEN e.raw_name_end_date IS NOT NULL AND e.name_end_date IS NULL THEN 'bad_end_date' END,
                CASE WHEN e.name_start_date IS NOT NULL AND e.name_end_date IS NOT NULL AND e.name_end_date < e.name_start_date THEN 'end_before_start' END,
                CASE WHEN COALESCE(d.n_duplicate_window_rows, 0) > 1 THEN 'duplicate_permno_window' END,
                CASE WHEN COALESCE(o.n_overlapping_rows, 0) > 0 THEN 'overlapping_permno_window' END,
                CASE WHEN e.ncusip IS NULL AND e.cusip IS NULL THEN 'missing_cusip_ncusip' END,
                CASE WHEN e.ticker IS NULL AND e.trading_symbol IS NULL THEN 'missing_ticker_symbol' END
            ) AS warning_reason
        FROM normalized_events e
        LEFT JOIN duplicate_windows d
            ON e.permno = d.permno
            AND e.name_start_date IS NOT DISTINCT FROM d.name_start_date
            AND e.name_end_date IS NOT DISTINCT FROM d.name_end_date
        LEFT JOIN overlap_counts o ON e.source_row_number = o.source_row_number
        ORDER BY e.permno, e.name_start_date, e.name_end_date, e.source_row_number
        """,
    )

    write_query_report(
        con,
        args.output_dir / "crsp_stock_events_names_permno_coverage.csv",
        f"""
        WITH link_by_permno AS (
            SELECT
                permno,
                COUNT(*) AS n_link_rows,
                MIN(first_link_month) AS first_link_month,
                MAX(last_link_month) AS last_link_month,
                string_agg(DISTINCT CAST(permco AS VARCHAR), '|') FILTER (WHERE permco IS NOT NULL) AS link_permcos,
                COUNT(DISTINCT bond_cusip) AS n_bond_cusip
            FROM bond_crsp_link
            GROUP BY permno
        ),
        events_by_permno AS (
            SELECT
                permno,
                COUNT(*) AS n_event_rows,
                MIN(name_start_date) AS first_event_start_date,
                MAX(name_end_date) AS last_event_end_date,
                string_agg(DISTINCT CAST(permco AS VARCHAR), '|') FILTER (WHERE permco IS NOT NULL) AS event_permcos,
                string_agg(DISTINCT ncusip, '|') FILTER (WHERE ncusip IS NOT NULL AND ncusip <> '') AS event_ncusips,
                string_agg(DISTINCT cusip, '|') FILTER (WHERE cusip IS NOT NULL AND cusip <> '') AS event_cusips,
                string_agg(DISTINCT ticker, '|') FILTER (WHERE ticker IS NOT NULL AND ticker <> '') AS event_tickers
            FROM normalized_events
            GROUP BY permno
        ),
        monthly_by_permno AS (
            SELECT
                permno,
                COUNT(*) AS n_monthly_stock_rows,
                COUNT(DISTINCT year_month) AS n_monthly_stock_months,
                MIN(year_month) AS first_monthly_stock_month,
                MAX(year_month) AS last_monthly_stock_month,
                SUM(CASE WHEN year_month BETWEEN '{TARGET_START}' AND '{TARGET_END}' THEN 1 ELSE 0 END) AS n_target_monthly_stock_rows,
                string_agg(DISTINCT CAST(permco AS VARCHAR), '|') FILTER (WHERE permco IS NOT NULL) AS monthly_permcos,
                string_agg(DISTINCT monthly_cusip, '|') FILTER (WHERE monthly_cusip IS NOT NULL AND monthly_cusip <> '') AS monthly_cusips,
                string_agg(DISTINCT monthly_ncusip, '|') FILTER (WHERE monthly_ncusip IS NOT NULL AND monthly_ncusip <> '') AS monthly_ncusips
            FROM monthly_stock
            GROUP BY permno
        ),
        header_by_permno AS (
            SELECT
                permno,
                COUNT(*) AS n_header_rows,
                string_agg(DISTINCT CAST(permco AS VARCHAR), '|') FILTER (WHERE permco IS NOT NULL) AS header_permcos,
                string_agg(DISTINCT header_cusip, '|') FILTER (WHERE header_cusip IS NOT NULL AND header_cusip <> '') AS header_cusips,
                MIN(header_begdat) AS first_header_begdat,
                MAX(header_enddat) AS last_header_enddat
            FROM stock_header
            GROUP BY permno
        ),
        permnos AS (
            SELECT permno FROM link_by_permno
            UNION SELECT permno FROM events_by_permno
            UNION SELECT permno FROM monthly_by_permno
            UNION SELECT permno FROM header_by_permno
        )
        SELECT
            p.permno,
            l.n_link_rows,
            l.first_link_month,
            l.last_link_month,
            l.link_permcos,
            l.n_bond_cusip,
            e.n_event_rows,
            e.first_event_start_date,
            e.last_event_end_date,
            e.event_permcos,
            e.event_ncusips,
            e.event_cusips,
            e.event_tickers,
            m.n_monthly_stock_rows,
            m.n_monthly_stock_months,
            m.first_monthly_stock_month,
            m.last_monthly_stock_month,
            m.n_target_monthly_stock_rows,
            m.monthly_permcos,
            m.monthly_cusips,
            m.monthly_ncusips,
            h.n_header_rows,
            h.header_permcos,
            h.header_cusips,
            h.first_header_begdat,
            h.last_header_enddat,
            l.permno IS NOT NULL AS in_bond_crsp_link_flag,
            e.permno IS NOT NULL AS in_events_names_flag,
            m.permno IS NOT NULL AS in_monthly_stock_flag,
            h.permno IS NOT NULL AS in_stock_header_flag
        FROM permnos p
        LEFT JOIN link_by_permno l ON p.permno = l.permno
        LEFT JOIN events_by_permno e ON p.permno = e.permno
        LEFT JOIN monthly_by_permno m ON p.permno = m.permno
        LEFT JOIN header_by_permno h ON p.permno = h.permno
        ORDER BY p.permno
        """,
    )

    write_query_report(
        con,
        args.output_dir / "crsp_stock_events_names_date_window_validation.csv",
        """
        WITH duplicate_windows AS (
            SELECT
                permno,
                name_start_date,
                name_end_date,
                COUNT(*) AS n_rows
            FROM normalized_events
            WHERE permno IS NOT NULL
            GROUP BY 1, 2, 3
            HAVING COUNT(*) > 1
        ),
        overlap_pairs AS (
            SELECT
                a.permno,
                a.source_row_number AS source_row_number_a,
                b.source_row_number AS source_row_number_b,
                a.name_start_date AS start_a,
                a.name_end_date AS end_a,
                b.name_start_date AS start_b,
                b.name_end_date AS end_b
            FROM normalized_events a
            JOIN normalized_events b
                ON a.permno = b.permno
                AND a.source_row_number < b.source_row_number
                AND COALESCE(a.name_start_date, DATE '1900-01-01') <= COALESCE(b.name_end_date, DATE '9999-12-31')
                AND COALESCE(b.name_start_date, DATE '1900-01-01') <= COALESCE(a.name_end_date, DATE '9999-12-31')
            WHERE a.permno IS NOT NULL
        )
        SELECT
            'duplicate_permno_date_window' AS issue_type,
            permno,
            name_start_date,
            name_end_date,
            n_rows,
            CAST(NULL AS BIGINT) AS source_row_number_a,
            CAST(NULL AS BIGINT) AS source_row_number_b,
            CAST(NULL AS DATE) AS overlap_start_a,
            CAST(NULL AS DATE) AS overlap_end_a,
            CAST(NULL AS DATE) AS overlap_start_b,
            CAST(NULL AS DATE) AS overlap_end_b
        FROM duplicate_windows
        UNION ALL
        SELECT
            'overlapping_permno_date_window',
            permno,
            CAST(NULL AS DATE),
            CAST(NULL AS DATE),
            2 AS n_rows,
            source_row_number_a,
            source_row_number_b,
            start_a,
            end_a,
            start_b,
            end_b
        FROM overlap_pairs
        ORDER BY issue_type, permno, name_start_date, source_row_number_a
        """,
    )

    write_query_report(
        con,
        args.output_dir / "crsp_stock_events_names_identifier_comparison.csv",
        """
        WITH event_by_permno AS (
            SELECT
                permno,
                COUNT(*) AS n_event_rows,
                string_agg(DISTINCT CAST(permco AS VARCHAR), '|') FILTER (WHERE permco IS NOT NULL) AS event_permcos,
                string_agg(DISTINCT ncusip, '|') FILTER (WHERE ncusip IS NOT NULL AND ncusip <> '') AS event_ncusips,
                string_agg(DISTINCT cusip, '|') FILTER (WHERE cusip IS NOT NULL AND cusip <> '') AS event_cusips,
                string_agg(DISTINCT ticker, '|') FILTER (WHERE ticker IS NOT NULL AND ticker <> '') AS event_tickers,
                string_agg(DISTINCT trading_symbol, '|') FILTER (WHERE trading_symbol IS NOT NULL AND trading_symbol <> '') AS event_trading_symbols,
                string_agg(DISTINCT CAST(share_code AS VARCHAR), '|') FILTER (WHERE share_code IS NOT NULL) AS event_share_codes,
                string_agg(DISTINCT CAST(exchange_code AS VARCHAR), '|') FILTER (WHERE exchange_code IS NOT NULL) AS event_exchange_codes,
                string_agg(DISTINCT CAST(sic_code AS VARCHAR), '|') FILTER (WHERE sic_code IS NOT NULL) AS event_sic_codes
            FROM normalized_events
            GROUP BY permno
        ),
        monthly_by_permno AS (
            SELECT
                permno,
                COUNT(*) AS n_monthly_rows,
                string_agg(DISTINCT CAST(permco AS VARCHAR), '|') FILTER (WHERE permco IS NOT NULL) AS monthly_permcos,
                string_agg(DISTINCT monthly_cusip, '|') FILTER (WHERE monthly_cusip IS NOT NULL AND monthly_cusip <> '') AS monthly_cusips,
                string_agg(DISTINCT monthly_ncusip, '|') FILTER (WHERE monthly_ncusip IS NOT NULL AND monthly_ncusip <> '') AS monthly_ncusips,
                string_agg(DISTINCT monthly_ticker, '|') FILTER (WHERE monthly_ticker IS NOT NULL AND monthly_ticker <> '') AS monthly_tickers,
                string_agg(DISTINCT CAST(monthly_share_code AS VARCHAR), '|') FILTER (WHERE monthly_share_code IS NOT NULL) AS monthly_share_codes,
                string_agg(DISTINCT CAST(monthly_exchange_code AS VARCHAR), '|') FILTER (WHERE monthly_exchange_code IS NOT NULL) AS monthly_exchange_codes,
                string_agg(DISTINCT CAST(monthly_sic_code AS VARCHAR), '|') FILTER (WHERE monthly_sic_code IS NOT NULL) AS monthly_sic_codes
            FROM monthly_stock
            GROUP BY permno
        ),
        header_by_permno AS (
            SELECT
                permno,
                COUNT(*) AS n_header_rows,
                string_agg(DISTINCT CAST(permco AS VARCHAR), '|') FILTER (WHERE permco IS NOT NULL) AS header_permcos,
                string_agg(DISTINCT header_cusip, '|') FILTER (WHERE header_cusip IS NOT NULL AND header_cusip <> '') AS header_cusips,
                string_agg(DISTINCT header_ticker, '|') FILTER (WHERE header_ticker IS NOT NULL AND header_ticker <> '') AS header_tickers,
                string_agg(DISTINCT header_trading_symbol, '|') FILTER (WHERE header_trading_symbol IS NOT NULL AND header_trading_symbol <> '') AS header_trading_symbols,
                string_agg(DISTINCT CAST(header_share_code AS VARCHAR), '|') FILTER (WHERE header_share_code IS NOT NULL) AS header_share_codes,
                string_agg(DISTINCT CAST(header_exchange_code AS VARCHAR), '|') FILTER (WHERE header_exchange_code IS NOT NULL) AS header_exchange_codes,
                string_agg(DISTINCT CAST(header_sic_code AS VARCHAR), '|') FILTER (WHERE header_sic_code IS NOT NULL) AS header_sic_codes
            FROM stock_header
            GROUP BY permno
        ),
        event_permco AS (
            SELECT DISTINCT permno, permco FROM normalized_events WHERE permno IS NOT NULL AND permco IS NOT NULL
        ),
        monthly_permco AS (
            SELECT DISTINCT permno, permco FROM monthly_stock WHERE permno IS NOT NULL AND permco IS NOT NULL
        ),
        header_permco AS (
            SELECT DISTINCT permno, permco FROM stock_header WHERE permno IS NOT NULL AND permco IS NOT NULL
        ),
        event_ids AS (
            SELECT DISTINCT permno, ncusip AS id_value FROM normalized_events WHERE permno IS NOT NULL AND ncusip IS NOT NULL AND ncusip <> ''
            UNION
            SELECT DISTINCT permno, cusip FROM normalized_events WHERE permno IS NOT NULL AND cusip IS NOT NULL AND cusip <> ''
        ),
        monthly_ids AS (
            SELECT DISTINCT permno, monthly_ncusip AS id_value FROM monthly_stock WHERE permno IS NOT NULL AND monthly_ncusip IS NOT NULL AND monthly_ncusip <> ''
            UNION
            SELECT DISTINCT permno, monthly_cusip FROM monthly_stock WHERE permno IS NOT NULL AND monthly_cusip IS NOT NULL AND monthly_cusip <> ''
        ),
        header_ids AS (
            SELECT DISTINCT permno, header_cusip AS id_value FROM stock_header WHERE permno IS NOT NULL AND header_cusip IS NOT NULL AND header_cusip <> ''
        ),
        event_tickers AS (
            SELECT DISTINCT permno, ticker AS ticker_value FROM normalized_events WHERE permno IS NOT NULL AND ticker IS NOT NULL AND ticker <> ''
            UNION
            SELECT DISTINCT permno, trading_symbol FROM normalized_events WHERE permno IS NOT NULL AND trading_symbol IS NOT NULL AND trading_symbol <> ''
        ),
        monthly_tickers AS (
            SELECT DISTINCT permno, monthly_ticker AS ticker_value FROM monthly_stock WHERE permno IS NOT NULL AND monthly_ticker IS NOT NULL AND monthly_ticker <> ''
        ),
        header_tickers AS (
            SELECT DISTINCT permno, header_ticker AS ticker_value FROM stock_header WHERE permno IS NOT NULL AND header_ticker IS NOT NULL AND header_ticker <> ''
            UNION
            SELECT DISTINCT permno, header_trading_symbol FROM stock_header WHERE permno IS NOT NULL AND header_trading_symbol IS NOT NULL AND header_trading_symbol <> ''
        ),
        permnos AS (
            SELECT permno FROM event_by_permno
            UNION SELECT permno FROM monthly_by_permno
            UNION SELECT permno FROM header_by_permno
        )
        SELECT
            p.permno,
            e.n_event_rows,
            m.n_monthly_rows,
            h.n_header_rows,
            e.event_permcos,
            m.monthly_permcos,
            h.header_permcos,
            e.event_ncusips,
            e.event_cusips,
            m.monthly_ncusips,
            m.monthly_cusips,
            h.header_cusips,
            e.event_tickers,
            e.event_trading_symbols,
            m.monthly_tickers,
            h.header_tickers,
            h.header_trading_symbols,
            e.event_share_codes,
            m.monthly_share_codes,
            h.header_share_codes,
            e.event_exchange_codes,
            m.monthly_exchange_codes,
            h.header_exchange_codes,
            e.event_sic_codes,
            m.monthly_sic_codes,
            h.header_sic_codes,
            e.permno IS NOT NULL AS in_events_names_flag,
            m.permno IS NOT NULL AS in_monthly_stock_flag,
            h.permno IS NOT NULL AS in_stock_header_flag,
            EXISTS (SELECT 1 FROM event_permco ep WHERE ep.permno = p.permno)
                AND EXISTS (SELECT 1 FROM monthly_permco mp WHERE mp.permno = p.permno)
                AND NOT EXISTS (
                    SELECT 1
                    FROM event_permco ep
                    JOIN monthly_permco mp ON ep.permno = mp.permno AND ep.permco = mp.permco
                    WHERE ep.permno = p.permno
                ) AS event_monthly_permco_mismatch_flag,
            EXISTS (SELECT 1 FROM event_permco ep WHERE ep.permno = p.permno)
                AND EXISTS (SELECT 1 FROM header_permco hp WHERE hp.permno = p.permno)
                AND NOT EXISTS (
                    SELECT 1
                    FROM event_permco ep
                    JOIN header_permco hp ON ep.permno = hp.permno AND ep.permco = hp.permco
                    WHERE ep.permno = p.permno
                ) AS event_header_permco_mismatch_flag,
            EXISTS (SELECT 1 FROM event_ids ei WHERE ei.permno = p.permno)
                AND EXISTS (SELECT 1 FROM monthly_ids mi WHERE mi.permno = p.permno)
                AND NOT EXISTS (
                    SELECT 1
                    FROM event_ids ei
                    JOIN monthly_ids mi ON ei.permno = mi.permno AND ei.id_value = mi.id_value
                    WHERE ei.permno = p.permno
                ) AS event_monthly_identifier_mismatch_flag,
            EXISTS (SELECT 1 FROM event_ids ei WHERE ei.permno = p.permno)
                AND EXISTS (SELECT 1 FROM header_ids hi WHERE hi.permno = p.permno)
                AND NOT EXISTS (
                    SELECT 1
                    FROM event_ids ei
                    JOIN header_ids hi ON ei.permno = hi.permno AND ei.id_value = hi.id_value
                    WHERE ei.permno = p.permno
                ) AS event_header_identifier_mismatch_flag,
            EXISTS (SELECT 1 FROM event_tickers et WHERE et.permno = p.permno)
                AND EXISTS (SELECT 1 FROM monthly_tickers mt WHERE mt.permno = p.permno)
                AND NOT EXISTS (
                    SELECT 1
                    FROM event_tickers et
                    JOIN monthly_tickers mt
                        ON et.permno = mt.permno AND et.ticker_value = mt.ticker_value
                    WHERE et.permno = p.permno
                ) AS event_monthly_ticker_mismatch_flag,
            EXISTS (SELECT 1 FROM event_tickers et WHERE et.permno = p.permno)
                AND EXISTS (SELECT 1 FROM header_tickers ht WHERE ht.permno = p.permno)
                AND NOT EXISTS (
                    SELECT 1
                    FROM event_tickers et
                    JOIN header_tickers ht
                        ON et.permno = ht.permno AND et.ticker_value = ht.ticker_value
                    WHERE et.permno = p.permno
                ) AS event_header_ticker_mismatch_flag
        FROM permnos p
        LEFT JOIN event_by_permno e ON p.permno = e.permno
        LEFT JOIN monthly_by_permno m ON p.permno = m.permno
        LEFT JOIN header_by_permno h ON p.permno = h.permno
        ORDER BY p.permno
        """,
    )

    summary_text = f"""CRSP Stock Events / Historical Descriptive input validation summary

Validation status: {validation_status}

Inputs:
- events/names: {args.input}
- monthly stock validated: {args.monthly_stock}
- stock header validated: {args.stock_header}
- Bond CRSP Link normalized: {args.bond_crsp_link if bond_crsp_link_available else 'not available'}

Normalized output:
- {args.normalized_output if structural_pass else 'not written'}

Required identifier columns present: {not missing_required}
Optional column groups present: {', '.join(optional_present)}

Core counts:
- event/name rows: {to_int(manifest['n_event_rows']):,}
- unique event/name PERMNOs: {to_int(manifest['n_unique_event_permno']):,}
- unique event/name PERMCOs: {to_int(manifest['n_unique_event_permco']):,}
- linked/upload PERMNOs: {to_int(manifest['n_link_permno']):,}
- linked PERMNOs present in events/names: {to_int(manifest['n_link_permno_in_events']):,}
- linked PERMNOs missing from events/names: {to_int(manifest['n_link_permno_missing_events']):,}
- monthly stock PERMNOs present in events/names: {to_int(manifest['n_monthly_permno_in_events']):,} / {to_int(manifest['n_monthly_stock_permno']):,}
- stock header PERMNOs present in events/names: {to_int(manifest['n_header_permno_in_events']):,} / {to_int(manifest['n_header_permno']):,}

Validation checks:
- bad PERMNO rows: {to_int(manifest['n_bad_permno']):,}
- bad PERMCO rows: {to_int(manifest['n_bad_permco']):,}
- bad start-date rows: {to_int(manifest['n_bad_start_date']):,}
- bad end-date rows: {to_int(manifest['n_bad_end_date']):,}
- end-before-start rows: {to_int(manifest['n_end_before_start']):,}
- duplicate PERMNO/date-window groups: {to_int(manifest['n_duplicate_permno_window_groups']):,}
- duplicate PERMNO/date-window extra rows: {to_int(manifest['n_duplicate_permno_window_extra_rows']):,}
- rows with overlapping PERMNO windows: {to_int(manifest['n_rows_with_overlapping_windows']):,}
- event/monthly PERMCO mismatch PERMNOs: {to_int(mismatch_stats['n_event_monthly_permco_mismatch_permno']):,}
- event/header PERMCO mismatch PERMNOs: {to_int(mismatch_stats['n_event_header_permco_mismatch_permno']):,}
- event/monthly identifier mismatch PERMNOs: {to_int(mismatch_stats['n_event_monthly_identifier_mismatch_permno']):,}
- event/header identifier mismatch PERMNOs: {to_int(mismatch_stats['n_event_header_identifier_mismatch_permno']):,}

Notes:
- Duplicate windows, overlapping windows, and identifier mismatches are reported, not resolved.
- This script does not link stock data to TRACE returns.
"""
    write_text(args.output_dir / "crsp_stock_events_names_validation_summary.txt", summary_text)

    print("\nCRSP Stock Events / Historical Descriptive input validation complete.")
    print(f"Validation status: {validation_status}")
    print(f"Event/name rows: {to_int(manifest['n_event_rows']):,}")
    print(f"Unique event/name PERMNOs: {to_int(manifest['n_unique_event_permno']):,}")
    print(
        "Linked PERMNOs present/missing in events/names: "
        f"{to_int(manifest['n_link_permno_in_events']):,} / "
        f"{to_int(manifest['n_link_permno_missing_events']):,}"
    )
    print(
        "Monthly stock PERMNOs present/missing in events/names: "
        f"{to_int(manifest['n_monthly_permno_in_events']):,} / "
        f"{to_int(manifest['n_monthly_permno_missing_events']):,}"
    )
    print(
        "Header PERMNOs present/missing in events/names: "
        f"{to_int(manifest['n_header_permno_in_events']):,} / "
        f"{to_int(manifest['n_header_permno_missing_events']):,}"
    )
    print(
        "Duplicate window groups/extra rows: "
        f"{to_int(manifest['n_duplicate_permno_window_groups']):,} / "
        f"{to_int(manifest['n_duplicate_permno_window_extra_rows']):,}"
    )
    print(f"Overlapping-window rows: {to_int(manifest['n_rows_with_overlapping_windows']):,}")
    print(f"Normalized output: {args.normalized_output if structural_pass else 'not written'}")
    print(f"Reports: {args.output_dir}")


if __name__ == "__main__":
    main()
