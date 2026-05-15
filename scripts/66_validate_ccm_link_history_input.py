#!/usr/bin/env python3
"""Validate and normalize CRSP/Compustat Merged link history input.

This script validates only the CCM link-history input and writes audit reports
plus a normalized input file and GVKEY upload list when structural validation
passes. It does not link CCM to TRACE returns, create a final panel, drop
production rows, construct scaled returns, cap, winsorize, or apply final
filters.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import duckdb


TARGET_START = "2003-08"
TARGET_END = "2020-09"
TARGET_START_DATE = "2003-08-01"
TARGET_END_DATE = "2020-09-30"
OPEN_END_DATE = "9999-12-31"
USABLE_LINKTYPES = ("LC", "LU", "LS")
USABLE_LINKPRIMS = ("P", "C")

REQUIRED_COLUMN_GROUPS = {
    "gvkey": ["GVKEY"],
    "permno": ["LPERMNO", "PERMNO"],
    "linkdt": ["LINKDT"],
    "linkenddt": ["LINKENDDT"],
    "linktype": ["LINKTYPE"],
    "linkprim": ["LINKPRIM"],
}
OPTIONAL_COLUMN_GROUPS = {
    "permco": ["LPERMCO", "PERMCO"],
    "liid": ["LIID"],
    "company_name": ["conm", "CONM"],
    "ticker": ["tic", "TIC"],
    "cusip": ["cusip", "CUSIP"],
    "cik": ["cik", "CIK"],
    "sic": ["sic", "SIC"],
    "naics": ["naics", "NAICS"],
    "costat": ["COSTAT"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate CCM link-history input.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/inputs/firm_linkage/ccm_link_history.csv"),
    )
    parser.add_argument(
        "--bond-crsp-link",
        type=Path,
        default=Path("data/inputs/firm_linkage/bond_crsp_link_target_baseline_normalized.csv"),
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
        "--stock-events-names",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/"
            "crsp_stock_events_names_validated.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/ccm_link_history_validation"),
    )
    parser.add_argument(
        "--normalized-output",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/firm_linkage/"
            "ccm_link_history_validated.csv"
        ),
    )
    parser.add_argument(
        "--gvkey-upload-output",
        type=Path,
        default=Path("data/inputs/compustat/compustat_gvkey_upload_from_ccm.txt"),
    )
    parser.add_argument("--duckdb-memory-limit", default="8GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_ccm_link_history_validation_duckdb"),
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


def create_views(
    con: duckdb.DuckDBPyConnection,
    input_path: Path,
    bond_crsp_link_path: Path,
    monthly_stock_path: Path,
    stock_header_path: Path,
    stock_events_names_path: Path,
    columns: dict[str, str],
) -> None:
    raw_linkend = raw_text_expr(columns, ["LINKENDDT"])
    raw_linkdt = raw_text_expr(columns, ["LINKDT"])
    raw_gvkey = raw_text_expr(columns, ["GVKEY"])
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW raw_ccm AS
        SELECT
            row_number() OVER () AS source_row_number,
            *
        FROM read_csv_auto({qstr(input_path)}, all_varchar=true)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW normalized_ccm AS
        SELECT
            source_row_number,
            {raw_gvkey} AS gvkey,
            TRY_CAST({raw_gvkey} AS BIGINT) AS gvkey_numeric,
            {int_expr(columns, ['LPERMNO', 'PERMNO'])} AS permno,
            {int_expr(columns, ['LPERMCO', 'PERMCO'])} AS permco,
            {raw_text_expr(columns, ['LIID'])} AS liid,
            {upper_text_expr(columns, ['LINKTYPE'])} AS linktype,
            {upper_text_expr(columns, ['LINKPRIM'])} AS linkprim,
            {date_expr(columns, ['LINKDT'])} AS linkdt,
            CASE
                WHEN {raw_linkend} IS NULL THEN NULL
                WHEN UPPER({raw_linkend}) IN ('E', 'END', 'OPEN', 'OPEN-ENDED') THEN NULL
                ELSE TRY_CAST({raw_linkend} AS DATE)
            END AS linkenddt,
            CASE
                WHEN {raw_linkend} IS NULL THEN TRUE
                WHEN UPPER({raw_linkend}) IN ('E', 'END', 'OPEN', 'OPEN-ENDED') THEN TRUE
                ELSE FALSE
            END AS linkenddt_open_ended_flag,
            COALESCE(
                CASE
                    WHEN {raw_linkend} IS NULL THEN NULL
                    WHEN UPPER({raw_linkend}) IN ('E', 'END', 'OPEN', 'OPEN-ENDED') THEN NULL
                    ELSE TRY_CAST({raw_linkend} AS DATE)
                END,
                DATE '{OPEN_END_DATE}'
            ) AS linkenddt_filled,
            {raw_text_expr(columns, ['conm', 'CONM'])} AS company_name,
            {upper_text_expr(columns, ['tic', 'TIC'])} AS ticker,
            {upper_text_expr(columns, ['cusip', 'CUSIP'])} AS company_cusip,
            {raw_text_expr(columns, ['cik', 'CIK'])} AS cik,
            {int_expr(columns, ['sic', 'SIC'])} AS sic,
            {int_expr(columns, ['naics', 'NAICS'])} AS naics,
            {raw_text_expr(columns, ['COSTAT'])} AS costat,
            {raw_text_expr(columns, ['DLRSN'])} AS dlrsn,
            {raw_text_expr(columns, ['FIC'])} AS fic,
            {raw_text_expr(columns, ['LOC'])} AS loc,
            {raw_text_expr(columns, ['INCORP'])} AS incorp,
            {raw_text_expr(columns, ['STATE'])} AS state,
            {raw_text_expr(columns, ['ipodate'])} AS ipodate_raw,
            TRY_CAST({raw_text_expr(columns, ['ipodate'])} AS DATE) AS ipodate,
            {raw_text_expr(columns, ['dldte'])} AS dldte_raw,
            TRY_CAST({raw_text_expr(columns, ['dldte'])} AS DATE) AS dldte,
            {raw_gvkey} IS NOT NULL AND TRY_CAST({raw_gvkey} AS BIGINT) IS NOT NULL AS gvkey_parseable_flag,
            {raw_text_expr(columns, ['LPERMNO', 'PERMNO'])} IS NULL
                OR TRY_CAST({raw_text_expr(columns, ['LPERMNO', 'PERMNO'])} AS BIGINT) IS NOT NULL AS permno_parseable_flag,
            {raw_text_expr(columns, ['LPERMCO', 'PERMCO'])} IS NULL
                OR TRY_CAST({raw_text_expr(columns, ['LPERMCO', 'PERMCO'])} AS BIGINT) IS NOT NULL AS permco_parseable_flag,
            {raw_linkdt} IS NULL OR TRY_CAST({raw_linkdt} AS DATE) IS NOT NULL AS linkdt_parseable_flag,
            CASE
                WHEN {raw_linkend} IS NULL THEN TRUE
                WHEN UPPER({raw_linkend}) IN ('E', 'END', 'OPEN', 'OPEN-ENDED') THEN TRUE
                ELSE TRY_CAST({raw_linkend} AS DATE) IS NOT NULL
            END AS linkenddt_parseable_or_open_flag,
            {raw_gvkey} AS raw_gvkey,
            {raw_text_expr(columns, ['LPERMNO', 'PERMNO'])} AS raw_permno,
            {raw_text_expr(columns, ['LPERMCO', 'PERMCO'])} AS raw_permco,
            {raw_linkdt} AS raw_linkdt,
            {raw_linkend} AS raw_linkenddt
        FROM raw_ccm
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW ccm_with_flags AS
        SELECT
            *,
            linktype IN ('LC', 'LU', 'LS') AS usable_linktype_flag,
            linkprim IN ('P', 'C') AS usable_linkprim_flag,
            linktype IN ('LC', 'LU', 'LS') AND linkprim IN ('P', 'C') AS usable_ccm_link_flag,
            linkdt <= DATE '{TARGET_END_DATE}'
                AND linkenddt_filled >= DATE '{TARGET_START_DATE}' AS overlaps_target_period_flag
        FROM normalized_ccm
        """
    )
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
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW monthly_stock AS
        SELECT DISTINCT
            TRY_CAST(permno AS BIGINT) AS permno,
            TRY_CAST(permco AS BIGINT) AS permco,
            year_month
        FROM read_csv_auto({qstr(monthly_stock_path)}, all_varchar=true)
        WHERE TRY_CAST(permno AS BIGINT) IS NOT NULL
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW stock_header AS
        SELECT DISTINCT
            TRY_CAST(permno AS BIGINT) AS permno,
            TRY_CAST(permco AS BIGINT) AS permco
        FROM read_csv_auto({qstr(stock_header_path)}, all_varchar=true)
        WHERE TRY_CAST(permno AS BIGINT) IS NOT NULL
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW stock_events_names AS
        SELECT DISTINCT
            TRY_CAST(permno AS BIGINT) AS permno,
            TRY_CAST(permco AS BIGINT) AS permco
        FROM read_csv_auto({qstr(stock_events_names_path)}, all_varchar=true)
        WHERE TRY_CAST(permno AS BIGINT) IS NOT NULL
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW target_month_calendar AS
        SELECT
            strftime(month_start, '%Y-%m') AS year_month,
            month_start,
            CAST(month_start + INTERVAL 1 MONTH - INTERVAL 1 DAY AS DATE) AS month_end
        FROM generate_series(
            DATE '{TARGET_START_DATE}',
            DATE '2020-09-01',
            INTERVAL 1 MONTH
        ) AS t(month_start)
        """
    )


def write_normalized_output(con: duckdb.DuckDBPyConnection, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"""
        COPY (
            SELECT
                gvkey,
                gvkey_numeric,
                permno,
                permco,
                liid,
                linktype,
                linkprim,
                linkdt,
                linkenddt,
                linkenddt_filled,
                linkenddt_open_ended_flag,
                usable_linktype_flag,
                usable_linkprim_flag,
                usable_ccm_link_flag,
                overlaps_target_period_flag,
                company_name,
                ticker,
                company_cusip,
                cik,
                sic,
                naics,
                costat,
                dlrsn,
                fic,
                loc,
                incorp,
                state,
                ipodate,
                dldte,
                source_row_number
            FROM ccm_with_flags
            ORDER BY permno, gvkey, linkdt, linkenddt_filled, source_row_number
        ) TO {qstr(path)} (HEADER, DELIMITER ',')
        """
    )
    print(f"Wrote {path}")


def write_gvkey_upload(con: duckdb.DuckDBPyConnection, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"""
        COPY (
            SELECT DISTINCT gvkey
            FROM ccm_with_flags
            WHERE gvkey IS NOT NULL AND gvkey <> ''
            ORDER BY gvkey
        ) TO {qstr(path)} (HEADER false, DELIMITER ',')
        """
    )
    count = fetch_one(
        con,
        """
        SELECT COUNT(DISTINCT gvkey) AS n_gvkey
        FROM ccm_with_flags
        WHERE gvkey IS NOT NULL AND gvkey <> ''
        """,
    )
    print(f"Wrote {path}")
    return to_int(count["n_gvkey"])


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path, label in [
        (args.input, "CCM link-history input"),
        (args.bond_crsp_link, "Bond CRSP Link normalized input"),
        (args.monthly_stock, "CRSP monthly stock validated input"),
        (args.stock_header, "CRSP stock header validated input"),
        (args.stock_events_names, "CRSP events/names validated input"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")

    header = csv_header(args.input)
    columns = header_lookup(header)
    missing_required_groups = [
        group
        for group, candidates in REQUIRED_COLUMN_GROUPS.items()
        if find_column(columns, candidates) is None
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
    permco_present = find_column(columns, ["LPERMCO", "PERMCO"]) is not None

    con = duckdb.connect()
    configure_duckdb(con, args)
    create_views(
        con,
        args.input,
        args.bond_crsp_link,
        args.monthly_stock,
        args.stock_header,
        args.stock_events_names,
        columns,
    )

    manifest = fetch_one(
        con,
        f"""
        WITH stats AS (
            SELECT
                COUNT(*) AS n_ccm_rows,
                COUNT(DISTINCT gvkey) AS n_unique_gvkey,
                COUNT(DISTINCT permno) AS n_unique_permno,
                COUNT(DISTINCT permco) AS n_unique_permco,
                MIN(linkdt) AS first_linkdt,
                MAX(CASE WHEN linkenddt_open_ended_flag THEN NULL ELSE linkenddt END) AS last_finite_linkenddt,
                SUM(CASE WHEN gvkey IS NULL OR gvkey = '' THEN 1 ELSE 0 END) AS n_missing_gvkey,
                SUM(CASE WHEN NOT gvkey_parseable_flag THEN 1 ELSE 0 END) AS n_bad_gvkey,
                SUM(CASE WHEN permno IS NULL THEN 1 ELSE 0 END) AS n_bad_permno,
                SUM(CASE WHEN NOT permco_parseable_flag THEN 1 ELSE 0 END) AS n_bad_permco,
                SUM(CASE WHEN NOT linkdt_parseable_flag OR linkdt IS NULL THEN 1 ELSE 0 END) AS n_bad_linkdt,
                SUM(CASE WHEN NOT linkenddt_parseable_or_open_flag THEN 1 ELSE 0 END) AS n_bad_linkenddt,
                SUM(CASE WHEN linkdt IS NOT NULL AND linkenddt_filled IS NOT NULL AND linkenddt_filled < linkdt THEN 1 ELSE 0 END) AS n_end_before_start,
                SUM(CASE WHEN linktype IS NULL OR linktype = '' THEN 1 ELSE 0 END) AS n_missing_linktype,
                SUM(CASE WHEN linkprim IS NULL OR linkprim = '' THEN 1 ELSE 0 END) AS n_missing_linkprim,
                SUM(CASE WHEN linkenddt_open_ended_flag THEN 1 ELSE 0 END) AS n_open_ended_links,
                SUM(CASE WHEN usable_ccm_link_flag THEN 1 ELSE 0 END) AS n_usable_link_rows,
                COUNT(DISTINCT permno) FILTER (WHERE usable_ccm_link_flag) AS n_usable_permno,
                COUNT(DISTINCT gvkey) FILTER (WHERE usable_ccm_link_flag) AS n_usable_gvkey,
                SUM(CASE WHEN overlaps_target_period_flag THEN 1 ELSE 0 END) AS n_rows_overlapping_target_period,
                COUNT(DISTINCT permno) FILTER (WHERE overlaps_target_period_flag) AS n_permno_overlapping_target_period,
                COUNT(DISTINCT gvkey) FILTER (WHERE overlaps_target_period_flag) AS n_gvkey_overlapping_target_period,
                SUM(CASE WHEN usable_ccm_link_flag AND overlaps_target_period_flag THEN 1 ELSE 0 END) AS n_usable_rows_overlapping_target_period,
                COUNT(DISTINCT permno) FILTER (WHERE usable_ccm_link_flag AND overlaps_target_period_flag) AS n_usable_permno_overlapping_target_period,
                COUNT(DISTINCT gvkey) FILTER (WHERE usable_ccm_link_flag AND overlaps_target_period_flag) AS n_usable_gvkey_overlapping_target_period
            FROM ccm_with_flags
        ),
        dup AS (
            SELECT
                COUNT(*) AS n_duplicate_gvkey_permno_window_groups,
                COALESCE(SUM(n_rows - 1), 0)::BIGINT AS n_duplicate_gvkey_permno_window_extra_rows
            FROM (
                SELECT gvkey, permno, linkdt, linkenddt_filled, COUNT(*) AS n_rows
                FROM ccm_with_flags
                WHERE gvkey IS NOT NULL AND permno IS NOT NULL
                GROUP BY 1, 2, 3, 4
                HAVING COUNT(*) > 1
            )
        ),
        overlap_rows AS (
            SELECT COUNT(DISTINCT a.source_row_number) AS n_rows_with_overlapping_permno_windows
            FROM ccm_with_flags a
            JOIN ccm_with_flags b
                ON a.permno = b.permno
                AND a.source_row_number <> b.source_row_number
                AND a.linkdt <= b.linkenddt_filled
                AND b.linkdt <= a.linkenddt_filled
            WHERE a.permno IS NOT NULL
        ),
        bond_permnos AS (
            SELECT COUNT(DISTINCT permno) AS n_bond_crsp_link_permno FROM bond_crsp_link
        ),
        bond_coverage AS (
            SELECT
                COUNT(DISTINCT b.permno) FILTER (WHERE c.permno IS NOT NULL) AS n_bond_permno_in_ccm,
                COUNT(DISTINCT b.permno) FILTER (WHERE c.permno IS NULL) AS n_bond_permno_missing_ccm,
                COUNT(DISTINCT b.permno) FILTER (WHERE c.usable_ccm_link_flag) AS n_bond_permno_with_usable_ccm,
                COUNT(DISTINCT b.permno) FILTER (WHERE c.usable_ccm_link_flag AND c.overlaps_target_period_flag) AS n_bond_permno_with_usable_target_ccm
            FROM (SELECT DISTINCT permno FROM bond_crsp_link) b
            LEFT JOIN ccm_with_flags c ON b.permno = c.permno
        ),
        monthly_permnos AS (
            SELECT COUNT(DISTINCT permno) AS n_monthly_stock_permno FROM monthly_stock
        ),
        monthly_coverage AS (
            SELECT
                COUNT(DISTINCT m.permno) FILTER (WHERE c.permno IS NOT NULL) AS n_monthly_permno_in_ccm,
                COUNT(DISTINCT m.permno) FILTER (WHERE c.permno IS NULL) AS n_monthly_permno_missing_ccm,
                COUNT(DISTINCT m.permno) FILTER (WHERE c.usable_ccm_link_flag) AS n_monthly_permno_with_usable_ccm,
                COUNT(DISTINCT m.permno) FILTER (WHERE c.usable_ccm_link_flag AND c.overlaps_target_period_flag) AS n_monthly_permno_with_usable_target_ccm
            FROM (SELECT DISTINCT permno FROM monthly_stock) m
            LEFT JOIN ccm_with_flags c ON m.permno = c.permno
        ),
        target_months AS (
            SELECT
                COUNT(DISTINCT cal.year_month) AS n_target_months,
                COUNT(DISTINCT cal.year_month) FILTER (WHERE c.permno IS NOT NULL) AS n_target_months_with_any_ccm,
                COUNT(DISTINCT cal.year_month) FILTER (WHERE c.usable_ccm_link_flag) AS n_target_months_with_usable_ccm
            FROM target_month_calendar cal
            LEFT JOIN ccm_with_flags c
                ON c.linkdt <= cal.month_end
                AND c.linkenddt_filled >= cal.month_start
        )
        SELECT *
        FROM stats, dup, overlap_rows, bond_permnos, bond_coverage,
             monthly_permnos, monthly_coverage, target_months
        """
    )

    multiple_stats = fetch_one(
        con,
        f"""
        WITH target_usable AS (
            SELECT *
            FROM ccm_with_flags
            WHERE usable_ccm_link_flag
              AND overlaps_target_period_flag
        ),
        gvkeys_per_permno AS (
            SELECT permno, COUNT(DISTINCT gvkey) AS n_gvkey
            FROM target_usable
            WHERE permno IS NOT NULL AND gvkey IS NOT NULL
            GROUP BY permno
        ),
        permnos_per_gvkey AS (
            SELECT gvkey, COUNT(DISTINCT permno) AS n_permno
            FROM target_usable
            WHERE permno IS NOT NULL AND gvkey IS NOT NULL
            GROUP BY gvkey
        )
        SELECT
            COUNT(*) FILTER (WHERE n_gvkey > 1) AS n_multiple_gvkey_per_permno_cases,
            COALESCE(SUM(CASE WHEN n_gvkey > 1 THEN n_gvkey ELSE 0 END), 0)::BIGINT AS n_gvkey_links_in_multiple_gvkey_permnos,
            (SELECT COUNT(*) FROM permnos_per_gvkey WHERE n_permno > 1) AS n_multiple_permno_per_gvkey_cases,
            (SELECT COALESCE(SUM(n_permno), 0)::BIGINT FROM permnos_per_gvkey WHERE n_permno > 1) AS n_permno_links_in_multiple_permno_gvkeys
        FROM gvkeys_per_permno
        """
    )

    structural_pass = (
        not missing_required_groups
        and to_int(manifest["n_missing_gvkey"]) == 0
        and to_int(manifest["n_bad_gvkey"]) == 0
        and to_int(manifest["n_bad_permno"]) == 0
        and (not permco_present or to_int(manifest["n_bad_permco"]) == 0)
        and to_int(manifest["n_bad_linkdt"]) == 0
        and to_int(manifest["n_bad_linkenddt"]) == 0
        and to_int(manifest["n_end_before_start"]) == 0
        and to_int(manifest["n_missing_linktype"]) == 0
        and to_int(manifest["n_missing_linkprim"]) == 0
    )
    validation_status = "PASS" if structural_pass else "FAIL"
    gvkey_upload_count = 0
    if structural_pass:
        write_normalized_output(con, args.normalized_output)
        gvkey_upload_count = write_gvkey_upload(con, args.gvkey_upload_output)

    write_dict_report(
        args.output_dir / "ccm_link_history_input_manifest.csv",
        [
            {
                "ccm_input_path": str(args.input),
                "bond_crsp_link_input_path": str(args.bond_crsp_link),
                "monthly_stock_input_path": str(args.monthly_stock),
                "stock_header_input_path": str(args.stock_header),
                "stock_events_names_input_path": str(args.stock_events_names),
                "ccm_file_exists": args.input.exists(),
                "bond_crsp_link_file_exists": args.bond_crsp_link.exists(),
                "monthly_stock_file_exists": args.monthly_stock.exists(),
                "stock_header_file_exists": args.stock_header.exists(),
                "stock_events_names_file_exists": args.stock_events_names.exists(),
                "required_columns_present": not missing_required_groups,
                "missing_required_column_groups": "|".join(missing_required_groups),
                "optional_column_groups_present": "|".join(optional_present),
                "optional_column_groups_missing": "|".join(optional_missing),
                "n_ccm_rows": manifest["n_ccm_rows"],
                "n_unique_gvkey": manifest["n_unique_gvkey"],
                "n_unique_permno": manifest["n_unique_permno"],
                "n_unique_permco": manifest["n_unique_permco"],
                "first_linkdt": manifest["first_linkdt"],
                "last_finite_linkenddt": manifest["last_finite_linkenddt"],
                "n_missing_gvkey": manifest["n_missing_gvkey"],
                "n_bad_gvkey": manifest["n_bad_gvkey"],
                "n_bad_permno": manifest["n_bad_permno"],
                "n_bad_permco": manifest["n_bad_permco"],
                "n_bad_linkdt": manifest["n_bad_linkdt"],
                "n_bad_linkenddt": manifest["n_bad_linkenddt"],
                "n_end_before_start": manifest["n_end_before_start"],
                "n_missing_linktype": manifest["n_missing_linktype"],
                "n_missing_linkprim": manifest["n_missing_linkprim"],
                "n_open_ended_links": manifest["n_open_ended_links"],
                "n_usable_link_rows": manifest["n_usable_link_rows"],
                "n_usable_permno": manifest["n_usable_permno"],
                "n_usable_gvkey": manifest["n_usable_gvkey"],
                "n_rows_overlapping_target_period": manifest["n_rows_overlapping_target_period"],
                "n_permno_overlapping_target_period": manifest[
                    "n_permno_overlapping_target_period"
                ],
                "n_gvkey_overlapping_target_period": manifest[
                    "n_gvkey_overlapping_target_period"
                ],
                "n_usable_rows_overlapping_target_period": manifest[
                    "n_usable_rows_overlapping_target_period"
                ],
                "n_usable_permno_overlapping_target_period": manifest[
                    "n_usable_permno_overlapping_target_period"
                ],
                "n_usable_gvkey_overlapping_target_period": manifest[
                    "n_usable_gvkey_overlapping_target_period"
                ],
                "n_duplicate_gvkey_permno_window_groups": manifest[
                    "n_duplicate_gvkey_permno_window_groups"
                ],
                "n_duplicate_gvkey_permno_window_extra_rows": manifest[
                    "n_duplicate_gvkey_permno_window_extra_rows"
                ],
                "n_rows_with_overlapping_permno_windows": manifest[
                    "n_rows_with_overlapping_permno_windows"
                ],
                "n_bond_crsp_link_permno": manifest["n_bond_crsp_link_permno"],
                "n_bond_permno_in_ccm": manifest["n_bond_permno_in_ccm"],
                "n_bond_permno_missing_ccm": manifest["n_bond_permno_missing_ccm"],
                "n_bond_permno_with_usable_ccm": manifest["n_bond_permno_with_usable_ccm"],
                "n_bond_permno_with_usable_target_ccm": manifest[
                    "n_bond_permno_with_usable_target_ccm"
                ],
                "n_monthly_stock_permno": manifest["n_monthly_stock_permno"],
                "n_monthly_permno_in_ccm": manifest["n_monthly_permno_in_ccm"],
                "n_monthly_permno_missing_ccm": manifest["n_monthly_permno_missing_ccm"],
                "n_monthly_permno_with_usable_ccm": manifest[
                    "n_monthly_permno_with_usable_ccm"
                ],
                "n_monthly_permno_with_usable_target_ccm": manifest[
                    "n_monthly_permno_with_usable_target_ccm"
                ],
                "n_target_months": manifest["n_target_months"],
                "n_target_months_with_any_ccm": manifest["n_target_months_with_any_ccm"],
                "n_target_months_with_usable_ccm": manifest[
                    "n_target_months_with_usable_ccm"
                ],
                "n_multiple_gvkey_per_permno_cases": multiple_stats[
                    "n_multiple_gvkey_per_permno_cases"
                ],
                "n_multiple_permno_per_gvkey_cases": multiple_stats[
                    "n_multiple_permno_per_gvkey_cases"
                ],
                "validation_status": validation_status,
                "normalized_output_path": str(args.normalized_output) if structural_pass else "",
                "gvkey_upload_output_path": str(args.gvkey_upload_output) if structural_pass else "",
                "n_gvkey_upload": gvkey_upload_count,
            }
        ],
        [
            "ccm_input_path",
            "bond_crsp_link_input_path",
            "monthly_stock_input_path",
            "stock_header_input_path",
            "stock_events_names_input_path",
            "ccm_file_exists",
            "bond_crsp_link_file_exists",
            "monthly_stock_file_exists",
            "stock_header_file_exists",
            "stock_events_names_file_exists",
            "required_columns_present",
            "missing_required_column_groups",
            "optional_column_groups_present",
            "optional_column_groups_missing",
            "n_ccm_rows",
            "n_unique_gvkey",
            "n_unique_permno",
            "n_unique_permco",
            "first_linkdt",
            "last_finite_linkenddt",
            "n_missing_gvkey",
            "n_bad_gvkey",
            "n_bad_permno",
            "n_bad_permco",
            "n_bad_linkdt",
            "n_bad_linkenddt",
            "n_end_before_start",
            "n_missing_linktype",
            "n_missing_linkprim",
            "n_open_ended_links",
            "n_usable_link_rows",
            "n_usable_permno",
            "n_usable_gvkey",
            "n_rows_overlapping_target_period",
            "n_permno_overlapping_target_period",
            "n_gvkey_overlapping_target_period",
            "n_usable_rows_overlapping_target_period",
            "n_usable_permno_overlapping_target_period",
            "n_usable_gvkey_overlapping_target_period",
            "n_duplicate_gvkey_permno_window_groups",
            "n_duplicate_gvkey_permno_window_extra_rows",
            "n_rows_with_overlapping_permno_windows",
            "n_bond_crsp_link_permno",
            "n_bond_permno_in_ccm",
            "n_bond_permno_missing_ccm",
            "n_bond_permno_with_usable_ccm",
            "n_bond_permno_with_usable_target_ccm",
            "n_monthly_stock_permno",
            "n_monthly_permno_in_ccm",
            "n_monthly_permno_missing_ccm",
            "n_monthly_permno_with_usable_ccm",
            "n_monthly_permno_with_usable_target_ccm",
            "n_target_months",
            "n_target_months_with_any_ccm",
            "n_target_months_with_usable_ccm",
            "n_multiple_gvkey_per_permno_cases",
            "n_multiple_permno_per_gvkey_cases",
            "validation_status",
            "normalized_output_path",
            "gvkey_upload_output_path",
            "n_gvkey_upload",
        ],
    )

    write_query_report(
        con,
        args.output_dir / "ccm_link_history_row_validation.csv",
        """
        WITH duplicate_windows AS (
            SELECT gvkey, permno, linkdt, linkenddt_filled, COUNT(*) AS n_duplicate_window_rows
            FROM ccm_with_flags
            WHERE gvkey IS NOT NULL AND permno IS NOT NULL
            GROUP BY 1, 2, 3, 4
            HAVING COUNT(*) > 1
        ),
        overlap_counts AS (
            SELECT a.source_row_number, COUNT(*) AS n_overlapping_permno_windows
            FROM ccm_with_flags a
            JOIN ccm_with_flags b
                ON a.permno = b.permno
                AND a.source_row_number <> b.source_row_number
                AND a.linkdt <= b.linkenddt_filled
                AND b.linkdt <= a.linkenddt_filled
            WHERE a.permno IS NOT NULL
            GROUP BY a.source_row_number
        )
        SELECT
            c.source_row_number,
            c.raw_gvkey,
            c.gvkey,
            c.gvkey_numeric,
            c.raw_permno,
            c.permno,
            c.raw_permco,
            c.permco,
            c.liid,
            c.linktype,
            c.linkprim,
            c.raw_linkdt,
            c.linkdt,
            c.raw_linkenddt,
            c.linkenddt,
            c.linkenddt_open_ended_flag,
            c.linkenddt_filled,
            c.usable_linktype_flag,
            c.usable_linkprim_flag,
            c.usable_ccm_link_flag,
            c.overlaps_target_period_flag,
            c.company_name,
            c.ticker,
            c.company_cusip,
            c.cik,
            c.sic,
            c.naics,
            c.costat,
            c.gvkey IS NULL OR c.gvkey = '' AS missing_gvkey_flag,
            NOT c.gvkey_parseable_flag AS bad_gvkey_flag,
            c.permno IS NULL AS bad_permno_flag,
            NOT c.permco_parseable_flag AS bad_permco_flag,
            NOT c.linkdt_parseable_flag OR c.linkdt IS NULL AS bad_linkdt_flag,
            NOT c.linkenddt_parseable_or_open_flag AS bad_linkenddt_flag,
            c.linkdt IS NOT NULL
                AND c.linkenddt_filled IS NOT NULL
                AND c.linkenddt_filled < c.linkdt AS end_before_start_flag,
            c.linktype IS NULL OR c.linktype = '' AS missing_linktype_flag,
            c.linkprim IS NULL OR c.linkprim = '' AS missing_linkprim_flag,
            COALESCE(d.n_duplicate_window_rows, 0) AS n_duplicate_window_rows,
            COALESCE(o.n_overlapping_permno_windows, 0) AS n_overlapping_permno_windows,
            CONCAT_WS(
                '|',
                CASE WHEN c.gvkey IS NULL OR c.gvkey = '' THEN 'missing_gvkey' END,
                CASE WHEN NOT c.gvkey_parseable_flag THEN 'bad_gvkey' END,
                CASE WHEN c.permno IS NULL THEN 'bad_permno' END,
                CASE WHEN NOT c.permco_parseable_flag THEN 'bad_permco' END,
                CASE WHEN NOT c.linkdt_parseable_flag OR c.linkdt IS NULL THEN 'bad_linkdt' END,
                CASE WHEN NOT c.linkenddt_parseable_or_open_flag THEN 'bad_linkenddt' END,
                CASE WHEN c.linkdt IS NOT NULL AND c.linkenddt_filled IS NOT NULL AND c.linkenddt_filled < c.linkdt THEN 'end_before_start' END,
                CASE WHEN c.linktype IS NULL OR c.linktype = '' THEN 'missing_linktype' END,
                CASE WHEN c.linkprim IS NULL OR c.linkprim = '' THEN 'missing_linkprim' END,
                CASE WHEN COALESCE(d.n_duplicate_window_rows, 0) > 1 THEN 'duplicate_gvkey_permno_window' END,
                CASE WHEN COALESCE(o.n_overlapping_permno_windows, 0) > 0 THEN 'overlapping_permno_window' END,
                CASE WHEN NOT c.usable_ccm_link_flag THEN 'not_usable_linktype_linkprim' END
            ) AS warning_reason
        FROM ccm_with_flags c
        LEFT JOIN duplicate_windows d
            ON c.gvkey = d.gvkey
            AND c.permno = d.permno
            AND c.linkdt IS NOT DISTINCT FROM d.linkdt
            AND c.linkenddt_filled IS NOT DISTINCT FROM d.linkenddt_filled
        LEFT JOIN overlap_counts o ON c.source_row_number = o.source_row_number
        ORDER BY c.permno, c.gvkey, c.linkdt, c.linkenddt_filled, c.source_row_number
        """,
    )

    write_query_report(
        con,
        args.output_dir / "ccm_link_history_permno_coverage.csv",
        f"""
        WITH bond AS (
            SELECT
                permno,
                COUNT(*) AS n_bond_link_rows,
                MIN(first_link_month) AS first_bond_link_month,
                MAX(last_link_month) AS last_bond_link_month,
                COUNT(DISTINCT permco) AS n_bond_permco,
                COUNT(DISTINCT bond_cusip) AS n_bond_cusip
            FROM bond_crsp_link
            GROUP BY permno
        ),
        monthly AS (
            SELECT
                permno,
                COUNT(*) AS n_monthly_stock_rows,
                COUNT(DISTINCT year_month) AS n_monthly_stock_months,
                MIN(year_month) AS first_monthly_stock_month,
                MAX(year_month) AS last_monthly_stock_month,
                SUM(CASE WHEN year_month BETWEEN '{TARGET_START}' AND '{TARGET_END}' THEN 1 ELSE 0 END) AS n_target_monthly_stock_rows
            FROM monthly_stock
            GROUP BY permno
        ),
        header AS (
            SELECT permno, COUNT(*) AS n_header_rows
            FROM stock_header
            GROUP BY permno
        ),
        events AS (
            SELECT permno, COUNT(*) AS n_events_names_rows
            FROM stock_events_names
            GROUP BY permno
        ),
        ccm AS (
            SELECT
                permno,
                COUNT(*) AS n_ccm_rows,
                COUNT(DISTINCT gvkey) AS n_gvkey,
                COUNT(DISTINCT gvkey) FILTER (WHERE usable_ccm_link_flag) AS n_usable_gvkey,
                COUNT(DISTINCT gvkey) FILTER (WHERE usable_ccm_link_flag AND overlaps_target_period_flag) AS n_usable_target_gvkey,
                MIN(linkdt) AS first_ccm_linkdt,
                MAX(CASE WHEN linkenddt_open_ended_flag THEN NULL ELSE linkenddt END) AS last_finite_ccm_linkenddt,
                SUM(CASE WHEN usable_ccm_link_flag THEN 1 ELSE 0 END) AS n_usable_ccm_rows,
                SUM(CASE WHEN usable_ccm_link_flag AND overlaps_target_period_flag THEN 1 ELSE 0 END) AS n_usable_target_ccm_rows,
                string_agg(DISTINCT gvkey, '|') FILTER (WHERE gvkey IS NOT NULL) AS gvkeys,
                string_agg(DISTINCT gvkey, '|') FILTER (WHERE usable_ccm_link_flag) AS usable_gvkeys,
                string_agg(DISTINCT linktype, '|') FILTER (WHERE linktype IS NOT NULL) AS linktypes,
                string_agg(DISTINCT linkprim, '|') FILTER (WHERE linkprim IS NOT NULL) AS linkprims
            FROM ccm_with_flags
            GROUP BY permno
        ),
        permnos AS (
            SELECT permno FROM bond
            UNION SELECT permno FROM monthly
            UNION SELECT permno FROM header
            UNION SELECT permno FROM events
            UNION SELECT permno FROM ccm
        )
        SELECT
            p.permno,
            b.n_bond_link_rows,
            b.first_bond_link_month,
            b.last_bond_link_month,
            b.n_bond_permco,
            b.n_bond_cusip,
            m.n_monthly_stock_rows,
            m.n_monthly_stock_months,
            m.first_monthly_stock_month,
            m.last_monthly_stock_month,
            m.n_target_monthly_stock_rows,
            h.n_header_rows,
            e.n_events_names_rows,
            c.n_ccm_rows,
            c.n_gvkey,
            c.n_usable_gvkey,
            c.n_usable_target_gvkey,
            c.first_ccm_linkdt,
            c.last_finite_ccm_linkenddt,
            c.n_usable_ccm_rows,
            c.n_usable_target_ccm_rows,
            c.gvkeys,
            c.usable_gvkeys,
            c.linktypes,
            c.linkprims,
            b.permno IS NOT NULL AS in_bond_crsp_link_flag,
            m.permno IS NOT NULL AS in_monthly_stock_flag,
            h.permno IS NOT NULL AS in_stock_header_flag,
            e.permno IS NOT NULL AS in_events_names_flag,
            c.permno IS NOT NULL AS in_ccm_flag,
            COALESCE(c.n_usable_target_ccm_rows, 0) > 0 AS has_usable_target_ccm_flag
        FROM permnos p
        LEFT JOIN bond b ON p.permno = b.permno
        LEFT JOIN monthly m ON p.permno = m.permno
        LEFT JOIN header h ON p.permno = h.permno
        LEFT JOIN events e ON p.permno = e.permno
        LEFT JOIN ccm c ON p.permno = c.permno
        ORDER BY p.permno
        """,
    )

    write_query_report(
        con,
        args.output_dir / "ccm_link_history_date_window_validation.csv",
        """
        WITH duplicate_windows AS (
            SELECT
                gvkey,
                permno,
                linkdt,
                linkenddt_filled,
                COUNT(*) AS n_rows
            FROM ccm_with_flags
            WHERE gvkey IS NOT NULL AND permno IS NOT NULL
            GROUP BY 1, 2, 3, 4
            HAVING COUNT(*) > 1
        ),
        overlap_pairs AS (
            SELECT
                a.permno,
                a.gvkey AS gvkey_a,
                b.gvkey AS gvkey_b,
                a.source_row_number AS source_row_number_a,
                b.source_row_number AS source_row_number_b,
                a.linkdt AS linkdt_a,
                a.linkenddt AS linkenddt_a,
                a.linkenddt_filled AS linkenddt_filled_a,
                b.linkdt AS linkdt_b,
                b.linkenddt AS linkenddt_b,
                b.linkenddt_filled AS linkenddt_filled_b,
                a.usable_ccm_link_flag AS usable_link_a,
                b.usable_ccm_link_flag AS usable_link_b
            FROM ccm_with_flags a
            JOIN ccm_with_flags b
                ON a.permno = b.permno
                AND a.source_row_number < b.source_row_number
                AND a.linkdt <= b.linkenddt_filled
                AND b.linkdt <= a.linkenddt_filled
            WHERE a.permno IS NOT NULL
        )
        SELECT
            'duplicate_gvkey_permno_date_window' AS issue_type,
            gvkey,
            permno,
            linkdt,
            linkenddt_filled,
            n_rows,
            CAST(NULL AS VARCHAR) AS gvkey_a,
            CAST(NULL AS VARCHAR) AS gvkey_b,
            CAST(NULL AS BIGINT) AS source_row_number_a,
            CAST(NULL AS BIGINT) AS source_row_number_b,
            CAST(NULL AS DATE) AS linkdt_a,
            CAST(NULL AS DATE) AS linkenddt_filled_a,
            CAST(NULL AS DATE) AS linkdt_b,
            CAST(NULL AS DATE) AS linkenddt_filled_b,
            CAST(NULL AS BOOLEAN) AS both_usable_links
        FROM duplicate_windows
        UNION ALL
        SELECT
            'overlapping_permno_date_window',
            CAST(NULL AS VARCHAR),
            permno,
            CAST(NULL AS DATE),
            CAST(NULL AS DATE),
            2 AS n_rows,
            gvkey_a,
            gvkey_b,
            source_row_number_a,
            source_row_number_b,
            linkdt_a,
            linkenddt_filled_a,
            linkdt_b,
            linkenddt_filled_b,
            usable_link_a AND usable_link_b AS both_usable_links
        FROM overlap_pairs
        ORDER BY issue_type, permno, linkdt, source_row_number_a
        """,
    )

    write_query_report(
        con,
        args.output_dir / "ccm_link_history_linktype_linkprim_summary.csv",
        f"""
        SELECT
            linktype,
            linkprim,
            usable_linktype_flag,
            usable_linkprim_flag,
            usable_ccm_link_flag,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT permno) AS n_permno,
            COUNT(DISTINCT gvkey) AS n_gvkey,
            SUM(CASE WHEN overlaps_target_period_flag THEN 1 ELSE 0 END) AS n_rows_overlapping_target_period,
            COUNT(DISTINCT permno) FILTER (WHERE overlaps_target_period_flag) AS n_permno_overlapping_target_period,
            COUNT(DISTINCT gvkey) FILTER (WHERE overlaps_target_period_flag) AS n_gvkey_overlapping_target_period,
            SUM(CASE WHEN linkenddt_open_ended_flag THEN 1 ELSE 0 END) AS n_open_ended_links,
            MIN(linkdt) AS first_linkdt,
            MAX(CASE WHEN linkenddt_open_ended_flag THEN NULL ELSE linkenddt END) AS last_finite_linkenddt
        FROM ccm_with_flags
        GROUP BY 1, 2, 3, 4, 5
        ORDER BY usable_ccm_link_flag DESC, linktype, linkprim
        """,
    )

    write_query_report(
        con,
        args.output_dir / "ccm_link_history_multiple_link_cases.csv",
        """
        WITH target_usable AS (
            SELECT *
            FROM ccm_with_flags
            WHERE usable_ccm_link_flag
              AND overlaps_target_period_flag
        ),
        gvkeys_per_permno AS (
            SELECT
                'multiple_gvkey_per_permno' AS case_type,
                CAST(permno AS VARCHAR) AS primary_identifier,
                COUNT(DISTINCT gvkey) AS n_distinct_links,
                string_agg(DISTINCT gvkey, '|') AS linked_identifiers,
                MIN(linkdt) AS first_linkdt,
                MAX(CASE WHEN linkenddt_open_ended_flag THEN NULL ELSE linkenddt END) AS last_finite_linkenddt,
                COUNT(*) AS n_link_rows
            FROM target_usable
            WHERE permno IS NOT NULL AND gvkey IS NOT NULL
            GROUP BY permno
            HAVING COUNT(DISTINCT gvkey) > 1
        ),
        permnos_per_gvkey AS (
            SELECT
                'multiple_permno_per_gvkey' AS case_type,
                gvkey AS primary_identifier,
                COUNT(DISTINCT permno) AS n_distinct_links,
                string_agg(DISTINCT CAST(permno AS VARCHAR), '|') AS linked_identifiers,
                MIN(linkdt) AS first_linkdt,
                MAX(CASE WHEN linkenddt_open_ended_flag THEN NULL ELSE linkenddt END) AS last_finite_linkenddt,
                COUNT(*) AS n_link_rows
            FROM target_usable
            WHERE permno IS NOT NULL AND gvkey IS NOT NULL
            GROUP BY gvkey
            HAVING COUNT(DISTINCT permno) > 1
        )
        SELECT *
        FROM gvkeys_per_permno
        UNION ALL
        SELECT *
        FROM permnos_per_gvkey
        ORDER BY case_type, n_distinct_links DESC, primary_identifier
        """,
    )

    summary_text = f"""CCM link-history input validation summary

Validation status: {validation_status}

Inputs:
- CCM link history: {args.input}
- Bond CRSP Link normalized: {args.bond_crsp_link}
- CRSP monthly stock validated: {args.monthly_stock}
- CRSP stock header validated: {args.stock_header}
- CRSP events/names validated: {args.stock_events_names}

Normalized output:
- {args.normalized_output if structural_pass else 'not written'}

Compustat GVKEY upload:
- {args.gvkey_upload_output if structural_pass else 'not written'}
- GVKEYs in upload: {gvkey_upload_count:,}

Required column groups present: {not missing_required_groups}
Optional column groups present: {', '.join(optional_present)}

Core counts:
- CCM rows: {to_int(manifest['n_ccm_rows']):,}
- unique GVKEYs: {to_int(manifest['n_unique_gvkey']):,}
- unique PERMNOs: {to_int(manifest['n_unique_permno']):,}
- unique PERMCOs: {to_int(manifest['n_unique_permco']):,}
- usable link rows, LC/LU/LS and P/C: {to_int(manifest['n_usable_link_rows']):,}
- usable PERMNOs: {to_int(manifest['n_usable_permno']):,}
- usable GVKEYs: {to_int(manifest['n_usable_gvkey']):,}
- usable target-period PERMNOs: {to_int(manifest['n_usable_permno_overlapping_target_period']):,}
- usable target-period GVKEYs: {to_int(manifest['n_usable_gvkey_overlapping_target_period']):,}

Validation checks:
- missing GVKEY rows: {to_int(manifest['n_missing_gvkey']):,}
- bad GVKEY rows: {to_int(manifest['n_bad_gvkey']):,}
- bad PERMNO rows: {to_int(manifest['n_bad_permno']):,}
- bad PERMCO rows: {to_int(manifest['n_bad_permco']):,}
- bad linkdt rows: {to_int(manifest['n_bad_linkdt']):,}
- bad linkenddt rows: {to_int(manifest['n_bad_linkenddt']):,}
- end-before-start rows: {to_int(manifest['n_end_before_start']):,}
- missing linktype rows: {to_int(manifest['n_missing_linktype']):,}
- missing linkprim rows: {to_int(manifest['n_missing_linkprim']):,}
- open-ended links: {to_int(manifest['n_open_ended_links']):,}
- duplicate GVKEY/PERMNO/window groups: {to_int(manifest['n_duplicate_gvkey_permno_window_groups']):,}
- duplicate GVKEY/PERMNO/window extra rows: {to_int(manifest['n_duplicate_gvkey_permno_window_extra_rows']):,}
- rows with overlapping PERMNO windows: {to_int(manifest['n_rows_with_overlapping_permno_windows']):,}

Coverage:
- Bond CRSP Link PERMNOs in CCM: {to_int(manifest['n_bond_permno_in_ccm']):,} / {to_int(manifest['n_bond_crsp_link_permno']):,}
- Bond CRSP Link PERMNOs with usable target CCM: {to_int(manifest['n_bond_permno_with_usable_target_ccm']):,}
- monthly stock PERMNOs in CCM: {to_int(manifest['n_monthly_permno_in_ccm']):,} / {to_int(manifest['n_monthly_stock_permno']):,}
- monthly stock PERMNOs with usable target CCM: {to_int(manifest['n_monthly_permno_with_usable_target_ccm']):,}
- target months with any CCM link: {to_int(manifest['n_target_months_with_any_ccm']):,} / {to_int(manifest['n_target_months']):,}
- target months with usable CCM link: {to_int(manifest['n_target_months_with_usable_ccm']):,} / {to_int(manifest['n_target_months']):,}

Multiple-link cases, usable target links:
- PERMNOs with multiple GVKEYs: {to_int(multiple_stats['n_multiple_gvkey_per_permno_cases']):,}
- GVKEYs with multiple PERMNOs: {to_int(multiple_stats['n_multiple_permno_per_gvkey_cases']):,}

Notes:
- Open-ended LINKENDDT values are normalized with linkenddt_filled = {OPEN_END_DATE}; raw LINKENDDT is preserved.
- Duplicate windows, overlapping windows, and multiple-link cases are reported, not resolved.
- This script does not link CCM to TRACE returns.
"""
    write_text(args.output_dir / "ccm_link_history_validation_summary.txt", summary_text)

    print("\nCCM link-history input validation complete.")
    print(f"Validation status: {validation_status}")
    print(f"CCM rows: {to_int(manifest['n_ccm_rows']):,}")
    print(f"Unique GVKEYs: {to_int(manifest['n_unique_gvkey']):,}")
    print(f"Unique PERMNOs: {to_int(manifest['n_unique_permno']):,}")
    print(
        "Usable target-period PERMNOs/GVKEYs: "
        f"{to_int(manifest['n_usable_permno_overlapping_target_period']):,} / "
        f"{to_int(manifest['n_usable_gvkey_overlapping_target_period']):,}"
    )
    print(
        "Bond CRSP Link PERMNOs in CCM/missing: "
        f"{to_int(manifest['n_bond_permno_in_ccm']):,} / "
        f"{to_int(manifest['n_bond_permno_missing_ccm']):,}"
    )
    print(
        "Monthly Stock PERMNOs in CCM/missing: "
        f"{to_int(manifest['n_monthly_permno_in_ccm']):,} / "
        f"{to_int(manifest['n_monthly_permno_missing_ccm']):,}"
    )
    print(
        "Duplicate window groups / overlapping-window rows: "
        f"{to_int(manifest['n_duplicate_gvkey_permno_window_groups']):,} / "
        f"{to_int(manifest['n_rows_with_overlapping_permno_windows']):,}"
    )
    print(
        "Multiple GVKEY-per-PERMNO / PERMNO-per-GVKEY cases: "
        f"{to_int(multiple_stats['n_multiple_gvkey_per_permno_cases']):,} / "
        f"{to_int(multiple_stats['n_multiple_permno_per_gvkey_cases']):,}"
    )
    print(f"Normalized output: {args.normalized_output if structural_pass else 'not written'}")
    print(f"GVKEY upload: {args.gvkey_upload_output if structural_pass else 'not written'}")
    print(f"Reports: {args.output_dir}")


if __name__ == "__main__":
    main()
