#!/usr/bin/env python3
"""Validate and normalize CRSP Stock Header Information input.

This script validates only the CRSP Stock Header Information file and writes
audit reports plus a normalized input file when structural validation passes.
It does not link CRSP stock data to TRACE returns, create a final panel, drop
production rows, construct scaled returns, cap, or winsorize returns.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import duckdb


REQUIRED_COLUMNS = ["PERMNO", "PERMCO"]
OPTIONAL_COLUMN_GROUPS = {
    "header_cusip": ["CUSIP", "HCUSIP"],
    "ticker": ["HTICK", "TICKER"],
    "trading_symbol": ["HTSYMBOL", "TSYMBOL"],
    "company_name": ["HCOMNAM", "COMNAM"],
    "share_code": ["HSHRCD", "SHRCD"],
    "exchange_code": ["HEXCD", "EXCHCD"],
    "primary_exchange": ["HPRIMEXC", "PRIMEXCH"],
    "sic": ["HSICCD", "SICCD"],
    "naics": ["HNAICS", "NAICS"],
    "date_ranges": ["BEGDAT", "ENDDAT", "BEGPRC", "ENDPRC", "BEGRET", "ENDRET"],
}
DATE_COLUMNS = ["BEGDAT", "ENDDAT", "BEGPRC", "ENDPRC", "BEGRET", "ENDRET", "BEGVOL", "ENDVOL"]
TARGET_START = "2003-08"
TARGET_END = "2020-09"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate CRSP Stock Header input.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/inputs/crsp_stock/crsp_stock_header_info.csv"),
    )
    parser.add_argument(
        "--bond-crsp-link",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/firm_linkage/"
            "bond_crsp_link_target_baseline_normalized.csv"
        ),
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
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/crsp_stock_header_validation"),
    )
    parser.add_argument(
        "--normalized-output",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/"
            "crsp_stock_header_validated.csv"
        ),
    )
    parser.add_argument("--duckdb-memory-limit", default="8GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_crsp_stock_header_validation_duckdb"),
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


def date_parse_flag_expr(columns: dict[str, str], candidates: list[str]) -> str:
    column = find_column(columns, candidates)
    if column is None:
        return "CAST(NULL AS BOOLEAN)"
    raw_expr = raw_text_expr(columns, candidates)
    return f"({raw_expr} IS NULL OR TRY_CAST({raw_expr} AS DATE) IS NOT NULL)"


def resolve_existing_path(path: Path, filename: str) -> Path:
    if path.exists():
        return path
    matches = sorted(Path(".").rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Input not found: {path}")
    return matches[0]


def create_views(
    con: duckdb.DuckDBPyConnection,
    input_path: Path,
    bond_crsp_link_path: Path,
    monthly_stock_path: Path,
    columns: dict[str, str],
) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW raw_header AS
        SELECT
            row_number() OVER () AS source_row_number,
            *
        FROM read_csv_auto({qstr(input_path)}, all_varchar=true)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW normalized_header AS
        SELECT
            source_row_number,
            {int_expr(columns, ['PERMNO'])} AS permno,
            {int_expr(columns, ['PERMCO'])} AS permco,
            {int_expr(columns, ['COMPNO'])} AS compno,
            {int_expr(columns, ['ISSUNO'])} AS issuno,
            {int_expr(columns, ['HSHRCD', 'SHRCD'])} AS header_share_code,
            {int_expr(columns, ['DLSTCD'])} AS delist_code,
            {upper_text_expr(columns, ['HTICK', 'TICKER'])} AS header_ticker,
            {raw_text_expr(columns, ['HCOMNAM', 'COMNAM'])} AS header_company_name,
            {upper_text_expr(columns, ['HTSYMBOL', 'TSYMBOL'])} AS header_trading_symbol,
            {int_expr(columns, ['HNAICS', 'NAICS'])} AS header_naics,
            {raw_text_expr(columns, ['HPRIMEXC', 'PRIMEXCH'])} AS header_primary_exchange,
            {raw_text_expr(columns, ['HTRDSTAT', 'TRDSTAT'])} AS header_trading_status,
            {raw_text_expr(columns, ['HSECSTAT', 'SECSTAT'])} AS header_security_status,
            {upper_text_expr(columns, ['CUSIP', 'HCUSIP'])} AS header_cusip,
            {int_expr(columns, ['HEXCD', 'EXCHCD'])} AS header_exchange_code,
            {int_expr(columns, ['HSICCD', 'SICCD'])} AS header_sic_code,
            {date_expr(columns, ['BEGDAT'])} AS begdat,
            {date_expr(columns, ['ENDDAT'])} AS enddat,
            {date_expr(columns, ['BEGPRC'])} AS begprc,
            {date_expr(columns, ['ENDPRC'])} AS endprc,
            {date_expr(columns, ['BEGRET'])} AS begret,
            {date_expr(columns, ['ENDRET'])} AS endret,
            {date_expr(columns, ['BEGVOL'])} AS begvol,
            {date_expr(columns, ['ENDVOL'])} AS endvol,
            {date_parse_flag_expr(columns, ['BEGDAT'])} AS begdat_parseable_flag,
            {date_parse_flag_expr(columns, ['ENDDAT'])} AS enddat_parseable_flag,
            {date_parse_flag_expr(columns, ['BEGPRC'])} AS begprc_parseable_flag,
            {date_parse_flag_expr(columns, ['ENDPRC'])} AS endprc_parseable_flag,
            {date_parse_flag_expr(columns, ['BEGRET'])} AS begret_parseable_flag,
            {date_parse_flag_expr(columns, ['ENDRET'])} AS endret_parseable_flag,
            {date_parse_flag_expr(columns, ['BEGVOL'])} AS begvol_parseable_flag,
            {date_parse_flag_expr(columns, ['ENDVOL'])} AS endvol_parseable_flag,
            {raw_text_expr(columns, ['PERMNO'])} AS raw_permno,
            {raw_text_expr(columns, ['PERMCO'])} AS raw_permco
        FROM raw_header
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
        SELECT
            TRY_CAST(permno AS BIGINT) AS permno,
            TRY_CAST(permco AS BIGINT) AS permco,
            year_month,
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


def write_normalized_output(con: duckdb.DuckDBPyConnection, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"""
        COPY (
            SELECT
                permno,
                permco,
                compno,
                issuno,
                header_cusip,
                header_ticker,
                header_trading_symbol,
                header_company_name,
                header_share_code,
                header_exchange_code,
                header_sic_code,
                header_naics,
                header_primary_exchange,
                header_trading_status,
                header_security_status,
                delist_code,
                begdat,
                enddat,
                begprc,
                endprc,
                begret,
                endret,
                begvol,
                endvol,
                source_row_number
            FROM normalized_header
            ORDER BY permno, permco, header_cusip, source_row_number
        ) TO {qstr(path)} (HEADER, DELIMITER ',')
        """
    )
    print(f"Wrote {path}")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.input.exists():
        raise FileNotFoundError(f"CRSP Stock Header input not found: {args.input}")
    args.bond_crsp_link = resolve_existing_path(
        args.bond_crsp_link, "bond_crsp_link_target_baseline_normalized.csv"
    )
    if not args.monthly_stock.exists():
        raise FileNotFoundError(f"CRSP monthly stock normalized input not found: {args.monthly_stock}")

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
    date_columns_present = [
        column for column in DATE_COLUMNS if find_column(columns, [column]) is not None
    ]

    con = duckdb.connect()
    configure_duckdb(con, args)
    create_views(con, args.input, args.bond_crsp_link, args.monthly_stock, columns)

    manifest = fetch_one(
        con,
        """
        WITH stats AS (
            SELECT
                COUNT(*) AS n_header_rows,
                COUNT(DISTINCT permno) AS n_unique_header_permno,
                COUNT(DISTINCT permco) AS n_unique_header_permco,
                SUM(CASE WHEN permno IS NULL THEN 1 ELSE 0 END) AS n_bad_permno,
                SUM(CASE WHEN permco IS NULL THEN 1 ELSE 0 END) AS n_bad_permco,
                SUM(CASE WHEN header_cusip IS NOT NULL AND header_cusip <> '' THEN 1 ELSE 0 END) AS n_rows_with_header_cusip,
                SUM(CASE WHEN header_ticker IS NOT NULL AND header_ticker <> '' THEN 1 ELSE 0 END) AS n_rows_with_ticker,
                SUM(CASE WHEN header_company_name IS NOT NULL AND header_company_name <> '' THEN 1 ELSE 0 END) AS n_rows_with_company_name,
                SUM(CASE WHEN header_share_code IS NOT NULL THEN 1 ELSE 0 END) AS n_rows_with_share_code,
                SUM(CASE WHEN header_exchange_code IS NOT NULL THEN 1 ELSE 0 END) AS n_rows_with_exchange_code,
                SUM(CASE WHEN header_sic_code IS NOT NULL THEN 1 ELSE 0 END) AS n_rows_with_sic,
                MIN(begdat) AS min_begdat,
                MAX(enddat) AS max_enddat,
                SUM(
                    CASE WHEN
                        COALESCE(begdat_parseable_flag, TRUE)
                        AND COALESCE(enddat_parseable_flag, TRUE)
                        AND COALESCE(begprc_parseable_flag, TRUE)
                        AND COALESCE(endprc_parseable_flag, TRUE)
                        AND COALESCE(begret_parseable_flag, TRUE)
                        AND COALESCE(endret_parseable_flag, TRUE)
                        AND COALESCE(begvol_parseable_flag, TRUE)
                        AND COALESCE(endvol_parseable_flag, TRUE)
                    THEN 0 ELSE 1 END
                ) AS n_rows_with_bad_date_ranges
            FROM normalized_header
        ),
        dup AS (
            SELECT
                COUNT(*) AS n_duplicate_permno_groups,
                COALESCE(SUM(n_rows - 1), 0)::BIGINT AS n_duplicate_permno_extra_rows
            FROM (
                SELECT permno, COUNT(*) AS n_rows
                FROM normalized_header
                WHERE permno IS NOT NULL
                GROUP BY 1
                HAVING COUNT(*) > 1
            )
        ),
        link_permnos AS (
            SELECT COUNT(DISTINCT permno) AS n_link_permno FROM bond_crsp_link
        ),
        link_header AS (
            SELECT
                COUNT(DISTINCT l.permno) FILTER (WHERE h.permno IS NOT NULL) AS n_link_permno_in_header,
                COUNT(DISTINCT l.permno) FILTER (WHERE h.permno IS NULL) AS n_link_permno_missing_header
            FROM (SELECT DISTINCT permno FROM bond_crsp_link) l
            LEFT JOIN normalized_header h ON l.permno = h.permno
        ),
        monthly_permnos AS (
            SELECT COUNT(DISTINCT permno) AS n_monthly_stock_permno FROM monthly_stock
        ),
        monthly_header AS (
            SELECT
                COUNT(DISTINCT m.permno) FILTER (WHERE h.permno IS NOT NULL) AS n_monthly_permno_in_header,
                COUNT(DISTINCT m.permno) FILTER (WHERE h.permno IS NULL) AS n_monthly_permno_missing_header
            FROM (SELECT DISTINCT permno FROM monthly_stock) m
            LEFT JOIN normalized_header h ON m.permno = h.permno
        ),
        link_monthly_header AS (
            SELECT
                COUNT(DISTINCT l.permno) FILTER (WHERE h.permno IS NOT NULL AND m.permno IS NOT NULL) AS n_link_permno_in_both_header_and_monthly,
                COUNT(DISTINCT l.permno) FILTER (WHERE h.permno IS NULL OR m.permno IS NULL) AS n_link_permno_missing_header_or_monthly
            FROM (SELECT DISTINCT permno FROM bond_crsp_link) l
            LEFT JOIN normalized_header h ON l.permno = h.permno
            LEFT JOIN monthly_stock m ON l.permno = m.permno
        )
        SELECT *
        FROM stats, dup, link_permnos, link_header, monthly_permnos, monthly_header, link_monthly_header
        """
    )

    mismatch_stats = fetch_one(
        con,
        """
        WITH header_by_permno AS (
            SELECT
                permno,
                COUNT(DISTINCT permco) AS n_header_permco,
                COUNT(DISTINCT header_cusip) FILTER (WHERE header_cusip IS NOT NULL AND header_cusip <> '') AS n_header_cusip,
                string_agg(DISTINCT CAST(permco AS VARCHAR), '|') FILTER (WHERE permco IS NOT NULL) AS header_permcos,
                string_agg(DISTINCT header_cusip, '|') FILTER (WHERE header_cusip IS NOT NULL AND header_cusip <> '') AS header_cusips
            FROM normalized_header
            GROUP BY permno
        ),
        monthly_by_permno AS (
            SELECT
                permno,
                COUNT(DISTINCT permco) AS n_monthly_permco,
                COUNT(DISTINCT monthly_cusip) FILTER (WHERE monthly_cusip IS NOT NULL AND monthly_cusip <> '') AS n_monthly_cusip,
                COUNT(DISTINCT monthly_ncusip) FILTER (WHERE monthly_ncusip IS NOT NULL AND monthly_ncusip <> '') AS n_monthly_ncusip,
                string_agg(DISTINCT CAST(permco AS VARCHAR), '|') FILTER (WHERE permco IS NOT NULL) AS monthly_permcos,
                string_agg(DISTINCT monthly_cusip, '|') FILTER (WHERE monthly_cusip IS NOT NULL AND monthly_cusip <> '') AS monthly_cusips,
                string_agg(DISTINCT monthly_ncusip, '|') FILTER (WHERE monthly_ncusip IS NOT NULL AND monthly_ncusip <> '') AS monthly_ncusips
            FROM monthly_stock
            GROUP BY permno
        ),
        comparison AS (
            SELECT
                COALESCE(h.permno, m.permno) AS permno,
                h.header_permcos,
                m.monthly_permcos,
                h.header_cusips,
                m.monthly_cusips,
                m.monthly_ncusips,
                h.permno IS NOT NULL AS in_header,
                m.permno IS NOT NULL AS in_monthly,
                h.header_permcos IS NOT NULL
                    AND m.monthly_permcos IS NOT NULL
                    AND h.header_permcos <> m.monthly_permcos AS permco_mismatch_flag,
                h.header_cusips IS NOT NULL
                    AND m.monthly_cusips IS NOT NULL
                    AND POSITION(h.header_cusips IN m.monthly_cusips) = 0
                    AND COALESCE(POSITION(h.header_cusips IN m.monthly_ncusips), 0) = 0 AS cusip_mismatch_flag
            FROM header_by_permno h
            FULL OUTER JOIN monthly_by_permno m ON h.permno = m.permno
        )
        SELECT
            SUM(CASE WHEN in_header AND in_monthly THEN 1 ELSE 0 END) AS n_permno_in_both_header_and_monthly,
            SUM(CASE WHEN in_header AND NOT in_monthly THEN 1 ELSE 0 END) AS n_permno_header_not_monthly,
            SUM(CASE WHEN in_monthly AND NOT in_header THEN 1 ELSE 0 END) AS n_permno_monthly_not_header,
            SUM(CASE WHEN permco_mismatch_flag THEN 1 ELSE 0 END) AS n_permco_mismatch_permno,
            SUM(CASE WHEN cusip_mismatch_flag THEN 1 ELSE 0 END) AS n_cusip_mismatch_permno
        FROM comparison
        """
    )

    structural_pass = (
        not missing_required
        and to_int(manifest["n_bad_permno"]) == 0
        and to_int(manifest["n_bad_permco"]) == 0
        and to_int(manifest["n_rows_with_bad_date_ranges"]) == 0
    )
    validation_status = "PASS" if structural_pass else "FAIL"
    if structural_pass:
        write_normalized_output(con, args.normalized_output)

    write_dict_report(
        args.output_dir / "crsp_stock_header_input_manifest.csv",
        [
            {
                "header_input_path": str(args.input),
                "bond_crsp_link_input_path": str(args.bond_crsp_link),
                "monthly_stock_input_path": str(args.monthly_stock),
                "header_file_exists": args.input.exists(),
                "bond_crsp_link_file_exists": args.bond_crsp_link.exists(),
                "monthly_stock_file_exists": args.monthly_stock.exists(),
                "required_columns_present": not missing_required,
                "missing_required_columns": "|".join(missing_required),
                "optional_column_groups_present": "|".join(optional_present),
                "optional_column_groups_missing": "|".join(optional_missing),
                "date_columns_present": "|".join(date_columns_present),
                "n_header_rows": manifest["n_header_rows"],
                "n_unique_header_permno": manifest["n_unique_header_permno"],
                "n_unique_header_permco": manifest["n_unique_header_permco"],
                "n_bad_permno": manifest["n_bad_permno"],
                "n_bad_permco": manifest["n_bad_permco"],
                "n_rows_with_bad_date_ranges": manifest["n_rows_with_bad_date_ranges"],
                "n_duplicate_permno_groups": manifest["n_duplicate_permno_groups"],
                "n_duplicate_permno_extra_rows": manifest["n_duplicate_permno_extra_rows"],
                "n_rows_with_header_cusip": manifest["n_rows_with_header_cusip"],
                "n_rows_with_ticker": manifest["n_rows_with_ticker"],
                "n_rows_with_company_name": manifest["n_rows_with_company_name"],
                "n_rows_with_share_code": manifest["n_rows_with_share_code"],
                "n_rows_with_exchange_code": manifest["n_rows_with_exchange_code"],
                "n_rows_with_sic": manifest["n_rows_with_sic"],
                "min_begdat": manifest["min_begdat"],
                "max_enddat": manifest["max_enddat"],
                "n_link_permno": manifest["n_link_permno"],
                "n_link_permno_in_header": manifest["n_link_permno_in_header"],
                "n_link_permno_missing_header": manifest["n_link_permno_missing_header"],
                "n_monthly_stock_permno": manifest["n_monthly_stock_permno"],
                "n_monthly_permno_in_header": manifest["n_monthly_permno_in_header"],
                "n_monthly_permno_missing_header": manifest["n_monthly_permno_missing_header"],
                "n_link_permno_in_both_header_and_monthly": manifest[
                    "n_link_permno_in_both_header_and_monthly"
                ],
                "n_link_permno_missing_header_or_monthly": manifest[
                    "n_link_permno_missing_header_or_monthly"
                ],
                "n_permno_in_both_header_and_monthly": mismatch_stats[
                    "n_permno_in_both_header_and_monthly"
                ],
                "n_permco_mismatch_permno": mismatch_stats["n_permco_mismatch_permno"],
                "n_cusip_mismatch_permno": mismatch_stats["n_cusip_mismatch_permno"],
                "validation_status": validation_status,
                "normalized_output_path": str(args.normalized_output) if structural_pass else "",
            }
        ],
        [
            "header_input_path",
            "bond_crsp_link_input_path",
            "monthly_stock_input_path",
            "header_file_exists",
            "bond_crsp_link_file_exists",
            "monthly_stock_file_exists",
            "required_columns_present",
            "missing_required_columns",
            "optional_column_groups_present",
            "optional_column_groups_missing",
            "date_columns_present",
            "n_header_rows",
            "n_unique_header_permno",
            "n_unique_header_permco",
            "n_bad_permno",
            "n_bad_permco",
            "n_rows_with_bad_date_ranges",
            "n_duplicate_permno_groups",
            "n_duplicate_permno_extra_rows",
            "n_rows_with_header_cusip",
            "n_rows_with_ticker",
            "n_rows_with_company_name",
            "n_rows_with_share_code",
            "n_rows_with_exchange_code",
            "n_rows_with_sic",
            "min_begdat",
            "max_enddat",
            "n_link_permno",
            "n_link_permno_in_header",
            "n_link_permno_missing_header",
            "n_monthly_stock_permno",
            "n_monthly_permno_in_header",
            "n_monthly_permno_missing_header",
            "n_link_permno_in_both_header_and_monthly",
            "n_link_permno_missing_header_or_monthly",
            "n_permno_in_both_header_and_monthly",
            "n_permco_mismatch_permno",
            "n_cusip_mismatch_permno",
            "validation_status",
            "normalized_output_path",
        ],
    )

    write_query_report(
        con,
        args.output_dir / "crsp_stock_header_row_validation.csv",
        """
        WITH duplicate_permnos AS (
            SELECT permno
            FROM normalized_header
            WHERE permno IS NOT NULL
            GROUP BY permno
            HAVING COUNT(*) > 1
        )
        SELECT
            h.source_row_number,
            h.raw_permno,
            h.raw_permco,
            h.permno,
            h.permco,
            h.header_cusip,
            h.header_ticker,
            h.header_trading_symbol,
            h.header_company_name,
            h.header_share_code,
            h.header_exchange_code,
            h.header_sic_code,
            h.begdat,
            h.enddat,
            h.begprc,
            h.endprc,
            h.begret,
            h.endret,
            h.begvol,
            h.endvol,
            h.permno IS NULL AS bad_permno_flag,
            h.permco IS NULL AS bad_permco_flag,
            d.permno IS NOT NULL AS duplicate_permno_flag,
            h.header_cusip IS NOT NULL AND h.header_cusip <> '' AS has_header_cusip,
            h.header_ticker IS NOT NULL AND h.header_ticker <> '' AS has_ticker,
            h.header_company_name IS NOT NULL AND h.header_company_name <> '' AS has_company_name,
            NOT (
                COALESCE(h.begdat_parseable_flag, TRUE)
                AND COALESCE(h.enddat_parseable_flag, TRUE)
                AND COALESCE(h.begprc_parseable_flag, TRUE)
                AND COALESCE(h.endprc_parseable_flag, TRUE)
                AND COALESCE(h.begret_parseable_flag, TRUE)
                AND COALESCE(h.endret_parseable_flag, TRUE)
                AND COALESCE(h.begvol_parseable_flag, TRUE)
                AND COALESCE(h.endvol_parseable_flag, TRUE)
            ) AS bad_date_range_flag,
            CONCAT_WS(
                '|',
                CASE WHEN h.permno IS NULL THEN 'bad_permno' END,
                CASE WHEN h.permco IS NULL THEN 'bad_permco' END,
                CASE WHEN d.permno IS NOT NULL THEN 'duplicate_permno' END,
                CASE WHEN h.header_cusip IS NULL OR h.header_cusip = '' THEN 'missing_header_cusip' END,
                CASE WHEN h.header_ticker IS NULL OR h.header_ticker = '' THEN 'missing_ticker' END,
                CASE WHEN h.header_company_name IS NULL OR h.header_company_name = '' THEN 'missing_company_name' END
            ) AS warning_reason
        FROM normalized_header h
        LEFT JOIN duplicate_permnos d ON h.permno = d.permno
        ORDER BY h.permno, h.source_row_number
        """,
    )

    write_query_report(
        con,
        args.output_dir / "crsp_stock_header_permno_coverage.csv",
        f"""
        WITH link_by_permno AS (
            SELECT
                permno,
                COUNT(*) AS n_link_rows,
                MIN(first_link_month) AS first_link_month,
                MAX(last_link_month) AS last_link_month,
                COUNT(DISTINCT permco) AS n_link_permco,
                string_agg(DISTINCT CAST(permco AS VARCHAR), '|') FILTER (WHERE permco IS NOT NULL) AS link_permcos,
                COUNT(DISTINCT bond_cusip) AS n_bond_cusip
            FROM bond_crsp_link
            GROUP BY permno
        ),
        header_by_permno AS (
            SELECT
                permno,
                COUNT(*) AS n_header_rows,
                COUNT(DISTINCT permco) AS n_header_permco,
                string_agg(DISTINCT CAST(permco AS VARCHAR), '|') FILTER (WHERE permco IS NOT NULL) AS header_permcos,
                string_agg(DISTINCT header_cusip, '|') FILTER (WHERE header_cusip IS NOT NULL AND header_cusip <> '') AS header_cusips,
                string_agg(DISTINCT header_ticker, '|') FILTER (WHERE header_ticker IS NOT NULL AND header_ticker <> '') AS header_tickers,
                string_agg(DISTINCT header_company_name, '|') FILTER (WHERE header_company_name IS NOT NULL AND header_company_name <> '') AS header_company_names,
                MIN(begdat) AS first_header_begdat,
                MAX(enddat) AS last_header_enddat
            FROM normalized_header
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
                COUNT(DISTINCT permco) AS n_monthly_permco,
                string_agg(DISTINCT CAST(permco AS VARCHAR), '|') FILTER (WHERE permco IS NOT NULL) AS monthly_permcos,
                string_agg(DISTINCT monthly_cusip, '|') FILTER (WHERE monthly_cusip IS NOT NULL AND monthly_cusip <> '') AS monthly_cusips,
                string_agg(DISTINCT monthly_ncusip, '|') FILTER (WHERE monthly_ncusip IS NOT NULL AND monthly_ncusip <> '') AS monthly_ncusips
            FROM monthly_stock
            GROUP BY permno
        )
        SELECT
            l.permno,
            l.n_link_rows,
            l.first_link_month,
            l.last_link_month,
            l.link_permcos,
            l.n_bond_cusip,
            h.n_header_rows,
            h.header_permcos,
            h.header_cusips,
            h.header_tickers,
            h.header_company_names,
            h.first_header_begdat,
            h.last_header_enddat,
            m.n_monthly_stock_rows,
            m.n_monthly_stock_months,
            m.first_monthly_stock_month,
            m.last_monthly_stock_month,
            m.n_target_monthly_stock_rows,
            m.monthly_permcos,
            m.monthly_cusips,
            m.monthly_ncusips,
            h.permno IS NOT NULL AS in_header_flag,
            m.permno IS NOT NULL AS in_monthly_stock_flag,
            h.permno IS NOT NULL AND m.permno IS NOT NULL AS in_header_and_monthly_stock_flag
        FROM link_by_permno l
        LEFT JOIN header_by_permno h ON l.permno = h.permno
        LEFT JOIN monthly_by_permno m ON l.permno = m.permno
        ORDER BY l.permno
        """,
    )

    write_query_report(
        con,
        args.output_dir / "crsp_stock_header_identifier_comparison.csv",
        """
        WITH header_by_permno AS (
            SELECT
                permno,
                COUNT(*) AS n_header_rows,
                string_agg(DISTINCT CAST(permco AS VARCHAR), '|') FILTER (WHERE permco IS NOT NULL) AS header_permcos,
                string_agg(DISTINCT header_cusip, '|') FILTER (WHERE header_cusip IS NOT NULL AND header_cusip <> '') AS header_cusips,
                string_agg(DISTINCT header_ticker, '|') FILTER (WHERE header_ticker IS NOT NULL AND header_ticker <> '') AS header_tickers,
                string_agg(DISTINCT header_company_name, '|') FILTER (WHERE header_company_name IS NOT NULL AND header_company_name <> '') AS header_company_names,
                string_agg(DISTINCT CAST(header_share_code AS VARCHAR), '|') FILTER (WHERE header_share_code IS NOT NULL) AS header_share_codes,
                string_agg(DISTINCT CAST(header_exchange_code AS VARCHAR), '|') FILTER (WHERE header_exchange_code IS NOT NULL) AS header_exchange_codes,
                string_agg(DISTINCT CAST(header_sic_code AS VARCHAR), '|') FILTER (WHERE header_sic_code IS NOT NULL) AS header_sic_codes
            FROM normalized_header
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
                string_agg(DISTINCT monthly_company_name, '|') FILTER (WHERE monthly_company_name IS NOT NULL AND monthly_company_name <> '') AS monthly_company_names,
                string_agg(DISTINCT CAST(monthly_share_code AS VARCHAR), '|') FILTER (WHERE monthly_share_code IS NOT NULL) AS monthly_share_codes,
                string_agg(DISTINCT CAST(monthly_exchange_code AS VARCHAR), '|') FILTER (WHERE monthly_exchange_code IS NOT NULL) AS monthly_exchange_codes,
                string_agg(DISTINCT CAST(monthly_sic_code AS VARCHAR), '|') FILTER (WHERE monthly_sic_code IS NOT NULL) AS monthly_sic_codes
            FROM monthly_stock
            GROUP BY permno
        )
        SELECT
            COALESCE(h.permno, m.permno) AS permno,
            h.n_header_rows,
            m.n_monthly_rows,
            h.header_permcos,
            m.monthly_permcos,
            h.header_cusips,
            m.monthly_cusips,
            m.monthly_ncusips,
            h.header_tickers,
            m.monthly_tickers,
            h.header_company_names,
            m.monthly_company_names,
            h.header_share_codes,
            m.monthly_share_codes,
            h.header_exchange_codes,
            m.monthly_exchange_codes,
            h.header_sic_codes,
            m.monthly_sic_codes,
            h.permno IS NOT NULL AS in_header_flag,
            m.permno IS NOT NULL AS in_monthly_stock_flag,
            h.header_permcos IS NOT NULL
                AND m.monthly_permcos IS NOT NULL
                AND h.header_permcos <> m.monthly_permcos AS permco_mismatch_flag,
            h.header_cusips IS NOT NULL
                AND m.monthly_cusips IS NOT NULL
                AND POSITION(h.header_cusips IN m.monthly_cusips) = 0
                AND COALESCE(POSITION(h.header_cusips IN m.monthly_ncusips), 0) = 0 AS cusip_mismatch_flag,
            h.header_tickers IS NOT NULL
                AND m.monthly_tickers IS NOT NULL
                AND POSITION(h.header_tickers IN m.monthly_tickers) = 0 AS ticker_mismatch_flag,
            h.header_share_codes IS NOT NULL
                AND m.monthly_share_codes IS NOT NULL
                AND POSITION(h.header_share_codes IN m.monthly_share_codes) = 0 AS share_code_mismatch_flag,
            h.header_exchange_codes IS NOT NULL
                AND m.monthly_exchange_codes IS NOT NULL
                AND POSITION(h.header_exchange_codes IN m.monthly_exchange_codes) = 0 AS exchange_code_mismatch_flag,
            h.header_sic_codes IS NOT NULL
                AND m.monthly_sic_codes IS NOT NULL
                AND POSITION(h.header_sic_codes IN m.monthly_sic_codes) = 0 AS sic_mismatch_flag
        FROM header_by_permno h
        FULL OUTER JOIN monthly_by_permno m ON h.permno = m.permno
        ORDER BY permno
        """,
    )

    summary_text = f"""CRSP Stock Header input validation summary

Validation status: {validation_status}

Inputs:
- header: {args.input}
- Bond CRSP Link normalized: {args.bond_crsp_link}
- CRSP monthly stock validated: {args.monthly_stock}

Normalized output:
- {args.normalized_output if structural_pass else 'not written'}

Required columns present: {not missing_required}
Optional column groups present: {', '.join(optional_present)}

Core counts:
- header rows: {to_int(manifest['n_header_rows']):,}
- unique header PERMNOs: {to_int(manifest['n_unique_header_permno']):,}
- unique header PERMCOs: {to_int(manifest['n_unique_header_permco']):,}
- linked/upload PERMNOs: {to_int(manifest['n_link_permno']):,}
- linked PERMNOs present in header: {to_int(manifest['n_link_permno_in_header']):,}
- linked PERMNOs missing from header: {to_int(manifest['n_link_permno_missing_header']):,}
- monthly stock PERMNOs: {to_int(manifest['n_monthly_stock_permno']):,}
- monthly stock PERMNOs present in header: {to_int(manifest['n_monthly_permno_in_header']):,}
- monthly stock PERMNOs missing from header: {to_int(manifest['n_monthly_permno_missing_header']):,}

Validation checks:
- bad PERMNO rows: {to_int(manifest['n_bad_permno']):,}
- bad PERMCO rows: {to_int(manifest['n_bad_permco']):,}
- bad date-range rows: {to_int(manifest['n_rows_with_bad_date_ranges']):,}
- duplicate PERMNO groups: {to_int(manifest['n_duplicate_permno_groups']):,}
- duplicate PERMNO extra rows: {to_int(manifest['n_duplicate_permno_extra_rows']):,}
- PERMCO mismatch PERMNOs vs monthly stock: {to_int(mismatch_stats['n_permco_mismatch_permno']):,}
- CUSIP mismatch PERMNOs vs monthly stock: {to_int(mismatch_stats['n_cusip_mismatch_permno']):,}

Notes:
- Duplicate PERMNO rows and identifier mismatches are reported, not resolved.
- This script does not link stock data to TRACE returns.
"""
    write_text(args.output_dir / "crsp_stock_header_validation_summary.txt", summary_text)

    print("\nCRSP Stock Header input validation complete.")
    print(f"Validation status: {validation_status}")
    print(f"Header rows: {to_int(manifest['n_header_rows']):,}")
    print(f"Unique header PERMNOs: {to_int(manifest['n_unique_header_permno']):,}")
    print(
        "Linked PERMNOs present/missing in header: "
        f"{to_int(manifest['n_link_permno_in_header']):,} / "
        f"{to_int(manifest['n_link_permno_missing_header']):,}"
    )
    print(
        "Monthly stock PERMNOs present/missing in header: "
        f"{to_int(manifest['n_monthly_permno_in_header']):,} / "
        f"{to_int(manifest['n_monthly_permno_missing_header']):,}"
    )
    print(
        "Duplicate PERMNO groups/extra rows: "
        f"{to_int(manifest['n_duplicate_permno_groups']):,} / "
        f"{to_int(manifest['n_duplicate_permno_extra_rows']):,}"
    )
    print(f"Normalized output: {args.normalized_output if structural_pass else 'not written'}")
    print(f"Reports: {args.output_dir}")


if __name__ == "__main__":
    main()
