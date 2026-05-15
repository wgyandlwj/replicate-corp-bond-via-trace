#!/usr/bin/env python3
"""Validate and normalize CRSP Monthly Stock input.

This script validates only the CRSP Monthly Stock input and writes audit reports
plus a normalized input file when structural validation passes. It does not link
to TRACE returns, create a final panel, drop production rows, construct scaled
returns, cap, or winsorize returns.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import duckdb


REQUIRED_COLUMNS = ["PERMNO", "PERMCO", "date", "RET", "PRC", "SHROUT"]
OPTIONAL_COLUMNS = [
    "CUSIP",
    "NCUSIP",
    "SHRCD",
    "EXCHCD",
    "DLRET",
    "RETX",
    "VOL",
    "BID",
    "ASK",
    "ALTPRC",
    "TICKER",
    "COMNAM",
]
FULL_START = "2001-01"
FULL_END = "2020-12"
TARGET_START = "2003-08"
TARGET_END = "2020-09"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate CRSP Monthly Stock input.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/inputs/crsp_stock/crsp_monthly_stock_2001_2020.csv"),
    )
    parser.add_argument(
        "--permno-upload-manifest",
        type=Path,
        default=Path(
            "data/audit/phase2/bond_crsp_link_validation/"
            "crsp_monthly_stock_permno_upload_manifest.csv"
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
        default=Path("data/audit/phase2/crsp_monthly_stock_validation"),
    )
    parser.add_argument(
        "--normalized-output",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/"
            "crsp_monthly_stock_validated.csv"
        ),
    )
    parser.add_argument("--duckdb-memory-limit", default="8GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_crsp_monthly_stock_validation_duckdb"),
    )
    return parser.parse_args()


def qstr(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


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


def fetch_dicts(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, Any]]:
    result = con.execute(sql)
    columns = [item[0] for item in result.description]
    return [dict(zip(columns, row)) for row in result.fetchall()]


def csv_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        return next(csv.reader(handle), [])


def read_permno_upload_path(manifest_path: Path) -> Path | None:
    if not manifest_path.exists():
        return None
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return None
    output_path = rows[0].get("output_path")
    return Path(output_path) if output_path else None


def create_views(
    con: duckdb.DuckDBPyConnection,
    input_path: Path,
    permno_upload_path: Path,
    bond_crsp_link_path: Path,
) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW raw_stock AS
        SELECT *
        FROM read_csv_auto({qstr(input_path)}, all_varchar = true)
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW normalized_stock AS
        SELECT
            TRY_CAST(NULLIF(TRIM(PERMNO), '') AS BIGINT) AS permno,
            TRY_CAST(NULLIF(TRIM(PERMCO), '') AS BIGINT) AS permco,
            TRY_CAST(NULLIF(TRIM(date), '') AS DATE) AS crsp_month_end_date,
            strftime(TRY_CAST(NULLIF(TRIM(date), '') AS DATE), '%Y-%m') AS year_month,
            TRY_CAST(NULLIF(TRIM(SHRCD), '') AS BIGINT) AS shrcd,
            TRY_CAST(NULLIF(TRIM(EXCHCD), '') AS BIGINT) AS exchcd,
            TRY_CAST(NULLIF(TRIM(SICCD), '') AS BIGINT) AS siccd,
            UPPER(TRIM(NCUSIP)) AS ncusip,
            UPPER(TRIM(CUSIP)) AS cusip,
            NULLIF(TRIM(TICKER), '') AS ticker,
            NULLIF(TRIM(COMNAM), '') AS comnam,
            NULLIF(TRIM(PRIMEXCH), '') AS primexch,
            NULLIF(TRIM(TRDSTAT), '') AS trdstat,
            NULLIF(TRIM(SECSTAT), '') AS secstat,
            NULLIF(TRIM(RET), '') AS ret_raw,
            TRY_CAST(NULLIF(TRIM(RET), '') AS DOUBLE) AS ret,
            NULLIF(TRIM(RETX), '') AS retx_raw,
            TRY_CAST(NULLIF(TRIM(RETX), '') AS DOUBLE) AS retx,
            NULLIF(TRIM(DLRET), '') AS dlret_raw,
            TRY_CAST(NULLIF(TRIM(DLRET), '') AS DOUBLE) AS dlret,
            TRY_CAST(NULLIF(TRIM(PRC), '') AS DOUBLE) AS prc,
            TRY_CAST(NULLIF(TRIM(ALTPRC), '') AS DOUBLE) AS altprc,
            TRY_CAST(NULLIF(TRIM(SHROUT), '') AS DOUBLE) AS shrout,
            TRY_CAST(NULLIF(TRIM(VOL), '') AS DOUBLE) AS vol,
            TRY_CAST(NULLIF(TRIM(BID), '') AS DOUBLE) AS bid,
            TRY_CAST(NULLIF(TRIM(ASK), '') AS DOUBLE) AS ask,
            CASE
                WHEN TRY_CAST(NULLIF(TRIM(PRC), '') AS DOUBLE) IS NOT NULL
                     AND TRY_CAST(NULLIF(TRIM(SHROUT), '') AS DOUBLE) IS NOT NULL
                THEN ABS(TRY_CAST(NULLIF(TRIM(PRC), '') AS DOUBLE))
                     * TRY_CAST(NULLIF(TRIM(SHROUT), '') AS DOUBLE)
                ELSE NULL
            END AS market_equity_raw_prc_shrout,
            PERMNO AS raw_permno,
            PERMCO AS raw_permco,
            date AS raw_date
        FROM raw_stock
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW upload_permnos AS
        SELECT DISTINCT TRY_CAST(column0 AS BIGINT) AS permno
        FROM read_csv({qstr(permno_upload_path)}, header=false, all_varchar=true)
        WHERE TRY_CAST(column0 AS BIGINT) IS NOT NULL
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW bond_crsp_link AS
        SELECT DISTINCT
            TRY_CAST(permno AS BIGINT) AS permno,
            TRY_CAST(permco AS BIGINT) AS permco,
            UPPER(TRIM(cusip)) AS bond_cusip,
            TRY_CAST(link_startdt AS DATE) AS link_startdt,
            TRY_CAST(link_enddt AS DATE) AS link_enddt
        FROM read_csv_auto({qstr(bond_crsp_link_path)}, all_varchar=true)
        WHERE TRY_CAST(permno AS BIGINT) IS NOT NULL
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW month_calendar AS
        SELECT strftime(month_start, '%Y-%m') AS year_month, month_start
        FROM generate_series(
            DATE '{FULL_START}-01',
            DATE '{FULL_END}-01',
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
                permno,
                permco,
                year_month,
                crsp_month_end_date,
                shrcd,
                exchcd,
                siccd,
                ncusip,
                cusip,
                ticker,
                comnam,
                primexch,
                trdstat,
                secstat,
                ret,
                ret_raw,
                retx,
                retx_raw,
                dlret,
                dlret_raw,
                prc,
                altprc,
                shrout,
                market_equity_raw_prc_shrout,
                vol,
                bid,
                ask
            FROM normalized_stock
            ORDER BY permno, year_month, crsp_month_end_date, cusip, ncusip
        ) TO {qstr(path)} (HEADER, DELIMITER ',')
        """
    )
    print(f"Wrote {path}")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.input.exists():
        raise FileNotFoundError(f"CRSP monthly stock input not found: {args.input}")
    permno_upload_path = read_permno_upload_path(args.permno_upload_manifest)
    if permno_upload_path is None or not permno_upload_path.exists():
        raise FileNotFoundError(
            f"PERMNO upload path from manifest not found: {args.permno_upload_manifest}"
        )
    if not args.bond_crsp_link.exists():
        matches = sorted(Path(".").rglob("bond_crsp_link_target_baseline_normalized.csv"))
        if not matches:
            raise FileNotFoundError(f"Bond CRSP Link normalized file not found: {args.bond_crsp_link}")
        args.bond_crsp_link = matches[0]

    header = csv_header(args.input)
    present = set(header)
    missing_required = [column for column in REQUIRED_COLUMNS if column not in present]
    optional_present = [column for column in OPTIONAL_COLUMNS if column in present]
    optional_missing = [column for column in OPTIONAL_COLUMNS if column not in present]

    con = duckdb.connect()
    configure_duckdb(con, args)
    create_views(con, args.input, permno_upload_path, args.bond_crsp_link)

    manifest = fetch_one(
        con,
        """
        WITH stats AS (
            SELECT
                COUNT(*) AS n_rows,
                COUNT(DISTINCT permno) AS n_unique_permno,
                COUNT(DISTINCT permco) AS n_unique_permco,
                MIN(year_month) AS first_year_month,
                MAX(year_month) AS last_year_month,
                SUM(CASE WHEN permno IS NULL THEN 1 ELSE 0 END) AS n_bad_permno,
                SUM(CASE WHEN permco IS NULL THEN 1 ELSE 0 END) AS n_bad_permco,
                SUM(CASE WHEN crsp_month_end_date IS NULL THEN 1 ELSE 0 END) AS n_bad_date,
                SUM(CASE WHEN ret_raw IS NULL THEN 1 ELSE 0 END) AS n_missing_ret,
                SUM(CASE WHEN ret IS NULL AND ret_raw IS NOT NULL THEN 1 ELSE 0 END) AS n_nonparseable_ret_codes,
                SUM(CASE WHEN prc IS NULL THEN 1 ELSE 0 END) AS n_missing_or_bad_prc,
                SUM(CASE WHEN shrout IS NULL THEN 1 ELSE 0 END) AS n_missing_or_bad_shrout,
                SUM(CASE WHEN market_equity_raw_prc_shrout IS NOT NULL THEN 1 ELSE 0 END) AS n_market_equity_computable
            FROM normalized_stock
        ),
        dup AS (
            SELECT
                COUNT(*) AS n_duplicate_permno_month_groups,
                COALESCE(SUM(n_rows - 1), 0)::BIGINT AS n_duplicate_permno_month_extra_rows
            FROM (
                SELECT permno, year_month, COUNT(*) AS n_rows
                FROM normalized_stock
                WHERE permno IS NOT NULL AND year_month IS NOT NULL
                GROUP BY 1, 2
                HAVING COUNT(*) > 1
            )
        ),
        upload AS (
            SELECT COUNT(DISTINCT permno) AS n_upload_permno FROM upload_permnos
        ),
        upload_coverage AS (
            SELECT
                COUNT(DISTINCT u.permno) FILTER (WHERE s.permno IS NOT NULL) AS n_upload_permno_in_stock_file,
                COUNT(DISTINCT u.permno) FILTER (WHERE s.permno IS NULL) AS n_upload_permno_missing_from_stock_file
            FROM upload_permnos u
            LEFT JOIN normalized_stock s ON u.permno = s.permno
        ),
        link_permnos AS (
            SELECT COUNT(DISTINCT permno) AS n_link_permno FROM bond_crsp_link
        )
        SELECT *
        FROM stats, dup, upload, upload_coverage, link_permnos
        """
    )

    structural_pass = (
        not missing_required
        and to_int(manifest["n_bad_permno"]) == 0
        and to_int(manifest["n_bad_permco"]) == 0
        and to_int(manifest["n_bad_date"]) == 0
        and to_int(manifest["n_missing_or_bad_prc"]) < to_int(manifest["n_rows"])
        and to_int(manifest["n_missing_or_bad_shrout"]) < to_int(manifest["n_rows"])
    )
    validation_status = "PASS" if structural_pass else "FAIL"
    if structural_pass:
        write_normalized_output(con, args.normalized_output)

    write_dict_report(
        args.output_dir / "crsp_monthly_stock_input_manifest.csv",
        [
            {
                "input_path": str(args.input),
                "file_exists": args.input.exists(),
                "required_columns_present": not missing_required,
                "missing_required_columns": "|".join(missing_required),
                "optional_columns_present": "|".join(optional_present),
                "optional_columns_missing": "|".join(optional_missing),
                "n_rows": manifest["n_rows"],
                "n_unique_permno": manifest["n_unique_permno"],
                "n_unique_permco": manifest["n_unique_permco"],
                "first_year_month": manifest["first_year_month"],
                "last_year_month": manifest["last_year_month"],
                "n_upload_permno": manifest["n_upload_permno"],
                "n_upload_permno_in_stock_file": manifest["n_upload_permno_in_stock_file"],
                "n_upload_permno_missing_from_stock_file": manifest[
                    "n_upload_permno_missing_from_stock_file"
                ],
                "n_link_permno": manifest["n_link_permno"],
                "n_bad_permno": manifest["n_bad_permno"],
                "n_bad_permco": manifest["n_bad_permco"],
                "n_bad_date": manifest["n_bad_date"],
                "n_nonparseable_ret_codes": manifest["n_nonparseable_ret_codes"],
                "n_duplicate_permno_month_groups": manifest[
                    "n_duplicate_permno_month_groups"
                ],
                "n_duplicate_permno_month_extra_rows": manifest[
                    "n_duplicate_permno_month_extra_rows"
                ],
                "n_market_equity_computable": manifest["n_market_equity_computable"],
                "validation_status": validation_status,
                "normalized_output_path": str(args.normalized_output) if structural_pass else "",
            }
        ],
        [
            "input_path",
            "file_exists",
            "required_columns_present",
            "missing_required_columns",
            "optional_columns_present",
            "optional_columns_missing",
            "n_rows",
            "n_unique_permno",
            "n_unique_permco",
            "first_year_month",
            "last_year_month",
            "n_upload_permno",
            "n_upload_permno_in_stock_file",
            "n_upload_permno_missing_from_stock_file",
            "n_link_permno",
            "n_bad_permno",
            "n_bad_permco",
            "n_bad_date",
            "n_nonparseable_ret_codes",
            "n_duplicate_permno_month_groups",
            "n_duplicate_permno_month_extra_rows",
            "n_market_equity_computable",
            "validation_status",
            "normalized_output_path",
        ],
    )

    write_query_report(
        con,
        args.output_dir / "crsp_monthly_stock_period_coverage.csv",
        """
        WITH by_month AS (
            SELECT
                m.year_month,
                COUNT(s.permno) AS n_rows,
                COUNT(DISTINCT s.permno) AS n_permno,
                COUNT(DISTINCT s.permco) AS n_permco,
                SUM(CASE WHEN s.ret IS NOT NULL THEN 1 ELSE 0 END) AS n_parseable_ret,
                SUM(CASE WHEN s.ret_raw IS NULL THEN 1 ELSE 0 END) AS n_missing_ret,
                SUM(CASE WHEN s.ret IS NULL AND s.ret_raw IS NOT NULL THEN 1 ELSE 0 END) AS n_nonparseable_ret_codes,
                SUM(CASE WHEN s.prc IS NOT NULL THEN 1 ELSE 0 END) AS n_parseable_prc,
                SUM(CASE WHEN s.shrout IS NOT NULL THEN 1 ELSE 0 END) AS n_parseable_shrout,
                SUM(CASE WHEN s.market_equity_raw_prc_shrout IS NOT NULL THEN 1 ELSE 0 END) AS n_market_equity_computable
            FROM month_calendar m
            LEFT JOIN normalized_stock s ON m.year_month = s.year_month
            GROUP BY m.year_month
        ),
        active_link_permnos AS (
            SELECT
                m.year_month,
                COUNT(DISTINCT l.permno) AS n_active_link_permno
            FROM month_calendar m
            LEFT JOIN bond_crsp_link l
                ON l.link_startdt <= CAST(m.month_start + INTERVAL 1 MONTH - INTERVAL 1 DAY AS DATE)
                AND l.link_enddt >= m.month_start
            GROUP BY m.year_month
        ),
        active_link_stock AS (
            SELECT
                m.year_month,
                COUNT(DISTINCT l.permno) FILTER (WHERE s.permno IS NOT NULL)
                    AS n_active_link_permno_with_stock,
                COUNT(DISTINCT l.permno) FILTER (WHERE s.permno IS NULL)
                    AS n_active_link_permno_missing_stock
            FROM month_calendar m
            LEFT JOIN bond_crsp_link l
                ON l.link_startdt <= CAST(m.month_start + INTERVAL 1 MONTH - INTERVAL 1 DAY AS DATE)
                AND l.link_enddt >= m.month_start
            LEFT JOIN normalized_stock s
                ON l.permno = s.permno
                AND m.year_month = s.year_month
            GROUP BY m.year_month
        )
        SELECT
            b.*,
            COALESCE(a.n_active_link_permno, 0) AS n_active_link_permno,
            COALESCE(s.n_active_link_permno_with_stock, 0) AS n_active_link_permno_with_stock,
            COALESCE(s.n_active_link_permno_missing_stock, 0) AS n_active_link_permno_missing_stock,
            b.year_month BETWEEN '2003-08' AND '2020-09' AS in_trace_target_period
        FROM by_month b
        LEFT JOIN active_link_permnos a ON b.year_month = a.year_month
        LEFT JOIN active_link_stock s ON b.year_month = s.year_month
        ORDER BY b.year_month
        """,
    )

    write_query_report(
        con,
        args.output_dir / "crsp_monthly_stock_permno_coverage.csv",
        """
        WITH stock_by_permno AS (
            SELECT
                u.permno,
                COUNT(s.year_month) AS n_stock_months,
                MIN(s.year_month) AS first_stock_month,
                MAX(s.year_month) AS last_stock_month,
                SUM(CASE WHEN s.year_month BETWEEN '2003-08' AND '2020-09' THEN 1 ELSE 0 END) AS n_target_months_available,
                SUM(CASE WHEN s.year_month BETWEEN '2003-08' AND '2020-09' AND s.ret IS NOT NULL THEN 1 ELSE 0 END) AS n_target_parseable_ret_months,
                SUM(CASE WHEN s.year_month BETWEEN '2003-08' AND '2020-09' AND s.market_equity_raw_prc_shrout IS NOT NULL THEN 1 ELSE 0 END) AS n_target_market_equity_months
            FROM upload_permnos u
            LEFT JOIN normalized_stock s ON u.permno = s.permno
            GROUP BY u.permno
        ),
        linked_window AS (
            SELECT
                permno,
                MIN(strftime(link_startdt, '%Y-%m')) AS first_link_month,
                MAX(strftime(link_enddt, '%Y-%m')) AS last_link_month
            FROM bond_crsp_link
            GROUP BY permno
        )
        SELECT
            s.*,
            l.first_link_month,
            l.last_link_month,
            s.n_stock_months > 0 AS has_any_stock_data,
            s.n_target_months_available > 0 AS has_target_period_stock_data
        FROM stock_by_permno s
        LEFT JOIN linked_window l ON s.permno = l.permno
        ORDER BY s.permno
        """,
    )

    write_query_report(
        con,
        args.output_dir / "crsp_monthly_stock_identifier_availability.csv",
        """
        SELECT
            'CUSIP' AS identifier_or_field,
            SUM(CASE WHEN cusip IS NOT NULL AND cusip <> '' THEN 1 ELSE 0 END) AS n_rows_present,
            COUNT(DISTINCT cusip) FILTER (WHERE cusip IS NOT NULL AND cusip <> '') AS n_unique_values,
            SUM(CASE WHEN cusip IS NULL OR cusip = '' THEN 1 ELSE 0 END) AS n_rows_missing
        FROM normalized_stock
        UNION ALL
        SELECT 'NCUSIP',
            SUM(CASE WHEN ncusip IS NOT NULL AND ncusip <> '' THEN 1 ELSE 0 END),
            COUNT(DISTINCT ncusip) FILTER (WHERE ncusip IS NOT NULL AND ncusip <> ''),
            SUM(CASE WHEN ncusip IS NULL OR ncusip = '' THEN 1 ELSE 0 END)
        FROM normalized_stock
        UNION ALL
        SELECT 'SHRCD',
            SUM(CASE WHEN shrcd IS NOT NULL THEN 1 ELSE 0 END),
            COUNT(DISTINCT shrcd),
            SUM(CASE WHEN shrcd IS NULL THEN 1 ELSE 0 END)
        FROM normalized_stock
        UNION ALL
        SELECT 'EXCHCD',
            SUM(CASE WHEN exchcd IS NOT NULL THEN 1 ELSE 0 END),
            COUNT(DISTINCT exchcd),
            SUM(CASE WHEN exchcd IS NULL THEN 1 ELSE 0 END)
        FROM normalized_stock
        UNION ALL
        SELECT 'DLRET',
            SUM(CASE WHEN dlret_raw IS NOT NULL THEN 1 ELSE 0 END),
            COUNT(DISTINCT dlret_raw) FILTER (WHERE dlret_raw IS NOT NULL),
            SUM(CASE WHEN dlret_raw IS NULL THEN 1 ELSE 0 END)
        FROM normalized_stock
        UNION ALL
        SELECT 'market_equity_raw_prc_shrout',
            SUM(CASE WHEN market_equity_raw_prc_shrout IS NOT NULL THEN 1 ELSE 0 END),
            COUNT(DISTINCT permno) FILTER (WHERE market_equity_raw_prc_shrout IS NOT NULL),
            SUM(CASE WHEN market_equity_raw_prc_shrout IS NULL THEN 1 ELSE 0 END)
        FROM normalized_stock
        """,
    )

    distribution_sql = """
        WITH long_values AS (
            SELECT 'RET' AS field_name, ret AS value FROM normalized_stock
            UNION ALL SELECT 'RETX', retx FROM normalized_stock
            UNION ALL SELECT 'DLRET', dlret FROM normalized_stock
            UNION ALL SELECT 'PRC', prc FROM normalized_stock
            UNION ALL SELECT 'abs_PRC', ABS(prc) FROM normalized_stock
            UNION ALL SELECT 'SHROUT', shrout FROM normalized_stock
            UNION ALL SELECT 'market_equity_raw_prc_shrout', market_equity_raw_prc_shrout FROM normalized_stock
        )
        SELECT
            field_name,
            COUNT(value) AS n,
            SUM(CASE WHEN value IS NULL THEN 1 ELSE 0 END) AS n_missing,
            MIN(value) AS min,
            quantile_cont(value, 0.01) AS p01,
            quantile_cont(value, 0.05) AS p05,
            median(value) AS median,
            AVG(value) AS mean,
            quantile_cont(value, 0.95) AS p95,
            quantile_cont(value, 0.99) AS p99,
            MAX(value) AS max,
            STDDEV_SAMP(value) AS std
        FROM long_values
        GROUP BY field_name
        ORDER BY field_name
    """
    write_query_report(
        con,
        args.output_dir / "crsp_monthly_stock_return_price_distribution.csv",
        distribution_sql,
    )

    write_query_report(
        con,
        args.output_dir / "crsp_monthly_stock_duplicate_permno_month_rows.csv",
        """
        SELECT
            permno,
            year_month,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT permco) AS n_permco,
            COUNT(DISTINCT cusip) AS n_cusip,
            COUNT(DISTINCT ncusip) AS n_ncusip,
            COUNT(DISTINCT shrcd) AS n_shrcd,
            COUNT(DISTINCT exchcd) AS n_exchcd,
            string_agg(DISTINCT COALESCE(cusip, ''), '|') AS cusips,
            string_agg(DISTINCT COALESCE(ncusip, ''), '|') AS ncusips
        FROM normalized_stock
        WHERE permno IS NOT NULL AND year_month IS NOT NULL
        GROUP BY 1, 2
        HAVING COUNT(*) > 1
        ORDER BY n_rows DESC, permno, year_month
        """,
    )

    ret_code_rows = fetch_dicts(
        con,
        """
        SELECT ret_raw AS ret_code, COUNT(*) AS n_rows
        FROM normalized_stock
        WHERE ret IS NULL AND ret_raw IS NOT NULL
        GROUP BY ret_raw
        ORDER BY n_rows DESC, ret_code
        """,
    )
    write_dict_report(
        args.output_dir / "crsp_monthly_stock_nonparseable_return_codes.csv",
        ret_code_rows,
        ["ret_code", "n_rows"],
    )

    summary_text = f"""CRSP Monthly Stock input validation summary

Validation status: {validation_status}

Input:
- {args.input}

Normalized output:
- {args.normalized_output if structural_pass else 'not written'}

Required columns present: {not missing_required}
Optional columns present: {', '.join(optional_present)}

Core counts:
- rows: {to_int(manifest['n_rows']):,}
- unique PERMNOs: {to_int(manifest['n_unique_permno']):,}
- unique PERMCOs: {to_int(manifest['n_unique_permco']):,}
- file coverage: {manifest['first_year_month']} through {manifest['last_year_month']}
- uploaded/link PERMNOs: {to_int(manifest['n_upload_permno']):,}
- uploaded PERMNOs present in stock file: {to_int(manifest['n_upload_permno_in_stock_file']):,}
- uploaded PERMNOs missing from stock file: {to_int(manifest['n_upload_permno_missing_from_stock_file']):,}

Validation checks:
- bad PERMNO rows: {to_int(manifest['n_bad_permno']):,}
- bad PERMCO rows: {to_int(manifest['n_bad_permco']):,}
- bad date rows: {to_int(manifest['n_bad_date']):,}
- nonparseable RET code rows: {to_int(manifest['n_nonparseable_ret_codes']):,}
- duplicate PERMNO-month groups: {to_int(manifest['n_duplicate_permno_month_groups']):,}
- duplicate PERMNO-month extra rows: {to_int(manifest['n_duplicate_permno_month_extra_rows']):,}
- market equity computable rows: {to_int(manifest['n_market_equity_computable']):,}

Notes:
- CRSP missing-return codes are preserved in ret_raw and numeric ret is null.
- Duplicate PERMNO-month rows are reported and not resolved here.
- This script does not link stock data to TRACE returns.
"""
    write_text(
        args.output_dir / "crsp_monthly_stock_validation_summary.txt",
        summary_text,
    )

    print("\nCRSP Monthly Stock input validation complete.")
    print(f"Validation status: {validation_status}")
    print(f"Rows: {to_int(manifest['n_rows']):,}")
    print(f"Unique PERMNOs: {to_int(manifest['n_unique_permno']):,}")
    print(
        "Uploaded PERMNOs present/missing: "
        f"{to_int(manifest['n_upload_permno_in_stock_file']):,} / "
        f"{to_int(manifest['n_upload_permno_missing_from_stock_file']):,}"
    )
    print(
        "Duplicate PERMNO-month groups/extra rows: "
        f"{to_int(manifest['n_duplicate_permno_month_groups']):,} / "
        f"{to_int(manifest['n_duplicate_permno_month_extra_rows']):,}"
    )
    print(f"Nonparseable RET code rows: {to_int(manifest['n_nonparseable_ret_codes']):,}")
    print(f"Normalized output: {args.normalized_output if structural_pass else 'not written'}")
    print(f"Reports: {args.output_dir}")


if __name__ == "__main__":
    main()
