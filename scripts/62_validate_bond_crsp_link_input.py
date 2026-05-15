#!/usr/bin/env python3
"""Validate and normalize WRDS Bond CRSP Link input files.

This script validates only the downloaded Bond CRSP Link input. It does not
link to the return panel, create a final panel, drop production rows, construct
scaled returns, cap or winsorize returns, or modify candidate return files.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import duckdb


REQUIRED_COLUMNS = [
    "cusip",
    "PERMNO",
    "PERMCO",
    "trace_startdt",
    "trace_enddt",
    "crsp_startdt",
    "crsp_enddt",
    "link_startdt",
    "link_enddt",
]
DATE_COLUMNS = [
    "trace_startdt",
    "trace_enddt",
    "crsp_startdt",
    "crsp_enddt",
    "link_startdt",
    "link_enddt",
]
TARGET_START = "2003-08"
TARGET_END = "2020-09"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate WRDS Bond CRSP Link input files."
    )
    parser.add_argument(
        "--input-glob",
        default="data/inputs/firm_linkage/bond_crsp_link_target_baseline*.csv",
    )
    parser.add_argument(
        "--upload-cusip-list",
        type=Path,
        default=Path(
            "data/inputs/firm_linkage/"
            "wrds_bond_crsp_link_cusip_list_target_baseline.txt"
        ),
    )
    parser.add_argument(
        "--normalized-output",
        type=Path,
        default=Path(
            "data/inputs/firm_linkage/bond_crsp_link_target_baseline_normalized.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/bond_crsp_link_validation"),
    )
    parser.add_argument("--duckdb-memory-limit", default="8GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_bond_crsp_link_validation_duckdb"),
    )
    return parser.parse_args()


def qstr(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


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
        reader = csv.reader(handle)
        return next(reader, [])


def validate_headers(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        header = csv_header(path)
        present = set(header)
        missing = [column for column in REQUIRED_COLUMNS if column not in present]
        unexpected = [column for column in header if column not in REQUIRED_COLUMNS]
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
            n_lines = max(sum(1 for _ in handle) - 1, 0)
        rows.append(
            {
                "input_path": str(path),
                "file_exists": path.exists(),
                "n_data_rows_raw": n_lines,
                "required_columns_present": not missing,
                "missing_required_columns": "|".join(missing),
                "unexpected_columns": "|".join(unexpected),
                "columns": "|".join(header),
            }
        )
    return rows


def path_list_sql(paths: list[Path]) -> str:
    return "[" + ",".join(qstr(path) for path in paths) + "]"


def create_views(
    con: duckdb.DuckDBPyConnection,
    input_paths: list[Path],
    upload_cusip_list: Path,
) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW raw_link AS
        SELECT
            filename AS source_file,
            *
        FROM read_csv_auto(
            {path_list_sql(input_paths)},
            all_varchar = true,
            union_by_name = true,
            filename = true
        )
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW normalized_link AS
        SELECT
            source_file,
            row_number() OVER () AS source_row_number,
            UPPER(TRIM(cusip)) AS cusip,
            TRY_CAST(NULLIF(TRIM(PERMNO), '') AS BIGINT) AS permno,
            TRY_CAST(NULLIF(TRIM(PERMCO), '') AS BIGINT) AS permco,
            TRY_CAST(NULLIF(TRIM(trace_startdt), '') AS DATE) AS trace_startdt,
            TRY_CAST(NULLIF(TRIM(trace_enddt), '') AS DATE) AS trace_enddt,
            TRY_CAST(NULLIF(TRIM(crsp_startdt), '') AS DATE) AS crsp_startdt,
            TRY_CAST(NULLIF(TRIM(crsp_enddt), '') AS DATE) AS crsp_enddt,
            TRY_CAST(NULLIF(TRIM(link_startdt), '') AS DATE) AS link_startdt,
            TRY_CAST(NULLIF(TRIM(link_enddt), '') AS DATE) AS link_enddt,
            cusip AS raw_cusip,
            PERMNO AS raw_permno,
            PERMCO AS raw_permco,
            trace_startdt AS raw_trace_startdt,
            trace_enddt AS raw_trace_enddt,
            crsp_startdt AS raw_crsp_startdt,
            crsp_enddt AS raw_crsp_enddt,
            link_startdt AS raw_link_startdt,
            link_enddt AS raw_link_enddt
        FROM raw_link
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW upload_cusips AS
        SELECT UPPER(TRIM(column0)) AS cusip
        FROM read_csv(
            {qstr(upload_cusip_list)},
            header = false,
            all_varchar = true
        )
        WHERE UPPER(TRIM(column0)) <> ''
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW target_months AS
        SELECT strftime(month_start, '%Y-%m') AS year_month, month_start
        FROM generate_series(
            DATE '{TARGET_START}-01',
            DATE '{TARGET_END}-01',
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
                cusip,
                permno,
                permco,
                trace_startdt,
                trace_enddt,
                crsp_startdt,
                crsp_enddt,
                link_startdt,
                link_enddt,
                source_file,
                source_row_number
            FROM normalized_link
            ORDER BY cusip, permno, permco, link_startdt, link_enddt, source_file, source_row_number
        ) TO {qstr(path)} (HEADER, DELIMITER ',')
        """
    )
    print(f"Wrote {path}")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    input_paths = sorted(Path().glob(args.input_glob))
    if not input_paths:
        raise FileNotFoundError(f"No input files matched {args.input_glob}")
    if not args.upload_cusip_list.exists():
        raise FileNotFoundError(f"Upload CUSIP list not found: {args.upload_cusip_list}")

    header_rows = validate_headers(input_paths)
    missing_required = any(not row["required_columns_present"] for row in header_rows)
    if missing_required:
        write_dict_report(
            args.output_dir / "bond_crsp_link_input_manifest.csv",
            header_rows,
            [
                "input_path",
                "file_exists",
                "n_data_rows_raw",
                "required_columns_present",
                "missing_required_columns",
                "unexpected_columns",
                "columns",
            ],
        )
        raise ValueError("Missing required columns in one or more input files")

    con = duckdb.connect()
    configure_duckdb(con, args)
    create_views(con, input_paths, args.upload_cusip_list)
    write_normalized_output(con, args.normalized_output)

    manifest_summary = fetch_one(
        con,
        """
        WITH stats AS (
            SELECT
                COUNT(*) AS n_rows_normalized,
                COUNT(DISTINCT cusip) AS n_unique_cusip_link_file,
                COUNT(DISTINCT permno) AS n_unique_permno,
                COUNT(DISTINCT permco) AS n_unique_permco,
                MIN(link_startdt) AS first_link_startdt,
                MAX(link_enddt) AS last_link_enddt,
                SUM(CASE WHEN cusip IS NULL OR cusip = '' THEN 1 ELSE 0 END) AS n_missing_cusip,
                SUM(CASE WHEN permno IS NULL THEN 1 ELSE 0 END) AS n_missing_permno,
                SUM(CASE WHEN permco IS NULL THEN 1 ELSE 0 END) AS n_missing_permco,
                SUM(CASE WHEN trace_startdt IS NULL THEN 1 ELSE 0 END) AS n_bad_trace_startdt,
                SUM(CASE WHEN trace_enddt IS NULL THEN 1 ELSE 0 END) AS n_bad_trace_enddt,
                SUM(CASE WHEN crsp_startdt IS NULL THEN 1 ELSE 0 END) AS n_bad_crsp_startdt,
                SUM(CASE WHEN crsp_enddt IS NULL THEN 1 ELSE 0 END) AS n_bad_crsp_enddt,
                SUM(CASE WHEN link_startdt IS NULL THEN 1 ELSE 0 END) AS n_bad_link_startdt,
                SUM(CASE WHEN link_enddt IS NULL THEN 1 ELSE 0 END) AS n_bad_link_enddt
            FROM normalized_link
        ),
        upload_stats AS (
            SELECT COUNT(DISTINCT cusip) AS n_upload_cusip FROM upload_cusips
        ),
        duplicates AS (
            SELECT COALESCE(SUM(n - 1), 0)::BIGINT AS n_duplicate_link_window_rows
            FROM (
                SELECT cusip, permno, permco, link_startdt, link_enddt, COUNT(*) AS n
                FROM normalized_link
                GROUP BY 1, 2, 3, 4, 5
                HAVING COUNT(*) > 1
            )
        ),
        upload_overlap AS (
            SELECT
                COUNT(DISTINCT u.cusip) FILTER (WHERE l.cusip IS NOT NULL) AS n_upload_cusip_with_link,
                COUNT(DISTINCT u.cusip) FILTER (WHERE l.cusip IS NULL) AS n_upload_cusip_without_link
            FROM upload_cusips u
            LEFT JOIN normalized_link l ON u.cusip = l.cusip
        ),
        target_overlap AS (
            SELECT COUNT(DISTINCT cusip) AS n_cusip_with_target_period_link
            FROM normalized_link
            WHERE link_startdt <= DATE '2020-09-30'
              AND link_enddt >= DATE '2003-08-01'
        )
        SELECT *
        FROM stats, upload_stats, duplicates, upload_overlap, target_overlap
        """
    )

    validation_pass = all(
        to_int(manifest_summary[field]) == 0
        for field in [
            "n_missing_cusip",
            "n_missing_permno",
            "n_missing_permco",
            "n_bad_trace_startdt",
            "n_bad_trace_enddt",
            "n_bad_crsp_startdt",
            "n_bad_crsp_enddt",
            "n_bad_link_startdt",
            "n_bad_link_enddt",
            "n_duplicate_link_window_rows",
        ]
    )

    manifest_rows = [
        {
            **header_row,
            "n_rows_normalized": manifest_summary["n_rows_normalized"],
            "n_unique_cusip_link_file": manifest_summary["n_unique_cusip_link_file"],
            "n_upload_cusip": manifest_summary["n_upload_cusip"],
            "n_upload_cusip_with_link": manifest_summary["n_upload_cusip_with_link"],
            "n_upload_cusip_without_link": manifest_summary["n_upload_cusip_without_link"],
            "n_cusip_with_target_period_link": manifest_summary[
                "n_cusip_with_target_period_link"
            ],
            "n_unique_permno": manifest_summary["n_unique_permno"],
            "n_unique_permco": manifest_summary["n_unique_permco"],
            "first_link_startdt": manifest_summary["first_link_startdt"],
            "last_link_enddt": manifest_summary["last_link_enddt"],
            "n_duplicate_link_window_rows": manifest_summary[
                "n_duplicate_link_window_rows"
            ],
            "validation_status": "PASS" if validation_pass else "WARN_OR_FAIL",
            "normalized_output_path": str(args.normalized_output),
        }
        for header_row in header_rows
    ]
    write_dict_report(
        args.output_dir / "bond_crsp_link_input_manifest.csv",
        manifest_rows,
        [
            "input_path",
            "file_exists",
            "n_data_rows_raw",
            "required_columns_present",
            "missing_required_columns",
            "unexpected_columns",
            "columns",
            "n_rows_normalized",
            "n_unique_cusip_link_file",
            "n_upload_cusip",
            "n_upload_cusip_with_link",
            "n_upload_cusip_without_link",
            "n_cusip_with_target_period_link",
            "n_unique_permno",
            "n_unique_permco",
            "first_link_startdt",
            "last_link_enddt",
            "n_duplicate_link_window_rows",
            "validation_status",
            "normalized_output_path",
        ],
    )

    write_query_report(
        con,
        args.output_dir / "bond_crsp_link_row_validation.csv",
        """
        SELECT
            source_file,
            source_row_number,
            cusip,
            permno,
            permco,
            trace_startdt,
            trace_enddt,
            crsp_startdt,
            crsp_enddt,
            link_startdt,
            link_enddt,
            cusip IS NOT NULL AND cusip <> '' AS cusip_parseable,
            permno IS NOT NULL AS permno_present,
            permco IS NOT NULL AS permco_present,
            trace_startdt IS NOT NULL AS trace_startdt_parseable,
            trace_enddt IS NOT NULL AS trace_enddt_parseable,
            crsp_startdt IS NOT NULL AS crsp_startdt_parseable,
            crsp_enddt IS NOT NULL AS crsp_enddt_parseable,
            link_startdt IS NOT NULL AS link_startdt_parseable,
            link_enddt IS NOT NULL AS link_enddt_parseable,
            link_startdt <= link_enddt AS link_window_valid,
            trace_startdt <= trace_enddt AS trace_window_valid,
            crsp_startdt <= crsp_enddt AS crsp_window_valid,
            link_startdt <= DATE '2020-09-30'
                AND link_enddt >= DATE '2003-08-01' AS overlaps_target_period
        FROM normalized_link
        WHERE
            cusip IS NULL OR cusip = ''
            OR permno IS NULL
            OR permco IS NULL
            OR trace_startdt IS NULL
            OR trace_enddt IS NULL
            OR crsp_startdt IS NULL
            OR crsp_enddt IS NULL
            OR link_startdt IS NULL
            OR link_enddt IS NULL
            OR NOT (link_startdt <= link_enddt)
            OR NOT (trace_startdt <= trace_enddt)
            OR NOT (crsp_startdt <= crsp_enddt)
        ORDER BY source_file, source_row_number
        """,
    )

    write_query_report(
        con,
        args.output_dir / "bond_crsp_link_cusip_coverage.csv",
        """
        SELECT
            u.cusip,
            COUNT(l.cusip) AS n_link_rows,
            COUNT(DISTINCT l.permno) AS n_permno,
            COUNT(DISTINCT l.permco) AS n_permco,
            MIN(l.link_startdt) AS first_link_startdt,
            MAX(l.link_enddt) AS last_link_enddt,
            COUNT(l.cusip) > 0 AS has_any_link,
            SUM(
                CASE
                    WHEN l.link_startdt <= DATE '2020-09-30'
                         AND l.link_enddt >= DATE '2003-08-01'
                    THEN 1 ELSE 0
                END
            ) > 0 AS has_target_period_link,
            COUNT(DISTINCT l.permno) > 1 OR COUNT(DISTINCT l.permco) > 1
                AS multiple_permno_permco_flag
        FROM upload_cusips u
        LEFT JOIN normalized_link l ON u.cusip = l.cusip
        GROUP BY u.cusip
        ORDER BY u.cusip
        """,
    )

    write_query_report(
        con,
        args.output_dir / "bond_crsp_link_monthly_coverage.csv",
        """
        WITH active_links AS (
            SELECT
                m.year_month,
                l.cusip,
                l.permno,
                l.permco
            FROM target_months m
            LEFT JOIN normalized_link l
                ON l.link_startdt <= CAST(m.month_start + INTERVAL 1 MONTH - INTERVAL 1 DAY AS DATE)
                AND l.link_enddt >= m.month_start
        )
        SELECT
            year_month,
            COUNT(*) FILTER (WHERE cusip IS NOT NULL) AS n_active_link_rows,
            COUNT(DISTINCT cusip) AS n_active_cusip,
            COUNT(DISTINCT permno) AS n_active_permno,
            COUNT(DISTINCT permco) AS n_active_permco
        FROM active_links
        GROUP BY year_month
        ORDER BY year_month
        """,
    )

    write_query_report(
        con,
        args.output_dir / "bond_crsp_link_duplicate_rows.csv",
        """
        SELECT
            cusip,
            permno,
            permco,
            link_startdt,
            link_enddt,
            COUNT(*) AS n_rows,
            string_agg(source_file || ':' || CAST(source_row_number AS VARCHAR), '; ') AS source_rows
        FROM normalized_link
        GROUP BY 1, 2, 3, 4, 5
        HAVING COUNT(*) > 1
        ORDER BY n_rows DESC, cusip
        """,
    )

    write_query_report(
        con,
        args.output_dir / "bond_crsp_link_multiple_link_cases.csv",
        """
        WITH per_cusip AS (
            SELECT
                cusip,
                COUNT(*) AS n_link_rows,
                COUNT(DISTINCT permno) AS n_permno,
                COUNT(DISTINCT permco) AS n_permco,
                MIN(link_startdt) AS first_link_startdt,
                MAX(link_enddt) AS last_link_enddt
            FROM normalized_link
            GROUP BY cusip
        ),
        monthly AS (
            SELECT
                m.year_month,
                l.cusip,
                COUNT(*) AS n_active_links,
                COUNT(DISTINCT l.permno) AS n_active_permno,
                COUNT(DISTINCT l.permco) AS n_active_permco
            FROM target_months m
            JOIN normalized_link l
                ON l.link_startdt <= CAST(m.month_start + INTERVAL 1 MONTH - INTERVAL 1 DAY AS DATE)
                AND l.link_enddt >= m.month_start
            GROUP BY 1, 2
            HAVING COUNT(*) > 1 OR COUNT(DISTINCT l.permno) > 1 OR COUNT(DISTINCT l.permco) > 1
        )
        SELECT
            p.cusip,
            p.n_link_rows,
            p.n_permno,
            p.n_permco,
            p.first_link_startdt,
            p.last_link_enddt,
            COUNT(m.year_month) AS n_months_with_multiple_active_links,
            MIN(m.year_month) AS first_multiple_link_month,
            MAX(m.year_month) AS last_multiple_link_month
        FROM per_cusip p
        LEFT JOIN monthly m ON p.cusip = m.cusip
        WHERE p.n_link_rows > 1 OR p.n_permno > 1 OR p.n_permco > 1 OR m.cusip IS NOT NULL
        GROUP BY 1, 2, 3, 4, 5, 6
        ORDER BY n_months_with_multiple_active_links DESC, n_permno DESC, n_link_rows DESC, cusip
        """,
    )

    write_query_report(
        con,
        args.output_dir / "bond_crsp_link_validation_summary_by_month.csv",
        """
        WITH active_upload AS (
            SELECT
                m.year_month,
                u.cusip,
                COUNT(l.cusip) AS n_active_links
            FROM target_months m
            CROSS JOIN upload_cusips u
            LEFT JOIN normalized_link l
                ON u.cusip = l.cusip
                AND l.link_startdt <= CAST(m.month_start + INTERVAL 1 MONTH - INTERVAL 1 DAY AS DATE)
                AND l.link_enddt >= m.month_start
            GROUP BY 1, 2
        )
        SELECT
            year_month,
            COUNT(*) AS n_upload_cusip,
            SUM(CASE WHEN n_active_links > 0 THEN 1 ELSE 0 END) AS n_upload_cusip_active_linked,
            SUM(CASE WHEN n_active_links = 0 THEN 1 ELSE 0 END) AS n_upload_cusip_not_active_linked,
            SUM(CASE WHEN n_active_links > 1 THEN 1 ELSE 0 END) AS n_upload_cusip_multiple_active_links
        FROM active_upload
        GROUP BY year_month
        ORDER BY year_month
        """,
    )

    text = f"""Bond CRSP Link input validation summary

Validation status: {'PASS' if validation_pass else 'WARN_OR_FAIL'}

Input files:
{chr(10).join('- ' + str(path) for path in input_paths)}

Normalized output:
- {args.normalized_output}

Core counts:
- raw/normalized link rows: {to_int(manifest_summary['n_rows_normalized']):,}
- upload CUSIPs: {to_int(manifest_summary['n_upload_cusip']):,}
- unique CUSIPs in link file: {to_int(manifest_summary['n_unique_cusip_link_file']):,}
- upload CUSIPs with at least one link: {to_int(manifest_summary['n_upload_cusip_with_link']):,}
- upload CUSIPs without a link: {to_int(manifest_summary['n_upload_cusip_without_link']):,}
- CUSIPs with a link overlapping 2003-08 through 2020-09: {to_int(manifest_summary['n_cusip_with_target_period_link']):,}
- unique PERMNO: {to_int(manifest_summary['n_unique_permno']):,}
- unique PERMCO: {to_int(manifest_summary['n_unique_permco']):,}

Validation checks:
- required columns present: {all(row['required_columns_present'] for row in header_rows)}
- missing CUSIP rows: {to_int(manifest_summary['n_missing_cusip']):,}
- missing PERMNO rows: {to_int(manifest_summary['n_missing_permno']):,}
- missing PERMCO rows: {to_int(manifest_summary['n_missing_permco']):,}
- bad trace_startdt / trace_enddt: {to_int(manifest_summary['n_bad_trace_startdt']):,} / {to_int(manifest_summary['n_bad_trace_enddt']):,}
- bad crsp_startdt / crsp_enddt: {to_int(manifest_summary['n_bad_crsp_startdt']):,} / {to_int(manifest_summary['n_bad_crsp_enddt']):,}
- bad link_startdt / link_enddt: {to_int(manifest_summary['n_bad_link_startdt']):,} / {to_int(manifest_summary['n_bad_link_enddt']):,}
- duplicate CUSIP/PERMNO/PERMCO/link-window rows: {to_int(manifest_summary['n_duplicate_link_window_rows']):,}

No TRACE return panel linkage was performed.
"""
    write_text(args.output_dir / "bond_crsp_link_validation_summary.txt", text)

    print("\nBond CRSP Link input validation complete.")
    print(f"Validation status: {'PASS' if validation_pass else 'WARN_OR_FAIL'}")
    print(f"Normalized rows: {to_int(manifest_summary['n_rows_normalized']):,}")
    print(f"Upload CUSIPs: {to_int(manifest_summary['n_upload_cusip']):,}")
    print(
        "Upload CUSIPs with at least one CRSP link: "
        f"{to_int(manifest_summary['n_upload_cusip_with_link']):,}"
    )
    print(
        "Upload CUSIPs without a CRSP link: "
        f"{to_int(manifest_summary['n_upload_cusip_without_link']):,}"
    )
    print(
        "CUSIPs with target-period-overlapping link: "
        f"{to_int(manifest_summary['n_cusip_with_target_period_link']):,}"
    )
    print(
        "Duplicate CUSIP/PERMNO/PERMCO/link-window rows: "
        f"{to_int(manifest_summary['n_duplicate_link_window_rows']):,}"
    )
    print(f"Reports: {args.output_dir}")


if __name__ == "__main__":
    main()
