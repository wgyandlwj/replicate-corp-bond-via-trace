#!/usr/bin/env python3
"""Validate and normalize Compustat annual and quarterly fundamentals inputs.

This script validates only the Compustat fundamentals input files and writes
audit reports plus normalized input files when structural validation passes. It
does not link Compustat to TRACE returns, create a final panel, drop production
rows, construct scaled returns, cap, winsorize, or apply final filters.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import duckdb


EXPECTED_START_YEAR = 1999
EXPECTED_END_YEAR = 2021
TARGET_START = "2003-08"
TARGET_END = "2020-09"


DATASETS = {
    "annual": {
        "input_arg": "annual_input",
        "normalized_arg": "annual_normalized_output",
        "raw_view": "raw_funda",
        "norm_view": "normalized_funda",
        "suffix": "",
        "currency_candidates": ["curcd", "curncd"],
        "fyear_candidates": ["fyear"],
        "fqtr_candidates": [],
        "standard_fields": {
            "indfmt": ["indfmt"],
            "datafmt": ["datafmt"],
            "popsrc": ["popsrc"],
            "consol": ["consol"],
            "currency": ["curcd", "curncd"],
            "company_status": ["costat"],
        },
        "fields": {
            "assets": ["at"],
            "liabilities": ["lt"],
            "debt_current": ["dlc"],
            "debt_long_term": ["dltt"],
            "sales": ["sale", "revt"],
            "ebitda": ["ebitda"],
            "oibdp": ["oibdp"],
            "income": ["ni", "ib"],
            "book_equity": ["ceq", "seq"],
            "shares": ["csho"],
            "price": ["prcc_f", "prcc_c", "prc"],
            "market_value": ["mkvalt"],
            "sic": ["sic", "sich"],
            "naics": ["naics", "naicsh"],
            "cusip": ["cusip"],
        },
    },
    "quarterly": {
        "input_arg": "quarterly_input",
        "normalized_arg": "quarterly_normalized_output",
        "raw_view": "raw_fundq",
        "norm_view": "normalized_fundq",
        "suffix": "q",
        "currency_candidates": ["curcdq", "curncdq"],
        "fyear_candidates": ["fyearq"],
        "fqtr_candidates": ["fqtr"],
        "standard_fields": {
            "indfmt": ["indfmt"],
            "datafmt": ["datafmt"],
            "popsrc": ["popsrc"],
            "consol": ["consol"],
            "currency": ["curcdq", "curncdq"],
            "company_status": ["costat"],
        },
        "fields": {
            "assets": ["atq"],
            "liabilities": ["ltq"],
            "debt_current": ["dlcq"],
            "debt_long_term": ["dlttq"],
            "sales": ["saleq", "revtq"],
            "ebitda": ["ebitdaq"],
            "oibdp": ["oibdpq"],
            "income": ["niq", "ibq"],
            "book_equity": ["ceqq", "seqq"],
            "shares": ["cshoq"],
            "price": ["prccq"],
            "market_value": ["mkvaltq"],
            "sic": ["sic"],
            "naics": ["naics"],
            "cusip": ["cusip"],
        },
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate Compustat annual and quarterly fundamentals inputs."
    )
    parser.add_argument(
        "--annual-input",
        type=Path,
        default=Path("data/inputs/compustat/compustat_funda_1999_2021.csv"),
    )
    parser.add_argument(
        "--quarterly-input",
        type=Path,
        default=Path("data/inputs/compustat/compustat_fundq_1999_2021.csv"),
    )
    parser.add_argument(
        "--gvkey-upload",
        type=Path,
        default=Path("data/inputs/compustat/compustat_gvkey_upload_from_ccm.txt"),
    )
    parser.add_argument(
        "--ccm-link",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/firm_linkage/"
            "ccm_link_history_validated.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/compustat_fundamentals_validation"),
    )
    parser.add_argument(
        "--annual-normalized-output",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/compustat/"
            "compustat_funda_validated.csv"
        ),
    )
    parser.add_argument(
        "--quarterly-normalized-output",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/compustat/"
            "compustat_fundq_validated.csv"
        ),
    )
    parser.add_argument("--duckdb-memory-limit", default="8GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_compustat_fundamentals_validation_duckdb"),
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


def fetch_dicts(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, Any]]:
    result = con.execute(sql)
    columns = [item[0] for item in result.description]
    return [dict(zip(columns, row)) for row in result.fetchall()]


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


def numeric_expr(columns: dict[str, str], candidates: list[str]) -> str:
    return f"TRY_CAST({raw_text_expr(columns, candidates)} AS DOUBLE)"


def int_expr(columns: dict[str, str], candidates: list[str]) -> str:
    return f"TRY_CAST({raw_text_expr(columns, candidates)} AS BIGINT)"


def date_expr(columns: dict[str, str], candidates: list[str]) -> str:
    return f"TRY_CAST({raw_text_expr(columns, candidates)} AS DATE)"


def coalesce_numeric_expr(columns: dict[str, str], candidates: list[str]) -> str:
    pieces = [numeric_expr(columns, [candidate]) for candidate in candidates if find_column(columns, [candidate])]
    if not pieces:
        return "CAST(NULL AS DOUBLE)"
    return "COALESCE(" + ", ".join(pieces) + ")"


def coalesce_text_expr(columns: dict[str, str], candidates: list[str]) -> str:
    pieces = [raw_text_expr(columns, [candidate]) for candidate in candidates if find_column(columns, [candidate])]
    if not pieces:
        return "CAST(NULL AS VARCHAR)"
    return "COALESCE(" + ", ".join(pieces) + ")"


def fields_present(columns: dict[str, str], fields: dict[str, list[str]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for field_name, candidates in fields.items():
        present = [candidate for candidate in candidates if find_column(columns, [candidate])]
        out[field_name] = "|".join(present)
    return out


def create_raw_and_normalized_view(
    con: duckdb.DuckDBPyConnection,
    dataset: str,
    input_path: Path,
    columns: dict[str, str],
) -> None:
    spec = DATASETS[dataset]
    raw_view = spec["raw_view"]
    norm_view = spec["norm_view"]
    fields = spec["fields"]
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW {raw_view} AS
        SELECT
            row_number() OVER () AS source_row_number,
            *
        FROM read_csv_auto({qstr(input_path)}, all_varchar=true)
        """
    )
    assets = coalesce_numeric_expr(columns, fields["assets"])
    liabilities = coalesce_numeric_expr(columns, fields["liabilities"])
    debt_current = coalesce_numeric_expr(columns, fields["debt_current"])
    debt_long_term = coalesce_numeric_expr(columns, fields["debt_long_term"])
    price = coalesce_numeric_expr(columns, fields["price"])
    shares = coalesce_numeric_expr(columns, fields["shares"])
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW {norm_view} AS
        SELECT
            {qstr(dataset)} AS dataset,
            source_row_number,
            {raw_text_expr(columns, ['gvkey', 'GVKEY'])} AS gvkey,
            TRY_CAST({raw_text_expr(columns, ['gvkey', 'GVKEY'])} AS BIGINT) AS gvkey_numeric,
            {date_expr(columns, ['datadate', 'DATADATE'])} AS datadate,
            strftime({date_expr(columns, ['datadate', 'DATADATE'])}, '%Y-%m') AS year_month,
            EXTRACT(YEAR FROM {date_expr(columns, ['datadate', 'DATADATE'])})::BIGINT AS calendar_year,
            {int_expr(columns, spec['fyear_candidates'])} AS fiscal_year,
            {int_expr(columns, spec['fqtr_candidates'])} AS fiscal_quarter,
            {upper_text_expr(columns, ['indfmt'])} AS indfmt,
            {upper_text_expr(columns, ['datafmt'])} AS datafmt,
            {upper_text_expr(columns, ['popsrc'])} AS popsrc,
            {upper_text_expr(columns, ['consol'])} AS consol,
            {upper_text_expr(columns, spec['currency_candidates'])} AS currency,
            {upper_text_expr(columns, ['costat'])} AS company_status,
            {raw_text_expr(columns, ['conm'])} AS company_name,
            {upper_text_expr(columns, ['tic'])} AS ticker,
            {upper_text_expr(columns, ['cusip'])} AS cusip,
            {raw_text_expr(columns, ['cik'])} AS cik,
            {int_expr(columns, ['sic', 'sich'])} AS sic,
            {int_expr(columns, ['naics', 'naicsh'])} AS naics,
            {assets} AS assets,
            {liabilities} AS liabilities,
            {debt_current} AS debt_current,
            {debt_long_term} AS debt_long_term,
            CASE
                WHEN {debt_current} IS NULL AND {debt_long_term} IS NULL THEN NULL
                ELSE COALESCE({debt_current}, 0) + COALESCE({debt_long_term}, 0)
            END AS debt_total_candidate,
            {coalesce_numeric_expr(columns, fields['sales'])} AS sales,
            {coalesce_numeric_expr(columns, fields['ebitda'])} AS ebitda,
            {coalesce_numeric_expr(columns, fields['oibdp'])} AS oibdp,
            {coalesce_numeric_expr(columns, fields['income'])} AS income,
            {coalesce_numeric_expr(columns, fields['book_equity'])} AS book_equity,
            {shares} AS shares,
            {price} AS price,
            {coalesce_numeric_expr(columns, fields['market_value'])} AS market_value,
            CASE
                WHEN {price} IS NOT NULL AND {shares} IS NOT NULL
                THEN ABS({price}) * {shares}
                ELSE NULL
            END AS market_equity_price_shares_candidate,
            {raw_text_expr(columns, ['gvkey', 'GVKEY'])} AS raw_gvkey,
            {raw_text_expr(columns, ['datadate', 'DATADATE'])} AS raw_datadate
        FROM {raw_view}
        """
    )


def create_reference_views(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW ccm_gvkey_upload AS
        SELECT DISTINCT NULLIF(TRIM(column0), '') AS gvkey
        FROM read_csv({qstr(args.gvkey_upload)}, header=false, all_varchar=true)
        WHERE NULLIF(TRIM(column0), '') IS NOT NULL
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW ccm_link AS
        SELECT DISTINCT gvkey, TRY_CAST(permno AS BIGINT) AS permno
        FROM read_csv_auto({qstr(args.ccm_link)}, all_varchar=true)
        WHERE gvkey IS NOT NULL AND gvkey <> ''
        """
    )


def write_normalized_output(
    con: duckdb.DuckDBPyConnection,
    view_name: str,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"""
        COPY (
            SELECT
                dataset,
                gvkey,
                gvkey_numeric,
                datadate,
                year_month,
                calendar_year,
                fiscal_year,
                fiscal_quarter,
                indfmt,
                datafmt,
                popsrc,
                consol,
                currency,
                company_status,
                company_name,
                ticker,
                cusip,
                cik,
                sic,
                naics,
                assets,
                liabilities,
                debt_current,
                debt_long_term,
                debt_total_candidate,
                sales,
                ebitda,
                oibdp,
                income,
                book_equity,
                shares,
                price,
                market_value,
                market_equity_price_shares_candidate,
                source_row_number
            FROM {view_name}
            ORDER BY gvkey, datadate, fiscal_year, fiscal_quarter, source_row_number
        ) TO {qstr(path)} (HEADER, DELIMITER ',')
        """
    )
    print(f"Wrote {path}")


def dataset_manifest(
    con: duckdb.DuckDBPyConnection,
    dataset: str,
    input_path: Path,
    columns: dict[str, str],
    missing_required: list[str],
) -> dict[str, Any]:
    norm_view = DATASETS[dataset]["norm_view"]
    stats = fetch_one(
        con,
        f"""
        WITH stats AS (
            SELECT
                COUNT(*) AS n_rows,
                COUNT(DISTINCT gvkey) AS n_unique_gvkey,
                MIN(datadate) AS first_datadate,
                MAX(datadate) AS last_datadate,
                MIN(calendar_year) AS first_calendar_year,
                MAX(calendar_year) AS last_calendar_year,
                SUM(CASE WHEN gvkey IS NULL OR gvkey = '' THEN 1 ELSE 0 END) AS n_missing_gvkey,
                SUM(CASE WHEN raw_gvkey IS NOT NULL AND gvkey_numeric IS NULL THEN 1 ELSE 0 END) AS n_bad_gvkey,
                SUM(CASE WHEN raw_datadate IS NULL OR datadate IS NULL THEN 1 ELSE 0 END) AS n_bad_datadate
            FROM {norm_view}
        ),
        dup AS (
            SELECT
                COUNT(*) AS n_duplicate_gvkey_datadate_groups,
                COALESCE(SUM(n_rows - 1), 0)::BIGINT AS n_duplicate_gvkey_datadate_extra_rows
            FROM (
                SELECT gvkey, datadate, COUNT(*) AS n_rows
                FROM {norm_view}
                WHERE gvkey IS NOT NULL AND datadate IS NOT NULL
                GROUP BY 1, 2
                HAVING COUNT(*) > 1
            )
        ),
        upload AS (
            SELECT COUNT(DISTINCT gvkey) AS n_upload_gvkey FROM ccm_gvkey_upload
        ),
        coverage AS (
            SELECT
                COUNT(DISTINCT u.gvkey) FILTER (WHERE n.gvkey IS NOT NULL) AS n_upload_gvkey_in_dataset,
                COUNT(DISTINCT u.gvkey) FILTER (WHERE n.gvkey IS NULL) AS n_upload_gvkey_missing_dataset
            FROM ccm_gvkey_upload u
            LEFT JOIN {norm_view} n ON u.gvkey = n.gvkey
        ),
        years AS (
            SELECT
                COUNT(DISTINCT calendar_year) FILTER (
                    WHERE calendar_year BETWEEN {EXPECTED_START_YEAR} AND {EXPECTED_END_YEAR}
                ) AS n_expected_years_present
            FROM {norm_view}
        )
        SELECT *
        FROM stats, dup, upload, coverage, years
        """
    )
    field_present = fields_present(columns, DATASETS[dataset]["fields"])
    standard_present = fields_present(columns, DATASETS[dataset]["standard_fields"])
    row = {
        "dataset": dataset,
        "input_path": str(input_path),
        "file_exists": input_path.exists(),
        "required_columns_present": not missing_required,
        "missing_required_columns": "|".join(missing_required),
        "field_columns_present": ";".join(
            f"{key}={value}" for key, value in field_present.items() if value
        ),
        "field_columns_missing": "|".join(
            key for key, value in field_present.items() if not value
        ),
        "standard_filter_columns_present": ";".join(
            f"{key}={value}" for key, value in standard_present.items() if value
        ),
        "standard_filter_columns_missing": "|".join(
            key for key, value in standard_present.items() if not value
        ),
    }
    row.update(stats)
    return row


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path, label in [
        (args.annual_input, "Compustat annual input"),
        (args.quarterly_input, "Compustat quarterly input"),
        (args.gvkey_upload, "CCM GVKEY upload"),
        (args.ccm_link, "validated CCM link history"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")

    annual_header = csv_header(args.annual_input)
    quarterly_header = csv_header(args.quarterly_input)
    annual_columns = header_lookup(annual_header)
    quarterly_columns = header_lookup(quarterly_header)
    column_maps = {"annual": annual_columns, "quarterly": quarterly_columns}
    input_paths = {"annual": args.annual_input, "quarterly": args.quarterly_input}
    missing_required = {
        dataset: [
            column
            for column in ["gvkey", "datadate"]
            if find_column(column_maps[dataset], [column]) is None
        ]
        for dataset in DATASETS
    }

    con = duckdb.connect()
    configure_duckdb(con, args)
    create_reference_views(con, args)
    create_raw_and_normalized_view(con, "annual", args.annual_input, annual_columns)
    create_raw_and_normalized_view(con, "quarterly", args.quarterly_input, quarterly_columns)

    manifest_rows = [
        dataset_manifest(
            con,
            dataset,
            input_paths[dataset],
            column_maps[dataset],
            missing_required[dataset],
        )
        for dataset in ["annual", "quarterly"]
    ]
    structural_pass = all(
        not missing_required[row["dataset"]]
        and to_int(row["n_missing_gvkey"]) == 0
        and to_int(row["n_bad_gvkey"]) == 0
        and to_int(row["n_bad_datadate"]) == 0
        and to_int(row["n_expected_years_present"]) == EXPECTED_END_YEAR - EXPECTED_START_YEAR + 1
        for row in manifest_rows
    )
    validation_status = "PASS" if structural_pass else "FAIL"
    for row in manifest_rows:
        row["validation_status"] = validation_status
        row["normalized_output_path"] = (
            str(getattr(args, DATASETS[row["dataset"]]["normalized_arg"]))
            if structural_pass
            else ""
        )
    if structural_pass:
        write_normalized_output(con, "normalized_funda", args.annual_normalized_output)
        write_normalized_output(con, "normalized_fundq", args.quarterly_normalized_output)

    manifest_columns = [
        "dataset",
        "input_path",
        "file_exists",
        "required_columns_present",
        "missing_required_columns",
        "field_columns_present",
        "field_columns_missing",
        "standard_filter_columns_present",
        "standard_filter_columns_missing",
        "n_rows",
        "n_unique_gvkey",
        "first_datadate",
        "last_datadate",
        "first_calendar_year",
        "last_calendar_year",
        "n_missing_gvkey",
        "n_bad_gvkey",
        "n_bad_datadate",
        "n_duplicate_gvkey_datadate_groups",
        "n_duplicate_gvkey_datadate_extra_rows",
        "n_upload_gvkey",
        "n_upload_gvkey_in_dataset",
        "n_upload_gvkey_missing_dataset",
        "n_expected_years_present",
        "validation_status",
        "normalized_output_path",
    ]
    write_dict_report(
        args.output_dir / "compustat_fundamentals_input_manifest.csv",
        manifest_rows,
        manifest_columns,
    )

    combined_union = """
        SELECT * FROM normalized_funda
        UNION ALL
        SELECT * FROM normalized_fundq
    """
    write_query_report(
        con,
        args.output_dir / "compustat_fundamentals_row_validation.csv",
        f"""
        WITH combined AS ({combined_union}),
        duplicate_rows AS (
            SELECT dataset, gvkey, datadate, COUNT(*) AS n_duplicate_rows
            FROM combined
            WHERE gvkey IS NOT NULL AND datadate IS NOT NULL
            GROUP BY 1, 2, 3
            HAVING COUNT(*) > 1
        )
        SELECT
            c.dataset,
            c.source_row_number,
            c.raw_gvkey,
            c.gvkey,
            c.gvkey_numeric,
            c.raw_datadate,
            c.datadate,
            c.year_month,
            c.calendar_year,
            c.fiscal_year,
            c.fiscal_quarter,
            c.indfmt,
            c.datafmt,
            c.popsrc,
            c.consol,
            c.currency,
            c.company_status,
            c.company_name,
            c.ticker,
            c.cusip,
            c.raw_gvkey IS NULL OR c.gvkey IS NULL OR c.gvkey = '' AS missing_gvkey_flag,
            c.raw_gvkey IS NOT NULL AND c.gvkey_numeric IS NULL AS bad_gvkey_flag,
            c.raw_datadate IS NULL OR c.datadate IS NULL AS bad_datadate_flag,
            COALESCE(d.n_duplicate_rows, 0) AS n_duplicate_gvkey_datadate_rows,
            CONCAT_WS(
                '|',
                CASE WHEN c.raw_gvkey IS NULL OR c.gvkey IS NULL OR c.gvkey = '' THEN 'missing_gvkey' END,
                CASE WHEN c.raw_gvkey IS NOT NULL AND c.gvkey_numeric IS NULL THEN 'bad_gvkey' END,
                CASE WHEN c.raw_datadate IS NULL OR c.datadate IS NULL THEN 'bad_datadate' END,
                CASE WHEN COALESCE(d.n_duplicate_rows, 0) > 1 THEN 'duplicate_gvkey_datadate' END
            ) AS warning_reason
        FROM combined c
        LEFT JOIN duplicate_rows d
            ON c.dataset = d.dataset
            AND c.gvkey = d.gvkey
            AND c.datadate IS NOT DISTINCT FROM d.datadate
        ORDER BY c.dataset, c.gvkey, c.datadate, c.source_row_number
        """,
    )

    write_query_report(
        con,
        args.output_dir / "compustat_fundamentals_duplicate_gvkey_datadate.csv",
        f"""
        WITH combined AS ({combined_union})
        SELECT
            dataset,
            gvkey,
            datadate,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT indfmt) AS n_indfmt,
            COUNT(DISTINCT datafmt) AS n_datafmt,
            COUNT(DISTINCT popsrc) AS n_popsrc,
            COUNT(DISTINCT consol) AS n_consol,
            COUNT(DISTINCT currency) AS n_currency,
            COUNT(DISTINCT company_status) AS n_company_status,
            string_agg(DISTINCT indfmt, '|') FILTER (WHERE indfmt IS NOT NULL) AS indfmt_values,
            string_agg(DISTINCT datafmt, '|') FILTER (WHERE datafmt IS NOT NULL) AS datafmt_values,
            string_agg(DISTINCT popsrc, '|') FILTER (WHERE popsrc IS NOT NULL) AS popsrc_values,
            string_agg(DISTINCT consol, '|') FILTER (WHERE consol IS NOT NULL) AS consol_values
        FROM combined
        WHERE gvkey IS NOT NULL AND datadate IS NOT NULL
        GROUP BY 1, 2, 3
        HAVING COUNT(*) > 1
        ORDER BY dataset, n_rows DESC, gvkey, datadate
        """,
    )

    write_query_report(
        con,
        args.output_dir / "compustat_fundamentals_year_coverage.csv",
        f"""
        WITH combined AS ({combined_union})
        SELECT
            dataset,
            calendar_year,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT gvkey) AS n_unique_gvkey,
            SUM(CASE WHEN assets IS NOT NULL THEN 1 ELSE 0 END) AS n_assets,
            SUM(CASE WHEN sales IS NOT NULL THEN 1 ELSE 0 END) AS n_sales,
            SUM(CASE WHEN book_equity IS NOT NULL THEN 1 ELSE 0 END) AS n_book_equity,
            SUM(CASE WHEN price IS NOT NULL THEN 1 ELSE 0 END) AS n_price,
            SUM(CASE WHEN shares IS NOT NULL THEN 1 ELSE 0 END) AS n_shares,
            SUM(CASE WHEN market_equity_price_shares_candidate IS NOT NULL THEN 1 ELSE 0 END) AS n_market_equity_computable
        FROM combined
        GROUP BY 1, 2
        ORDER BY dataset, calendar_year
        """,
    )

    write_query_report(
        con,
        args.output_dir / "compustat_fundamentals_gvkey_coverage.csv",
        """
        WITH annual AS (
            SELECT
                gvkey,
                COUNT(*) AS n_annual_rows,
                MIN(datadate) AS first_annual_datadate,
                MAX(datadate) AS last_annual_datadate,
                COUNT(DISTINCT calendar_year) AS n_annual_years,
                SUM(CASE WHEN assets IS NOT NULL THEN 1 ELSE 0 END) AS n_annual_assets,
                SUM(CASE WHEN sales IS NOT NULL THEN 1 ELSE 0 END) AS n_annual_sales,
                SUM(CASE WHEN book_equity IS NOT NULL THEN 1 ELSE 0 END) AS n_annual_book_equity,
                SUM(CASE WHEN market_equity_price_shares_candidate IS NOT NULL THEN 1 ELSE 0 END) AS n_annual_market_equity
            FROM normalized_funda
            GROUP BY gvkey
        ),
        quarterly AS (
            SELECT
                gvkey,
                COUNT(*) AS n_quarterly_rows,
                MIN(datadate) AS first_quarterly_datadate,
                MAX(datadate) AS last_quarterly_datadate,
                COUNT(DISTINCT year_month) AS n_quarterly_months,
                SUM(CASE WHEN assets IS NOT NULL THEN 1 ELSE 0 END) AS n_quarterly_assets,
                SUM(CASE WHEN sales IS NOT NULL THEN 1 ELSE 0 END) AS n_quarterly_sales,
                SUM(CASE WHEN book_equity IS NOT NULL THEN 1 ELSE 0 END) AS n_quarterly_book_equity,
                SUM(CASE WHEN market_equity_price_shares_candidate IS NOT NULL THEN 1 ELSE 0 END) AS n_quarterly_market_equity
            FROM normalized_fundq
            GROUP BY gvkey
        ),
        ccm AS (
            SELECT gvkey, COUNT(DISTINCT permno) AS n_ccm_permno
            FROM ccm_link
            GROUP BY gvkey
        )
        SELECT
            u.gvkey,
            c.n_ccm_permno,
            a.n_annual_rows,
            a.first_annual_datadate,
            a.last_annual_datadate,
            a.n_annual_years,
            a.n_annual_assets,
            a.n_annual_sales,
            a.n_annual_book_equity,
            a.n_annual_market_equity,
            q.n_quarterly_rows,
            q.first_quarterly_datadate,
            q.last_quarterly_datadate,
            q.n_quarterly_months,
            q.n_quarterly_assets,
            q.n_quarterly_sales,
            q.n_quarterly_book_equity,
            q.n_quarterly_market_equity,
            a.gvkey IS NOT NULL AS in_annual_flag,
            q.gvkey IS NOT NULL AS in_quarterly_flag,
            a.gvkey IS NOT NULL AND q.gvkey IS NOT NULL AS in_both_flag
        FROM ccm_gvkey_upload u
        LEFT JOIN annual a ON u.gvkey = a.gvkey
        LEFT JOIN quarterly q ON u.gvkey = q.gvkey
        LEFT JOIN ccm c ON u.gvkey = c.gvkey
        ORDER BY u.gvkey
        """,
    )

    field_rows: list[dict[str, Any]] = []
    for dataset in ["annual", "quarterly"]:
        view = DATASETS[dataset]["norm_view"]
        fields = [
            "assets",
            "liabilities",
            "debt_current",
            "debt_long_term",
            "debt_total_candidate",
            "sales",
            "ebitda",
            "oibdp",
            "income",
            "book_equity",
            "shares",
            "price",
            "market_value",
            "market_equity_price_shares_candidate",
            "sic",
            "naics",
            "cusip",
            "indfmt",
            "datafmt",
            "popsrc",
            "consol",
            "currency",
            "company_status",
        ]
        for field in fields:
            row = fetch_one(
                con,
                f"""
                SELECT
                    {qstr(dataset)} AS dataset,
                    {qstr(field)} AS field_or_characteristic,
                    COUNT(*) AS n_rows,
                    SUM(CASE WHEN {field} IS NOT NULL THEN 1 ELSE 0 END) AS availability_rows,
                    AVG(CASE WHEN {field} IS NOT NULL THEN 1.0 ELSE 0.0 END) AS availability_share,
                    COUNT(DISTINCT gvkey) FILTER (WHERE {field} IS NOT NULL) AS n_unique_gvkey_with_field,
                    COUNT(DISTINCT calendar_year) FILTER (WHERE {field} IS NOT NULL) AS n_unique_years_with_field
                FROM {view}
                """,
            )
            field_rows.append(row)
    write_dict_report(
        args.output_dir / "compustat_fundamentals_field_availability.csv",
        field_rows,
        [
            "dataset",
            "field_or_characteristic",
            "n_rows",
            "availability_rows",
            "availability_share",
            "n_unique_gvkey_with_field",
            "n_unique_years_with_field",
        ],
    )

    write_query_report(
        con,
        args.output_dir / "compustat_fundamentals_standard_filter_summary.csv",
        f"""
        WITH combined AS ({combined_union})
        SELECT
            dataset,
            indfmt,
            datafmt,
            popsrc,
            consol,
            currency,
            company_status,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT gvkey) AS n_unique_gvkey,
            MIN(datadate) AS first_datadate,
            MAX(datadate) AS last_datadate,
            SUM(CASE WHEN indfmt = 'INDL' AND datafmt = 'STD' AND consol = 'C' THEN 1 ELSE 0 END) AS n_standard_indl_std_c_rows
        FROM combined
        GROUP BY 1, 2, 3, 4, 5, 6, 7
        ORDER BY dataset, n_rows DESC
        """,
    )

    annual_manifest = next(row for row in manifest_rows if row["dataset"] == "annual")
    quarterly_manifest = next(row for row in manifest_rows if row["dataset"] == "quarterly")
    coverage_summary = fetch_one(
        con,
        """
        WITH annual AS (SELECT DISTINCT gvkey FROM normalized_funda),
        quarterly AS (SELECT DISTINCT gvkey FROM normalized_fundq)
        SELECT
            COUNT(DISTINCT u.gvkey) AS n_upload_gvkey,
            COUNT(DISTINCT u.gvkey) FILTER (WHERE a.gvkey IS NOT NULL) AS n_upload_gvkey_in_annual,
            COUNT(DISTINCT u.gvkey) FILTER (WHERE q.gvkey IS NOT NULL) AS n_upload_gvkey_in_quarterly,
            COUNT(DISTINCT u.gvkey) FILTER (WHERE a.gvkey IS NOT NULL AND q.gvkey IS NOT NULL) AS n_upload_gvkey_in_both,
            COUNT(DISTINCT u.gvkey) FILTER (WHERE a.gvkey IS NULL OR q.gvkey IS NULL) AS n_upload_gvkey_missing_either
        FROM ccm_gvkey_upload u
        LEFT JOIN annual a ON u.gvkey = a.gvkey
        LEFT JOIN quarterly q ON u.gvkey = q.gvkey
        """,
    )
    summary_text = f"""Compustat fundamentals input validation summary

Validation status: {validation_status}

Inputs:
- annual: {args.annual_input}
- quarterly: {args.quarterly_input}
- GVKEY upload: {args.gvkey_upload}
- validated CCM link history: {args.ccm_link}

Normalized outputs:
- annual: {args.annual_normalized_output if structural_pass else 'not written'}
- quarterly: {args.quarterly_normalized_output if structural_pass else 'not written'}

Annual:
- rows: {to_int(annual_manifest['n_rows']):,}
- unique GVKEYs: {to_int(annual_manifest['n_unique_gvkey']):,}
- date coverage: {annual_manifest['first_datadate']} through {annual_manifest['last_datadate']}
- calendar years present in 1999-2021: {to_int(annual_manifest['n_expected_years_present']):,} / 23
- missing/bad GVKEY rows: {to_int(annual_manifest['n_missing_gvkey']):,} / {to_int(annual_manifest['n_bad_gvkey']):,}
- bad datadate rows: {to_int(annual_manifest['n_bad_datadate']):,}
- duplicate GVKEY+DATADATE groups: {to_int(annual_manifest['n_duplicate_gvkey_datadate_groups']):,}
- uploaded GVKEYs covered: {to_int(annual_manifest['n_upload_gvkey_in_dataset']):,} / {to_int(annual_manifest['n_upload_gvkey']):,}

Quarterly:
- rows: {to_int(quarterly_manifest['n_rows']):,}
- unique GVKEYs: {to_int(quarterly_manifest['n_unique_gvkey']):,}
- date coverage: {quarterly_manifest['first_datadate']} through {quarterly_manifest['last_datadate']}
- calendar years present in 1999-2021: {to_int(quarterly_manifest['n_expected_years_present']):,} / 23
- missing/bad GVKEY rows: {to_int(quarterly_manifest['n_missing_gvkey']):,} / {to_int(quarterly_manifest['n_bad_gvkey']):,}
- bad datadate rows: {to_int(quarterly_manifest['n_bad_datadate']):,}
- duplicate GVKEY+DATADATE groups: {to_int(quarterly_manifest['n_duplicate_gvkey_datadate_groups']):,}
- uploaded GVKEYs covered: {to_int(quarterly_manifest['n_upload_gvkey_in_dataset']):,} / {to_int(quarterly_manifest['n_upload_gvkey']):,}

GVKEY coverage:
- upload GVKEYs: {to_int(coverage_summary['n_upload_gvkey']):,}
- covered in annual: {to_int(coverage_summary['n_upload_gvkey_in_annual']):,}
- covered in quarterly: {to_int(coverage_summary['n_upload_gvkey_in_quarterly']):,}
- covered in both: {to_int(coverage_summary['n_upload_gvkey_in_both']):,}
- missing either annual or quarterly: {to_int(coverage_summary['n_upload_gvkey_missing_either']):,}

Notes:
- Normalized outputs retain all rows and do not apply Compustat standard filters.
- Standard filter fields are reported for audit only.
- This script does not link Compustat to TRACE returns.
"""
    write_text(args.output_dir / "compustat_fundamentals_validation_summary.txt", summary_text)

    print("\nCompustat fundamentals input validation complete.")
    print(f"Validation status: {validation_status}")
    print(
        "Annual rows/GVKEYs: "
        f"{to_int(annual_manifest['n_rows']):,} / {to_int(annual_manifest['n_unique_gvkey']):,}"
    )
    print(
        "Quarterly rows/GVKEYs: "
        f"{to_int(quarterly_manifest['n_rows']):,} / {to_int(quarterly_manifest['n_unique_gvkey']):,}"
    )
    print(
        "Upload GVKEYs covered annual/quarterly/both: "
        f"{to_int(coverage_summary['n_upload_gvkey_in_annual']):,} / "
        f"{to_int(coverage_summary['n_upload_gvkey_in_quarterly']):,} / "
        f"{to_int(coverage_summary['n_upload_gvkey_in_both']):,}"
    )
    print(
        "Duplicate GVKEY+DATADATE groups annual/quarterly: "
        f"{to_int(annual_manifest['n_duplicate_gvkey_datadate_groups']):,} / "
        f"{to_int(quarterly_manifest['n_duplicate_gvkey_datadate_groups']):,}"
    )
    print(f"Reports: {args.output_dir}")
    print(f"Annual normalized output: {args.annual_normalized_output if structural_pass else 'not written'}")
    print(f"Quarterly normalized output: {args.quarterly_normalized_output if structural_pass else 'not written'}")


if __name__ == "__main__":
    main()
