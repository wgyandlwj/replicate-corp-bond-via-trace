#!/usr/bin/env python3
"""Validate and normalize CRSP Daily Stock input.

This script validates only the CRSP daily stock input layer and writes audit
reports plus a normalized Parquet file when structural validation passes. It
does not link to TRACE, create a final panel, drop rows, construct daily
volatility/beta/VIX-beta/distance-to-default variables, construct scaled
returns, cap, winsorize, or apply final filters.
"""

from __future__ import annotations

import argparse
import csv
import zipfile
from pathlib import Path
from typing import Any

import duckdb


EXPECTED_START = "2001-01-01"
EXPECTED_END = "2020-12-31"
TARGET_START = "2003-08"
TARGET_END = "2020-09"

FIELD_CANDIDATES = {
    "permno": ["permno", "PERMNO"],
    "permco": ["permco", "PERMCO"],
    "date": ["date", "DATE", "caldt", "CALDT"],
    "shrcd": ["shrcd", "SHRCD"],
    "exchcd": ["exchcd", "EXCHCD"],
    "siccd": ["siccd", "SICCD", "hsiccd", "HSICCD"],
    "ncusip": ["ncusip", "NCUSIP"],
    "cusip": ["cusip", "CUSIP"],
    "ticker": ["ticker", "TICKER", "tsymbol", "TSYMBOL"],
    "comnam": ["comnam", "COMNAM"],
    "ret": ["ret", "RET"],
    "retx": ["retx", "RETX"],
    "dlret": ["dlret", "DLRET"],
    "prc": ["prc", "PRC"],
    "vol": ["vol", "VOL"],
    "shrout": ["shrout", "SHROUT"],
    "bid": ["bid", "BID"],
    "ask": ["ask", "ASK"],
    "bidlo": ["bidlo", "BIDLO"],
    "askhi": ["askhi", "ASKHI"],
    "openprc": ["openprc", "OPENPRC"],
    "numtrd": ["numtrd", "NUMTRD"],
}

REQUIRED_FIELDS = ["permno", "date", "ret", "prc", "vol"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate CRSP Daily Stock input.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/inputs/crsp_stock"),
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        default=Path("data/inputs/crsp_stock/crsp_daily_stock_2001_2020.csv"),
    )
    parser.add_argument(
        "--permno-upload",
        type=Path,
        default=Path("data/inputs/crsp_stock/crsp_monthly_stock_permno_upload.txt"),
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
        default=Path("data/audit/phase2/crsp_daily_stock_validation"),
    )
    parser.add_argument(
        "--normalized-output",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/"
            "crsp_daily_stock_validated.parquet"
        ),
    )
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_crsp_daily_stock_validation_duckdb"),
    )
    parser.add_argument(
        "--zip-extract-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_crsp_daily_stock_zip_extract"),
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


def discover_input_paths(args: argparse.Namespace) -> list[Path]:
    if args.input_path.exists():
        return [args.input_path]
    patterns = [
        "crsp_daily_stock_*.csv",
        "crsp_daily_stock_*.csv.gz",
        "crsp_daily_stock_*.zip",
    ]
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(sorted(args.input_dir.glob(pattern)))
    return paths


def prepare_paths(paths: list[Path], extract_dir: Path) -> list[Path]:
    prepared: list[Path] = []
    extract_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        if path.suffix.lower() != ".zip":
            prepared.append(path)
            continue
        with zipfile.ZipFile(path) as zf:
            members = [
                item
                for item in zf.namelist()
                if item.lower().endswith(".csv") and not item.endswith("/")
            ]
            if not members:
                raise ValueError(f"No CSV member found in zip input: {path}")
            for member in members:
                out_path = extract_dir / Path(member).name
                if not out_path.exists():
                    with zf.open(member) as source, out_path.open("wb") as target:
                        target.write(source.read())
                prepared.append(out_path)
    return prepared


def duckdb_path_literal(paths: list[Path]) -> str:
    if len(paths) == 1:
        return qstr(paths[0])
    return "[" + ", ".join(qstr(path) for path in paths) + "]"


def connect(args: argparse.Namespace) -> duckdb.DuckDBPyConnection:
    args.duckdb_temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = {qstr(args.duckdb_memory_limit)}")
    con.execute(f"SET temp_directory = {qstr(args.duckdb_temp_dir)}")
    con.execute("SET preserve_insertion_order = false")
    return con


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
            writer.writerow({column: csv_value(row.get(column)) for column in columns})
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


def detect_columns(con: duckdb.DuckDBPyConnection, paths: list[Path]) -> list[str]:
    path_literal = duckdb_path_literal(paths)
    rows = con.execute(
        f"""
        DESCRIBE SELECT *
        FROM read_csv_auto({path_literal}, all_varchar=true, union_by_name=true, filename=true)
        LIMIT 0
        """
    ).fetchall()
    return [row[0] for row in rows]


def build_mapping(columns: list[str]) -> dict[str, str | None]:
    by_lower = {column.lower(): column for column in columns}
    mapping: dict[str, str | None] = {}
    for field, candidates in FIELD_CANDIDATES.items():
        mapped = None
        for candidate in candidates:
            if candidate.lower() in by_lower:
                mapped = by_lower[candidate.lower()]
                break
        mapping[field] = mapped
    return mapping


def mapped_expr(mapping: dict[str, str | None], field: str, cast_type: str | None = None) -> str:
    column = mapping.get(field)
    if column is None:
        return f"CAST(NULL AS {cast_type or 'VARCHAR'})"
    expr = qident(column)
    if cast_type is None:
        return expr
    return f"TRY_CAST({expr} AS {cast_type})"


def raw_expr(mapping: dict[str, str | None], field: str) -> str:
    column = mapping.get(field)
    if column is None:
        return "CAST(NULL AS VARCHAR)"
    return qident(column)


def structural_validation(mapping: dict[str, str | None]) -> tuple[bool, list[str]]:
    missing = [field for field in REQUIRED_FIELDS if mapping.get(field) is None]
    return not missing, missing


def create_reference_tables(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE uploaded_permnos AS
        SELECT DISTINCT TRY_CAST(column0 AS BIGINT) AS permno
        FROM read_csv_auto({qstr(args.permno_upload)}, header=false, all_varchar=true)
        WHERE TRY_CAST(column0 AS BIGINT) IS NOT NULL
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE monthly_permnos AS
        SELECT DISTINCT TRY_CAST(permno AS BIGINT) AS permno
        FROM read_csv_auto({qstr(args.monthly_stock)}, all_varchar=true)
        WHERE TRY_CAST(permno AS BIGINT) IS NOT NULL
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE header_permnos AS
        SELECT DISTINCT TRY_CAST(permno AS BIGINT) AS permno
        FROM read_csv_auto({qstr(args.stock_header)}, all_varchar=true)
        WHERE TRY_CAST(permno AS BIGINT) IS NOT NULL
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE names_permnos AS
        SELECT DISTINCT TRY_CAST(permno AS BIGINT) AS permno
        FROM read_csv_auto({qstr(args.stock_events_names)}, all_varchar=true)
        WHERE TRY_CAST(permno AS BIGINT) IS NOT NULL
        """
    )


def normalize_daily_stock(
    con: duckdb.DuckDBPyConnection,
    paths: list[Path],
    mapping: dict[str, str | None],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    path_literal = duckdb_path_literal(paths)
    source_sql = (
        f"read_csv_auto({path_literal}, all_varchar=true, union_by_name=true, filename=true)"
    )
    select_sql = f"""
        SELECT
            {mapped_expr(mapping, 'permno', 'BIGINT')} AS permno,
            {mapped_expr(mapping, 'permco', 'BIGINT')} AS permco,
            {mapped_expr(mapping, 'date', 'DATE')} AS date,
            strftime({mapped_expr(mapping, 'date', 'DATE')}, '%Y-%m') AS year_month,
            {mapped_expr(mapping, 'shrcd', 'BIGINT')} AS shrcd,
            {mapped_expr(mapping, 'exchcd', 'BIGINT')} AS exchcd,
            {mapped_expr(mapping, 'siccd', 'BIGINT')} AS siccd,
            UPPER(TRIM({raw_expr(mapping, 'ncusip')})) AS ncusip,
            UPPER(TRIM({raw_expr(mapping, 'cusip')})) AS cusip,
            UPPER(TRIM({raw_expr(mapping, 'ticker')})) AS ticker,
            TRIM({raw_expr(mapping, 'comnam')}) AS comnam,
            {mapped_expr(mapping, 'ret', 'DOUBLE')} AS ret,
            {raw_expr(mapping, 'ret')} AS ret_raw,
            {mapped_expr(mapping, 'retx', 'DOUBLE')} AS retx,
            {raw_expr(mapping, 'retx')} AS retx_raw,
            {mapped_expr(mapping, 'dlret', 'DOUBLE')} AS dlret,
            {raw_expr(mapping, 'dlret')} AS dlret_raw,
            {mapped_expr(mapping, 'prc', 'DOUBLE')} AS prc,
            {mapped_expr(mapping, 'vol', 'DOUBLE')} AS vol,
            {mapped_expr(mapping, 'shrout', 'DOUBLE')} AS shrout,
            CASE
                WHEN {mapped_expr(mapping, 'prc', 'DOUBLE')} IS NOT NULL
                 AND {mapped_expr(mapping, 'shrout', 'DOUBLE')} IS NOT NULL
                THEN abs({mapped_expr(mapping, 'prc', 'DOUBLE')}) * {mapped_expr(mapping, 'shrout', 'DOUBLE')}
                ELSE NULL
            END AS market_equity_raw_prc_shrout,
            {mapped_expr(mapping, 'bid', 'DOUBLE')} AS bid,
            {mapped_expr(mapping, 'ask', 'DOUBLE')} AS ask,
            {mapped_expr(mapping, 'bidlo', 'DOUBLE')} AS bidlo,
            {mapped_expr(mapping, 'askhi', 'DOUBLE')} AS askhi,
            {mapped_expr(mapping, 'openprc', 'DOUBLE')} AS openprc,
            {mapped_expr(mapping, 'numtrd', 'DOUBLE')} AS numtrd,
            filename AS source_file
        FROM {source_sql}
    """
    con.execute(f"COPY ({select_sql}) TO {qstr(output_path)} (FORMAT PARQUET)")
    print(f"Wrote {output_path}")


def write_manifest_report(
    con: duckdb.DuckDBPyConnection,
    args: argparse.Namespace,
    detected_paths: list[Path],
    missing_required: list[str],
    validation_status: str,
) -> dict[str, Any]:
    row = fetch_one(
        con,
        f"""
        WITH daily AS (
            SELECT * FROM read_parquet({qstr(args.normalized_output)})
        ),
        uploaded AS (
            SELECT COUNT(*) AS n_uploaded_permnos FROM uploaded_permnos
        ),
        uploaded_present AS (
            SELECT COUNT(*) AS n_uploaded_permnos_present
            FROM uploaded_permnos u
            WHERE EXISTS (SELECT 1 FROM daily d WHERE d.permno = u.permno)
        )
        SELECT
            COUNT(*) AS n_rows,
            COUNT(DISTINCT permno) AS n_unique_permno,
            COUNT(DISTINCT permco) AS n_unique_permco,
            MIN(date) AS first_date,
            MAX(date) AS last_date,
            (SELECT n_uploaded_permnos FROM uploaded) AS n_uploaded_permnos,
            (SELECT n_uploaded_permnos_present FROM uploaded_present) AS n_uploaded_permnos_present
        FROM daily
        """
    )
    row["input_paths_detected"] = ";".join(str(path) for path in detected_paths)
    row["n_files"] = len(detected_paths)
    row["expected_date_start"] = EXPECTED_START
    row["expected_date_end"] = EXPECTED_END
    row["n_uploaded_permnos_missing"] = (
        to_int(row["n_uploaded_permnos"]) - to_int(row["n_uploaded_permnos_present"])
    )
    row["validation_status"] = validation_status
    row["missing_required_fields"] = ";".join(missing_required)
    columns = [
        "input_paths_detected",
        "n_files",
        "n_rows",
        "n_unique_permno",
        "n_unique_permco",
        "first_date",
        "last_date",
        "expected_date_start",
        "expected_date_end",
        "n_uploaded_permnos",
        "n_uploaded_permnos_present",
        "n_uploaded_permnos_missing",
        "missing_required_fields",
        "validation_status",
    ]
    write_dict_report(args.output_dir / "crsp_daily_stock_input_manifest.csv", [row], columns)
    return row


def write_period_coverage(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    write_query_report(
        con,
        args.output_dir / "crsp_daily_stock_period_coverage.csv",
        f"""
        SELECT
            year(date)::BIGINT AS year,
            month(date)::BIGINT AS month,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT permno) AS n_unique_permno,
            COUNT(DISTINCT permco) AS n_unique_permco,
            COUNT(ret) AS n_parseable_returns,
            SUM(CASE WHEN ret_raw IS NULL OR TRIM(ret_raw) = '' THEN 1 ELSE 0 END) AS n_missing_returns,
            SUM(CASE WHEN ret_raw IS NOT NULL AND TRIM(ret_raw) <> '' AND ret IS NULL THEN 1 ELSE 0 END) AS n_nonnumeric_return_codes,
            COUNT(prc) AS n_price_available,
            COUNT(vol) AS n_volume_available,
            COUNT(shrout) AS n_shares_available
        FROM read_parquet({qstr(args.normalized_output)})
        GROUP BY year(date), month(date)
        ORDER BY year, month
        """,
    )


def write_permno_coverage(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    write_query_report(
        con,
        args.output_dir / "crsp_daily_stock_permno_coverage.csv",
        f"""
        WITH daily AS (
            SELECT
                permno,
                MIN(date) AS first_date,
                MAX(date) AS last_date,
                COUNT(*) AS n_trading_days,
                COUNT(ret) AS n_parseable_returns,
                SUM(CASE WHEN ret_raw IS NULL OR TRIM(ret_raw) = '' THEN 1 ELSE 0 END) AS n_missing_returns,
                SUM(CASE WHEN ret_raw IS NOT NULL AND TRIM(ret_raw) <> '' AND ret IS NULL THEN 1 ELSE 0 END) AS n_nonnumeric_return_codes
            FROM read_parquet({qstr(args.normalized_output)})
            GROUP BY permno
        )
        SELECT
            u.permno,
            d.permno IS NOT NULL AS present_in_daily,
            d.first_date,
            d.last_date,
            COALESCE(d.n_trading_days, 0) AS n_trading_days,
            COALESCE(d.n_parseable_returns, 0) AS n_parseable_returns,
            COALESCE(d.n_missing_returns, 0) AS n_missing_returns,
            COALESCE(d.n_nonnumeric_return_codes, 0) AS n_nonnumeric_return_codes,
            m.permno IS NOT NULL AS present_in_monthly_stock,
            h.permno IS NOT NULL AS present_in_header,
            n.permno IS NOT NULL AS present_in_names
        FROM uploaded_permnos u
        LEFT JOIN daily d USING (permno)
        LEFT JOIN monthly_permnos m USING (permno)
        LEFT JOIN header_permnos h USING (permno)
        LEFT JOIN names_permnos n USING (permno)
        ORDER BY u.permno
        """,
    )


def stat_expr(column: str, prefix: str) -> str:
    return f"""
        COUNT({column}) AS n_{prefix},
        MIN({column}) AS min_{prefix},
        quantile_cont({column}, 0.01) AS p01_{prefix},
        quantile_cont({column}, 0.05) AS p05_{prefix},
        quantile_cont({column}, 0.50) AS median_{prefix},
        AVG({column}) AS mean_{prefix},
        quantile_cont({column}, 0.95) AS p95_{prefix},
        quantile_cont({column}, 0.99) AS p99_{prefix},
        MAX({column}) AS max_{prefix},
        stddev_samp({column}) AS std_{prefix}
    """


def write_distribution(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    write_query_report(
        con,
        args.output_dir / "crsp_daily_stock_return_price_distribution.csv",
        f"""
        SELECT
            COUNT(*) AS n,
            MIN(ret) AS min_daily_return,
            quantile_cont(ret, 0.01) AS p01_daily_return,
            quantile_cont(ret, 0.05) AS p05_daily_return,
            quantile_cont(ret, 0.50) AS median_daily_return,
            AVG(ret) AS mean_daily_return,
            quantile_cont(ret, 0.95) AS p95_daily_return,
            quantile_cont(ret, 0.99) AS p99_daily_return,
            MAX(ret) AS max_daily_return,
            stddev_samp(ret) AS std_daily_return,
            SUM(CASE WHEN abs(ret) > 0.20 THEN 1 ELSE 0 END) AS n_abs_return_gt_20pct,
            SUM(CASE WHEN abs(ret) > 0.50 THEN 1 ELSE 0 END) AS n_abs_return_gt_50pct,
            SUM(CASE WHEN abs(ret) > 1.00 THEN 1 ELSE 0 END) AS n_abs_return_gt_100pct,
            {stat_expr('prc', 'price')},
            {stat_expr('vol', 'volume')},
            {stat_expr('market_equity_raw_prc_shrout', 'market_equity')}
        FROM read_parquet({qstr(args.normalized_output)})
        """,
    )


def write_duplicates(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    write_query_report(
        con,
        args.output_dir / "crsp_daily_stock_duplicate_rows.csv",
        f"""
        SELECT
            permno,
            date,
            COUNT(*) AS n_rows,
            string_agg(DISTINCT CAST(permco AS VARCHAR), '|') AS sample_permco,
            string_agg(DISTINCT cusip, '|') FILTER (WHERE cusip IS NOT NULL AND cusip <> '') AS sample_cusip,
            string_agg(DISTINCT ticker, '|') FILTER (WHERE ticker IS NOT NULL AND ticker <> '') AS sample_ticker,
            MIN(ret_raw) AS sample_ret_raw,
            MIN(prc) AS sample_prc,
            MIN(vol) AS sample_vol
        FROM read_parquet({qstr(args.normalized_output)})
        GROUP BY permno, date
        HAVING COUNT(*) > 1
        ORDER BY n_rows DESC, permno, date
        """,
    )


def write_identifier_availability(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    fields = [
        ("permno", "permno IS NOT NULL"),
        ("permco", "permco IS NOT NULL"),
        ("cusip", "cusip IS NOT NULL AND cusip <> ''"),
        ("ncusip", "ncusip IS NOT NULL AND ncusip <> ''"),
        ("ticker", "ticker IS NOT NULL AND ticker <> ''"),
        ("company_name", "comnam IS NOT NULL AND comnam <> ''"),
        ("share_code", "shrcd IS NOT NULL"),
        ("exchange_code", "exchcd IS NOT NULL"),
        ("sic", "siccd IS NOT NULL"),
        ("price", "prc IS NOT NULL"),
        ("return", "ret IS NOT NULL"),
        ("volume", "vol IS NOT NULL"),
        ("shares_outstanding", "shrout IS NOT NULL"),
        ("market_equity", "market_equity_raw_prc_shrout IS NOT NULL"),
    ]
    parts = []
    for field, condition in fields:
        parts.append(
            f"""
            SELECT
                {qstr(field)} AS field_name,
                COUNT(*) AS n_rows,
                SUM(CASE WHEN {condition} THEN 1 ELSE 0 END) AS n_available,
                AVG(CASE WHEN {condition} THEN 1.0 ELSE 0.0 END) AS availability_share
            FROM read_parquet({qstr(args.normalized_output)})
            """
        )
    write_query_report(
        con,
        args.output_dir / "crsp_daily_stock_identifier_availability.csv",
        "\nUNION ALL\n".join(parts) + "\nORDER BY field_name",
    )


def write_summary(
    con: duckdb.DuckDBPyConnection,
    args: argparse.Namespace,
    manifest: dict[str, Any],
    missing_required: list[str],
) -> None:
    diagnostics = fetch_one(
        con,
        f"""
        WITH daily AS (
            SELECT * FROM read_parquet({qstr(args.normalized_output)}
            )
        ),
        duplicates AS (
            SELECT COUNT(*) AS n_duplicate_permno_date_groups
            FROM (
                SELECT permno, date
                FROM daily
                GROUP BY permno, date
                HAVING COUNT(*) > 1
            )
        )
        SELECT
            COUNT(*) AS n_rows,
            SUM(CASE WHEN ret_raw IS NOT NULL AND TRIM(ret_raw) <> '' AND ret IS NULL THEN 1 ELSE 0 END) AS n_nonnumeric_return_codes,
            COUNT(market_equity_raw_prc_shrout) AS n_market_equity_computable,
            (SELECT n_duplicate_permno_date_groups FROM duplicates) AS n_duplicate_permno_date_groups
        FROM daily
        """
    )
    status = manifest["validation_status"]
    text = f"""CRSP Daily Stock Validation Summary

Validation status: {status}
Input path(s): {manifest['input_paths_detected']}
Rows: {to_int(manifest['n_rows']):,}
Unique PERMNOs: {to_int(manifest['n_unique_permno']):,}
Unique PERMCOs: {to_int(manifest['n_unique_permco']):,}
Date coverage: {manifest['first_date']} through {manifest['last_date']}
Expected date range: {EXPECTED_START} through {EXPECTED_END}
Uploaded PERMNOs present: {to_int(manifest['n_uploaded_permnos_present']):,} / {to_int(manifest['n_uploaded_permnos']):,}
Uploaded PERMNOs missing: {to_int(manifest['n_uploaded_permnos_missing']):,}
Duplicate PERMNO + date groups: {to_int(diagnostics['n_duplicate_permno_date_groups']):,}
Nonnumeric CRSP return-code rows: {to_int(diagnostics['n_nonnumeric_return_codes']):,}
Market equity computable rows: {to_int(diagnostics['n_market_equity_computable']):,}
Missing required fields: {', '.join(missing_required) if missing_required else 'none'}

Assessment:
- Direct CSV input is acceptable.
- Non-numeric CRSP return codes were preserved in raw return fields and set to
  null in numeric return fields.
- The normalized daily stock file is ready for future daily-equity
  characteristic construction, subject to the duplicate and coverage diagnostics
  in the audit reports.

Scope note:
- No TRACE linkage, daily volatility, beta, VIX beta, distance-to-default,
  final panel, scaled returns, caps, winsorization, or filters were constructed.
"""
    write_text(args.output_dir / "crsp_daily_stock_validation_summary.txt", text)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in [
        args.permno_upload,
        args.monthly_stock,
        args.stock_header,
        args.stock_events_names,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Required reference input not found: {path}")
    detected_paths = discover_input_paths(args)
    if not detected_paths:
        raise FileNotFoundError(f"No CRSP daily stock files found under {args.input_dir}")
    prepared_paths = prepare_paths(detected_paths, args.zip_extract_dir)
    con = connect(args)
    columns = detect_columns(con, prepared_paths)
    mapping = build_mapping(columns)
    structural_ok, missing_required = structural_validation(mapping)
    if not structural_ok:
        row = {
            "input_paths_detected": ";".join(str(path) for path in detected_paths),
            "n_files": len(detected_paths),
            "n_rows": 0,
            "n_unique_permno": 0,
            "n_unique_permco": 0,
            "first_date": "",
            "last_date": "",
            "expected_date_start": EXPECTED_START,
            "expected_date_end": EXPECTED_END,
            "n_uploaded_permnos": 0,
            "n_uploaded_permnos_present": 0,
            "n_uploaded_permnos_missing": 0,
            "missing_required_fields": ";".join(missing_required),
            "validation_status": "FAIL",
        }
        write_dict_report(
            args.output_dir / "crsp_daily_stock_input_manifest.csv",
            [row],
            list(row.keys()),
        )
        raise ValueError(f"Missing required CRSP daily stock fields: {missing_required}")

    create_reference_tables(con, args)
    normalize_daily_stock(con, prepared_paths, mapping, args.normalized_output)
    date_info = fetch_one(
        con,
        f"""
        SELECT MIN(date) AS first_date, MAX(date) AS last_date
        FROM read_parquet({qstr(args.normalized_output)})
        """
    )
    validation_status = "PASS"
    if str(date_info["last_date"]) < EXPECTED_END:
        validation_status = "PASS_WITH_WARNINGS"
    manifest = write_manifest_report(
        con,
        args,
        detected_paths,
        missing_required,
        validation_status,
    )
    write_period_coverage(con, args)
    write_permno_coverage(con, args)
    write_distribution(con, args)
    write_duplicates(con, args)
    write_identifier_availability(con, args)
    write_summary(con, args, manifest, missing_required)

    diagnostics = fetch_one(
        con,
        f"""
        SELECT
            COUNT(*) AS n_rows,
            COUNT(DISTINCT permno) AS n_permno,
            MIN(date) AS first_date,
            MAX(date) AS last_date,
            SUM(CASE WHEN ret_raw IS NOT NULL AND TRIM(ret_raw) <> '' AND ret IS NULL THEN 1 ELSE 0 END) AS n_nonnumeric_return_codes,
            COUNT(market_equity_raw_prc_shrout) AS n_market_equity
        FROM read_parquet({qstr(args.normalized_output)})
        """
    )
    duplicate_groups = fetch_one(
        con,
        f"""
        SELECT COUNT(*) AS n_duplicate_groups
        FROM (
            SELECT permno, date
            FROM read_parquet({qstr(args.normalized_output)})
            GROUP BY permno, date
            HAVING COUNT(*) > 1
        )
        """
    )
    print("CRSP daily stock validation complete.")
    print(f"Validation status: {validation_status}")
    print(f"Input path(s): {';'.join(str(path) for path in detected_paths)}")
    print(f"Rows: {to_int(diagnostics['n_rows']):,}")
    print(f"Unique PERMNOs: {to_int(diagnostics['n_permno']):,}")
    print(f"Date coverage: {diagnostics['first_date']} through {diagnostics['last_date']}")
    print(f"Duplicate PERMNO/date groups: {to_int(duplicate_groups['n_duplicate_groups']):,}")
    print(f"Nonnumeric return-code rows: {to_int(diagnostics['n_nonnumeric_return_codes']):,}")
    print(f"Market equity computable rows: {to_int(diagnostics['n_market_equity']):,}")
    print(f"Normalized output: {args.normalized_output}")
    print(f"Reports: {args.output_dir}")


if __name__ == "__main__":
    main()
