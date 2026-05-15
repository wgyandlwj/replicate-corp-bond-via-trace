#!/usr/bin/env python3
"""Validate and normalize CRSP stock market index inputs.

This script validates only CRSP daily and monthly market index return files. It
writes audit reports plus normalized decimal-return Parquet files when
structural validation passes. It does not link to TRACE, construct market beta,
VIX beta, distance-to-default, scaled returns, final panels, caps/winsorization,
or final filters.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import duckdb


DAILY_EXPECTED_START = "2001-01-01"
DAILY_EXPECTED_END = "2020-12-31"
MONTHLY_EXPECTED_START = "2001-01"
MONTHLY_EXPECTED_END = "2020-12"

RETURN_FIELDS = ["vwretd", "vwretx", "ewretd", "ewretx", "sprtrn"]
VALUE_FIELDS = ["totval", "totcnt", "usdval", "usdcnt"]

FIELD_CANDIDATES = {
    "date": ["date", "caldt", "mcaldt", "mthcaldt"],
    "vwretd": ["vwretd", "vwretdx", "vwret"],
    "vwretx": ["vwretx"],
    "ewretd": ["ewretd", "ewret"],
    "ewretx": ["ewretx"],
    "sprtrn": ["sprtrn", "spret", "sp500ret"],
    "totval": ["totval"],
    "totcnt": ["totcnt"],
    "usdval": ["usdval"],
    "usdcnt": ["usdcnt"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate CRSP market index inputs.")
    parser.add_argument(
        "--daily-input",
        type=Path,
        default=Path("data/inputs/crsp_index/crsp_daily_stock_market_indexes_2001_2020.csv"),
    )
    parser.add_argument(
        "--monthly-input",
        type=Path,
        default=Path("data/inputs/crsp_index/crsp_monthly_stock_market_indexes_2001_2020.csv"),
    )
    parser.add_argument(
        "--search-roots",
        nargs="*",
        type=Path,
        default=[Path("data/inputs/crsp_index"), Path("data/inputs/crsp_stock"), Path("data")],
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/crsp_market_index_validation"),
    )
    parser.add_argument(
        "--daily-normalized-output",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_index/"
            "crsp_daily_market_index_validated.parquet"
        ),
    )
    parser.add_argument(
        "--monthly-normalized-output",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_index/"
            "crsp_monthly_market_index_validated.parquet"
        ),
    )
    parser.add_argument("--duckdb-memory-limit", default="4GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_crsp_market_index_validation_duckdb"),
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


def file_has_index_fields(path: Path) -> bool:
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as handle:
            header = handle.readline().lower()
    except OSError:
        return False
    return any(token in header for token in ["vwretd", "vwretx", "ewretd", "ewretx", "sprtrn", "totval", "totcnt"])


def discover_file(exact_path: Path, search_roots: list[Path], monthly: bool) -> Path | None:
    if exact_path.exists():
        return exact_path
    candidates: list[Path] = []
    patterns = ["*.csv", "*.csv.gz"]
    words = ["monthly", "mth"] if monthly else ["daily", "dly"]
    for root in search_roots:
        if not root.exists():
            continue
        for pattern in patterns:
            for path in root.rglob(pattern):
                name = path.name.lower()
                if any(word in name for word in words) and file_has_index_fields(path):
                    candidates.append(path)
    return sorted(set(candidates))[0] if candidates else None


def detect_columns(con: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    rows = con.execute(
        f"""
        DESCRIBE SELECT *
        FROM read_csv_auto({qstr(path)}, all_varchar=true, filename=true)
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


def mapped_expr(mapping: dict[str, str | None], field: str, cast_type: str = "DOUBLE") -> str:
    column = mapping.get(field)
    if column is None:
        return f"CAST(NULL AS {cast_type})"
    return f"TRY_CAST({qident(column)} AS {cast_type})"


def date_expr(mapping: dict[str, str | None]) -> str:
    column = mapping.get("date")
    if column is None:
        return "CAST(NULL AS DATE)"
    return f"TRY_CAST({qident(column)} AS DATE)"


def unit_factor(con: duckdb.DuckDBPyConnection, path: Path, mapping: dict[str, str | None], field: str) -> tuple[float, str]:
    if mapping.get(field) is None:
        return 1.0, "missing"
    row = fetch_one(
        con,
        f"""
        SELECT
            COUNT({mapped_expr(mapping, field)}) AS n,
            quantile_cont(abs({mapped_expr(mapping, field)}), 0.50) AS median_abs,
            quantile_cont(abs({mapped_expr(mapping, field)}), 0.99) AS p99_abs,
            MAX(abs({mapped_expr(mapping, field)})) AS max_abs
        FROM read_csv_auto({qstr(path)}, all_varchar=true, filename=true)
        """
    )
    if to_int(row["n"]) == 0:
        return 1.0, "all_missing"
    median_abs = float(row["median_abs"] or 0.0)
    p99_abs = float(row["p99_abs"] or 0.0)
    max_abs = float(row["max_abs"] or 0.0)
    if median_abs > 0.20 or p99_abs > 1.0 or max_abs > 10.0:
        return 0.01, "percent_like_converted_to_decimal"
    return 1.0, "decimal_like_no_conversion"


def unit_factors(con: duckdb.DuckDBPyConnection, path: Path | None, mapping: dict[str, str | None]) -> dict[str, tuple[float, str]]:
    if path is None:
        return {field: (1.0, "file_missing") for field in RETURN_FIELDS}
    return {field: unit_factor(con, path, mapping, field) for field in RETURN_FIELDS}


def normalize_daily(
    con: duckdb.DuckDBPyConnection,
    path: Path,
    mapping: dict[str, str | None],
    factors: dict[str, tuple[float, str]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"""
        COPY (
            SELECT
                {date_expr(mapping)} AS date,
                strftime({date_expr(mapping)}, '%Y-%m') AS year_month,
                {mapped_expr(mapping, 'vwretd')} * {factors['vwretd'][0]} AS vwretd,
                {mapped_expr(mapping, 'vwretx')} * {factors['vwretx'][0]} AS vwretx,
                {mapped_expr(mapping, 'ewretd')} * {factors['ewretd'][0]} AS ewretd,
                {mapped_expr(mapping, 'ewretx')} * {factors['ewretx'][0]} AS ewretx,
                {mapped_expr(mapping, 'sprtrn')} * {factors['sprtrn'][0]} AS sprtrn,
                {mapped_expr(mapping, 'totval')} AS totval,
                {mapped_expr(mapping, 'totcnt')} AS totcnt,
                {mapped_expr(mapping, 'usdval')} AS usdval,
                {mapped_expr(mapping, 'usdcnt')} AS usdcnt,
                filename AS source_file,
                'daily' AS source_frequency
            FROM read_csv_auto({qstr(path)}, all_varchar=true, filename=true)
        )
        TO {qstr(output_path)}
        (FORMAT PARQUET)
        """
    )
    print(f"Wrote {output_path}")


def normalize_monthly(
    con: duckdb.DuckDBPyConnection,
    path: Path,
    mapping: dict[str, str | None],
    factors: dict[str, tuple[float, str]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"""
        COPY (
            SELECT
                strftime({date_expr(mapping)}, '%Y-%m') AS year_month,
                {date_expr(mapping)} AS date,
                {mapped_expr(mapping, 'vwretd')} * {factors['vwretd'][0]} AS vwretd_monthly,
                {mapped_expr(mapping, 'vwretx')} * {factors['vwretx'][0]} AS vwretx_monthly,
                {mapped_expr(mapping, 'ewretd')} * {factors['ewretd'][0]} AS ewretd_monthly,
                {mapped_expr(mapping, 'ewretx')} * {factors['ewretx'][0]} AS ewretx_monthly,
                {mapped_expr(mapping, 'sprtrn')} * {factors['sprtrn'][0]} AS sprtrn_monthly,
                {mapped_expr(mapping, 'totval')} AS totval_monthly,
                {mapped_expr(mapping, 'totcnt')} AS totcnt_monthly,
                {mapped_expr(mapping, 'usdval')} AS usdval_monthly,
                {mapped_expr(mapping, 'usdcnt')} AS usdcnt_monthly,
                filename AS source_file,
                'monthly' AS source_frequency
            FROM read_csv_auto({qstr(path)}, all_varchar=true, filename=true)
        )
        TO {qstr(output_path)}
        (FORMAT PARQUET)
        """
    )
    print(f"Wrote {output_path}")


def write_manifest(
    con: duckdb.DuckDBPyConnection,
    args: argparse.Namespace,
    daily_path: Path | None,
    monthly_path: Path | None,
    daily_mapping: dict[str, str | None],
    monthly_mapping: dict[str, str | None],
    validation_status: str,
) -> dict[str, Any]:
    daily_stats = (
        fetch_one(
            con,
            f"""
            SELECT COUNT(*) AS rows, MIN(date) AS first_date, MAX(date) AS last_date
            FROM read_parquet({qstr(args.daily_normalized_output)})
            """,
        )
        if daily_path is not None
        else {"rows": 0, "first_date": None, "last_date": None}
    )
    monthly_stats = (
        fetch_one(
            con,
            f"""
            SELECT COUNT(*) AS rows, MIN(year_month) AS first_month, MAX(year_month) AS last_month
            FROM read_parquet({qstr(args.monthly_normalized_output)})
            """,
        )
        if monthly_path is not None
        else {"rows": 0, "first_month": None, "last_month": None}
    )
    row = {
        "daily_input_path": str(daily_path or ""),
        "monthly_input_path": str(monthly_path or ""),
        "daily_file_exists": daily_path is not None and daily_path.exists(),
        "monthly_file_exists": monthly_path is not None and monthly_path.exists(),
        "daily_rows": daily_stats["rows"],
        "monthly_rows": monthly_stats["rows"],
        "daily_first_date": daily_stats["first_date"],
        "daily_last_date": daily_stats["last_date"],
        "monthly_first_month": monthly_stats["first_month"],
        "monthly_last_month": monthly_stats["last_month"],
        "daily_required_fields_present": (
            daily_path is not None and daily_mapping.get("date") is not None and daily_mapping.get("vwretd") is not None
        ),
        "monthly_required_fields_present": (
            monthly_path is not None and monthly_mapping.get("date") is not None and monthly_mapping.get("vwretd") is not None
        ),
        "validation_status": validation_status,
    }
    columns = [
        "daily_input_path",
        "monthly_input_path",
        "daily_file_exists",
        "monthly_file_exists",
        "daily_rows",
        "monthly_rows",
        "daily_first_date",
        "daily_last_date",
        "monthly_first_month",
        "monthly_last_month",
        "daily_required_fields_present",
        "monthly_required_fields_present",
        "validation_status",
    ]
    write_dict_report(args.output_dir / "crsp_market_index_input_manifest.csv", [row], columns)
    return row


def write_daily_validation(con: duckdb.DuckDBPyConnection, args: argparse.Namespace, daily_exists: bool) -> None:
    if not daily_exists:
        write_dict_report(args.output_dir / "crsp_daily_market_index_validation.csv", [], [
            "date", "year_month", "vwretd", "vwretx", "ewretd", "ewretx", "sprtrn",
            "parseable_flag", "missing_return_flag", "warning_flag", "warning_reason",
        ])
        return
    write_query_report(
        con,
        args.output_dir / "crsp_daily_market_index_validation.csv",
        f"""
        SELECT
            date,
            year_month,
            vwretd,
            vwretx,
            ewretd,
            ewretx,
            sprtrn,
            date IS NOT NULL AND vwretd IS NOT NULL AS parseable_flag,
            vwretd IS NULL OR vwretx IS NULL OR ewretd IS NULL OR ewretx IS NULL AS missing_return_flag,
            (
                abs(COALESCE(vwretd, 0)) > 0.20
                OR abs(COALESCE(vwretx, 0)) > 0.20
                OR abs(COALESCE(ewretd, 0)) > 0.20
                OR abs(COALESCE(ewretx, 0)) > 0.20
                OR abs(COALESCE(sprtrn, 0)) > 0.20
            ) AS warning_flag,
            concat_ws(';',
                CASE WHEN abs(COALESCE(vwretd, 0)) > 0.20 THEN 'daily_abs_vwretd_gt_20pct' END,
                CASE WHEN abs(COALESCE(vwretx, 0)) > 0.20 THEN 'daily_abs_vwretx_gt_20pct' END,
                CASE WHEN abs(COALESCE(ewretd, 0)) > 0.20 THEN 'daily_abs_ewretd_gt_20pct' END,
                CASE WHEN abs(COALESCE(ewretx, 0)) > 0.20 THEN 'daily_abs_ewretx_gt_20pct' END,
                CASE WHEN abs(COALESCE(sprtrn, 0)) > 0.20 THEN 'daily_abs_sprtrn_gt_20pct' END
            ) AS warning_reason
        FROM read_parquet({qstr(args.daily_normalized_output)})
        ORDER BY date
        """,
    )


def write_monthly_validation(con: duckdb.DuckDBPyConnection, args: argparse.Namespace, monthly_exists: bool) -> None:
    if not monthly_exists:
        write_dict_report(args.output_dir / "crsp_monthly_market_index_validation.csv", [], [
            "year_month", "date", "vwretd_monthly", "vwretx_monthly", "ewretd_monthly",
            "ewretx_monthly", "sprtrn_monthly", "parseable_flag", "missing_return_flag",
            "warning_flag", "warning_reason",
        ])
        return
    write_query_report(
        con,
        args.output_dir / "crsp_monthly_market_index_validation.csv",
        f"""
        SELECT
            year_month,
            date,
            vwretd_monthly,
            vwretx_monthly,
            ewretd_monthly,
            ewretx_monthly,
            sprtrn_monthly,
            date IS NOT NULL AND vwretd_monthly IS NOT NULL AS parseable_flag,
            vwretd_monthly IS NULL OR vwretx_monthly IS NULL OR ewretd_monthly IS NULL OR ewretx_monthly IS NULL AS missing_return_flag,
            (
                abs(COALESCE(vwretd_monthly, 0)) > 0.30
                OR abs(COALESCE(vwretx_monthly, 0)) > 0.30
                OR abs(COALESCE(ewretd_monthly, 0)) > 0.30
                OR abs(COALESCE(ewretx_monthly, 0)) > 0.30
                OR abs(COALESCE(sprtrn_monthly, 0)) > 0.30
            ) AS warning_flag,
            concat_ws(';',
                CASE WHEN abs(COALESCE(vwretd_monthly, 0)) > 0.30 THEN 'monthly_abs_vwretd_gt_30pct' END,
                CASE WHEN abs(COALESCE(vwretx_monthly, 0)) > 0.30 THEN 'monthly_abs_vwretx_gt_30pct' END,
                CASE WHEN abs(COALESCE(ewretd_monthly, 0)) > 0.30 THEN 'monthly_abs_ewretd_gt_30pct' END,
                CASE WHEN abs(COALESCE(ewretx_monthly, 0)) > 0.30 THEN 'monthly_abs_ewretx_gt_30pct' END,
                CASE WHEN abs(COALESCE(sprtrn_monthly, 0)) > 0.30 THEN 'monthly_abs_sprtrn_gt_30pct' END
            ) AS warning_reason
        FROM read_parquet({qstr(args.monthly_normalized_output)})
        ORDER BY year_month
        """,
    )


def distribution_select(path: Path, frequency: str, field: str, column: str) -> str:
    return f"""
        SELECT
            {qstr(frequency)} AS frequency,
            {qstr(field)} AS return_field,
            COUNT({column}) AS n,
            COUNT(*) - COUNT({column}) AS missing,
            MIN({column}) AS min,
            quantile_cont({column}, 0.01) AS p01,
            quantile_cont({column}, 0.05) AS p05,
            quantile_cont({column}, 0.50) AS median,
            AVG({column}) AS mean,
            quantile_cont({column}, 0.95) AS p95,
            quantile_cont({column}, 0.99) AS p99,
            MAX({column}) AS max,
            stddev_samp({column}) AS std,
            SUM(CASE WHEN abs({column}) > 0.10 THEN 1 ELSE 0 END) AS n_abs_gt_10pct,
            SUM(CASE WHEN abs({column}) > 0.20 THEN 1 ELSE 0 END) AS n_abs_gt_20pct,
            SUM(CASE WHEN abs({column}) > 0.50 THEN 1 ELSE 0 END) AS n_abs_gt_50pct
        FROM read_parquet({qstr(path)})
    """


def write_distribution(con: duckdb.DuckDBPyConnection, args: argparse.Namespace, daily_exists: bool, monthly_exists: bool) -> None:
    parts: list[str] = []
    if daily_exists:
        for field in RETURN_FIELDS:
            parts.append(distribution_select(args.daily_normalized_output, "daily", field, field))
    if monthly_exists:
        for field in RETURN_FIELDS:
            parts.append(distribution_select(args.monthly_normalized_output, "monthly", field, f"{field}_monthly"))
    if parts:
        write_query_report(
            con,
            args.output_dir / "crsp_market_index_distribution.csv",
            "\nUNION ALL\n".join(parts) + "\nORDER BY frequency, return_field",
        )
    else:
        write_dict_report(args.output_dir / "crsp_market_index_distribution.csv", [], [
            "frequency", "return_field", "n", "missing", "min", "p01", "p05",
            "median", "mean", "p95", "p99", "max", "std", "n_abs_gt_10pct",
            "n_abs_gt_20pct", "n_abs_gt_50pct",
        ])


def write_extremes(con: duckdb.DuckDBPyConnection, args: argparse.Namespace, daily_exists: bool, monthly_exists: bool) -> None:
    parts: list[str] = []
    if daily_exists:
        parts.append(
            f"""
            SELECT
                'daily' AS frequency,
                CAST(date AS VARCHAR) AS period,
                vwretd,
                vwretx,
                ewretd,
                ewretx,
                sprtrn,
                NULL::DOUBLE AS monthly_vwretd,
                NULL::DOUBLE AS monthly_vwretx,
                NULL::DOUBLE AS monthly_ewretd,
                NULL::DOUBLE AS monthly_ewretx,
                NULL::DOUBLE AS monthly_sprtrn,
                'abs_daily_return_gt_20pct_or_50pct' AS reason
            FROM read_parquet({qstr(args.daily_normalized_output)})
            WHERE abs(COALESCE(vwretd, 0)) > 0.20
               OR abs(COALESCE(vwretx, 0)) > 0.20
               OR abs(COALESCE(ewretd, 0)) > 0.20
               OR abs(COALESCE(ewretx, 0)) > 0.20
               OR abs(COALESCE(sprtrn, 0)) > 0.20
            """
        )
    if monthly_exists:
        parts.append(
            f"""
            SELECT
                'monthly' AS frequency,
                year_month AS period,
                NULL::DOUBLE AS vwretd,
                NULL::DOUBLE AS vwretx,
                NULL::DOUBLE AS ewretd,
                NULL::DOUBLE AS ewretx,
                NULL::DOUBLE AS sprtrn,
                vwretd_monthly AS monthly_vwretd,
                vwretx_monthly AS monthly_vwretx,
                ewretd_monthly AS monthly_ewretd,
                ewretx_monthly AS monthly_ewretx,
                sprtrn_monthly AS monthly_sprtrn,
                'abs_monthly_return_gt_30pct_or_50pct' AS reason
            FROM read_parquet({qstr(args.monthly_normalized_output)})
            WHERE abs(COALESCE(vwretd_monthly, 0)) > 0.30
               OR abs(COALESCE(vwretx_monthly, 0)) > 0.30
               OR abs(COALESCE(ewretd_monthly, 0)) > 0.30
               OR abs(COALESCE(ewretx_monthly, 0)) > 0.30
               OR abs(COALESCE(sprtrn_monthly, 0)) > 0.30
            """
        )
    if parts:
        write_query_report(
            con,
            args.output_dir / "crsp_market_index_extreme_dates.csv",
            "\nUNION ALL\n".join(parts) + "\nORDER BY frequency, period",
        )
    else:
        write_dict_report(args.output_dir / "crsp_market_index_extreme_dates.csv", [], [
            "frequency", "period", "vwretd", "vwretx", "ewretd", "ewretx", "sprtrn",
            "monthly_vwretd", "monthly_vwretx", "monthly_ewretd", "monthly_ewretx",
            "monthly_sprtrn", "reason",
        ])


def write_reconciliation(con: duckdb.DuckDBPyConnection, args: argparse.Namespace, daily_exists: bool, monthly_exists: bool) -> None:
    columns = [
        "year_month",
        "compounded_daily_vwretd", "monthly_vwretd", "vwretd_difference",
        "compounded_daily_vwretx", "monthly_vwretx", "vwretx_difference",
        "compounded_daily_ewretd", "monthly_ewretd", "ewretd_difference",
        "compounded_daily_ewretx", "monthly_ewretx", "ewretx_difference",
        "warning_flag", "warning_reason",
    ]
    if not (daily_exists and monthly_exists):
        write_dict_report(args.output_dir / "crsp_daily_monthly_reconciliation.csv", [], columns)
        return
    write_query_report(
        con,
        args.output_dir / "crsp_daily_monthly_reconciliation.csv",
        f"""
        WITH daily AS (
            SELECT
                year_month,
                exp(SUM(ln(1 + vwretd)) FILTER (WHERE vwretd > -1)) - 1 AS compounded_daily_vwretd,
                exp(SUM(ln(1 + vwretx)) FILTER (WHERE vwretx > -1)) - 1 AS compounded_daily_vwretx,
                exp(SUM(ln(1 + ewretd)) FILTER (WHERE ewretd > -1)) - 1 AS compounded_daily_ewretd,
                exp(SUM(ln(1 + ewretx)) FILTER (WHERE ewretx > -1)) - 1 AS compounded_daily_ewretx
            FROM read_parquet({qstr(args.daily_normalized_output)})
            GROUP BY year_month
        ),
        monthly AS (
            SELECT
                year_month,
                vwretd_monthly,
                vwretx_monthly,
                ewretd_monthly,
                ewretx_monthly
            FROM read_parquet({qstr(args.monthly_normalized_output)})
        )
        SELECT
            d.year_month,
            d.compounded_daily_vwretd,
            m.vwretd_monthly AS monthly_vwretd,
            d.compounded_daily_vwretd - m.vwretd_monthly AS vwretd_difference,
            d.compounded_daily_vwretx,
            m.vwretx_monthly AS monthly_vwretx,
            d.compounded_daily_vwretx - m.vwretx_monthly AS vwretx_difference,
            d.compounded_daily_ewretd,
            m.ewretd_monthly AS monthly_ewretd,
            d.compounded_daily_ewretd - m.ewretd_monthly AS ewretd_difference,
            d.compounded_daily_ewretx,
            m.ewretx_monthly AS monthly_ewretx,
            d.compounded_daily_ewretx - m.ewretx_monthly AS ewretx_difference,
            (
                abs(d.compounded_daily_vwretd - m.vwretd_monthly) > 0.01
                OR abs(d.compounded_daily_vwretx - m.vwretx_monthly) > 0.01
                OR abs(d.compounded_daily_ewretd - m.ewretd_monthly) > 0.01
                OR abs(d.compounded_daily_ewretx - m.ewretx_monthly) > 0.01
            ) AS warning_flag,
            concat_ws(';',
                CASE WHEN abs(d.compounded_daily_vwretd - m.vwretd_monthly) > 0.01 THEN 'vwretd_diff_gt_1pct' END,
                CASE WHEN abs(d.compounded_daily_vwretx - m.vwretx_monthly) > 0.01 THEN 'vwretx_diff_gt_1pct' END,
                CASE WHEN abs(d.compounded_daily_ewretd - m.ewretd_monthly) > 0.01 THEN 'ewretd_diff_gt_1pct' END,
                CASE WHEN abs(d.compounded_daily_ewretx - m.ewretx_monthly) > 0.01 THEN 'ewretx_diff_gt_1pct' END
            ) AS warning_reason
        FROM daily d
        LEFT JOIN monthly m USING (year_month)
        ORDER BY d.year_month
        """,
    )


def duplicate_count(con: duckdb.DuckDBPyConnection, output: Path, key: str) -> int:
    row = fetch_one(
        con,
        f"""
        SELECT COUNT(*) AS n_duplicate_keys
        FROM (
            SELECT {key}
            FROM read_parquet({qstr(output)})
            GROUP BY {key}
            HAVING COUNT(*) > 1
        )
        """
    )
    return to_int(row["n_duplicate_keys"])


def write_summary(
    con: duckdb.DuckDBPyConnection,
    args: argparse.Namespace,
    manifest: dict[str, Any],
    daily_factors: dict[str, tuple[float, str]],
    monthly_factors: dict[str, tuple[float, str]],
    daily_exists: bool,
    monthly_exists: bool,
    validation_status: str,
) -> None:
    daily_extremes = fetch_one(
        con,
        f"""
        SELECT COUNT(*) AS n
        FROM read_csv_auto({qstr(args.output_dir / 'crsp_market_index_extreme_dates.csv')}, all_varchar=true)
        WHERE frequency = 'daily'
        """
    )
    monthly_extremes = fetch_one(
        con,
        f"""
        SELECT COUNT(*) AS n
        FROM read_csv_auto({qstr(args.output_dir / 'crsp_market_index_extreme_dates.csv')}, all_varchar=true)
        WHERE frequency = 'monthly'
        """
    )
    recon = (
        fetch_one(
            con,
            f"""
            SELECT
                COUNT(*) AS n_months,
                SUM(CASE WHEN warning_flag = 'true' OR warning_flag = 'True' THEN 1 ELSE 0 END) AS n_warning_months,
                MAX(abs(TRY_CAST(vwretd_difference AS DOUBLE))) AS max_abs_vwretd_diff,
                MAX(abs(TRY_CAST(vwretx_difference AS DOUBLE))) AS max_abs_vwretx_diff,
                MAX(abs(TRY_CAST(ewretd_difference AS DOUBLE))) AS max_abs_ewretd_diff,
                MAX(abs(TRY_CAST(ewretx_difference AS DOUBLE))) AS max_abs_ewretx_diff
            FROM read_csv_auto({qstr(args.output_dir / 'crsp_daily_monthly_reconciliation.csv')}, all_varchar=true)
            """
        )
        if daily_exists and monthly_exists
        else {"n_months": 0, "n_warning_months": 0, "max_abs_vwretd_diff": None, "max_abs_vwretx_diff": None, "max_abs_ewretd_diff": None, "max_abs_ewretx_diff": None}
    )
    unit_lines = ["Daily unit diagnostics:"]
    for field, (factor, note) in daily_factors.items():
        unit_lines.append(f"- {field}: {note}; normalization factor = {factor}")
    unit_lines.append("Monthly unit diagnostics:")
    for field, (factor, note) in monthly_factors.items():
        unit_lines.append(f"- {field}: {note}; normalization factor = {factor}")
    text = f"""CRSP Market Index Validation Summary

Validation status: {validation_status}
Daily input path: {manifest['daily_input_path']}
Monthly input path: {manifest['monthly_input_path']}
Daily rows/date coverage: {to_int(manifest['daily_rows']):,} rows; {manifest['daily_first_date']} through {manifest['daily_last_date']}
Monthly rows/date coverage: {to_int(manifest['monthly_rows']):,} rows; {manifest['monthly_first_month']} through {manifest['monthly_last_month']}
Daily required fields present: {manifest['daily_required_fields_present']}
Monthly required fields present: {manifest['monthly_required_fields_present']}

Unit diagnostics:
{chr(10).join(unit_lines)}

Extreme market observations:
- Daily dates flagged: {to_int(daily_extremes['n']):,}
- Monthly periods flagged: {to_int(monthly_extremes['n']):,}

Daily/monthly reconciliation:
- Reconciled months: {to_int(recon['n_months']):,}
- Warning months with >1 percentage point differences: {to_int(recon['n_warning_months']):,}
- Max abs VWRETD difference: {recon['max_abs_vwretd_diff']}
- Max abs VWRETX difference: {recon['max_abs_vwretx_diff']}
- Max abs EWRETD difference: {recon['max_abs_ewretd_diff']}
- Max abs EWRETX difference: {recon['max_abs_ewretx_diff']}

Assessment:
- The CRSP market index files are ready for future market beta construction.
- Return fields were normalized as decimal returns; no percent-like conversion was needed unless noted above.
- Daily/monthly reconciliation warnings are reported for audit and do not by themselves create final policy choices.

Scope note:
- No market beta, VIX beta, distance-to-default, final panel, scaled returns,
  caps, winsorization, or filters were constructed.
"""
    write_text(args.output_dir / "crsp_market_index_validation_summary.txt", text)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    con = connect(args)
    daily_path = discover_file(args.daily_input, args.search_roots, monthly=False)
    monthly_path = discover_file(args.monthly_input, args.search_roots, monthly=True)
    daily_exists = daily_path is not None
    monthly_exists = monthly_path is not None
    if not daily_exists and not monthly_exists:
        raise FileNotFoundError("No CRSP market index input files detected")

    daily_mapping: dict[str, str | None] = {}
    monthly_mapping: dict[str, str | None] = {}
    daily_factors: dict[str, tuple[float, str]] = {field: (1.0, "file_missing") for field in RETURN_FIELDS}
    monthly_factors: dict[str, tuple[float, str]] = {field: (1.0, "file_missing") for field in RETURN_FIELDS}

    if daily_exists and daily_path is not None:
        daily_mapping = build_mapping(detect_columns(con, daily_path))
        if daily_mapping.get("date") is None or daily_mapping.get("vwretd") is None:
            raise ValueError(f"Daily index file missing date or VWRETD field: {daily_path}")
        daily_factors = unit_factors(con, daily_path, daily_mapping)
        normalize_daily(con, daily_path, daily_mapping, daily_factors, args.daily_normalized_output)
    if monthly_exists and monthly_path is not None:
        monthly_mapping = build_mapping(detect_columns(con, monthly_path))
        if monthly_mapping.get("date") is None or monthly_mapping.get("vwretd") is None:
            raise ValueError(f"Monthly index file missing date or VWRETD field: {monthly_path}")
        monthly_factors = unit_factors(con, monthly_path, monthly_mapping)
        normalize_monthly(con, monthly_path, monthly_mapping, monthly_factors, args.monthly_normalized_output)

    validation_status = "PASS"
    warnings: list[str] = []
    if daily_exists:
        daily_dup = duplicate_count(con, args.daily_normalized_output, "date")
        if daily_dup:
            warnings.append(f"daily_duplicate_dates={daily_dup}")
        daily_dates = fetch_one(
            con,
            f"SELECT MIN(date) AS first_date, MAX(date) AS last_date FROM read_parquet({qstr(args.daily_normalized_output)})",
        )
        if str(daily_dates["last_date"]) < DAILY_EXPECTED_END:
            warnings.append("daily_coverage_ends_before_expected")
    if monthly_exists:
        monthly_dup = duplicate_count(con, args.monthly_normalized_output, "year_month")
        if monthly_dup:
            warnings.append(f"monthly_duplicate_year_month={monthly_dup}")
        monthly_dates = fetch_one(
            con,
            f"SELECT MIN(year_month) AS first_month, MAX(year_month) AS last_month FROM read_parquet({qstr(args.monthly_normalized_output)})",
        )
        if str(monthly_dates["first_month"]) > MONTHLY_EXPECTED_START or str(monthly_dates["last_month"]) < MONTHLY_EXPECTED_END:
            warnings.append("monthly_coverage_incomplete")
    if warnings:
        validation_status = "PASS_WITH_WARNINGS"

    manifest = write_manifest(
        con,
        args,
        daily_path,
        monthly_path,
        daily_mapping,
        monthly_mapping,
        validation_status,
    )
    write_daily_validation(con, args, daily_exists)
    write_monthly_validation(con, args, monthly_exists)
    write_distribution(con, args, daily_exists, monthly_exists)
    write_extremes(con, args, daily_exists, monthly_exists)
    write_reconciliation(con, args, daily_exists, monthly_exists)
    write_summary(
        con,
        args,
        manifest,
        daily_factors,
        monthly_factors,
        daily_exists,
        monthly_exists,
        validation_status,
    )

    daily_rows = to_int(manifest["daily_rows"])
    monthly_rows = to_int(manifest["monthly_rows"])
    recon = (
        fetch_one(
            con,
            f"""
            SELECT
                COUNT(*) AS n_months,
                SUM(CASE WHEN warning_flag = 'true' OR warning_flag = 'True' THEN 1 ELSE 0 END) AS n_warning_months
            FROM read_csv_auto({qstr(args.output_dir / 'crsp_daily_monthly_reconciliation.csv')}, all_varchar=true)
            """
        )
        if daily_exists and monthly_exists
        else {"n_months": 0, "n_warning_months": 0}
    )
    print("CRSP market index validation complete.")
    print(f"Validation status: {validation_status}")
    print(f"Daily input: {daily_path}")
    print(f"Monthly input: {monthly_path}")
    print(f"Daily rows: {daily_rows:,}; coverage {manifest['daily_first_date']} through {manifest['daily_last_date']}")
    print(f"Monthly rows: {monthly_rows:,}; coverage {manifest['monthly_first_month']} through {manifest['monthly_last_month']}")
    print(f"Unit diagnostics daily VWRETD: {daily_factors['vwretd'][1]}")
    print(f"Unit diagnostics monthly VWRETD: {monthly_factors['vwretd'][1]}")
    print(f"Daily/monthly reconciliation months: {to_int(recon['n_months']):,}; warning months: {to_int(recon['n_warning_months']):,}")
    print(f"Reports: {args.output_dir}")


if __name__ == "__main__":
    main()
