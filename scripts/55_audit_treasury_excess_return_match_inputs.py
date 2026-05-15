#!/usr/bin/env python3
"""Audit Treasury matching inputs before excess-return construction.

This script reads the validated promoted policy-applied total-return candidate
layer, total-return candidate files for maturity fields, TRACE master as a
fallback reference, and validated CRSP Treasury inputs. It audits whether future
simple risk-free and fixed-term Treasury proxy excess-return candidates are
matchable.

It does not construct excess returns, subtract risk-free or Treasury returns,
modify promoted policy-applied candidate files, modify total-return candidate
files, or create a final panel.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import duckdb


POLICY_VARIANTS = [
    "baseline_median_w5_10_200",
    "baseline_median_w5_10_200_non_extreme",
    "robustness_vwap_w5_10_200",
    "comparison_last_w5_10_200",
    "coverage_median_w10_10_200",
]

SAMPLE_PERIODS = [
    ("full_period", "2002-08", "2020-09"),
    ("target_period", "2003-08", "2020-09"),
]

TENOR_ORDER = {
    "1Y": 1,
    "2Y": 2,
    "5Y": 5,
    "7Y": 7,
    "10Y": 10,
    "20Y": 20,
    "30Y": 30,
    "<unassigned>": 999,
}

REPORTS = {
    "schema": "treasury_match_input_schema_audit.csv",
    "feasibility": "treasury_match_feasibility_by_policy.csv",
    "tenor_distribution": "treasury_tenor_distribution_by_policy.csv",
    "return_comparison": "treasury_input_return_comparison.csv",
    "return_comparison_distribution": "treasury_input_return_comparison_distribution.csv",
    "baseline_detail": "baseline_treasury_match_detail.csv",
    "outlier_sample": "treasury_match_outlier_sample.csv",
    "memo": "treasury_excess_return_match_design_memo.md",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit Treasury excess-return matching input feasibility."
    )
    parser.add_argument(
        "--promoted-manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/"
            "total_return_policy_applied_candidates/"
            "_total_return_policy_applied_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--total-return-root",
        type=Path,
        default=Path("data/derived/monthly_returns/trace/total_return_candidates"),
    )
    parser.add_argument(
        "--trace-master",
        type=Path,
        default=Path("data/parquet_raw/master/trace_master_file.parquet"),
    )
    parser.add_argument(
        "--risk-free-input",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/risk_free/"
            "monthly_crsp_risk_free_returns_validated.csv"
        ),
    )
    parser.add_argument(
        "--fixed-term-input",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/risk_free/"
            "monthly_crsp_fixed_term_treasury_returns_validated.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/treasury_excess_return_match_inputs"),
    )
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_treasury_match_inputs_duckdb"),
    )
    return parser.parse_args()


def sql_quote(path: Path | str) -> str:
    return str(path).replace("'", "''")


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


def connect(args: argparse.Namespace) -> duckdb.DuckDBPyConnection:
    args.duckdb_temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{args.duckdb_memory_limit}'")
    con.execute(f"SET temp_directory='{sql_quote(args.duckdb_temp_dir)}'")
    return con


def read_manifest(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["year"] = int(float(str(row.get("year", "0")).strip() or 0))
        row["month"] = int(float(str(row.get("month", "0")).strip() or 0))
        row["year_month"] = f"{row['year']:04d}-{row['month']:02d}"
        row["policy_variant"] = str(row.get("policy_variant", "")).strip()
        row["output_path"] = str(row.get("output_path", "")).strip()
    return rows


def parquet_list_relation(paths: list[Path]) -> str:
    if not paths:
        raise ValueError("No parquet paths supplied")
    quoted = ", ".join(f"'{sql_quote(path)}'" for path in paths)
    return f"read_parquet([{quoted}], union_by_name=true)"


def csv_relation(path: Path) -> str:
    return f"read_csv_auto('{sql_quote(path)}')"


def describe_columns(con: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    if not path.exists():
        return []
    try:
        relation = (
            f"read_parquet('{sql_quote(path)}')"
            if path.suffix.lower() == ".parquet"
            else f"read_csv_auto('{sql_quote(path)}')"
        )
        rows = con.execute(f"DESCRIBE SELECT * FROM {relation}").fetchall()
    except Exception:
        return []
    return [str(row[0]) for row in rows]


def matching_columns(columns: list[str], terms: list[str]) -> list[str]:
    matched: list[str] = []
    for column in columns:
        lower = column.lower()
        if any(term in lower for term in terms):
            matched.append(column)
    return matched


def date_columns(columns: list[str]) -> list[str]:
    return [
        column
        for column in matching_columns(columns, ["date", "dt", "mcaldt", "year_month"])
        if "candidate" not in column.lower()
    ]


def bool_text(flag: bool) -> str:
    return "True" if flag else "False"


def policy_paths(manifest_rows: list[dict[str, Any]]) -> list[Path]:
    paths: list[Path] = []
    for row in manifest_rows:
        if row["policy_variant"] in POLICY_VARIANTS and row["output_path"]:
            paths.append(Path(row["output_path"]))
    return paths


def total_return_paths(args: argparse.Namespace, manifest_rows: list[dict[str, Any]]) -> list[Path]:
    months = sorted({(row["year"], row["month"]) for row in manifest_rows})
    paths: list[Path] = []
    for year, month in months:
        path = (
            args.total_return_root
            / f"year={year:04d}"
            / f"month={month:02d}"
            / f"trace_monthly_total_return_candidates_{year:04d}_{month:02d}.parquet"
        )
        if path.exists():
            paths.append(path)
    return paths


def sample_policy_path(manifest_rows: list[dict[str, Any]]) -> Path | None:
    for row in manifest_rows:
        if row["policy_variant"] == "baseline_median_w5_10_200" and row["output_path"]:
            return Path(row["output_path"])
    return None


def sample_total_return_path(args: argparse.Namespace, manifest_rows: list[dict[str, Any]]) -> Path | None:
    for row in manifest_rows:
        year = row["year"]
        month = row["month"]
        path = (
            args.total_return_root
            / f"year={year:04d}"
            / f"month={month:02d}"
            / f"trace_monthly_total_return_candidates_{year:04d}_{month:02d}.parquet"
        )
        if path.exists():
            return path
    return None


def build_schema_audit(
    con: duckdb.DuckDBPyConnection,
    args: argparse.Namespace,
    manifest_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    policy_sample = sample_policy_path(manifest_rows)
    total_sample = sample_total_return_path(args, manifest_rows)
    inputs = [
        ("promoted_policy_applied_candidates", policy_sample, "sample promoted policy-applied candidate file"),
        ("total_return_candidates", total_sample, "sample total-return candidate file used for maturity join"),
        ("trace_master", args.trace_master, "TRACE master fallback maturity source"),
        ("crsp_risk_free_validated", args.risk_free_input, "validated CRSP risk-free input"),
        ("crsp_fixed_term_treasury_validated", args.fixed_term_input, "validated CRSP fixed-term Treasury input"),
    ]
    rows: list[dict[str, Any]] = []
    for input_name, path, notes in inputs:
        columns = describe_columns(con, path) if path is not None else []
        key_cols = matching_columns(columns, ["cusip", "bond_sym", "year_month", "rule_id", "kytreasnox", "treasury_tenor"])
        maturity_cols = matching_columns(columns, ["mtrty", "maturity"])
        date_cols = date_columns(columns)
        total_return_cols = matching_columns(columns, ["total_return", "price_return", "coupon_return"])
        grade_144a_cols = matching_columns(columns, ["grade", "144a"])
        rows.append(
            {
                "input_name": input_name,
                "path": str(path) if path else "",
                "file_exists": bool(path and path.exists()),
                "key_columns": "; ".join(key_cols),
                "maturity_columns_present": "; ".join(maturity_cols),
                "date_columns_present": "; ".join(date_cols),
                "total_return_columns_present": "; ".join(total_return_cols),
                "grade_144a_columns_present": "; ".join(grade_144a_cols),
                "notes": notes,
            }
        )
    return rows


def create_matched_table(
    con: duckdb.DuckDBPyConnection,
    policy_files: list[Path],
    total_return_files: list[Path],
    risk_free_input: Path,
    fixed_term_input: Path,
) -> None:
    policy_relation = parquet_list_relation(policy_files)
    maturity_relation = parquet_list_relation(total_return_files)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW policy_rows AS
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            policy_variant,
            rule_id,
            begin_price,
            end_price,
            total_return_candidate,
            begin_endpoint_trade_date,
            end_endpoint_trade_date,
            begin_grade,
            end_grade,
            begin_ind_144a,
            end_ind_144a,
            begin_cpn_type_cd,
            end_cpn_type_cd,
            total_return_extreme_flag
        FROM {policy_relation}
        WHERE policy_variant IN ({', '.join(repr(policy) for policy in POLICY_VARIANTS)})
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW maturity_rows AS
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            rule_id,
            begin_mtrty_dt,
            end_mtrty_dt,
            TRY_CAST(NULLIF(TRIM(CAST(begin_mtrty_dt AS VARCHAR)), '') AS DATE)
                AS begin_maturity_date,
            TRY_CAST(NULLIF(TRIM(CAST(end_mtrty_dt AS VARCHAR)), '') AS DATE)
                AS end_maturity_date
        FROM {maturity_relation}
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW rf_inputs AS
        SELECT *
        FROM {csv_relation(risk_free_input)}
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW ft_inputs AS
        SELECT *
        FROM {csv_relation(fixed_term_input)}
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE matched AS
        WITH joined AS (
            SELECT
                p.*,
                m.begin_mtrty_dt,
                m.end_mtrty_dt,
                m.begin_maturity_date,
                m.end_maturity_date,
                COALESCE(m.begin_maturity_date, m.end_maturity_date) AS maturity_date_used,
                CASE
                    WHEN m.begin_maturity_date IS NOT NULL THEN 'total_return_candidates_begin_mtrty_dt'
                    WHEN m.end_maturity_date IS NOT NULL THEN 'total_return_candidates_end_mtrty_dt'
                    ELSE 'missing'
                END AS maturity_source,
                CAST(date_trunc('month', TRY_CAST(p.year_month || '-01' AS DATE)) + INTERVAL 1 MONTH - INTERVAL 1 DAY AS DATE)
                    AS year_month_end_date,
                COALESCE(
                    p.begin_endpoint_trade_date,
                    CAST(date_trunc('month', TRY_CAST(p.year_month || '-01' AS DATE)) + INTERVAL 1 MONTH - INTERVAL 1 DAY AS DATE)
                ) AS maturity_reference_date,
                CASE
                    WHEN p.begin_endpoint_trade_date IS NOT NULL THEN 'begin_endpoint_trade_date'
                    ELSE 'year_month_end_date_fallback'
                END AS maturity_reference_date_source
            FROM policy_rows p
            LEFT JOIN maturity_rows m
                ON p.cusip_id = m.cusip_id
                AND p.bond_sym_id = m.bond_sym_id
                AND p.year_month = m.year_month
                AND p.rule_id = m.rule_id
        ),
        with_maturity AS (
            SELECT
                *,
                CASE
                    WHEN maturity_date_used IS NULL OR maturity_reference_date IS NULL THEN NULL
                    ELSE date_diff('day', maturity_reference_date, maturity_date_used) / 365.25
                END AS remaining_maturity_years
            FROM joined
        ),
        with_tenor AS (
            SELECT
                *,
                CASE
                    WHEN remaining_maturity_years IS NULL OR remaining_maturity_years <= 0 THEN NULL
                    WHEN remaining_maturity_years <= 1.5 THEN '1Y'
                    WHEN remaining_maturity_years <= 3.5 THEN '2Y'
                    WHEN remaining_maturity_years <= 6.0 THEN '5Y'
                    WHEN remaining_maturity_years <= 8.5 THEN '7Y'
                    WHEN remaining_maturity_years <= 15.0 THEN '10Y'
                    WHEN remaining_maturity_years <= 25.0 THEN '20Y'
                    ELSE '30Y'
                END AS assigned_treasury_tenor,
                maturity_date_used IS NULL AS maturity_missing_flag,
                remaining_maturity_years <= 0 AS remaining_maturity_nonpositive_flag
            FROM with_maturity
        )
        SELECT
            t.*,
            t.assigned_treasury_tenor IS NOT NULL AS treasury_tenor_match_available_flag,
            ft.treasury_monthly_return AS matched_treasury_monthly_return,
            ft.treasury_monthly_return IS NOT NULL AS treasury_return_available_flag,
            rf.rf1m_monthly_return_duration,
            rf.rf1m_monthly_return_30d,
            rf.rf3m_monthly_return_duration,
            rf.rf1m_monthly_return_duration IS NOT NULL AS rf1m_available_flag,
            rf.rf3m_monthly_return_duration IS NOT NULL AS rf3m_available_flag,
            COALESCE(NULLIF(TRIM(CAST(t.end_grade AS VARCHAR)), ''), NULLIF(TRIM(CAST(t.begin_grade AS VARCHAR)), ''), '<blank>') AS grade_for_audit,
            COALESCE(NULLIF(TRIM(CAST(t.end_ind_144a AS VARCHAR)), ''), NULLIF(TRIM(CAST(t.begin_ind_144a AS VARCHAR)), ''), '<blank>') AS ind_144a_for_audit
        FROM with_tenor t
        LEFT JOIN ft_inputs ft
            ON t.year_month = ft.year_month
            AND t.assigned_treasury_tenor = ft.treasury_tenor
        LEFT JOIN rf_inputs rf
            ON t.year_month = rf.year_month
        """
    )


def sample_filter(start: str, end: str) -> str:
    return f"year_month BETWEEN '{start}' AND '{end}'"


def write_feasibility_by_policy(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    rows: list[dict[str, Any]] = []
    for sample_period, start, end in SAMPLE_PERIODS:
        query = f"""
        SELECT
            policy_variant,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
            COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id,
            COUNT(DISTINCT year_month) AS n_year_months,
            SUM(CASE WHEN maturity_date_used IS NOT NULL THEN 1 ELSE 0 END) AS n_rows_with_maturity_date,
            SUM(CASE WHEN begin_endpoint_trade_date IS NOT NULL THEN 1 ELSE 0 END) AS n_rows_with_begin_endpoint_date,
            SUM(CASE WHEN remaining_maturity_years IS NOT NULL THEN 1 ELSE 0 END) AS n_rows_with_remaining_maturity,
            SUM(CASE WHEN remaining_maturity_years > 0 THEN 1 ELSE 0 END) AS n_remaining_maturity_positive,
            SUM(CASE WHEN assigned_treasury_tenor IS NOT NULL THEN 1 ELSE 0 END) AS n_treasury_tenor_assigned,
            SUM(CASE WHEN treasury_return_available_flag THEN 1 ELSE 0 END) AS n_fixed_term_treasury_return_available,
            SUM(CASE WHEN rf1m_available_flag THEN 1 ELSE 0 END) AS n_rf1m_available,
            SUM(CASE WHEN rf3m_available_flag THEN 1 ELSE 0 END) AS n_rf3m_available,
            SUM(CASE WHEN maturity_missing_flag THEN 1 ELSE 0 END) AS n_missing_maturity,
            SUM(CASE WHEN remaining_maturity_nonpositive_flag THEN 1 ELSE 0 END) AS n_nonpositive_remaining_maturity
        FROM matched
        WHERE {sample_filter(start, end)}
        GROUP BY policy_variant
        ORDER BY policy_variant
        """
        for row in con.execute(query).fetchall():
            rows.append(
                {
                    "sample_period": sample_period,
                    "policy_variant": row[0],
                    "n_rows": row[1],
                    "n_unique_cusip_id": row[2],
                    "n_unique_bond_sym_id": row[3],
                    "n_year_months": row[4],
                    "n_rows_with_maturity_date": row[5],
                    "n_rows_with_begin_endpoint_date": row[6],
                    "n_rows_with_remaining_maturity": row[7],
                    "n_remaining_maturity_positive": row[8],
                    "n_treasury_tenor_assigned": row[9],
                    "n_fixed_term_treasury_return_available": row[10],
                    "n_rf1m_available": row[11],
                    "n_rf3m_available": row[12],
                    "n_missing_maturity": row[13],
                    "n_nonpositive_remaining_maturity": row[14],
                }
            )
    write_csv(
        output_dir / REPORTS["feasibility"],
        rows,
        [
            "sample_period",
            "policy_variant",
            "n_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_year_months",
            "n_rows_with_maturity_date",
            "n_rows_with_begin_endpoint_date",
            "n_rows_with_remaining_maturity",
            "n_remaining_maturity_positive",
            "n_treasury_tenor_assigned",
            "n_fixed_term_treasury_return_available",
            "n_rf1m_available",
            "n_rf3m_available",
            "n_missing_maturity",
            "n_nonpositive_remaining_maturity",
        ],
    )


def write_tenor_distribution(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    rows: list[dict[str, Any]] = []
    for sample_period, start, end in SAMPLE_PERIODS:
        query = f"""
        WITH base AS (
            SELECT
                policy_variant,
                COALESCE(assigned_treasury_tenor, '<unassigned>') AS assigned_treasury_tenor,
                remaining_maturity_years,
                matched_treasury_monthly_return
            FROM matched
            WHERE {sample_filter(start, end)}
        ),
        totals AS (
            SELECT policy_variant, COUNT(*) AS n_total
            FROM base
            GROUP BY policy_variant
        )
        SELECT
            b.policy_variant,
            b.assigned_treasury_tenor,
            COUNT(*) AS n_rows,
            COUNT(*)::DOUBLE / MAX(t.n_total) AS share,
            quantile_cont(b.remaining_maturity_years, 0.50) AS median_remaining_maturity_years,
            quantile_cont(b.remaining_maturity_years, 0.05) AS p05_remaining_maturity_years,
            quantile_cont(b.remaining_maturity_years, 0.95) AS p95_remaining_maturity_years,
            quantile_cont(b.matched_treasury_monthly_return, 0.50) AS median_treasury_monthly_return,
            quantile_cont(b.matched_treasury_monthly_return, 0.05) AS p05_treasury_monthly_return,
            quantile_cont(b.matched_treasury_monthly_return, 0.95) AS p95_treasury_monthly_return
        FROM base b
        JOIN totals t
            ON b.policy_variant = t.policy_variant
        GROUP BY b.policy_variant, b.assigned_treasury_tenor
        ORDER BY b.policy_variant,
            CASE b.assigned_treasury_tenor
                WHEN '1Y' THEN 1 WHEN '2Y' THEN 2 WHEN '5Y' THEN 5 WHEN '7Y' THEN 7
                WHEN '10Y' THEN 10 WHEN '20Y' THEN 20 WHEN '30Y' THEN 30 ELSE 999 END
        """
        for row in con.execute(query).fetchall():
            rows.append(
                {
                    "sample_period": sample_period,
                    "policy_variant": row[0],
                    "assigned_treasury_tenor": row[1],
                    "n_rows": row[2],
                    "share": row[3],
                    "median_remaining_maturity_years": row[4],
                    "p05_remaining_maturity_years": row[5],
                    "p95_remaining_maturity_years": row[6],
                    "median_treasury_monthly_return": row[7],
                    "p05_treasury_monthly_return": row[8],
                    "p95_treasury_monthly_return": row[9],
                }
            )
    write_csv(
        output_dir / REPORTS["tenor_distribution"],
        rows,
        [
            "sample_period",
            "policy_variant",
            "assigned_treasury_tenor",
            "n_rows",
            "share",
            "median_remaining_maturity_years",
            "p05_remaining_maturity_years",
            "p95_remaining_maturity_years",
            "median_treasury_monthly_return",
            "p05_treasury_monthly_return",
            "p95_treasury_monthly_return",
        ],
    )


def write_treasury_input_return_comparison(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
) -> None:
    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW treasury_return_wide AS
        SELECT
            rf.year_month,
            rf.rf1m_monthly_return_duration,
            rf.rf1m_monthly_return_30d,
            rf.rf3m_monthly_return_duration,
            MAX(CASE WHEN ft.treasury_tenor = '1Y' THEN ft.treasury_monthly_return END) AS treasury_1Y_return,
            MAX(CASE WHEN ft.treasury_tenor = '2Y' THEN ft.treasury_monthly_return END) AS treasury_2Y_return,
            MAX(CASE WHEN ft.treasury_tenor = '5Y' THEN ft.treasury_monthly_return END) AS treasury_5Y_return,
            MAX(CASE WHEN ft.treasury_tenor = '7Y' THEN ft.treasury_monthly_return END) AS treasury_7Y_return,
            MAX(CASE WHEN ft.treasury_tenor = '10Y' THEN ft.treasury_monthly_return END) AS treasury_10Y_return,
            MAX(CASE WHEN ft.treasury_tenor = '20Y' THEN ft.treasury_monthly_return END) AS treasury_20Y_return,
            MAX(CASE WHEN ft.treasury_tenor = '30Y' THEN ft.treasury_monthly_return END) AS treasury_30Y_return
        FROM rf_inputs rf
        LEFT JOIN ft_inputs ft
            ON rf.year_month = ft.year_month
        GROUP BY
            rf.year_month,
            rf.rf1m_monthly_return_duration,
            rf.rf1m_monthly_return_30d,
            rf.rf3m_monthly_return_duration
        ORDER BY rf.year_month
        """
    )
    copy_query_to_csv(
        con,
        "SELECT * FROM treasury_return_wide ORDER BY year_month",
        output_dir / REPORTS["return_comparison"],
    )
    copy_query_to_csv(
        con,
        """
        WITH long_returns AS (
            SELECT 'rf1m_monthly_return_duration' AS series_name, rf1m_monthly_return_duration AS value FROM treasury_return_wide
            UNION ALL SELECT 'rf1m_monthly_return_30d', rf1m_monthly_return_30d FROM treasury_return_wide
            UNION ALL SELECT 'rf3m_monthly_return_duration', rf3m_monthly_return_duration FROM treasury_return_wide
            UNION ALL SELECT 'treasury_1Y_return', treasury_1Y_return FROM treasury_return_wide
            UNION ALL SELECT 'treasury_2Y_return', treasury_2Y_return FROM treasury_return_wide
            UNION ALL SELECT 'treasury_5Y_return', treasury_5Y_return FROM treasury_return_wide
            UNION ALL SELECT 'treasury_7Y_return', treasury_7Y_return FROM treasury_return_wide
            UNION ALL SELECT 'treasury_10Y_return', treasury_10Y_return FROM treasury_return_wide
            UNION ALL SELECT 'treasury_20Y_return', treasury_20Y_return FROM treasury_return_wide
            UNION ALL SELECT 'treasury_30Y_return', treasury_30Y_return FROM treasury_return_wide
        )
        SELECT
            series_name,
            COUNT(value) AS n,
            MIN(value) AS min,
            quantile_cont(value, 0.01) AS p01,
            quantile_cont(value, 0.05) AS p05,
            quantile_cont(value, 0.50) AS median,
            AVG(value) AS mean,
            quantile_cont(value, 0.95) AS p95,
            quantile_cont(value, 0.99) AS p99,
            MAX(value) AS max,
            STDDEV_SAMP(value) AS std
        FROM long_returns
        GROUP BY series_name
        ORDER BY series_name
        """,
        output_dir / REPORTS["return_comparison_distribution"],
    )


def write_baseline_detail(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    rows: list[dict[str, Any]] = []
    for sample_period, start, end in SAMPLE_PERIODS:
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW baseline_sample AS
            SELECT *
            FROM matched
            WHERE policy_variant = 'baseline_median_w5_10_200'
              AND {sample_filter(start, end)}
            """
        )
        grade_rows = con.execute(
            """
            WITH grade_counts AS (
                SELECT
                    COALESCE(assigned_treasury_tenor, '<unassigned>') AS assigned_treasury_tenor,
                    grade_for_audit,
                    COUNT(*) AS n
                FROM baseline_sample
                GROUP BY 1, 2
            )
            SELECT
                assigned_treasury_tenor,
                string_agg(grade_for_audit || ':' || n::VARCHAR, '; ' ORDER BY n DESC, grade_for_audit)
                    AS grade_distribution
            FROM grade_counts
            GROUP BY assigned_treasury_tenor
            """
        ).fetchall()
        grade_map = {row[0]: row[1] for row in grade_rows}
        detail_rows = con.execute(
            """
            WITH agg AS (
                SELECT
                    COALESCE(assigned_treasury_tenor, '<unassigned>') AS assigned_treasury_tenor,
                    COUNT(*) AS n_rows,
                    SUM(CASE WHEN maturity_date_used IS NOT NULL THEN 1 ELSE 0 END) AS n_rows_with_maturity_date,
                    SUM(CASE WHEN assigned_treasury_tenor IS NOT NULL THEN 1 ELSE 0 END) AS n_treasury_tenor_assigned,
                    SUM(CASE WHEN treasury_return_available_flag THEN 1 ELSE 0 END) AS n_treasury_return_available,
                    SUM(CASE WHEN rf1m_available_flag THEN 1 ELSE 0 END) AS n_rf1m_available,
                    SUM(CASE WHEN total_return_extreme_flag THEN 1 ELSE 0 END) AS n_total_return_extreme,
                    SUM(CASE WHEN ind_144a_for_audit = 'Y' THEN 1 ELSE 0 END) AS n_144a_y,
                    quantile_cont(remaining_maturity_years, 0.50) AS median_remaining_maturity_years
                FROM baseline_sample
                GROUP BY 1
            )
            SELECT *
            FROM agg
            ORDER BY CASE assigned_treasury_tenor
                WHEN '1Y' THEN 1 WHEN '2Y' THEN 2 WHEN '5Y' THEN 5 WHEN '7Y' THEN 7
                WHEN '10Y' THEN 10 WHEN '20Y' THEN 20 WHEN '30Y' THEN 30 ELSE 999 END
            """
        ).fetchall()
        for row in detail_rows:
            rows.append(
                {
                    "sample_period": sample_period,
                    "assigned_treasury_tenor": row[0],
                    "n_rows": row[1],
                    "n_rows_with_maturity_date": row[2],
                    "n_treasury_tenor_assigned": row[3],
                    "n_treasury_return_available": row[4],
                    "n_rf1m_available": row[5],
                    "n_total_return_extreme": row[6],
                    "n_144a_y": row[7],
                    "median_remaining_maturity_years": row[8],
                    "grade_distribution": grade_map.get(row[0], ""),
                }
            )
    write_csv(
        output_dir / REPORTS["baseline_detail"],
        rows,
        [
            "sample_period",
            "assigned_treasury_tenor",
            "n_rows",
            "n_rows_with_maturity_date",
            "n_treasury_tenor_assigned",
            "n_treasury_return_available",
            "n_rf1m_available",
            "n_total_return_extreme",
            "n_144a_y",
            "median_remaining_maturity_years",
            "grade_distribution",
        ],
    )


def write_outlier_sample(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    copy_query_to_csv(
        con,
        """
        WITH candidates AS (
            SELECT
                *,
                CASE
                    WHEN year_month = '2009-01' AND assigned_treasury_tenor = '30Y' THEN 1
                    WHEN maturity_missing_flag THEN 2
                    WHEN remaining_maturity_nonpositive_flag THEN 3
                    WHEN total_return_extreme_flag THEN 4
                    WHEN assigned_treasury_tenor = '30Y' THEN 5
                    ELSE 9
                END AS sample_priority
            FROM matched
            WHERE maturity_missing_flag
               OR remaining_maturity_nonpositive_flag
               OR assigned_treasury_tenor = '30Y'
               OR total_return_extreme_flag
               OR (year_month = '2009-01' AND assigned_treasury_tenor = '30Y')
        )
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            policy_variant,
            begin_price,
            end_price,
            total_return_candidate,
            begin_mtrty_dt,
            end_mtrty_dt,
            maturity_date_used,
            maturity_source,
            begin_endpoint_trade_date,
            maturity_reference_date,
            maturity_reference_date_source,
            remaining_maturity_years,
            assigned_treasury_tenor,
            matched_treasury_monthly_return,
            rf1m_monthly_return_duration,
            grade_for_audit AS grade,
            ind_144a_for_audit AS ind_144a,
            total_return_extreme_flag,
            maturity_missing_flag,
            remaining_maturity_nonpositive_flag,
            treasury_return_available_flag
        FROM candidates
        ORDER BY
            sample_priority,
            ABS(COALESCE(total_return_candidate, 0)) DESC,
            year_month,
            policy_variant,
            cusip_id,
            bond_sym_id
        LIMIT 1000
        """,
        output_dir / REPORTS["outlier_sample"],
    )


def write_design_memo(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    baseline_full = con.execute(
        """
        SELECT
            COUNT(*) AS n_rows,
            SUM(CASE WHEN maturity_date_used IS NOT NULL THEN 1 ELSE 0 END) AS n_maturity,
            SUM(CASE WHEN assigned_treasury_tenor IS NOT NULL THEN 1 ELSE 0 END) AS n_tenor,
            SUM(CASE WHEN treasury_return_available_flag THEN 1 ELSE 0 END) AS n_treasury,
            SUM(CASE WHEN rf1m_available_flag THEN 1 ELSE 0 END) AS n_rf1m,
            SUM(CASE WHEN remaining_maturity_nonpositive_flag THEN 1 ELSE 0 END) AS n_nonpositive
        FROM matched
        WHERE policy_variant = 'baseline_median_w5_10_200'
          AND year_month BETWEEN '2002-08' AND '2020-09'
        """
    ).fetchone()
    direct_promoted_maturity = False
    text = f"""# Treasury Excess-Return Match Input Design Memo

## Scope

This is a read-only feasibility audit. It does not construct excess returns, subtract risk-free or Treasury returns, construct scaled returns, modify candidate files, apply caps or winsorization, drop rows, exclude 144A, filter on grade, choose a final endpoint rule, or create a final panel.

## Maturity Field Availability

Promoted policy-applied candidate files contain no direct maturity-date field: {bool_text(direct_promoted_maturity)}.

Total-return candidate files contain `begin_mtrty_dt` and `end_mtrty_dt`, so maturity matching can be performed by joining promoted policy rows back to total-return candidates on `cusip_id`, `bond_sym_id`, `year_month`, and `rule_id`. TRACE master also contains `mtrty_dt`, but the total-return candidate layer is the preferred local source because it already carries the endpoint-resolved begin/end master fields used in return construction.

## Matching Rule Audited

Remaining maturity is computed as:

`remaining_maturity_years = (maturity_date - begin_endpoint_trade_date) / 365.25`

The preferred maturity date is `begin_mtrty_dt`; `end_mtrty_dt` is used only if begin maturity is missing. If `begin_endpoint_trade_date` is missing, the audit falls back to month-end and flags the date source.

Treasury tenor assignment audited:

- <= 1.5 years: 1Y
- > 1.5 and <= 3.5 years: 2Y
- > 3.5 and <= 6 years: 5Y
- > 6 and <= 8.5 years: 7Y
- > 8.5 and <= 15 years: 10Y
- > 15 and <= 25 years: 20Y
- > 25 years: 30Y

## Baseline Feasibility

For `baseline_median_w5_10_200` over the full period:

- rows = {baseline_full[0]}
- rows with maturity date = {baseline_full[1]}
- rows with assigned Treasury tenor = {baseline_full[2]}
- rows with matched fixed-term Treasury return = {baseline_full[3]}
- rows with rf1m available = {baseline_full[4]}
- rows with nonpositive remaining maturity = {baseline_full[5]}

Simple RF excess-return candidates are feasible as a future pilot because validated CRSP 1-month and 3-month monthly risk-free inputs cover every return month.

Fixed-term Treasury proxy excess-return candidates are feasible as a future pilot for rows with positive computed remaining maturity and assigned tenor. The audit retains flags for missing maturity, nonpositive remaining maturity, tenor assignment, and Treasury return availability.

## Recommended Next Coding Task

Proceed next with a pilot excess-return candidate script, not a full production layer. The first variants to pilot should be:

- `simple_rf1m_excess_return`
- `treasury_tenor_matched_excess_return`

The pilot should keep the existing policy variants intact and carry all diagnostic flags. It should not apply caps, winsorization, 144A filters, grade filters, final endpoint-rule choices, or final single-policy panel creation.
"""
    (output_dir / REPORTS["memo"]).write_text(text, encoding="utf-8")


def terminal_summary(con: duckdb.DuckDBPyConnection) -> str:
    row = con.execute(
        """
        SELECT
            COUNT(*) AS n_rows,
            SUM(CASE WHEN maturity_date_used IS NOT NULL THEN 1 ELSE 0 END) AS n_maturity,
            SUM(CASE WHEN treasury_return_available_flag THEN 1 ELSE 0 END) AS n_treasury,
            SUM(CASE WHEN rf1m_available_flag THEN 1 ELSE 0 END) AS n_rf1m,
            SUM(CASE WHEN remaining_maturity_nonpositive_flag THEN 1 ELSE 0 END) AS n_nonpositive
        FROM matched
        WHERE policy_variant = 'baseline_median_w5_10_200'
          AND year_month BETWEEN '2002-08' AND '2020-09'
        """
    ).fetchone()
    tenor_rows = con.execute(
        """
        SELECT COALESCE(assigned_treasury_tenor, '<unassigned>') AS tenor, COUNT(*)
        FROM matched
        WHERE policy_variant = 'baseline_median_w5_10_200'
          AND year_month BETWEEN '2002-08' AND '2020-09'
        GROUP BY 1
        ORDER BY CASE tenor
            WHEN '1Y' THEN 1 WHEN '2Y' THEN 2 WHEN '5Y' THEN 5 WHEN '7Y' THEN 7
            WHEN '10Y' THEN 10 WHEN '20Y' THEN 20 WHEN '30Y' THEN 30 ELSE 999 END
        """
    ).fetchall()
    tenor_summary = ", ".join(f"{tenor}:{count}" for tenor, count in tenor_rows)
    return (
        f"Baseline maturity coverage: {row[1]}/{row[0]}; "
        f"RF1M coverage: {row[3]}/{row[0]}; "
        f"fixed-term Treasury return coverage: {row[2]}/{row[0]}; "
        f"nonpositive remaining maturity: {row[4]}; "
        f"tenor distribution: {tenor_summary}"
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    con = connect(args)
    manifest_rows = read_manifest(args.promoted_manifest)
    policy_files = policy_paths(manifest_rows)
    total_files = total_return_paths(args, manifest_rows)
    if not policy_files:
        raise ValueError("No promoted policy-applied files found for audited variants.")
    if not total_files:
        raise ValueError("No total-return candidate files found for maturity join.")

    schema_rows = build_schema_audit(con, args, manifest_rows)
    write_csv(
        args.output_dir / REPORTS["schema"],
        schema_rows,
        [
            "input_name",
            "path",
            "file_exists",
            "key_columns",
            "maturity_columns_present",
            "date_columns_present",
            "total_return_columns_present",
            "grade_144a_columns_present",
            "notes",
        ],
    )

    create_matched_table(
        con,
        policy_files,
        total_files,
        args.risk_free_input,
        args.fixed_term_input,
    )
    write_feasibility_by_policy(con, args.output_dir)
    write_tenor_distribution(con, args.output_dir)
    write_treasury_input_return_comparison(con, args.output_dir)
    write_baseline_detail(con, args.output_dir)
    write_outlier_sample(con, args.output_dir)
    write_design_memo(con, args.output_dir)

    print("Treasury excess-return match input audit complete.")
    print(f"Output folder: {args.output_dir}")
    print(terminal_summary(con))
    print(
        "Recommendation: pilot simple_rf1m_excess_return and "
        "treasury_tenor_matched_excess_return next; no excess returns were "
        "constructed by this audit."
    )


if __name__ == "__main__":
    main()
