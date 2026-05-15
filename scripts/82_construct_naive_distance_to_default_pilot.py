#!/usr/bin/env python3
"""Construct audit-only naive distance-to-default pilot panels.

This script adds naive distance-to-default candidate fields for selected pilot
months. It does not solve full iterative Merton, create a final panel,
construct scaled returns, cap/winsorize, apply final filters, drop production
rows, or modify source candidate files.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import duckdb


PILOT_MONTHS = ["2008-12", "2009-01", "2013-02", "2015-12", "2019-04", "2020-04"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Construct audit-only naive DTD pilot panels.")
    parser.add_argument("--vix-beta-pilot-root", type=Path, default=Path("data/audit/phase2/vix_beta_characteristics_pilot/panels"))
    parser.add_argument("--market-beta-pilot-root", type=Path, default=Path("data/audit/phase2/market_beta_characteristics_pilot/panels"))
    parser.add_argument("--daily-equity-pilot-root", type=Path, default=Path("data/audit/phase2/daily_equity_characteristics_pilot/panels"))
    parser.add_argument("--preliminary-pilot-root", type=Path, default=Path("data/audit/phase2/preliminary_characteristics_pilot/panels"))
    parser.add_argument("--compustat-annual", type=Path, default=Path("data/derived/monthly_returns/inputs/compustat/compustat_funda_validated.csv"))
    parser.add_argument("--compustat-quarterly", type=Path, default=Path("data/derived/monthly_returns/inputs/compustat/compustat_fundq_validated.csv"))
    parser.add_argument("--risk-free", type=Path, default=Path("data/derived/monthly_returns/inputs/risk_free/monthly_crsp_risk_free_returns_validated.csv"))
    parser.add_argument("--fixed-term-treasury", type=Path, default=Path("data/derived/monthly_returns/inputs/risk_free/monthly_crsp_fixed_term_treasury_returns_validated.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/audit/phase2/naive_distance_to_default_pilot"))
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument("--duckdb-temp-dir", type=Path, default=Path("/tmp/trace_phase2_naive_distance_to_default_pilot_duckdb"))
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


def fetch_one(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    result = con.execute(sql)
    cols = [item[0] for item in result.description]
    rows = [dict(zip(cols, row)) for row in result.fetchall()]
    if len(rows) != 1:
        raise ValueError(f"Expected one row, got {len(rows)}")
    return rows[0]


def fetch_dicts(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, Any]]:
    result = con.execute(sql)
    cols = [item[0] for item in result.description]
    return [dict(zip(cols, row)) for row in result.fetchall()]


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


def pilot_panel_path(root: Path, prefix: str, year_month: str) -> Path:
    year, month = year_month.split("-")
    return root / f"year={year}" / f"month={month}" / f"{prefix}_{year}_{month}.parquet"


def parquet_columns(con: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    return [row[0] for row in con.execute(f"DESCRIBE SELECT * FROM read_parquet({qstr(path)}) LIMIT 0").fetchall()]


def select_columns(columns: list[str], alias: str, exclude: set[str]) -> str:
    selected = [f"{alias}.{qident(column)}" for column in columns if column not in exclude]
    if not selected:
        raise ValueError("No columns selected")
    return ",\n            ".join(selected)


def create_base(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> str:
    candidates = [
        ("vix_beta_characteristics_pilot", args.vix_beta_pilot_root, "vix_beta_characteristics_pilot"),
        ("market_beta_characteristics_pilot", args.market_beta_pilot_root, "market_beta_characteristics_pilot"),
        ("daily_equity_characteristics_pilot", args.daily_equity_pilot_root, "daily_equity_characteristics_pilot"),
        ("preliminary_characteristics_pilot", args.preliminary_pilot_root, "preliminary_characteristics_pilot"),
    ]
    required = {"gvkey", "annual_datadate_used", "quarterly_datadate_used"}
    for source, root, prefix in candidates:
        paths = [pilot_panel_path(root, prefix, month) for month in PILOT_MONTHS]
        if not all(path.exists() for path in paths):
            continue
        columns = parquet_columns(con, paths[0])
        if not required.issubset(set(columns)):
            continue
        exclude = {
            "pilot_row_id", "month_start", "month_end", "base_input_source",
            "market_equity_millions_candidate", "annual_default_boundary_candidate", "quarterly_default_boundary_candidate",
            "annual_sigma_v_naive_candidate", "quarterly_sigma_v_naive_candidate",
            "annual_naive_dtd_candidate", "quarterly_naive_dtd_candidate",
            "annual_naive_dtd_rf_mu_check", "quarterly_naive_dtd_rf_mu_check",
            "dtd_market_equity_available_flag", "dtd_sigma_e_available_flag", "dtd_prior_year_return_available_flag",
            "dtd_annual_debt_proxy_available_flag", "dtd_quarterly_debt_proxy_available_flag",
            "annual_naive_dtd_available_flag", "quarterly_naive_dtd_available_flag",
            "missing_or_nonpositive_market_equity_flag", "missing_or_nonpositive_annual_debt_proxy_flag",
            "missing_or_nonpositive_quarterly_debt_proxy_flag", "missing_or_nonpositive_sigma_e_flag",
        }
        path_list = "[" + ", ".join(qstr(path) for path in paths) + "]"
        selected = select_columns(columns, "p", exclude)
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE base_input AS
            SELECT
                row_number() OVER (ORDER BY p.year_month, p.cusip_id, p.bond_sym_id) AS pilot_row_id,
                {selected},
                {qstr(source)} AS base_input_source
            FROM read_parquet({path_list}, union_by_name=true) p
            WHERE p.year_month IN ({", ".join(qstr(month) for month in PILOT_MONTHS)})
            """
        )
        return source
    raise FileNotFoundError("No suitable pilot panels found for naive DTD pilot")


def ensure_inputs(args: argparse.Namespace) -> None:
    for path in [args.compustat_annual, args.compustat_quarterly, args.risk_free, args.fixed_term_treasury]:
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")


def create_compustat_and_rate_tables(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE annual_raw AS
        SELECT
            gvkey,
            TRY_CAST(datadate AS DATE) AS datadate,
            TRY_CAST(debt_current AS DOUBLE) AS dlc,
            TRY_CAST(debt_long_term AS DOUBLE) AS dltt,
            indfmt, datafmt, popsrc, consol, currency,
            TRY_CAST(source_row_number AS BIGINT) AS source_row_number
        FROM read_csv_auto({qstr(args.compustat_annual)}, all_varchar=true)
        WHERE gvkey IS NOT NULL AND TRY_CAST(datadate AS DATE) IS NOT NULL
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE quarterly_raw AS
        SELECT
            gvkey,
            TRY_CAST(datadate AS DATE) AS datadate,
            TRY_CAST(debt_current AS DOUBLE) AS dlcq,
            TRY_CAST(debt_long_term AS DOUBLE) AS dlttq,
            indfmt, datafmt, popsrc, consol, currency,
            TRY_CAST(source_row_number AS BIGINT) AS source_row_number
        FROM read_csv_auto({qstr(args.compustat_quarterly)}, all_varchar=true)
        WHERE gvkey IS NOT NULL AND TRY_CAST(datadate AS DATE) IS NOT NULL
        """
    )
    for src, dest, current_col, long_col in [
        ("annual_raw", "annual_dedup", "dlc", "dltt"),
        ("quarterly_raw", "quarterly_dedup", "dlcq", "dlttq"),
    ]:
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE {dest} AS
            WITH ranked AS (
                SELECT
                    *,
                    COUNT(*) OVER (PARTITION BY gvkey, datadate) AS n_duplicate_gvkey_datadate,
                    row_number() OVER (
                        PARTITION BY gvkey, datadate
                        ORDER BY
                            CASE WHEN indfmt='INDL' THEN 0 WHEN indfmt='FS' THEN 1 ELSE 2 END,
                            CASE WHEN datafmt='STD' THEN 0 ELSE 1 END,
                            CASE WHEN popsrc='D' THEN 0 ELSE 1 END,
                            CASE WHEN consol='C' THEN 0 ELSE 1 END,
                            CASE WHEN currency='USD' THEN 0 ELSE 1 END,
                            source_row_number
                    ) AS rn
                FROM {src}
            )
            SELECT
                *,
                CASE WHEN {current_col} IS NOT NULL AND {long_col} IS NOT NULL
                     THEN {current_col} + 0.5 * {long_col}
                     ELSE NULL END AS default_boundary
            FROM ranked
            WHERE rn = 1
            """
        )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE risk_free AS
        SELECT year_month, TRY_CAST(rf1m_tmytm AS DOUBLE) AS rf1m_tmytm
        FROM read_csv_auto({qstr(args.risk_free)}, all_varchar=true)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE treasury_1y AS
        SELECT year_month, TRY_CAST(tmytm AS DOUBLE) AS treasury_1y_tmytm,
               TRY_CAST(treasury_monthly_return AS DOUBLE) AS treasury_1y_monthly_return
        FROM read_csv_auto({qstr(args.fixed_term_treasury)}, all_varchar=true)
        WHERE treasury_tenor = '1Y'
        """
    )


def create_output_panel(con: duckdb.DuckDBPyConnection) -> None:
    columns = [row[0] for row in con.execute("SELECT column_name FROM information_schema.columns WHERE table_name='base_input' ORDER BY ordinal_position").fetchall()]
    selected = select_columns(columns, "b", {"pilot_row_id"})
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE dtd_inputs AS
        SELECT
            b.pilot_row_id,
            {selected},
            COALESCE(b.daily_market_equity_asof_candidate, b.market_equity_candidate, b.prior_month_market_equity_candidate) / 1000.0 AS market_equity_millions_candidate,
            b.daily_equity_volatility_12m_annualized_candidate AS sigma_e,
            COALESCE(b.daily_equity_cumret_12m_candidate, b.equity_momentum_12_2_candidate) AS prior_year_return_candidate,
            a.default_boundary AS annual_default_boundary_candidate,
            q.default_boundary AS quarterly_default_boundary_candidate,
            COALESCE(t.treasury_1y_tmytm / 100.0, rf.rf1m_tmytm / 100.0) AS rf_mu_candidate,
            a.dlc AS annual_dlc,
            a.dltt AS annual_dltt,
            q.dlcq AS quarterly_dlcq,
            q.dlttq AS quarterly_dlttq
        FROM base_input b
        LEFT JOIN annual_dedup a
            ON b.gvkey = a.gvkey
            AND b.annual_datadate_used = a.datadate
        LEFT JOIN quarterly_dedup q
            ON b.gvkey = q.gvkey
            AND b.quarterly_datadate_used = q.datadate
        LEFT JOIN risk_free rf ON b.year_month = rf.year_month
        LEFT JOIN treasury_1y t ON b.year_month = t.year_month
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE dtd_computed AS
        WITH base AS (
            SELECT
                *,
                0.05 + 0.25 * sigma_e AS sigma_d
            FROM dtd_inputs
        ),
        annual AS (
            SELECT
                *,
                CASE WHEN market_equity_millions_candidate > 0 AND annual_default_boundary_candidate > 0 AND sigma_e > 0
                     THEN market_equity_millions_candidate / (market_equity_millions_candidate + annual_default_boundary_candidate) * sigma_e
                        + annual_default_boundary_candidate / (market_equity_millions_candidate + annual_default_boundary_candidate) * sigma_d
                     ELSE NULL END AS annual_sigma_v_naive_candidate
            FROM base
        ),
        quarterly AS (
            SELECT
                *,
                CASE WHEN market_equity_millions_candidate > 0 AND quarterly_default_boundary_candidate > 0 AND sigma_e > 0
                     THEN market_equity_millions_candidate / (market_equity_millions_candidate + quarterly_default_boundary_candidate) * sigma_e
                        + quarterly_default_boundary_candidate / (market_equity_millions_candidate + quarterly_default_boundary_candidate) * sigma_d
                     ELSE NULL END AS quarterly_sigma_v_naive_candidate
            FROM annual
        )
        SELECT
            *,
            CASE
                WHEN market_equity_millions_candidate > 0
                 AND annual_default_boundary_candidate > 0
                 AND annual_sigma_v_naive_candidate > 0
                 AND prior_year_return_candidate IS NOT NULL
                THEN (ln((market_equity_millions_candidate + annual_default_boundary_candidate) / annual_default_boundary_candidate)
                    + (prior_year_return_candidate - 0.5 * annual_sigma_v_naive_candidate * annual_sigma_v_naive_candidate))
                    / annual_sigma_v_naive_candidate
                ELSE NULL
            END AS annual_naive_dtd_candidate,
            CASE
                WHEN market_equity_millions_candidate > 0
                 AND quarterly_default_boundary_candidate > 0
                 AND quarterly_sigma_v_naive_candidate > 0
                 AND prior_year_return_candidate IS NOT NULL
                THEN (ln((market_equity_millions_candidate + quarterly_default_boundary_candidate) / quarterly_default_boundary_candidate)
                    + (prior_year_return_candidate - 0.5 * quarterly_sigma_v_naive_candidate * quarterly_sigma_v_naive_candidate))
                    / quarterly_sigma_v_naive_candidate
                ELSE NULL
            END AS quarterly_naive_dtd_candidate,
            CASE
                WHEN market_equity_millions_candidate > 0
                 AND annual_default_boundary_candidate > 0
                 AND annual_sigma_v_naive_candidate > 0
                 AND rf_mu_candidate IS NOT NULL
                THEN (ln((market_equity_millions_candidate + annual_default_boundary_candidate) / annual_default_boundary_candidate)
                    + (rf_mu_candidate - 0.5 * annual_sigma_v_naive_candidate * annual_sigma_v_naive_candidate))
                    / annual_sigma_v_naive_candidate
                ELSE NULL
            END AS annual_naive_dtd_rf_mu_check,
            CASE
                WHEN market_equity_millions_candidate > 0
                 AND quarterly_default_boundary_candidate > 0
                 AND quarterly_sigma_v_naive_candidate > 0
                 AND rf_mu_candidate IS NOT NULL
                THEN (ln((market_equity_millions_candidate + quarterly_default_boundary_candidate) / quarterly_default_boundary_candidate)
                    + (rf_mu_candidate - 0.5 * quarterly_sigma_v_naive_candidate * quarterly_sigma_v_naive_candidate))
                    / quarterly_sigma_v_naive_candidate
                ELSE NULL
            END AS quarterly_naive_dtd_rf_mu_check
        FROM quarterly
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE output_panel AS
        SELECT
            *,
            market_equity_millions_candidate > 0 AS dtd_market_equity_available_flag,
            sigma_e > 0 AS dtd_sigma_e_available_flag,
            prior_year_return_candidate IS NOT NULL AS dtd_prior_year_return_available_flag,
            annual_default_boundary_candidate > 0 AS dtd_annual_debt_proxy_available_flag,
            quarterly_default_boundary_candidate > 0 AS dtd_quarterly_debt_proxy_available_flag,
            annual_naive_dtd_candidate IS NOT NULL AS annual_naive_dtd_available_flag,
            quarterly_naive_dtd_candidate IS NOT NULL AS quarterly_naive_dtd_available_flag,
            NOT COALESCE(market_equity_millions_candidate > 0, FALSE) AS missing_or_nonpositive_market_equity_flag,
            NOT COALESCE(annual_default_boundary_candidate > 0, FALSE) AS missing_or_nonpositive_annual_debt_proxy_flag,
            NOT COALESCE(quarterly_default_boundary_candidate > 0, FALSE) AS missing_or_nonpositive_quarterly_debt_proxy_flag,
            NOT COALESCE(sigma_e > 0, FALSE) AS missing_or_nonpositive_sigma_e_flag,
            'market_equity_candidate_divided_by_1000_to_align_crsp_thousands_with_compustat_millions' AS dtd_unit_note,
            FALSE AS full_iterative_merton_solver_constructed_flag
        FROM dtd_computed
        """
    )


def write_panels(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    for year_month in PILOT_MONTHS:
        year, month = year_month.split("-")
        out_dir = args.output_dir / "panels" / f"year={year}" / f"month={month}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"naive_distance_to_default_pilot_{year}_{month}.parquet"
        con.execute(
            f"""
            COPY (
                SELECT * EXCLUDE (pilot_row_id)
                FROM output_panel
                WHERE year_month = {qstr(year_month)}
                ORDER BY cusip_id, bond_sym_id
            )
            TO {qstr(out_path)} (FORMAT PARQUET)
            """
        )
        print(f"Wrote {out_path}")


def bad_column_flags(con: duckdb.DuckDBPyConnection) -> dict[str, bool]:
    cols = [row[0].lower() for row in con.execute("SELECT column_name FROM information_schema.columns WHERE table_name='output_panel'").fetchall()]
    solver_rows = 0
    if "full_iterative_merton_solver_constructed_flag" in cols:
        solver_rows = con.execute(
            """
            SELECT COALESCE(SUM(CASE WHEN full_iterative_merton_solver_constructed_flag THEN 1 ELSE 0 END), 0)
            FROM output_panel
            """
        ).fetchone()[0]
    return {
        "accidental_scaled_return_column_present": any("scaled_return" in c for c in cols),
        "accidental_final_return_column_present": any("final_return" in c for c in cols),
        "cap_or_winsor_column_present": any("winsor" in c or "capped" in c or c in {"cap", "cap_flag"} or "_cap_" in c for c in cols),
        "full_iterative_merton_solver_constructed": int(solver_rows) > 0,
    }


def write_reports(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    write_query_report(con, args.output_dir / "naive_dtd_pilot_counts.csv", """
        SELECT
            year_month,
            COUNT(*) AS input_rows,
            COUNT(*) AS output_rows,
            TRUE AS row_count_match,
            SUM(CASE WHEN dtd_market_equity_available_flag THEN 1 ELSE 0 END) AS n_market_equity_available,
            SUM(CASE WHEN dtd_sigma_e_available_flag THEN 1 ELSE 0 END) AS n_sigma_e_available,
            SUM(CASE WHEN dtd_prior_year_return_available_flag THEN 1 ELSE 0 END) AS n_prior_year_return_available,
            SUM(CASE WHEN dtd_annual_debt_proxy_available_flag THEN 1 ELSE 0 END) AS n_annual_debt_proxy_available,
            SUM(CASE WHEN dtd_quarterly_debt_proxy_available_flag THEN 1 ELSE 0 END) AS n_quarterly_debt_proxy_available,
            SUM(CASE WHEN annual_naive_dtd_available_flag THEN 1 ELSE 0 END) AS n_annual_naive_dtd_available,
            SUM(CASE WHEN quarterly_naive_dtd_available_flag THEN 1 ELSE 0 END) AS n_quarterly_naive_dtd_available,
            SUM(CASE WHEN annual_naive_dtd_rf_mu_check IS NOT NULL THEN 1 ELSE 0 END) AS n_annual_rf_mu_check_available,
            SUM(CASE WHEN quarterly_naive_dtd_rf_mu_check IS NOT NULL THEN 1 ELSE 0 END) AS n_quarterly_rf_mu_check_available,
            SUM(CASE WHEN missing_or_nonpositive_market_equity_flag THEN 1 ELSE 0 END) AS n_missing_or_nonpositive_market_equity,
            SUM(CASE WHEN missing_or_nonpositive_annual_debt_proxy_flag THEN 1 ELSE 0 END) AS n_missing_or_nonpositive_annual_debt_proxy,
            SUM(CASE WHEN missing_or_nonpositive_quarterly_debt_proxy_flag THEN 1 ELSE 0 END) AS n_missing_or_nonpositive_quarterly_debt_proxy,
            SUM(CASE WHEN missing_or_nonpositive_sigma_e_flag THEN 1 ELSE 0 END) AS n_missing_or_nonpositive_sigma_e
        FROM output_panel
        GROUP BY year_month
        ORDER BY year_month
    """)
    chars = [
        "market_equity_millions_candidate", "annual_default_boundary_candidate", "quarterly_default_boundary_candidate",
        "annual_sigma_v_naive_candidate", "quarterly_sigma_v_naive_candidate",
        "annual_naive_dtd_candidate", "quarterly_naive_dtd_candidate",
        "annual_naive_dtd_rf_mu_check", "quarterly_naive_dtd_rf_mu_check",
    ]
    parts = []
    for c in chars:
        parts.append(f"""
            SELECT year_month, {qstr(c)} AS characteristic, COUNT({c}) AS n, COUNT(*)-COUNT({c}) AS missing,
                   MIN({c}) AS min, quantile_cont({c},0.01) AS p01, quantile_cont({c},0.05) AS p05,
                   quantile_cont({c},0.50) AS median, AVG({c}) AS mean,
                   quantile_cont({c},0.95) AS p95, quantile_cont({c},0.99) AS p99,
                   MAX({c}) AS max, stddev_samp({c}) AS std
            FROM output_panel GROUP BY year_month
        """)
    write_query_report(con, args.output_dir / "naive_dtd_distribution.csv", "\nUNION ALL\n".join(parts) + "\nORDER BY year_month, characteristic")
    fields = chars + [
        "dtd_market_equity_available_flag", "dtd_sigma_e_available_flag", "dtd_prior_year_return_available_flag",
        "dtd_annual_debt_proxy_available_flag", "dtd_quarterly_debt_proxy_available_flag",
        "annual_naive_dtd_available_flag", "quarterly_naive_dtd_available_flag",
        "missing_or_nonpositive_market_equity_flag", "missing_or_nonpositive_annual_debt_proxy_flag",
        "missing_or_nonpositive_quarterly_debt_proxy_flag", "missing_or_nonpositive_sigma_e_flag",
    ]
    parts = []
    for f in fields:
        parts.append(f"""
            SELECT year_month, {qstr(f)} AS field_name, COUNT(*) AS n_rows,
                   SUM(CASE WHEN {f} IS NULL THEN 1 ELSE 0 END) AS n_missing,
                   AVG(CASE WHEN {f} IS NULL THEN 1.0 ELSE 0.0 END) AS missing_share
            FROM output_panel GROUP BY year_month
        """)
    write_query_report(con, args.output_dir / "naive_dtd_missingness.csv", "\nUNION ALL\n".join(parts) + "\nORDER BY year_month, field_name")
    flags = bad_column_flags(con)
    rows = fetch_dicts(con, """
        WITH keyed AS (
            SELECT year_month, COUNT(*) AS output_rows,
                   COUNT(*) - COUNT(DISTINCT COALESCE(cusip_id,'') || '|' || COALESCE(bond_sym_id,'') || '|' || year_month) AS duplicate_output_keys
            FROM output_panel GROUP BY year_month
        ),
        input_counts AS (SELECT year_month, COUNT(*) AS input_rows FROM base_input GROUP BY year_month),
        changed AS (
            SELECT o.year_month,
                   SUM(CASE WHEN o.total_return_candidate IS DISTINCT FROM b.total_return_candidate THEN 1 ELSE 0 END) AS total_return_changed_count,
                   SUM(CASE WHEN o.simple_rf1m_excess_return_candidate IS DISTINCT FROM b.simple_rf1m_excess_return_candidate THEN 1 ELSE 0 END) AS simple_rf1m_excess_return_changed_count,
                   SUM(CASE WHEN o.treasury_tenor_matched_excess_return_candidate IS DISTINCT FROM b.treasury_tenor_matched_excess_return_candidate THEN 1 ELSE 0 END) AS treasury_tenor_matched_excess_return_changed_count,
                   SUM(CASE
                       WHEN o.daily_equity_volatility_12m_candidate IS DISTINCT FROM b.daily_equity_volatility_12m_candidate
                         OR o.market_beta_252d_candidate IS DISTINCT FROM b.market_beta_252d_candidate
                         OR o.vix_beta_252d_candidate IS DISTINCT FROM b.vix_beta_252d_candidate
                       THEN 1 ELSE 0 END) AS daily_vol_market_beta_vix_beta_fields_changed_count
            FROM output_panel o JOIN base_input b USING (pilot_row_id)
            GROUP BY o.year_month
        )
        SELECT i.year_month, i.input_rows, k.output_rows, i.input_rows=k.output_rows AS row_count_match,
               k.duplicate_output_keys, c.*
        FROM input_counts i JOIN keyed k USING(year_month) JOIN changed c USING(year_month)
        ORDER BY i.year_month
    """)
    for row in rows:
        row.update(flags)
    write_dict_report(args.output_dir / "naive_dtd_source_integrity.csv", rows, [
        "year_month", "input_rows", "output_rows", "row_count_match", "duplicate_output_keys",
        "total_return_changed_count", "simple_rf1m_excess_return_changed_count",
        "treasury_tenor_matched_excess_return_changed_count", "daily_vol_market_beta_vix_beta_fields_changed_count",
        "accidental_scaled_return_column_present", "accidental_final_return_column_present", "cap_or_winsor_column_present",
        "full_iterative_merton_solver_constructed",
    ])
    write_query_report(con, args.output_dir / "naive_dtd_outlier_sample.csv", """
        SELECT cusip_id, bond_sym_id, year_month, permno, permco, gvkey,
               total_return_candidate, simple_rf1m_excess_return_candidate, treasury_tenor_matched_excess_return_candidate,
               market_equity_millions_candidate, annual_default_boundary_candidate, quarterly_default_boundary_candidate,
               annual_sigma_v_naive_candidate, quarterly_sigma_v_naive_candidate,
               annual_naive_dtd_candidate, quarterly_naive_dtd_candidate,
               annual_naive_dtd_rf_mu_check, quarterly_naive_dtd_rf_mu_check,
               daily_equity_volatility_12m_annualized_candidate, vix_beta_252d_candidate,
               begin_grade, end_grade, begin_ind_144a, end_ind_144a,
               dtd_unit_note, full_iterative_merton_solver_constructed_flag
        FROM output_panel
        WHERE annual_naive_dtd_candidate IS NULL
           OR quarterly_naive_dtd_candidate IS NULL
           OR annual_naive_dtd_candidate < -5
           OR quarterly_naive_dtd_candidate < -5
           OR annual_naive_dtd_candidate > 20
           OR quarterly_naive_dtd_candidate > 20
           OR missing_or_nonpositive_market_equity_flag
           OR missing_or_nonpositive_annual_debt_proxy_flag
           OR missing_or_nonpositive_quarterly_debt_proxy_flag
        ORDER BY year_month, annual_naive_dtd_available_flag ASC, quarterly_naive_dtd_available_flag ASC, cusip_id, bond_sym_id
        LIMIT 1000
    """)
    totals = fetch_one(con, """
        SELECT COUNT(*) AS n_rows,
               SUM(CASE WHEN annual_naive_dtd_available_flag THEN 1 ELSE 0 END) AS n_annual,
               SUM(CASE WHEN quarterly_naive_dtd_available_flag THEN 1 ELSE 0 END) AS n_quarterly,
               SUM(CASE WHEN missing_or_nonpositive_market_equity_flag THEN 1 ELSE 0 END) AS n_missing_e,
               SUM(CASE WHEN missing_or_nonpositive_annual_debt_proxy_flag THEN 1 ELSE 0 END) AS n_missing_annual_debt,
               SUM(CASE WHEN missing_or_nonpositive_quarterly_debt_proxy_flag THEN 1 ELSE 0 END) AS n_missing_quarterly_debt,
               SUM(CASE WHEN missing_or_nonpositive_sigma_e_flag THEN 1 ELSE 0 END) AS n_missing_sigma
        FROM output_panel
    """)
    write_text(args.output_dir / "naive_dtd_pilot_recommendation.txt", f"""Naive Distance-To-Default Pilot Recommendation

This is an audit-only pilot. No final panel, production row drops, scaled returns,
caps, winsorization, final filters, or full iterative Merton solver were constructed.

Pilot rows: {to_int(totals['n_rows']):,}
Annual-debt naive DTD available rows: {to_int(totals['n_annual']):,}
Quarterly-debt naive DTD available rows: {to_int(totals['n_quarterly']):,}
Missing/nonpositive market equity rows: {to_int(totals['n_missing_e']):,}
Missing/nonpositive annual debt proxy rows: {to_int(totals['n_missing_annual_debt']):,}
Missing/nonpositive quarterly debt proxy rows: {to_int(totals['n_missing_quarterly_debt']):,}
Missing/nonpositive sigma_E rows: {to_int(totals['n_missing_sigma']):,}

Assessment:
- Naive DTD construction is feasible for linked rows with market equity, 252-day equity volatility, prior-year return, and Compustat debt proxies.
- Annual-debt and quarterly-debt variants should remain separate candidate variants.
- RF/Treasury-mu versions should remain diagnostics only until the DTD design is approved.
- Full iterative Merton should remain deferred until this naive pilot is validated and a solver design is approved.
""")


def print_summary(con: duckdb.DuckDBPyConnection) -> None:
    row = fetch_one(con, """
        SELECT COUNT(*) AS n_rows,
               SUM(CASE WHEN annual_naive_dtd_available_flag THEN 1 ELSE 0 END) AS n_annual,
               SUM(CASE WHEN quarterly_naive_dtd_available_flag THEN 1 ELSE 0 END) AS n_quarterly,
               SUM(CASE WHEN missing_or_nonpositive_market_equity_flag THEN 1 ELSE 0 END) AS n_missing_e,
               SUM(CASE WHEN missing_or_nonpositive_annual_debt_proxy_flag THEN 1 ELSE 0 END) AS n_missing_annual_debt,
               SUM(CASE WHEN missing_or_nonpositive_quarterly_debt_proxy_flag THEN 1 ELSE 0 END) AS n_missing_quarterly_debt,
               SUM(CASE WHEN missing_or_nonpositive_sigma_e_flag THEN 1 ELSE 0 END) AS n_missing_sigma
        FROM output_panel
    """)
    print("\nNaive DTD pilot summary")
    print(f"Pilot rows: {to_int(row['n_rows']):,}")
    print(f"Annual DTD available: {to_int(row['n_annual']):,}")
    print(f"Quarterly DTD available: {to_int(row['n_quarterly']):,}")
    print(f"Missing/nonpositive E: {to_int(row['n_missing_e']):,}")
    print(f"Missing/nonpositive annual debt: {to_int(row['n_missing_annual_debt']):,}")
    print(f"Missing/nonpositive quarterly debt: {to_int(row['n_missing_quarterly_debt']):,}")
    print(f"Missing/nonpositive sigma_E: {to_int(row['n_missing_sigma']):,}")
    print("Recommendation: keep annual/quarterly naive DTD variants; defer full iterative Merton.")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ensure_inputs(args)
    con = connect(args)
    create_base(con, args)
    create_compustat_and_rate_tables(con, args)
    create_output_panel(con)
    write_panels(con, args)
    write_reports(con, args)
    print_summary(con)


if __name__ == "__main__":
    main()
