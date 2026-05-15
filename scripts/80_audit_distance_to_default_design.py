#!/usr/bin/env python3
"""Audit distance-to-default input feasibility and naive design candidates.

This is a read-only design audit. It constructs audit-only naive
distance-to-default formula diagnostics for selected pilot months and evaluates
whether a fuller Merton implementation is feasible from validated CRSP,
Compustat, and Treasury inputs. It does not create a final panel, construct
final distance-to-default, solve full Merton, construct scaled returns, cap or
winsorize returns, drop production rows, apply final filters, or modify source
candidate files.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import duckdb


PILOT_MONTHS = ["2008-12", "2009-01", "2013-02", "2015-12", "2019-04", "2020-04"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit distance-to-default design feasibility.")
    parser.add_argument(
        "--market-beta-pilot-root",
        type=Path,
        default=Path("data/audit/phase2/market_beta_characteristics_pilot/panels"),
    )
    parser.add_argument(
        "--daily-equity-pilot-root",
        type=Path,
        default=Path("data/audit/phase2/daily_equity_characteristics_pilot/panels"),
    )
    parser.add_argument(
        "--preliminary-pilot-root",
        type=Path,
        default=Path("data/audit/phase2/preliminary_characteristics_pilot/panels"),
    )
    parser.add_argument(
        "--crsp-daily-stock",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/"
            "crsp_daily_stock_validated.parquet"
        ),
    )
    parser.add_argument(
        "--crsp-monthly-stock",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/"
            "crsp_monthly_stock_validated.csv"
        ),
    )
    parser.add_argument(
        "--compustat-annual",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/compustat/"
            "compustat_funda_validated.csv"
        ),
    )
    parser.add_argument(
        "--compustat-quarterly",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/compustat/"
            "compustat_fundq_validated.csv"
        ),
    )
    parser.add_argument(
        "--risk-free",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/risk_free/"
            "monthly_crsp_risk_free_returns_validated.csv"
        ),
    )
    parser.add_argument(
        "--fixed-term-treasury",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/risk_free/"
            "monthly_crsp_fixed_term_treasury_returns_validated.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/distance_to_default_design"),
    )
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_distance_to_default_design_duckdb"),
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


def connect(args: argparse.Namespace) -> duckdb.DuckDBPyConnection:
    args.duckdb_temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = {qstr(args.duckdb_memory_limit)}")
    con.execute(f"SET temp_directory = {qstr(args.duckdb_temp_dir)}")
    con.execute("SET preserve_insertion_order = false")
    return con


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


def parquet_columns(con: duckdb.DuckDBPyConnection, path: Path) -> set[str]:
    rows = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet({qstr(path)}) LIMIT 0"
    ).fetchall()
    return {row[0] for row in rows}


def choose_pilot_source(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> tuple[str, list[Path]]:
    candidates = [
        ("market_beta_characteristics_pilot", args.market_beta_pilot_root, "market_beta_characteristics_pilot"),
        ("daily_equity_characteristics_pilot", args.daily_equity_pilot_root, "daily_equity_characteristics_pilot"),
        ("preliminary_characteristics_pilot", args.preliminary_pilot_root, "preliminary_characteristics_pilot"),
    ]
    for source_name, root, prefix in candidates:
        paths = [pilot_panel_path(root, prefix, month) for month in PILOT_MONTHS]
        if not all(path.exists() for path in paths):
            continue
        columns = parquet_columns(con, paths[0])
        required = {"gvkey", "annual_datadate_used", "quarterly_datadate_used"}
        if required.issubset(columns):
            return source_name, paths
    raise FileNotFoundError("No suitable pilot panel source found for DTD audit")


def ensure_inputs(args: argparse.Namespace) -> None:
    for path in [
        args.crsp_daily_stock,
        args.crsp_monthly_stock,
        args.compustat_annual,
        args.compustat_quarterly,
        args.risk_free,
        args.fixed_term_treasury,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")


def create_input_tables(
    con: duckdb.DuckDBPyConnection,
    args: argparse.Namespace,
    pilot_paths: list[Path],
) -> None:
    path_list = "[" + ", ".join(qstr(path) for path in pilot_paths) + "]"
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE pilot_base AS
        SELECT
            *,
            COALESCE(
                TRY_CAST(characteristic_asof_date AS DATE),
                CAST(date_trunc('month', strptime(year_month || '-01', '%Y-%m-%d')) - INTERVAL 1 DAY AS DATE)
            ) AS dtd_asof_date
        FROM read_parquet({path_list}, union_by_name=true)
        WHERE year_month IN ({", ".join(qstr(month) for month in PILOT_MONTHS)})
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE annual_raw AS
        SELECT
            gvkey,
            TRY_CAST(datadate AS DATE) AS datadate,
            TRY_CAST(debt_current AS DOUBLE) AS dlc,
            TRY_CAST(debt_long_term AS DOUBLE) AS dltt,
            TRY_CAST(debt_total_candidate AS DOUBLE) AS debt_total_candidate,
            indfmt,
            datafmt,
            popsrc,
            consol,
            currency,
            TRY_CAST(sic AS BIGINT) AS sic,
            TRY_CAST(source_row_number AS BIGINT) AS source_row_number
        FROM read_csv_auto({qstr(args.compustat_annual)}, all_varchar=true)
        WHERE gvkey IS NOT NULL
          AND TRY_CAST(datadate AS DATE) IS NOT NULL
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
            TRY_CAST(debt_total_candidate AS DOUBLE) AS debt_total_candidate,
            indfmt,
            datafmt,
            popsrc,
            consol,
            currency,
            TRY_CAST(sic AS BIGINT) AS sic,
            TRY_CAST(source_row_number AS BIGINT) AS source_row_number
        FROM read_csv_auto({qstr(args.compustat_quarterly)}, all_varchar=true)
        WHERE gvkey IS NOT NULL
          AND TRY_CAST(datadate AS DATE) IS NOT NULL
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
                            CASE WHEN indfmt = 'INDL' THEN 0 WHEN indfmt = 'FS' THEN 1 ELSE 2 END,
                            CASE WHEN datafmt = 'STD' THEN 0 ELSE 1 END,
                            CASE WHEN popsrc = 'D' THEN 0 ELSE 1 END,
                            CASE WHEN consol = 'C' THEN 0 ELSE 1 END,
                            CASE WHEN currency = 'USD' THEN 0 ELSE 1 END,
                            source_row_number
                    ) AS rn
                FROM {src}
            )
            SELECT
                *,
                CASE
                    WHEN {current_col} IS NOT NULL AND {long_col} IS NOT NULL
                    THEN {current_col} + 0.5 * {long_col}
                    ELSE NULL
                END AS default_point_proxy,
                n_duplicate_gvkey_datadate > 1 AS duplicate_compustat_gvkey_datadate_flag
            FROM ranked
            WHERE rn = 1
            """
        )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE risk_free AS
        SELECT
            year_month,
            TRY_CAST(rf1m_monthly_return_duration AS DOUBLE) AS rf1m_monthly_return_duration,
            TRY_CAST(rf1m_monthly_return_30d AS DOUBLE) AS rf1m_monthly_return_30d,
            TRY_CAST(rf1m_tmytm AS DOUBLE) AS rf1m_tmytm
        FROM read_csv_auto({qstr(args.risk_free)}, all_varchar=true)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE treasury_1y AS
        SELECT
            year_month,
            TRY_CAST(treasury_monthly_return AS DOUBLE) AS treasury_1y_monthly_return,
            TRY_CAST(tmytm AS DOUBLE) AS treasury_1y_tmytm,
            TRY_CAST(tmduratn AS DOUBLE) AS treasury_1y_duration
        FROM read_csv_auto({qstr(args.fixed_term_treasury)}, all_varchar=true)
        WHERE treasury_tenor = '1Y'
        """
    )


def create_formula_table(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE dtd_formula_inputs AS
        SELECT
            p.cusip_id,
            p.bond_sym_id,
            p.year_month,
            p.permno,
            p.permco,
            p.gvkey,
            p.dtd_asof_date,
            p.annual_datadate_used,
            p.quarterly_datadate_used,
            p.total_return_candidate,
            p.simple_rf1m_excess_return_candidate,
            p.treasury_tenor_matched_excess_return_candidate,
            p.begin_grade,
            p.end_grade,
            p.begin_ind_144a,
            p.end_ind_144a,
            COALESCE(p.daily_market_equity_asof_candidate, p.market_equity_candidate, p.prior_month_market_equity_candidate) AS market_equity_raw_candidate,
            CASE
                WHEN p.daily_market_equity_asof_candidate IS NOT NULL THEN 'daily_market_equity_asof_candidate'
                WHEN p.market_equity_candidate IS NOT NULL THEN 'monthly_market_equity_candidate'
                WHEN p.prior_month_market_equity_candidate IS NOT NULL THEN 'prior_month_market_equity_candidate'
                ELSE 'missing'
            END AS market_equity_source,
            COALESCE(p.daily_market_equity_asof_candidate, p.market_equity_candidate, p.prior_month_market_equity_candidate) / 1000.0 AS market_equity_millions_candidate,
            p.daily_equity_volatility_12m_annualized_candidate AS sigma_e_252d_annualized,
            p.daily_equity_cumret_12m_candidate AS prior_year_equity_return_candidate,
            a.dlc AS annual_dlc,
            a.dltt AS annual_dltt,
            a.default_point_proxy AS annual_default_point_proxy,
            a.duplicate_compustat_gvkey_datadate_flag AS annual_duplicate_compustat_flag,
            q.dlcq AS quarterly_dlcq,
            q.dlttq AS quarterly_dlttq,
            q.default_point_proxy AS quarterly_default_point_proxy,
            q.duplicate_compustat_gvkey_datadate_flag AS quarterly_duplicate_compustat_flag,
            rf.rf1m_monthly_return_duration,
            rf.rf1m_monthly_return_30d,
            rf.rf1m_tmytm,
            t.treasury_1y_monthly_return,
            t.treasury_1y_tmytm,
            t.treasury_1y_duration
        FROM pilot_base p
        LEFT JOIN annual_dedup a
            ON p.gvkey = a.gvkey
            AND p.annual_datadate_used = a.datadate
        LEFT JOIN quarterly_dedup q
            ON p.gvkey = q.gvkey
            AND p.quarterly_datadate_used = q.datadate
        LEFT JOIN risk_free rf
            ON p.year_month = rf.year_month
        LEFT JOIN treasury_1y t
            ON p.year_month = t.year_month
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE dtd_naive_candidates AS
        WITH base AS (
            SELECT
                *,
                market_equity_millions_candidate AS e_millions,
                sigma_e_252d_annualized AS sigma_e,
                prior_year_equity_return_candidate AS mu_naive,
                0.05 + 0.25 * sigma_e_252d_annualized AS sigma_d
            FROM dtd_formula_inputs
        ),
        variants AS (
            SELECT *, 'annual_debt_proxy' AS debt_variant, annual_default_point_proxy AS f_millions
            FROM base
            UNION ALL
            SELECT *, 'quarterly_debt_proxy' AS debt_variant, quarterly_default_point_proxy AS f_millions
            FROM base
        ),
        computed AS (
            SELECT
                *,
                e_millions + f_millions AS v_naive,
                CASE
                    WHEN e_millions > 0 AND f_millions > 0 AND sigma_e > 0
                    THEN e_millions / (e_millions + f_millions) * sigma_e
                       + f_millions / (e_millions + f_millions) * sigma_d
                    ELSE NULL
                END AS sigma_v_naive
            FROM variants
        )
        SELECT
            *,
            e_millions IS NOT NULL AND e_millions > 0 AS market_equity_available_flag,
            sigma_e IS NOT NULL AND sigma_e > 0 AS equity_volatility_252d_available_flag,
            mu_naive IS NOT NULL AS prior_year_equity_return_available_flag,
            f_millions IS NOT NULL AND f_millions > 0 AS debt_proxy_available_flag,
            rf1m_monthly_return_duration IS NOT NULL AS rf1m_available_flag,
            treasury_1y_monthly_return IS NOT NULL AS treasury_1y_available_flag,
            CASE
                WHEN e_millions > 0
                 AND f_millions > 0
                 AND sigma_v_naive > 0
                 AND mu_naive IS NOT NULL
                THEN (ln(v_naive / f_millions) + (mu_naive - 0.5 * sigma_v_naive * sigma_v_naive)) / sigma_v_naive
                ELSE NULL
            END AS naive_distance_to_default_candidate,
            CASE
                WHEN e_millions IS NULL OR e_millions <= 0 THEN 'missing_or_nonpositive_market_equity'
                WHEN f_millions IS NULL OR f_millions <= 0 THEN 'missing_or_nonpositive_debt_proxy'
                WHEN sigma_e IS NULL OR sigma_e <= 0 THEN 'missing_or_nonpositive_sigma_e'
                WHEN mu_naive IS NULL THEN 'missing_prior_year_equity_return'
                WHEN sigma_v_naive IS NULL OR sigma_v_naive <= 0 THEN 'missing_or_nonpositive_sigma_v'
                ELSE ''
            END AS naive_dtd_missing_reason,
            'market_equity_raw_divided_by_1000_to_align_crsp_price_times_shrout_thousands_with_compustat_millions' AS unit_alignment_note
        FROM computed
        """
    )


def write_reports(con: duckdb.DuckDBPyConnection, args: argparse.Namespace, pilot_source: str) -> None:
    input_rows = [
        {
            "input_name": "crsp_daily_stock_validated",
            "path": args.crsp_daily_stock,
            "exists": args.crsp_daily_stock.exists(),
            "notes": "Used for feasibility provenance; pilot formulas use approved pilot 252-day daily volatility fields.",
        },
        {
            "input_name": "crsp_monthly_stock_validated",
            "path": args.crsp_monthly_stock,
            "exists": args.crsp_monthly_stock.exists(),
            "notes": "Used for market equity provenance and future full-sample matching.",
        },
        {
            "input_name": "compustat_funda_validated",
            "path": args.compustat_annual,
            "exists": args.compustat_annual.exists(),
            "notes": "Used to audit annual dlc + 0.5 * dltt default-point proxy.",
        },
        {
            "input_name": "compustat_fundq_validated",
            "path": args.compustat_quarterly,
            "exists": args.compustat_quarterly.exists(),
            "notes": "Used to audit quarterly dlcq + 0.5 * dlttq default-point proxy.",
        },
        {
            "input_name": "crsp_risk_free_validated",
            "path": args.risk_free,
            "exists": args.risk_free.exists(),
            "notes": "Used to audit risk-free availability for future full Merton design.",
        },
        {
            "input_name": "crsp_fixed_term_treasury_validated",
            "path": args.fixed_term_treasury,
            "exists": args.fixed_term_treasury.exists(),
            "notes": "Used to audit 1Y Treasury availability for future full Merton design.",
        },
        {
            "input_name": "pilot_panel_source",
            "path": pilot_source,
            "exists": True,
            "notes": "Used for pilot-month market equity, equity volatility, prior-year equity return, and linked GVKEY/date fields.",
        },
    ]
    write_dict_report(
        args.output_dir / "distance_to_default_input_manifest.csv",
        input_rows,
        ["input_name", "path", "exists", "notes"],
    )
    write_query_report(
        con,
        args.output_dir / "distance_to_default_field_availability.csv",
        """
        WITH checks AS (
            SELECT 'market_equity_candidate' AS field_group, COUNT(*) AS n_rows, COUNT(e_millions) FILTER (WHERE e_millions > 0) AS n_available FROM dtd_naive_candidates WHERE debt_variant = 'annual_debt_proxy'
            UNION ALL SELECT '252d_annualized_equity_volatility', COUNT(*), COUNT(sigma_e) FILTER (WHERE sigma_e > 0) FROM dtd_naive_candidates WHERE debt_variant = 'annual_debt_proxy'
            UNION ALL SELECT 'prior_year_equity_return', COUNT(*), COUNT(mu_naive) FROM dtd_naive_candidates WHERE debt_variant = 'annual_debt_proxy'
            UNION ALL SELECT 'annual_dlc_plus_half_dltt', COUNT(*), COUNT(f_millions) FILTER (WHERE f_millions > 0) FROM dtd_naive_candidates WHERE debt_variant = 'annual_debt_proxy'
            UNION ALL SELECT 'quarterly_dlcq_plus_half_dlttq', COUNT(*), COUNT(f_millions) FILTER (WHERE f_millions > 0) FROM dtd_naive_candidates WHERE debt_variant = 'quarterly_debt_proxy'
            UNION ALL SELECT 'rf1m_monthly_return_duration', COUNT(*), COUNT(rf1m_monthly_return_duration) FROM dtd_naive_candidates WHERE debt_variant = 'annual_debt_proxy'
            UNION ALL SELECT 'treasury_1y_monthly_return', COUNT(*), COUNT(treasury_1y_monthly_return) FROM dtd_naive_candidates WHERE debt_variant = 'annual_debt_proxy'
        )
        SELECT
            field_group,
            n_rows,
            n_available,
            n_rows - n_available AS n_missing,
            n_available * 1.0 / NULLIF(n_rows, 0) AS availability_share
        FROM checks
        ORDER BY field_group
        """,
    )
    write_query_report(
        con,
        args.output_dir / "distance_to_default_pilot_counts.csv",
        """
        SELECT
            year_month,
            debt_variant,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
            COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id,
            SUM(CASE WHEN market_equity_available_flag THEN 1 ELSE 0 END) AS n_market_equity_available,
            SUM(CASE WHEN equity_volatility_252d_available_flag THEN 1 ELSE 0 END) AS n_equity_volatility_252d_available,
            SUM(CASE WHEN prior_year_equity_return_available_flag THEN 1 ELSE 0 END) AS n_prior_year_equity_return_available,
            SUM(CASE WHEN debt_proxy_available_flag THEN 1 ELSE 0 END) AS n_debt_proxy_available,
            SUM(CASE WHEN rf1m_available_flag THEN 1 ELSE 0 END) AS n_rf1m_available,
            SUM(CASE WHEN treasury_1y_available_flag THEN 1 ELSE 0 END) AS n_treasury_1y_available,
            COUNT(naive_distance_to_default_candidate) AS n_naive_dtd_available,
            SUM(CASE WHEN annual_duplicate_compustat_flag AND debt_variant = 'annual_debt_proxy' THEN 1 ELSE 0 END) AS n_annual_duplicate_compustat_rows,
            SUM(CASE WHEN quarterly_duplicate_compustat_flag AND debt_variant = 'quarterly_debt_proxy' THEN 1 ELSE 0 END) AS n_quarterly_duplicate_compustat_rows
        FROM dtd_naive_candidates
        GROUP BY year_month, debt_variant
        ORDER BY year_month, debt_variant
        """,
    )
    write_query_report(
        con,
        args.output_dir / "distance_to_default_pilot_distribution.csv",
        """
        WITH long_values AS (
            SELECT year_month, debt_variant, 'market_equity_millions_candidate' AS field_name, e_millions AS value FROM dtd_naive_candidates
            UNION ALL SELECT year_month, debt_variant, 'debt_proxy_millions', f_millions FROM dtd_naive_candidates
            UNION ALL SELECT year_month, debt_variant, 'sigma_e_252d_annualized', sigma_e FROM dtd_naive_candidates
            UNION ALL SELECT year_month, debt_variant, 'sigma_d', sigma_d FROM dtd_naive_candidates
            UNION ALL SELECT year_month, debt_variant, 'sigma_v_naive', sigma_v_naive FROM dtd_naive_candidates
            UNION ALL SELECT year_month, debt_variant, 'prior_year_equity_return_candidate', mu_naive FROM dtd_naive_candidates
            UNION ALL SELECT year_month, debt_variant, 'naive_distance_to_default_candidate', naive_distance_to_default_candidate FROM dtd_naive_candidates
        )
        SELECT
            year_month,
            debt_variant,
            field_name,
            COUNT(value) AS n,
            COUNT(*) - COUNT(value) AS missing,
            MIN(value) AS min,
            quantile_cont(value, 0.01) AS p01,
            quantile_cont(value, 0.05) AS p05,
            quantile_cont(value, 0.50) AS median,
            AVG(value) AS mean,
            quantile_cont(value, 0.95) AS p95,
            quantile_cont(value, 0.99) AS p99,
            MAX(value) AS max,
            stddev_samp(value) AS std
        FROM long_values
        GROUP BY year_month, debt_variant, field_name
        ORDER BY year_month, debt_variant, field_name
        """,
    )
    write_query_report(
        con,
        args.output_dir / "distance_to_default_missing_reason_counts.csv",
        """
        SELECT
            debt_variant,
            naive_dtd_missing_reason,
            COUNT(*) AS n_rows
        FROM dtd_naive_candidates
        WHERE naive_distance_to_default_candidate IS NULL
        GROUP BY debt_variant, naive_dtd_missing_reason
        ORDER BY debt_variant, n_rows DESC
        """,
    )
    write_query_report(
        con,
        args.output_dir / "distance_to_default_pilot_formula_candidates.csv",
        """
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            permno,
            permco,
            gvkey,
            debt_variant,
            dtd_asof_date,
            annual_datadate_used,
            quarterly_datadate_used,
            market_equity_source,
            market_equity_raw_candidate,
            e_millions AS market_equity_millions_candidate,
            f_millions AS debt_proxy_millions,
            sigma_e AS sigma_e_252d_annualized,
            sigma_d,
            sigma_v_naive,
            v_naive,
            mu_naive AS prior_year_equity_return_candidate,
            naive_distance_to_default_candidate,
            naive_dtd_missing_reason,
            rf1m_monthly_return_duration,
            treasury_1y_monthly_return,
            annual_dlc,
            annual_dltt,
            quarterly_dlcq,
            quarterly_dlttq,
            unit_alignment_note
        FROM dtd_naive_candidates
        ORDER BY year_month, debt_variant, cusip_id, bond_sym_id
        """,
    )
    write_query_report(
        con,
        args.output_dir / "distance_to_default_outlier_sample.csv",
        """
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            permno,
            gvkey,
            debt_variant,
            total_return_candidate,
            simple_rf1m_excess_return_candidate,
            treasury_tenor_matched_excess_return_candidate,
            e_millions AS market_equity_millions_candidate,
            f_millions AS debt_proxy_millions,
            sigma_e AS sigma_e_252d_annualized,
            sigma_v_naive,
            mu_naive AS prior_year_equity_return_candidate,
            naive_distance_to_default_candidate,
            naive_dtd_missing_reason,
            begin_grade,
            end_grade,
            begin_ind_144a,
            end_ind_144a,
            unit_alignment_note
        FROM dtd_naive_candidates
        WHERE naive_distance_to_default_candidate IS NULL
           OR naive_distance_to_default_candidate < -5
           OR naive_distance_to_default_candidate > 20
           OR f_millions <= 0
           OR e_millions <= 0
           OR sigma_e > 2
           OR abs(mu_naive) > 2
        ORDER BY
            year_month,
            debt_variant,
            naive_distance_to_default_candidate IS NULL DESC,
            abs(COALESCE(naive_distance_to_default_candidate, 0)) DESC,
            cusip_id,
            bond_sym_id
        LIMIT 1000
        """,
    )


def write_design_memo(con: duckdb.DuckDBPyConnection, args: argparse.Namespace, pilot_source: str) -> None:
    totals = fetch_dicts(
        con,
        """
        SELECT
            debt_variant,
            COUNT(*) AS n_rows,
            SUM(CASE WHEN market_equity_available_flag THEN 1 ELSE 0 END) AS n_market_equity,
            SUM(CASE WHEN equity_volatility_252d_available_flag THEN 1 ELSE 0 END) AS n_sigma_e,
            SUM(CASE WHEN prior_year_equity_return_available_flag THEN 1 ELSE 0 END) AS n_mu,
            SUM(CASE WHEN debt_proxy_available_flag THEN 1 ELSE 0 END) AS n_debt,
            SUM(CASE WHEN rf1m_available_flag THEN 1 ELSE 0 END) AS n_rf1m,
            SUM(CASE WHEN treasury_1y_available_flag THEN 1 ELSE 0 END) AS n_treasury_1y,
            COUNT(naive_distance_to_default_candidate) AS n_naive_dtd
        FROM dtd_naive_candidates
        GROUP BY debt_variant
        ORDER BY debt_variant
        """,
    )
    lines = [
        "# Distance-To-Default Design Audit",
        "",
        "This is a read-only feasibility/design audit. It does not construct final distance-to-default, solve full Merton, create a final panel, drop production rows, construct scaled returns, cap/winsorize, apply final filters, or modify source candidate files.",
        "",
        f"Pilot source: `{pilot_source}`",
        "",
        "## Audit-Only Naive Formula",
        "",
        "- E = market equity candidate. CRSP `price * shares outstanding` is treated as thousands of dollars and divided by 1,000 to align with Compustat millions.",
        "- F annual = `dlc + 0.5 * dltt` from validated annual Compustat.",
        "- F quarterly = `dlcq + 0.5 * dlttq` from validated quarterly Compustat.",
        "- sigma_E = 252-day annualized equity volatility from the approved daily equity pilot.",
        "- sigma_D = `0.05 + 0.25 * sigma_E`.",
        "- sigma_V_naive = `E/(E+F) * sigma_E + F/(E+F) * sigma_D`.",
        "- V_naive = `E + F`.",
        "- mu_naive = prior-year daily equity return candidate.",
        "- naive_distance_to_default = `(log(V_naive / F) + (mu_naive - 0.5 * sigma_V_naive^2)) / sigma_V_naive`.",
        "",
        "## Pilot Coverage",
    ]
    for row in totals:
        lines.extend(
            [
                "",
                f"Debt variant: `{row['debt_variant']}`",
                f"- Rows: {to_int(row['n_rows']):,}",
                f"- Market equity available: {to_int(row['n_market_equity']):,}",
                f"- 252-day equity volatility available: {to_int(row['n_sigma_e']):,}",
                f"- Prior-year equity return available: {to_int(row['n_mu']):,}",
                f"- Debt proxy available: {to_int(row['n_debt']):,}",
                f"- RF1M available: {to_int(row['n_rf1m']):,}",
                f"- 1Y Treasury available: {to_int(row['n_treasury_1y']):,}",
                f"- Naive DTD formula available: {to_int(row['n_naive_dtd']):,}",
            ]
        )
    lines.extend(
        [
            "",
            "## Full Merton Feasibility",
            "",
            "Full iterative Merton appears feasible in principle because linked pilot rows can supply market equity, equity volatility, debt proxies, and Treasury/risk-free inputs. It should not be implemented until the debt definition, market-equity units, risk-free horizon, reporting lag, and duplicate Compustat resolution policy are explicitly approved.",
            "",
            "## Recommendation",
            "",
            "Implement the naive distance-to-default candidate first as a full-sample audit candidate after approving unit conventions and debt-proxy definitions. Defer full iterative Merton until the naive candidate is validated and a separate iterative solver design is approved.",
        ]
    )
    write_text(args.output_dir / "distance_to_default_design_memo.md", "\n".join(lines) + "\n")


def print_summary(con: duckdb.DuckDBPyConnection, pilot_source: str) -> None:
    totals = fetch_dicts(
        con,
        """
        SELECT
            debt_variant,
            COUNT(*) AS n_rows,
            COUNT(naive_distance_to_default_candidate) AS n_naive_dtd_available,
            SUM(CASE WHEN market_equity_available_flag THEN 1 ELSE 0 END) AS n_market_equity_available,
            SUM(CASE WHEN equity_volatility_252d_available_flag THEN 1 ELSE 0 END) AS n_sigma_e_available,
            SUM(CASE WHEN debt_proxy_available_flag THEN 1 ELSE 0 END) AS n_debt_proxy_available,
            SUM(CASE WHEN rf1m_available_flag THEN 1 ELSE 0 END) AS n_rf1m_available,
            SUM(CASE WHEN treasury_1y_available_flag THEN 1 ELSE 0 END) AS n_treasury_1y_available
        FROM dtd_naive_candidates
        GROUP BY debt_variant
        ORDER BY debt_variant
        """,
    )
    print("\nDistance-to-default design audit summary")
    print(f"Pilot source: {pilot_source}")
    for row in totals:
        print(
            f"{row['debt_variant']}: rows={to_int(row['n_rows']):,}, "
            f"naive_dtd_available={to_int(row['n_naive_dtd_available']):,}, "
            f"E={to_int(row['n_market_equity_available']):,}, "
            f"sigma_E={to_int(row['n_sigma_e_available']):,}, "
            f"debt={to_int(row['n_debt_proxy_available']):,}, "
            f"rf1m={to_int(row['n_rf1m_available']):,}, "
            f"1Y={to_int(row['n_treasury_1y_available']):,}"
        )
    print("Recommendation: implement naive DTD first after approving units/debt definitions; defer full iterative Merton.")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ensure_inputs(args)
    con = connect(args)
    pilot_source, pilot_paths = choose_pilot_source(con, args)
    create_input_tables(con, args, pilot_paths)
    create_formula_table(con)
    write_reports(con, args, pilot_source)
    write_design_memo(con, args, pilot_source)
    print_summary(con, pilot_source)


if __name__ == "__main__":
    main()
