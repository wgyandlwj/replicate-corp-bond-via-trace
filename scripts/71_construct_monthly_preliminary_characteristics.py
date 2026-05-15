#!/usr/bin/env python3
"""Construct one monthly preliminary-characteristics candidate panel.

This remains a candidate layer, not a final analysis-ready panel. It reuses the
approved audit-only pilot construction logic from script 70 for one target month
and the baseline_median_w5_10_200 policy, then writes a production-style
candidate parquet under data/derived.

It does not drop rows, construct scaled returns, cap/winsorize returns, choose
final filters, or modify source candidate files.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb


POLICY_VARIANT = "baseline_median_w5_10_200"

STAT_COLUMNS = [
    "n_rows",
    "n_bond_crsp_link_available",
    "n_crsp_monthly_available",
    "n_ccm_link_available",
    "n_annual_compustat_available",
    "n_quarterly_compustat_available",
    "n_market_equity_available",
    "n_annual_book_equity_available",
    "n_annual_leverage_available",
    "n_annual_debt_to_ebitda_available",
    "n_annual_profitability_available",
    "n_quarterly_leverage_available",
    "n_equity_momentum_available",
    "n_equity_volatility_monthly_available",
    "n_all_preliminary_characteristics_available",
    "n_unresolved_bond_crsp_multiple",
    "n_unresolved_ccm_multiple",
    "n_duplicate_compustat_candidates",
    "n_total_return_extreme",
    "n_simple_rf1m_excess_extreme",
    "n_treasury_matched_excess_extreme",
    "n_daily_equity_features_available",
    "n_daily_market_equity_available",
    "n_daily_volatility_252d_available",
    "n_daily_momentum_12_2_available",
    "n_market_beta_252d_available",
    "n_idiosyncratic_volatility_252d_available",
    "n_vix_beta_252d_available",
    "n_twofactor_vix_beta_252d_available",
    "n_annual_naive_dtd_available",
    "n_quarterly_naive_dtd_available",
    "n_all_extended_preliminary_characteristics_available",
    "n_all_extended_preliminary_characteristics_quarterly_dtd_available",
    "n_missing_or_nonpositive_market_equity",
    "n_missing_or_nonpositive_annual_debt_proxy",
    "n_missing_or_nonpositive_quarterly_debt_proxy",
    "n_missing_or_nonpositive_sigma_e",
    "duplicate_output_keys",
    "total_return_changed_count",
    "simple_rf1m_excess_return_changed_count",
    "treasury_tenor_matched_excess_return_changed_count",
    "accidental_scaled_return_column_present",
    "accidental_final_return_column_present",
    "cap_or_winsor_column_present",
]


@dataclass(frozen=True)
class Target:
    year: int
    month: int
    policy_variant: str = POLICY_VARIANT

    @property
    def year_month(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"

    @property
    def year_month_file(self) -> str:
        return f"{self.year:04d}_{self.month:02d}"


def load_pilot_module() -> Any:
    path = Path(__file__).with_name("70_construct_preliminary_characteristics_pilot.py")
    spec = importlib.util.spec_from_file_location("preliminary_characteristics_pilot", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load approved pilot module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


PILOT = load_pilot_module()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Construct one monthly preliminary-characteristics candidate panel."
    )
    parser.add_argument("--year", type=int)
    parser.add_argument("--month", type=int)
    parser.add_argument("--target-year", type=int)
    parser.add_argument("--target-month", type=int)
    parser.add_argument("--policy-variant", choices=[POLICY_VARIANT], default=POLICY_VARIANT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--excess-return-root",
        type=Path,
        default=Path("data/derived/monthly_returns/trace/excess_return_candidates"),
    )
    parser.add_argument(
        "--excess-return-manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/excess_return_candidates/"
            "_excess_return_candidates_manifest.csv"
        ),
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
        "--crsp-monthly-stock",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/"
            "crsp_monthly_stock_validated.csv"
        ),
    )
    parser.add_argument(
        "--crsp-stock-header",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/"
            "crsp_stock_header_validated.csv"
        ),
    )
    parser.add_argument(
        "--crsp-stock-events-names",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/"
            "crsp_stock_events_names_validated.csv"
        ),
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
        "--monthly-daily-equity-features-manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/monthly_daily_equity_features/"
            "_monthly_daily_equity_features_manifest.csv"
        ),
    )
    parser.add_argument(
        "--monthly-daily-equity-features-root",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/monthly_daily_equity_features"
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
        "--output-root",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/preliminary_characteristics_candidates"
        ),
    )
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_preliminary_characteristics_candidates_duckdb"),
    )
    return parser.parse_args()


def validate_month(year: int, month: int) -> None:
    if month < 1 or month > 12:
        raise ValueError(f"Invalid month {year}-{month:02d}")


def selected_target(args: argparse.Namespace) -> Target:
    target_used = args.target_year is not None or args.target_month is not None
    year_month_used = args.year is not None or args.month is not None
    if target_used and year_month_used:
        raise ValueError("Use either --target-year/--target-month or --year/--month")
    if target_used:
        if args.target_year is None or args.target_month is None:
            raise ValueError("--target-year and --target-month must be supplied together")
        validate_month(args.target_year, args.target_month)
        return Target(args.target_year, args.target_month, args.policy_variant)
    if args.year is None or args.month is None:
        raise ValueError("Supply --year/--month or --target-year/--target-month")
    validate_month(args.year, args.month)
    return Target(args.year, args.month, args.policy_variant)


def qstr(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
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


def excess_input_path(root: Path, target: Target) -> Path:
    return (
        root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"policy_variant={target.policy_variant}"
        / f"trace_excess_return_candidates_{target.year_month_file}_{target.policy_variant}.parquet"
    )


def output_path(root: Path, target: Target) -> Path:
    return (
        root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"policy_variant={target.policy_variant}"
        / (
            f"trace_preliminary_characteristics_candidates_"
            f"{target.year_month_file}_{target.policy_variant}.parquet"
        )
    )


def temp_output_path(path: Path) -> Path:
    return path.with_name(path.stem + ".tmp.parquet")


def daily_equity_features_path(root: Path, target: Target) -> Path:
    return (
        root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"crsp_monthly_daily_equity_features_{target.year_month_file}.parquet"
    )


def pilot_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        excess_return_root=args.excess_return_root,
        excess_return_manifest=args.excess_return_manifest,
        bond_crsp_link=args.bond_crsp_link,
        crsp_monthly_stock=args.crsp_monthly_stock,
        crsp_stock_header=args.crsp_stock_header,
        crsp_stock_events_names=args.crsp_stock_events_names,
        ccm_link=args.ccm_link,
        compustat_annual=args.compustat_annual,
        compustat_quarterly=args.compustat_quarterly,
        output_dir=args.output_root,
        duckdb_memory_limit=args.duckdb_memory_limit,
        duckdb_temp_dir=args.duckdb_temp_dir,
    )


def connect(
    memory_limit: str = "12GB",
    temp_dir: Path = Path("/tmp/trace_phase2_preliminary_characteristics_candidates_duckdb"),
) -> duckdb.DuckDBPyConnection:
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = {qstr(memory_limit)}")
    con.execute(f"SET temp_directory = {qstr(temp_dir)}")
    con.execute("SET preserve_insertion_order = false")
    return con


def build_panel(con: duckdb.DuckDBPyConnection, args: argparse.Namespace, target: Target) -> None:
    pa = pilot_args(args)
    PILOT.PILOT_MONTHS = [target.year_month]
    PILOT.POLICY_VARIANT = target.policy_variant
    PILOT.ensure_inputs(pa)
    input_path = excess_input_path(args.excess_return_root, target)
    if not input_path.exists():
        raise FileNotFoundError(f"Excess-return candidate input not found: {input_path}")
    daily_feature_path = daily_equity_features_path(args.monthly_daily_equity_features_root, target)
    for path in [
        args.monthly_daily_equity_features_manifest,
        daily_feature_path,
        args.risk_free,
        args.fixed_term_treasury,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")
    PILOT.create_inputs(con, pa)
    PILOT.create_link_tables(con)
    PILOT.create_compustat_tables(con)
    PILOT.create_panel_table(con)
    extend_panel_with_daily_features_and_dtd(con, args, target)


def extend_panel_with_daily_features_and_dtd(
    con: duckdb.DuckDBPyConnection,
    args: argparse.Namespace,
    target: Target,
) -> None:
    daily_feature_path = daily_equity_features_path(args.monthly_daily_equity_features_root, target)
    con.execute("CREATE OR REPLACE TEMP TABLE panel_base AS SELECT * FROM panel")
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE daily_equity_features AS
        SELECT *
        FROM read_parquet({qstr(daily_feature_path)})
        WHERE year_month = {qstr(target.year_month)}
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE risk_free_input AS
        SELECT
            year_month,
            TRY_CAST(rf1m_tmytm AS DOUBLE) AS rf1m_tmytm
        FROM read_csv_auto({qstr(args.risk_free)}, all_varchar=true)
        WHERE year_month = {qstr(target.year_month)}
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE treasury_1y_input AS
        SELECT
            year_month,
            TRY_CAST(tmytm AS DOUBLE) AS treasury_1y_tmytm
        FROM read_csv_auto({qstr(args.fixed_term_treasury)}, all_varchar=true)
        WHERE year_month = {qstr(target.year_month)}
          AND treasury_tenor = '1Y'
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE panel_daily_joined AS
        SELECT
            p.*,
            df.permno IS NOT NULL AS daily_equity_features_available_flag,
            df.daily_market_equity_asof_candidate,
            df.daily_price_asof,
            df.daily_shares_asof,
            df.daily_equity_return_count_21d,
            df.daily_equity_return_count_63d,
            df.daily_equity_return_count_126d,
            df.daily_equity_return_count_252d,
            df.daily_equity_return_count_12_2,
            df.daily_equity_volatility_21d_candidate,
            df.daily_equity_volatility_63d_candidate,
            df.daily_equity_volatility_126d_candidate,
            df.daily_equity_volatility_252d_candidate,
            df.daily_equity_volatility_21d_annualized_candidate,
            df.daily_equity_volatility_63d_annualized_candidate,
            df.daily_equity_volatility_126d_annualized_candidate,
            df.daily_equity_volatility_252d_annualized_candidate,
            df.daily_equity_cumret_21d_candidate,
            df.daily_equity_cumret_63d_candidate,
            df.daily_equity_cumret_126d_candidate,
            df.daily_equity_cumret_252d_candidate,
            df.daily_equity_momentum_12_2_candidate,
            df.market_beta_63d_candidate,
            df.market_beta_126d_candidate,
            df.market_beta_252d_candidate,
            df.market_r2_252d_candidate,
            df.idiosyncratic_volatility_252d_candidate,
            df.idiosyncratic_volatility_252d_annualized_candidate,
            df.vix_beta_63d_candidate,
            df.vix_beta_126d_candidate,
            df.vix_beta_252d_candidate,
            df.vix_r2_252d_candidate,
            df.twofactor_market_beta_252d_candidate,
            df.twofactor_vix_beta_252d_candidate,
            df.twofactor_r2_252d_candidate,
            COALESCE(df.daily_market_equity_available_flag, FALSE) AS daily_market_equity_available_flag,
            COALESCE(df.daily_volatility_252d_available_flag, FALSE) AS daily_volatility_252d_available_flag,
            COALESCE(df.daily_momentum_12_2_available_flag, FALSE) AS daily_momentum_12_2_available_flag,
            COALESCE(df.market_beta_252d_available_flag, FALSE) AS market_beta_252d_available_flag,
            COALESCE(df.idiosyncratic_volatility_252d_available_flag, FALSE) AS idiosyncratic_volatility_252d_available_flag,
            COALESCE(df.vix_beta_252d_available_flag, FALSE) AS vix_beta_252d_available_flag,
            COALESCE(df.twofactor_vix_beta_252d_available_flag, FALSE) AS twofactor_vix_beta_252d_available_flag,
            COALESCE(df.insufficient_daily_stock_history_flag, FALSE) AS insufficient_daily_stock_history_flag,
            COALESCE(df.insufficient_market_index_history_flag, FALSE) AS insufficient_market_index_history_flag,
            COALESCE(df.insufficient_vix_history_flag, FALSE) AS insufficient_vix_history_flag,
            CASE WHEN p.market_equity_candidate IS NOT NULL THEN p.market_equity_candidate / 1000.0 ELSE NULL END
                AS monthly_market_equity_millions_fallback_candidate,
            p.market_equity_candidate IS NOT NULL AS dtd_monthly_market_equity_fallback_available_flag,
            CASE
                WHEN df.daily_equity_cumret_252d_candidate IS NOT NULL THEN df.daily_equity_cumret_252d_candidate
                WHEN df.daily_equity_momentum_12_2_candidate IS NOT NULL THEN df.daily_equity_momentum_12_2_candidate
                ELSE p.equity_momentum_12_2_candidate
            END AS dtd_mu_candidate,
            CASE
                WHEN df.daily_equity_cumret_252d_candidate IS NOT NULL THEN 'daily_equity_cumret_252d_candidate'
                WHEN df.daily_equity_momentum_12_2_candidate IS NOT NULL THEN 'daily_equity_momentum_12_2_candidate'
                WHEN p.equity_momentum_12_2_candidate IS NOT NULL THEN 'monthly_equity_momentum_12_2_candidate'
                ELSE NULL
            END AS dtd_mu_candidate_source,
            CASE
                WHEN ar.debt_current IS NOT NULL OR ar.debt_long_term IS NOT NULL
                THEN COALESCE(ar.debt_current, 0) + 0.5 * COALESCE(ar.debt_long_term, 0)
                ELSE NULL
            END AS annual_default_boundary_candidate,
            CASE
                WHEN qr.debt_current IS NOT NULL OR qr.debt_long_term IS NOT NULL
                THEN COALESCE(qr.debt_current, 0) + 0.5 * COALESCE(qr.debt_long_term, 0)
                ELSE NULL
            END AS quarterly_default_boundary_candidate,
            COALESCE(t.treasury_1y_tmytm / 100.0, rf.rf1m_tmytm / 100.0) AS dtd_rf_mu_candidate
        FROM panel_base p
        LEFT JOIN daily_equity_features df
            ON p.permno = df.permno
            AND p.year_month = df.year_month
        LEFT JOIN annual_resolved ar
            ON p.baseline_row_id = ar.baseline_row_id
            AND ar.lag_policy = 'annual_6m_lag'
        LEFT JOIN quarterly_resolved qr
            ON p.baseline_row_id = qr.baseline_row_id
            AND qr.lag_policy = 'quarterly_3m_lag'
        LEFT JOIN risk_free_input rf
            ON p.year_month = rf.year_month
        LEFT JOIN treasury_1y_input t
            ON p.year_month = t.year_month
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE panel_dtd_stage AS
        WITH base AS (
            SELECT
                *,
                daily_market_equity_asof_candidate / 1000.0 AS market_equity_millions_candidate,
                daily_equity_volatility_252d_annualized_candidate AS dtd_sigma_e_candidate
            FROM panel_daily_joined
        ),
        sigma AS (
            SELECT
                *,
                0.05 + 0.25 * dtd_sigma_e_candidate AS dtd_sigma_d_candidate
            FROM base
        ),
        sigma_v AS (
            SELECT
                *,
                CASE
                    WHEN market_equity_millions_candidate > 0
                     AND annual_default_boundary_candidate > 0
                     AND dtd_sigma_e_candidate > 0
                    THEN market_equity_millions_candidate / (market_equity_millions_candidate + annual_default_boundary_candidate) * dtd_sigma_e_candidate
                       + annual_default_boundary_candidate / (market_equity_millions_candidate + annual_default_boundary_candidate) * dtd_sigma_d_candidate
                    ELSE NULL
                END AS annual_sigma_v_naive_candidate,
                CASE
                    WHEN market_equity_millions_candidate > 0
                     AND quarterly_default_boundary_candidate > 0
                     AND dtd_sigma_e_candidate > 0
                    THEN market_equity_millions_candidate / (market_equity_millions_candidate + quarterly_default_boundary_candidate) * dtd_sigma_e_candidate
                       + quarterly_default_boundary_candidate / (market_equity_millions_candidate + quarterly_default_boundary_candidate) * dtd_sigma_d_candidate
                    ELSE NULL
                END AS quarterly_sigma_v_naive_candidate
            FROM sigma
        )
        SELECT
            *,
            CASE
                WHEN market_equity_millions_candidate > 0
                 AND annual_default_boundary_candidate > 0
                 AND annual_sigma_v_naive_candidate > 0
                 AND dtd_mu_candidate IS NOT NULL
                THEN (ln((market_equity_millions_candidate + annual_default_boundary_candidate) / annual_default_boundary_candidate)
                    + (dtd_mu_candidate - 0.5 * annual_sigma_v_naive_candidate * annual_sigma_v_naive_candidate))
                    / annual_sigma_v_naive_candidate
                ELSE NULL
            END AS annual_naive_dtd_candidate,
            CASE
                WHEN market_equity_millions_candidate > 0
                 AND quarterly_default_boundary_candidate > 0
                 AND quarterly_sigma_v_naive_candidate > 0
                 AND dtd_mu_candidate IS NOT NULL
                THEN (ln((market_equity_millions_candidate + quarterly_default_boundary_candidate) / quarterly_default_boundary_candidate)
                    + (dtd_mu_candidate - 0.5 * quarterly_sigma_v_naive_candidate * quarterly_sigma_v_naive_candidate))
                    / quarterly_sigma_v_naive_candidate
                ELSE NULL
            END AS quarterly_naive_dtd_candidate,
            CASE
                WHEN market_equity_millions_candidate > 0
                 AND annual_default_boundary_candidate > 0
                 AND annual_sigma_v_naive_candidate > 0
                 AND dtd_rf_mu_candidate IS NOT NULL
                THEN (ln((market_equity_millions_candidate + annual_default_boundary_candidate) / annual_default_boundary_candidate)
                    + (dtd_rf_mu_candidate - 0.5 * annual_sigma_v_naive_candidate * annual_sigma_v_naive_candidate))
                    / annual_sigma_v_naive_candidate
                ELSE NULL
            END AS annual_naive_dtd_rf_mu_check,
            CASE
                WHEN market_equity_millions_candidate > 0
                 AND quarterly_default_boundary_candidate > 0
                 AND quarterly_sigma_v_naive_candidate > 0
                 AND dtd_rf_mu_candidate IS NOT NULL
                THEN (ln((market_equity_millions_candidate + quarterly_default_boundary_candidate) / quarterly_default_boundary_candidate)
                    + (dtd_rf_mu_candidate - 0.5 * quarterly_sigma_v_naive_candidate * quarterly_sigma_v_naive_candidate))
                    / quarterly_sigma_v_naive_candidate
                ELSE NULL
            END AS quarterly_naive_dtd_rf_mu_check
        FROM sigma_v
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE panel AS
        SELECT
            * EXCLUDE (dtd_sigma_e_candidate, dtd_sigma_d_candidate, dtd_rf_mu_candidate),
            market_equity_millions_candidate > 0 AS dtd_market_equity_available_flag,
            dtd_sigma_e_candidate > 0 AS dtd_sigma_e_available_flag,
            dtd_mu_candidate IS NOT NULL AS dtd_prior_year_return_available_flag,
            annual_default_boundary_candidate > 0 AS dtd_annual_debt_proxy_available_flag,
            quarterly_default_boundary_candidate > 0 AS dtd_quarterly_debt_proxy_available_flag,
            annual_naive_dtd_candidate IS NOT NULL AS annual_naive_dtd_available_flag,
            quarterly_naive_dtd_candidate IS NOT NULL AS quarterly_naive_dtd_available_flag,
            NOT COALESCE(market_equity_millions_candidate > 0, FALSE) AS missing_or_nonpositive_market_equity_flag,
            NOT COALESCE(annual_default_boundary_candidate > 0, FALSE) AS missing_or_nonpositive_annual_debt_proxy_flag,
            NOT COALESCE(quarterly_default_boundary_candidate > 0, FALSE) AS missing_or_nonpositive_quarterly_debt_proxy_flag,
            NOT COALESCE(dtd_sigma_e_candidate > 0, FALSE) AS missing_or_nonpositive_sigma_e_flag,
            'daily_market_equity_asof_candidate_divided_by_1000_to_align_crsp_thousands_with_compustat_millions' AS dtd_unit_convention_note,
            (
                all_preliminary_characteristics_available_flag
                AND daily_market_equity_available_flag
                AND daily_volatility_252d_available_flag
                AND daily_momentum_12_2_available_flag
                AND market_beta_252d_available_flag
                AND idiosyncratic_volatility_252d_available_flag
                AND vix_beta_252d_available_flag
                AND annual_naive_dtd_candidate IS NOT NULL
            ) AS all_extended_preliminary_characteristics_available_flag,
            (
                all_preliminary_characteristics_available_flag
                AND daily_market_equity_available_flag
                AND daily_volatility_252d_available_flag
                AND daily_momentum_12_2_available_flag
                AND market_beta_252d_available_flag
                AND idiosyncratic_volatility_252d_available_flag
                AND vix_beta_252d_available_flag
                AND quarterly_naive_dtd_candidate IS NOT NULL
            ) AS all_extended_preliminary_characteristics_quarterly_dtd_available_flag,
            FALSE AS full_iterative_merton_solver_constructed_flag
        FROM panel_dtd_stage
        """
    )


def write_output(con: duckdb.DuckDBPyConnection, out_path: Path, overwrite: bool) -> None:
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Output exists and --overwrite was not supplied: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"""
        COPY (
            SELECT * EXCLUDE (baseline_row_id, cusip6)
            FROM panel
            ORDER BY cusip_id, bond_sym_id
        )
        TO {qstr(out_path)}
        (FORMAT PARQUET)
        """
    )


def bad_column_flags(con: duckdb.DuckDBPyConnection, table_name: str) -> dict[str, bool]:
    rows = con.execute(
        f"""
        SELECT lower(column_name) AS column_name
        FROM information_schema.columns
        WHERE table_name = {qstr(table_name)}
        """
    ).fetchall()
    cols = [row[0] for row in rows]
    return {
        "accidental_scaled_return_column_present": any("scaled_return" in col for col in cols),
        "accidental_final_return_column_present": any("final_return" in col for col in cols),
        "cap_or_winsor_column_present": any(
            "winsor" in col
            or "capped" in col
            or col in {"cap", "cap_flag"}
            or "_cap_" in col
            for col in cols
        ),
    }


def collect_stats(
    con: duckdb.DuckDBPyConnection,
    target: Target,
    input_root: Path,
    out_path: Path,
) -> dict[str, Any]:
    in_path = excess_input_path(input_root, target)
    if not in_path.exists():
        raise FileNotFoundError(f"Missing input file: {in_path}")
    if not out_path.exists():
        raise FileNotFoundError(f"Missing output file: {out_path}")
    con.execute(f"CREATE OR REPLACE TEMP TABLE source_input AS SELECT * FROM read_parquet({qstr(in_path)})")
    con.execute(f"CREATE OR REPLACE TEMP TABLE output_panel AS SELECT * FROM read_parquet({qstr(out_path)})")
    row = con.execute(
        """
        SELECT
            COUNT(*) AS n_rows,
            SUM(CASE WHEN bond_crsp_link_available_flag THEN 1 ELSE 0 END) AS n_bond_crsp_link_available,
            SUM(CASE WHEN crsp_monthly_available_flag THEN 1 ELSE 0 END) AS n_crsp_monthly_available,
            SUM(CASE WHEN ccm_link_available_flag THEN 1 ELSE 0 END) AS n_ccm_link_available,
            SUM(CASE WHEN annual_compustat_available_flag THEN 1 ELSE 0 END) AS n_annual_compustat_available,
            SUM(CASE WHEN quarterly_compustat_available_flag THEN 1 ELSE 0 END) AS n_quarterly_compustat_available,
            SUM(CASE WHEN market_equity_available_flag THEN 1 ELSE 0 END) AS n_market_equity_available,
            SUM(CASE WHEN annual_book_equity_available_flag THEN 1 ELSE 0 END) AS n_annual_book_equity_available,
            SUM(CASE WHEN annual_leverage_available_flag THEN 1 ELSE 0 END) AS n_annual_leverage_available,
            SUM(CASE WHEN annual_debt_to_ebitda_available_flag THEN 1 ELSE 0 END) AS n_annual_debt_to_ebitda_available,
            SUM(CASE WHEN annual_profitability_available_flag THEN 1 ELSE 0 END) AS n_annual_profitability_available,
            SUM(CASE WHEN quarterly_leverage_available_flag THEN 1 ELSE 0 END) AS n_quarterly_leverage_available,
            SUM(CASE WHEN equity_momentum_available_flag THEN 1 ELSE 0 END) AS n_equity_momentum_available,
            SUM(CASE WHEN equity_volatility_monthly_available_flag THEN 1 ELSE 0 END) AS n_equity_volatility_monthly_available,
            SUM(CASE WHEN all_preliminary_characteristics_available_flag THEN 1 ELSE 0 END) AS n_all_preliminary_characteristics_available,
            SUM(CASE WHEN unresolved_bond_crsp_multiple_flag THEN 1 ELSE 0 END) AS n_unresolved_bond_crsp_multiple,
            SUM(CASE WHEN unresolved_ccm_multiple_flag THEN 1 ELSE 0 END) AS n_unresolved_ccm_multiple,
            SUM(CASE WHEN COALESCE(annual_duplicate_candidate_flag, FALSE) OR COALESCE(quarterly_duplicate_candidate_flag, FALSE) THEN 1 ELSE 0 END) AS n_duplicate_compustat_candidates,
            SUM(CASE WHEN total_return_extreme_flag THEN 1 ELSE 0 END) AS n_total_return_extreme,
            SUM(CASE WHEN simple_rf1m_excess_return_extreme_flag THEN 1 ELSE 0 END) AS n_simple_rf1m_excess_extreme,
            SUM(CASE WHEN treasury_tenor_matched_excess_return_extreme_flag THEN 1 ELSE 0 END) AS n_treasury_matched_excess_extreme,
            SUM(CASE WHEN daily_equity_features_available_flag THEN 1 ELSE 0 END) AS n_daily_equity_features_available,
            SUM(CASE WHEN daily_market_equity_available_flag THEN 1 ELSE 0 END) AS n_daily_market_equity_available,
            SUM(CASE WHEN daily_volatility_252d_available_flag THEN 1 ELSE 0 END) AS n_daily_volatility_252d_available,
            SUM(CASE WHEN daily_momentum_12_2_available_flag THEN 1 ELSE 0 END) AS n_daily_momentum_12_2_available,
            SUM(CASE WHEN market_beta_252d_available_flag THEN 1 ELSE 0 END) AS n_market_beta_252d_available,
            SUM(CASE WHEN idiosyncratic_volatility_252d_available_flag THEN 1 ELSE 0 END) AS n_idiosyncratic_volatility_252d_available,
            SUM(CASE WHEN vix_beta_252d_available_flag THEN 1 ELSE 0 END) AS n_vix_beta_252d_available,
            SUM(CASE WHEN twofactor_vix_beta_252d_available_flag THEN 1 ELSE 0 END) AS n_twofactor_vix_beta_252d_available,
            SUM(CASE WHEN annual_naive_dtd_available_flag THEN 1 ELSE 0 END) AS n_annual_naive_dtd_available,
            SUM(CASE WHEN quarterly_naive_dtd_available_flag THEN 1 ELSE 0 END) AS n_quarterly_naive_dtd_available,
            SUM(CASE WHEN all_extended_preliminary_characteristics_available_flag THEN 1 ELSE 0 END) AS n_all_extended_preliminary_characteristics_available,
            SUM(CASE WHEN all_extended_preliminary_characteristics_quarterly_dtd_available_flag THEN 1 ELSE 0 END) AS n_all_extended_preliminary_characteristics_quarterly_dtd_available,
            SUM(CASE WHEN missing_or_nonpositive_market_equity_flag THEN 1 ELSE 0 END) AS n_missing_or_nonpositive_market_equity,
            SUM(CASE WHEN missing_or_nonpositive_annual_debt_proxy_flag THEN 1 ELSE 0 END) AS n_missing_or_nonpositive_annual_debt_proxy,
            SUM(CASE WHEN missing_or_nonpositive_quarterly_debt_proxy_flag THEN 1 ELSE 0 END) AS n_missing_or_nonpositive_quarterly_debt_proxy,
            SUM(CASE WHEN missing_or_nonpositive_sigma_e_flag THEN 1 ELSE 0 END) AS n_missing_or_nonpositive_sigma_e,
            COUNT(*) - COUNT(DISTINCT cusip_id || '|' || bond_sym_id || '|' || year_month) AS duplicate_output_keys
        FROM output_panel
        """
    )
    columns = [item[0] for item in row.description]
    stats = dict(zip(columns, row.fetchone()))
    changed = con.execute(
        """
        SELECT
            COUNT(*) AS joined_rows,
            SUM(CASE WHEN o.total_return_candidate IS DISTINCT FROM s.total_return_candidate THEN 1 ELSE 0 END) AS total_return_changed_count,
            SUM(CASE WHEN o.simple_rf1m_excess_return_candidate IS DISTINCT FROM s.simple_rf1m_excess_return_candidate THEN 1 ELSE 0 END) AS simple_rf1m_excess_return_changed_count,
            SUM(CASE WHEN o.treasury_tenor_matched_excess_return_candidate IS DISTINCT FROM s.treasury_tenor_matched_excess_return_candidate THEN 1 ELSE 0 END) AS treasury_tenor_matched_excess_return_changed_count
        FROM output_panel o
        JOIN source_input s USING (cusip_id, bond_sym_id, year_month)
        """
    )
    change_cols = [item[0] for item in changed.description]
    change_stats = dict(zip(change_cols, changed.fetchone()))
    source_rows = con.execute("SELECT COUNT(*) FROM source_input").fetchone()[0]
    output_rows = to_int(stats["n_rows"])
    if source_rows != output_rows:
        raise ValueError(f"Row count mismatch: source={source_rows}, output={output_rows}")
    if to_int(change_stats["joined_rows"]) != output_rows:
        raise ValueError("Source/output key join did not cover every output row")
    stats.update({k: v for k, v in change_stats.items() if k != "joined_rows"})
    stats.update(bad_column_flags(con, "output_panel"))
    dtd_formula_stats = con.execute(
        """
        WITH recomputed AS (
            SELECT
                annual_naive_dtd_candidate,
                quarterly_naive_dtd_candidate,
                CASE
                    WHEN market_equity_millions_candidate > 0
                     AND annual_default_boundary_candidate > 0
                     AND annual_sigma_v_naive_candidate > 0
                     AND dtd_mu_candidate IS NOT NULL
                    THEN (ln((market_equity_millions_candidate + annual_default_boundary_candidate) / annual_default_boundary_candidate)
                        + (dtd_mu_candidate - 0.5 * annual_sigma_v_naive_candidate * annual_sigma_v_naive_candidate))
                        / annual_sigma_v_naive_candidate
                    ELSE NULL
                END AS annual_naive_dtd_expected,
                CASE
                    WHEN market_equity_millions_candidate > 0
                     AND quarterly_default_boundary_candidate > 0
                     AND quarterly_sigma_v_naive_candidate > 0
                     AND dtd_mu_candidate IS NOT NULL
                    THEN (ln((market_equity_millions_candidate + quarterly_default_boundary_candidate) / quarterly_default_boundary_candidate)
                        + (dtd_mu_candidate - 0.5 * quarterly_sigma_v_naive_candidate * quarterly_sigma_v_naive_candidate))
                        / quarterly_sigma_v_naive_candidate
                    ELSE NULL
                END AS quarterly_naive_dtd_expected,
                0 AS placeholder
            FROM output_panel
        )
        SELECT
            SUM(CASE
                WHEN annual_naive_dtd_candidate IS NULL AND annual_naive_dtd_expected IS NULL THEN 0
                WHEN annual_naive_dtd_candidate IS NULL OR annual_naive_dtd_expected IS NULL THEN 1
                WHEN abs(annual_naive_dtd_candidate - annual_naive_dtd_expected)
                    > greatest(1e-10, 1e-12 * greatest(abs(annual_naive_dtd_candidate), abs(annual_naive_dtd_expected), 1.0))
                THEN 1 ELSE 0 END
            ) AS annual_mismatches,
            SUM(CASE
                WHEN quarterly_naive_dtd_candidate IS NULL AND quarterly_naive_dtd_expected IS NULL THEN 0
                WHEN quarterly_naive_dtd_candidate IS NULL OR quarterly_naive_dtd_expected IS NULL THEN 1
                WHEN abs(quarterly_naive_dtd_candidate - quarterly_naive_dtd_expected)
                    > greatest(1e-10, 1e-12 * greatest(abs(quarterly_naive_dtd_candidate), abs(quarterly_naive_dtd_expected), 1.0))
                THEN 1 ELSE 0 END
            ) AS quarterly_mismatches
        FROM recomputed
        """
    )
    dtd_cols = [item[0] for item in dtd_formula_stats.description]
    dtd_mismatches = dict(zip(dtd_cols, dtd_formula_stats.fetchone()))
    dtd_formula_mismatch_count = sum(to_int(value) for value in dtd_mismatches.values())
    failures = [
        to_int(stats["duplicate_output_keys"]) != 0,
        to_int(stats["total_return_changed_count"]) != 0,
        to_int(stats["simple_rf1m_excess_return_changed_count"]) != 0,
        to_int(stats["treasury_tenor_matched_excess_return_changed_count"]) != 0,
        dtd_formula_mismatch_count != 0,
        stats["accidental_scaled_return_column_present"],
        stats["accidental_final_return_column_present"],
        stats["cap_or_winsor_column_present"],
    ]
    if any(failures):
        raise ValueError(f"Validation failure for {target.year_month}: {stats}")
    return {column: stats.get(column, 0) for column in STAT_COLUMNS}


def construct_target(
    con: duckdb.DuckDBPyConnection,
    target: Target,
    args: argparse.Namespace,
) -> dict[str, Any]:
    out_path = output_path(args.output_root, target)
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists and --overwrite was not supplied: {out_path}")
    build_panel(con, args, target)
    tmp_path = temp_output_path(out_path)
    if tmp_path.exists():
        tmp_path.unlink()
    write_output(con, tmp_path, overwrite=True)
    try:
        stats = collect_stats(con, target, args.excess_return_root, tmp_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    tmp_path.replace(out_path)
    return stats


def main() -> None:
    args = parse_args()
    target = selected_target(args)
    con = connect(args.duckdb_memory_limit, args.duckdb_temp_dir)
    stats = construct_target(con, target, args)
    out_path = output_path(args.output_root, target)
    print("Monthly preliminary-characteristics candidate construction complete.")
    print(f"Target: {target.year_month} / {target.policy_variant}")
    print(f"Rows: {to_int(stats['n_rows']):,}")
    print(
        "All preliminary characteristics available: "
        f"{to_int(stats['n_all_preliminary_characteristics_available']):,}"
    )
    print(f"Duplicate output keys: {to_int(stats['duplicate_output_keys']):,}")
    print(f"Changed return fields: {to_int(stats['total_return_changed_count']) + to_int(stats['simple_rf1m_excess_return_changed_count']) + to_int(stats['treasury_tenor_matched_excess_return_changed_count']):,}")
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()
