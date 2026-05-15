#!/usr/bin/env python3
"""Validate monthly preliminary-characteristics candidate panels.

This read-only validator checks the full target-period preliminary-
characteristics candidate layer before any final sample choice, scaling, caps,
winsorization, or final panel construction. It does not modify candidate files,
drop rows, create a final panel, construct scaled returns, or solve full
iterative Merton.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


POLICY_VARIANT = "baseline_median_w5_10_200"
EXPECTED_START = "2003-08"
EXPECTED_END = "2020-09"
EXPECTED_MONTHS = 206
EXPECTED_TOTAL_ROWS = 1_450_737
PAPER_ROWS = 144_933
PAPER_BONDS = 4_380
SPOTCHECK_MONTHS = ["2003-08", "2008-12", "2009-01", "2013-02", "2020-04"]
SPOTCHECK_ROWS_PER_MONTH = 25

TOLERANCE_SQL = "greatest(1e-10, 1e-12 * greatest(abs(actual), abs(expected), 1.0))"

REQUIRED_COLUMNS = [
    "cusip_id",
    "bond_sym_id",
    "year_month",
    "policy_variant",
    "total_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
    "permno",
    "gvkey",
    "bond_crsp_link_available_flag",
    "crsp_monthly_available_flag",
    "ccm_link_available_flag",
    "annual_compustat_available_flag",
    "quarterly_compustat_available_flag",
    "daily_equity_features_available_flag",
    "daily_market_equity_asof_candidate",
    "daily_equity_volatility_252d_candidate",
    "daily_equity_momentum_12_2_candidate",
    "market_beta_252d_candidate",
    "idiosyncratic_volatility_252d_candidate",
    "vix_beta_252d_candidate",
    "twofactor_vix_beta_252d_candidate",
    "annual_default_boundary_candidate",
    "quarterly_default_boundary_candidate",
    "market_equity_millions_candidate",
    "annual_sigma_v_naive_candidate",
    "quarterly_sigma_v_naive_candidate",
    "annual_naive_dtd_candidate",
    "quarterly_naive_dtd_candidate",
    "all_preliminary_characteristics_available_flag",
    "all_extended_preliminary_characteristics_available_flag",
    "all_extended_preliminary_characteristics_quarterly_dtd_available_flag",
]

PERIOD_COLUMNS = [
    "year_month",
    "output_file_path",
    "output_file_exists",
    "output_file_readable",
    "output_rows",
    "source_excess_rows",
    "row_count_match",
    "duplicate_output_keys",
    "n_bond_crsp_link_available",
    "n_crsp_monthly_available",
    "n_ccm_link_available",
    "n_annual_compustat_available",
    "n_quarterly_compustat_available",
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
    "n_all_preliminary_characteristics_available",
    "n_all_extended_preliminary_characteristics_available",
    "n_all_extended_preliminary_characteristics_quarterly_dtd_available",
    "n_unresolved_bond_crsp_multiple",
    "n_unresolved_ccm_multiple",
    "n_duplicate_compustat_candidates",
    "n_missing_or_nonpositive_market_equity",
    "n_missing_or_nonpositive_annual_debt_proxy",
    "n_missing_or_nonpositive_quarterly_debt_proxy",
    "n_missing_or_nonpositive_sigma_e",
    "total_return_changed_count",
    "simple_rf1m_excess_return_changed_count",
    "treasury_tenor_matched_excess_return_changed_count",
    "dtd_formula_mismatch_count",
    "future_leakage_count",
    "required_column_missing_count",
    "accidental_scaled_return_column_present",
    "accidental_final_return_column_present",
    "cap_or_winsor_column_present",
    "error_message",
]

FEATURES_FOR_DISTRIBUTION = [
    "total_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
    "market_equity_candidate",
    "daily_market_equity_asof_candidate",
    "annual_book_to_market_candidate",
    "annual_leverage_candidate",
    "annual_debt_to_ebitda_candidate",
    "annual_profitability_candidate",
    "quarterly_leverage_candidate",
    "quarterly_profitability_candidate",
    "daily_equity_volatility_252d_candidate",
    "daily_equity_momentum_12_2_candidate",
    "market_beta_252d_candidate",
    "idiosyncratic_volatility_252d_candidate",
    "vix_beta_252d_candidate",
    "twofactor_vix_beta_252d_candidate",
    "annual_naive_dtd_candidate",
    "quarterly_naive_dtd_candidate",
    "remaining_maturity_years",
]


@dataclass(frozen=True)
class MonthTarget:
    year: int
    month: int

    @property
    def year_month(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"

    @property
    def file_suffix(self) -> str:
        return f"{self.year:04d}_{self.month:02d}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate preliminary-characteristics candidates.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/preliminary_characteristics_candidates/"
            "_preliminary_characteristics_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--preliminary-root",
        type=Path,
        default=Path("data/derived/monthly_returns/trace/preliminary_characteristics_candidates"),
    )
    parser.add_argument(
        "--excess-root",
        type=Path,
        default=Path("data/derived/monthly_returns/trace/excess_return_candidates"),
    )
    parser.add_argument(
        "--daily-features-manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/monthly_daily_equity_features/"
            "_monthly_daily_equity_features_manifest.csv"
        ),
    )
    parser.add_argument(
        "--daily-features-root",
        type=Path,
        default=Path("data/derived/monthly_returns/inputs/crsp_stock/monthly_daily_equity_features"),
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
        default=Path("data/derived/monthly_returns/inputs/compustat/compustat_funda_validated.csv"),
    )
    parser.add_argument(
        "--compustat-quarterly",
        type=Path,
        default=Path("data/derived/monthly_returns/inputs/compustat/compustat_fundq_validated.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/preliminary_characteristics_candidates_validation"),
    )
    parser.add_argument("--duckdb-memory-limit", default="16GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_preliminary_characteristics_validation_duckdb"),
    )
    return parser.parse_args()


def qstr(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value


def to_int(value: Any) -> int:
    if value is None:
        return 0
    text = str(value).strip()
    if not text:
        return 0
    return int(float(text))


def month_index(year: int, month: int) -> int:
    return year * 12 + month


def month_targets() -> list[MonthTarget]:
    start_year, start_month = [int(part) for part in EXPECTED_START.split("-")]
    end_year, end_month = [int(part) for part in EXPECTED_END.split("-")]
    targets: list[MonthTarget] = []
    year, month = start_year, start_month
    while month_index(year, month) <= month_index(end_year, end_month):
        targets.append(MonthTarget(year, month))
        if month == 12:
            year += 1
            month = 1
        else:
            month += 1
    return targets


def preliminary_path(root: Path, target: MonthTarget) -> Path:
    return (
        root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"policy_variant={POLICY_VARIANT}"
        / f"trace_preliminary_characteristics_candidates_{target.file_suffix}_{POLICY_VARIANT}.parquet"
    )


def excess_path(root: Path, target: MonthTarget) -> Path:
    return (
        root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"policy_variant={POLICY_VARIANT}"
        / f"trace_excess_return_candidates_{target.file_suffix}_{POLICY_VARIANT}.parquet"
    )


def daily_feature_path(root: Path, target: MonthTarget) -> Path:
    return (
        root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"crsp_monthly_daily_equity_features_{target.file_suffix}.parquet"
    )


def parquet_list(paths: list[Path]) -> str:
    return "[" + ", ".join(qstr(path) for path in paths) + "]"


def connect(args: argparse.Namespace) -> duckdb.DuckDBPyConnection:
    args.duckdb_temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = {qstr(args.duckdb_memory_limit)}")
    con.execute(f"SET temp_directory = {qstr(args.duckdb_temp_dir)}")
    con.execute("SET preserve_insertion_order = false")
    return con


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
        raise ValueError(f"Expected one row, got {len(rows)}")
    return rows[0]


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def column_names(con: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    return [row[0] for row in con.execute(f"DESCRIBE SELECT * FROM read_parquet({qstr(path)}) LIMIT 0").fetchall()]


def forbidden_flags(columns: list[str]) -> dict[str, bool]:
    lower = [column.lower() for column in columns]
    return {
        "accidental_scaled_return_column_present": any("scaled_return" in column for column in lower),
        "accidental_final_return_column_present": any("final_return" in column for column in lower),
        "cap_or_winsor_column_present": any(
            "winsor" in column
            or "capped" in column
            or column in {"cap", "cap_flag"}
            or "_cap_" in column
            for column in lower
        ),
    }


def create_layers(
    con: duckdb.DuckDBPyConnection,
    preliminary_paths: list[Path],
    excess_paths: list[Path],
    daily_paths: list[Path],
    args: argparse.Namespace,
) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE prelim_layer AS
        SELECT *
        FROM read_parquet({parquet_list(preliminary_paths)}, union_by_name=true)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE excess_layer AS
        SELECT cusip_id, bond_sym_id, year_month,
               total_return_candidate,
               simple_rf1m_excess_return_candidate,
               treasury_tenor_matched_excess_return_candidate
        FROM read_parquet({parquet_list(excess_paths)}, union_by_name=true)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE daily_features AS
        SELECT *
        FROM read_parquet({parquet_list(daily_paths)}, union_by_name=true)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE comp_annual AS
        SELECT
            gvkey,
            TRY_CAST(datadate AS DATE) AS datadate,
            TRY_CAST(debt_current AS DOUBLE) AS debt_current,
            TRY_CAST(debt_long_term AS DOUBLE) AS debt_long_term,
            TRY_CAST(sic AS BIGINT) AS sic,
            indfmt,
            datafmt,
            popsrc,
            consol,
            currency,
            TRY_CAST(source_row_number AS BIGINT) AS source_row_number
        FROM read_csv_auto({qstr(args.compustat_annual)}, all_varchar=true)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE comp_quarterly AS
        SELECT
            gvkey,
            TRY_CAST(datadate AS DATE) AS datadate,
            TRY_CAST(debt_current AS DOUBLE) AS debt_current,
            TRY_CAST(debt_long_term AS DOUBLE) AS debt_long_term,
            TRY_CAST(sic AS BIGINT) AS sic,
            indfmt,
            datafmt,
            popsrc,
            consol,
            currency,
            TRY_CAST(source_row_number AS BIGINT) AS source_row_number
        FROM read_csv_auto({qstr(args.compustat_quarterly)}, all_varchar=true)
        """
    )


def create_formula_and_match_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE prelim_with_dates AS
        SELECT
            *,
            CAST(date_trunc('month', strptime(year_month || '-01', '%Y-%m-%d')) + INTERVAL 1 MONTH - INTERVAL 1 DAY AS DATE) AS month_end,
            CAST(date_trunc('month', strptime(year_month || '-01', '%Y-%m-%d')) - INTERVAL 1 DAY AS DATE) AS expected_daily_asof_date
        FROM prelim_layer
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE annual_selected AS
        WITH base AS (
            SELECT DISTINCT gvkey, year_month, month_end
            FROM prelim_with_dates
            WHERE gvkey IS NOT NULL
        ),
        candidates AS (
            SELECT
                b.gvkey,
                b.year_month,
                c.datadate,
                c.debt_current,
                c.debt_long_term,
                c.source_row_number,
                (c.datafmt = 'STD' AND c.consol = 'C' AND (c.popsrc IS NULL OR c.popsrc = '' OR c.popsrc = 'D')) AS standard_filter_flag,
                c.currency = 'USD' AS currency_usd_flag,
                c.indfmt = CASE WHEN c.sic BETWEEN 6000 AND 6999 THEN 'FS' ELSE 'INDL' END AS preferred_indfmt_by_sic_flag
            FROM base b
            JOIN comp_annual c
              ON b.gvkey = c.gvkey
             AND c.datadate <= CAST(b.month_end - INTERVAL '6 months' AS DATE)
             AND c.datadate >= CAST(b.month_end - INTERVAL '24 months' AS DATE)
        ),
        ranked AS (
            SELECT
                *,
                row_number() OVER (
                    PARTITION BY gvkey, year_month
                    ORDER BY datadate DESC, standard_filter_flag DESC, currency_usd_flag DESC,
                             preferred_indfmt_by_sic_flag DESC, source_row_number
                ) AS rn
            FROM candidates
        )
        SELECT
            gvkey,
            year_month,
            datadate,
            CASE
                WHEN debt_current IS NOT NULL OR debt_long_term IS NOT NULL
                THEN COALESCE(debt_current, 0) + 0.5 * COALESCE(debt_long_term, 0)
                ELSE NULL
            END AS annual_default_boundary_expected
        FROM ranked
        WHERE rn = 1
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE quarterly_selected AS
        WITH base AS (
            SELECT DISTINCT gvkey, year_month, month_end
            FROM prelim_with_dates
            WHERE gvkey IS NOT NULL
        ),
        candidates AS (
            SELECT
                b.gvkey,
                b.year_month,
                c.datadate,
                c.debt_current,
                c.debt_long_term,
                c.source_row_number,
                (c.datafmt = 'STD' AND c.consol = 'C' AND (c.popsrc IS NULL OR c.popsrc = '' OR c.popsrc = 'D')) AS standard_filter_flag,
                c.currency = 'USD' AS currency_usd_flag,
                c.indfmt = CASE WHEN c.sic BETWEEN 6000 AND 6999 THEN 'FS' ELSE 'INDL' END AS preferred_indfmt_by_sic_flag
            FROM base b
            JOIN comp_quarterly c
              ON b.gvkey = c.gvkey
             AND c.datadate <= CAST(b.month_end - INTERVAL '3 months' AS DATE)
             AND c.datadate >= CAST(b.month_end - INTERVAL '12 months' AS DATE)
        ),
        ranked AS (
            SELECT
                *,
                row_number() OVER (
                    PARTITION BY gvkey, year_month
                    ORDER BY datadate DESC, standard_filter_flag DESC, currency_usd_flag DESC,
                             preferred_indfmt_by_sic_flag DESC, source_row_number
                ) AS rn
            FROM candidates
        )
        SELECT
            gvkey,
            year_month,
            datadate,
            CASE
                WHEN debt_current IS NOT NULL OR debt_long_term IS NOT NULL
                THEN COALESCE(debt_current, 0) + 0.5 * COALESCE(debt_long_term, 0)
                ELSE NULL
            END AS quarterly_default_boundary_expected
        FROM ranked
        WHERE rn = 1
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE source_match_validation AS
        WITH joined AS (
            SELECT
                COALESCE(o.year_month, s.year_month) AS year_month,
                o.cusip_id AS output_cusip_id,
                s.cusip_id AS source_cusip_id,
                o.total_return_candidate AS output_total_return,
                s.total_return_candidate AS source_total_return,
                o.simple_rf1m_excess_return_candidate AS output_simple_excess,
                s.simple_rf1m_excess_return_candidate AS source_simple_excess,
                o.treasury_tenor_matched_excess_return_candidate AS output_treasury_excess,
                s.treasury_tenor_matched_excess_return_candidate AS source_treasury_excess
            FROM prelim_layer o
            FULL OUTER JOIN excess_layer s
              ON o.cusip_id = s.cusip_id
             AND o.bond_sym_id = s.bond_sym_id
             AND o.year_month = s.year_month
        )
        SELECT
            year_month,
            SUM(CASE WHEN source_cusip_id IS NOT NULL THEN 1 ELSE 0 END) AS source_excess_rows,
            SUM(CASE WHEN output_cusip_id IS NOT NULL THEN 1 ELSE 0 END) AS preliminary_rows,
            SUM(CASE WHEN source_cusip_id IS NOT NULL THEN 1 ELSE 0 END)
                = SUM(CASE WHEN output_cusip_id IS NOT NULL THEN 1 ELSE 0 END) AS row_count_match,
            SUM(CASE WHEN source_cusip_id IS NULL OR output_cusip_id IS NULL THEN 1 ELSE 0 END) AS key_mismatch_count,
            SUM(CASE WHEN output_total_return IS DISTINCT FROM source_total_return THEN 1 ELSE 0 END) AS total_return_changed_count,
            SUM(CASE WHEN output_simple_excess IS DISTINCT FROM source_simple_excess THEN 1 ELSE 0 END) AS simple_rf1m_excess_return_changed_count,
            SUM(CASE WHEN output_treasury_excess IS DISTINCT FROM source_treasury_excess THEN 1 ELSE 0 END) AS treasury_tenor_matched_excess_return_changed_count
        FROM joined
        GROUP BY year_month
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE formula_checks AS
        WITH joined AS (
            SELECT
                p.*,
                a.annual_default_boundary_expected,
                q.quarterly_default_boundary_expected,
                df.asof_date AS daily_feature_asof_date,
                df.latest_daily_date_used AS daily_feature_latest_daily_date_used,
                df.daily_market_equity_asof_candidate AS daily_feature_market_equity,
                df.daily_equity_volatility_252d_candidate AS daily_feature_vol252,
                df.daily_equity_momentum_12_2_candidate AS daily_feature_mom,
                df.market_beta_252d_candidate AS daily_feature_beta,
                df.idiosyncratic_volatility_252d_candidate AS daily_feature_idio,
                df.vix_beta_252d_candidate AS daily_feature_vix,
                df.twofactor_vix_beta_252d_candidate AS daily_feature_twofactor_vix
            FROM prelim_with_dates p
            LEFT JOIN annual_selected a USING (gvkey, year_month)
            LEFT JOIN quarterly_selected q USING (gvkey, year_month)
            LEFT JOIN daily_features df
              ON p.permno = df.permno
             AND p.year_month = df.year_month
        ),
        expected AS (
            SELECT
                *,
                daily_market_equity_asof_candidate / 1000.0 AS market_equity_millions_expected,
                CASE
                    WHEN market_equity_millions_candidate > 0
                     AND annual_default_boundary_candidate > 0
                     AND daily_equity_volatility_252d_annualized_candidate > 0
                    THEN market_equity_millions_candidate / (market_equity_millions_candidate + annual_default_boundary_candidate)
                         * daily_equity_volatility_252d_annualized_candidate
                       + annual_default_boundary_candidate / (market_equity_millions_candidate + annual_default_boundary_candidate)
                         * (0.05 + 0.25 * daily_equity_volatility_252d_annualized_candidate)
                    ELSE NULL
                END AS annual_sigma_v_expected,
                CASE
                    WHEN market_equity_millions_candidate > 0
                     AND quarterly_default_boundary_candidate > 0
                     AND daily_equity_volatility_252d_annualized_candidate > 0
                    THEN market_equity_millions_candidate / (market_equity_millions_candidate + quarterly_default_boundary_candidate)
                         * daily_equity_volatility_252d_annualized_candidate
                       + quarterly_default_boundary_candidate / (market_equity_millions_candidate + quarterly_default_boundary_candidate)
                         * (0.05 + 0.25 * daily_equity_volatility_252d_annualized_candidate)
                    ELSE NULL
                END AS quarterly_sigma_v_expected
            FROM joined
        ),
        dtd_expected AS (
            SELECT
                *,
                CASE
                    WHEN market_equity_millions_candidate > 0
                     AND annual_default_boundary_candidate > 0
                     AND annual_sigma_v_expected > 0
                     AND dtd_mu_candidate IS NOT NULL
                    THEN (ln((market_equity_millions_candidate + annual_default_boundary_candidate) / annual_default_boundary_candidate)
                         + (dtd_mu_candidate - 0.5 * annual_sigma_v_expected * annual_sigma_v_expected))
                         / annual_sigma_v_expected
                    ELSE NULL
                END AS annual_naive_dtd_expected,
                CASE
                    WHEN market_equity_millions_candidate > 0
                     AND quarterly_default_boundary_candidate > 0
                     AND quarterly_sigma_v_expected > 0
                     AND dtd_mu_candidate IS NOT NULL
                    THEN (ln((market_equity_millions_candidate + quarterly_default_boundary_candidate) / quarterly_default_boundary_candidate)
                         + (dtd_mu_candidate - 0.5 * quarterly_sigma_v_expected * quarterly_sigma_v_expected))
                         / quarterly_sigma_v_expected
                    ELSE NULL
                END AS quarterly_naive_dtd_expected,
                (
                    bond_crsp_link_available_flag
                    AND crsp_monthly_available_flag
                    AND ccm_link_available_flag
                    AND annual_compustat_available_flag
                    AND quarterly_compustat_available_flag
                    AND market_equity_candidate IS NOT NULL
                    AND annual_book_equity_candidate IS NOT NULL
                    AND annual_leverage_available_flag
                    AND annual_debt_to_ebitda_available_flag
                    AND quarterly_leverage_available_flag
                    AND equity_momentum_12_2_candidate IS NOT NULL
                    AND equity_volatility_12m_monthly_candidate IS NOT NULL
                ) AS all_preliminary_expected,
                (
                    all_preliminary_characteristics_available_flag
                    AND daily_market_equity_available_flag
                    AND daily_volatility_252d_available_flag
                    AND daily_momentum_12_2_available_flag
                    AND market_beta_252d_available_flag
                    AND idiosyncratic_volatility_252d_available_flag
                    AND vix_beta_252d_available_flag
                    AND annual_naive_dtd_candidate IS NOT NULL
                ) AS all_extended_expected,
                (
                    all_preliminary_characteristics_available_flag
                    AND daily_market_equity_available_flag
                    AND daily_volatility_252d_available_flag
                    AND daily_momentum_12_2_available_flag
                    AND market_beta_252d_available_flag
                    AND idiosyncratic_volatility_252d_available_flag
                    AND vix_beta_252d_available_flag
                    AND quarterly_naive_dtd_candidate IS NOT NULL
                ) AS all_extended_quarterly_expected
            FROM expected
        )
        SELECT
            *,
            CASE WHEN actual IS NULL AND expected IS NULL THEN FALSE
                 WHEN actual IS NULL OR expected IS NULL THEN TRUE
                 ELSE abs(actual - expected) > {TOLERANCE_SQL}
            END AS generic_mismatch_placeholder
        FROM (
            SELECT
                dtd_expected.*,
                CAST(NULL AS DOUBLE) AS actual,
                CAST(NULL AS DOUBLE) AS expected
            FROM dtd_expected
        )
        """
    )


def mismatch_expr(actual: str, expected: str) -> str:
    return f"""
        CASE
            WHEN {actual} IS NULL AND {expected} IS NULL THEN 0
            WHEN {actual} IS NULL OR {expected} IS NULL THEN 1
            WHEN abs({actual} - {expected}) > greatest(1e-10, 1e-12 * greatest(abs({actual}), abs({expected}), 1.0)) THEN 1
            ELSE 0
        END
    """


def write_distribution(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    parts = []
    for feature in FEATURES_FOR_DISTRIBUTION:
        parts.append(
            f"""
            SELECT
                {qstr(feature)} AS feature,
                COUNT({feature}) AS n,
                COUNT(*) - COUNT({feature}) AS missing,
                MIN({feature}) AS min,
                quantile_cont({feature}, 0.01) AS p01,
                quantile_cont({feature}, 0.05) AS p05,
                quantile_cont({feature}, 0.50) AS median,
                AVG({feature}) AS mean,
                quantile_cont({feature}, 0.95) AS p95,
                quantile_cont({feature}, 0.99) AS p99,
                MAX({feature}) AS max,
                stddev_samp({feature}) AS std
            FROM prelim_layer
            """
        )
    write_query_report(
        con,
        output_dir / "preliminary_characteristics_distribution.csv",
        "\nUNION ALL\n".join(parts) + "\nORDER BY feature",
    )


def validate_periods(
    con: duckdb.DuckDBPyConnection,
    args: argparse.Namespace,
    targets: list[MonthTarget],
) -> tuple[list[dict[str, Any]], list[Path], list[Path], list[Path]]:
    schema_rows: list[dict[str, Any]] = []
    prelim_paths: list[Path] = []
    excess_paths: list[Path] = []
    daily_paths: list[Path] = []
    for target in targets:
        p_path = preliminary_path(args.preliminary_root, target)
        e_path = excess_path(args.excess_root, target)
        d_path = daily_feature_path(args.daily_features_root, target)
        row: dict[str, Any] = {
            "year_month": target.year_month,
            "output_file_path": str(p_path),
            "output_file_exists": p_path.exists(),
            "output_file_readable": False,
            "required_column_missing_count": len(REQUIRED_COLUMNS),
            "accidental_scaled_return_column_present": False,
            "accidental_final_return_column_present": False,
            "cap_or_winsor_column_present": False,
            "error_message": "",
        }
        if not p_path.exists():
            schema_rows.append(row)
            continue
        try:
            columns = column_names(con, p_path)
            lower = {column.lower() for column in columns}
            missing = [column for column in REQUIRED_COLUMNS if column.lower() not in lower]
            row["required_column_missing_count"] = len(missing)
            row.update(forbidden_flags(columns))
            row["output_file_readable"] = True
            prelim_paths.append(p_path)
            excess_paths.append(e_path)
            daily_paths.append(d_path)
        except Exception as exc:
            row["error_message"] = str(exc)
        schema_rows.append(row)
    return schema_rows, prelim_paths, excess_paths, daily_paths


def build_period_report(
    con: duckdb.DuckDBPyConnection,
    schema_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE period_stats AS
        SELECT
            p.year_month,
            COUNT(*) AS output_rows,
            COUNT(*) - COUNT(DISTINCT cusip_id || '|' || bond_sym_id || '|' || year_month) AS duplicate_output_keys,
            SUM(CASE WHEN bond_crsp_link_available_flag THEN 1 ELSE 0 END) AS n_bond_crsp_link_available,
            SUM(CASE WHEN crsp_monthly_available_flag THEN 1 ELSE 0 END) AS n_crsp_monthly_available,
            SUM(CASE WHEN ccm_link_available_flag THEN 1 ELSE 0 END) AS n_ccm_link_available,
            SUM(CASE WHEN annual_compustat_available_flag THEN 1 ELSE 0 END) AS n_annual_compustat_available,
            SUM(CASE WHEN quarterly_compustat_available_flag THEN 1 ELSE 0 END) AS n_quarterly_compustat_available,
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
            SUM(CASE WHEN all_preliminary_characteristics_available_flag THEN 1 ELSE 0 END) AS n_all_preliminary_characteristics_available,
            SUM(CASE WHEN all_extended_preliminary_characteristics_available_flag THEN 1 ELSE 0 END) AS n_all_extended_preliminary_characteristics_available,
            SUM(CASE WHEN all_extended_preliminary_characteristics_quarterly_dtd_available_flag THEN 1 ELSE 0 END) AS n_all_extended_preliminary_characteristics_quarterly_dtd_available,
            SUM(CASE WHEN unresolved_bond_crsp_multiple_flag THEN 1 ELSE 0 END) AS n_unresolved_bond_crsp_multiple,
            SUM(CASE WHEN unresolved_ccm_multiple_flag THEN 1 ELSE 0 END) AS n_unresolved_ccm_multiple,
            SUM(CASE WHEN COALESCE(annual_duplicate_candidate_flag, FALSE) OR COALESCE(quarterly_duplicate_candidate_flag, FALSE) THEN 1 ELSE 0 END) AS n_duplicate_compustat_candidates,
            SUM(CASE WHEN missing_or_nonpositive_market_equity_flag THEN 1 ELSE 0 END) AS n_missing_or_nonpositive_market_equity,
            SUM(CASE WHEN missing_or_nonpositive_annual_debt_proxy_flag THEN 1 ELSE 0 END) AS n_missing_or_nonpositive_annual_debt_proxy,
            SUM(CASE WHEN missing_or_nonpositive_quarterly_debt_proxy_flag THEN 1 ELSE 0 END) AS n_missing_or_nonpositive_quarterly_debt_proxy,
            SUM(CASE WHEN missing_or_nonpositive_sigma_e_flag THEN 1 ELSE 0 END) AS n_missing_or_nonpositive_sigma_e
        FROM prelim_layer p
        GROUP BY p.year_month
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE dtd_formula_period AS
        SELECT
            year_month,
            SUM(
                {mismatch_expr("market_equity_millions_candidate", "market_equity_millions_expected")}
              + {mismatch_expr("annual_default_boundary_candidate", "annual_default_boundary_expected")}
              + {mismatch_expr("quarterly_default_boundary_candidate", "quarterly_default_boundary_expected")}
              + {mismatch_expr("annual_sigma_v_naive_candidate", "annual_sigma_v_expected")}
              + {mismatch_expr("quarterly_sigma_v_naive_candidate", "quarterly_sigma_v_expected")}
              + {mismatch_expr("annual_naive_dtd_candidate", "annual_naive_dtd_expected")}
              + {mismatch_expr("quarterly_naive_dtd_candidate", "quarterly_naive_dtd_expected")}
              + CASE WHEN COALESCE(all_preliminary_characteristics_available_flag, FALSE) IS DISTINCT FROM COALESCE(all_preliminary_expected, FALSE) THEN 1 ELSE 0 END
              + CASE WHEN COALESCE(all_extended_preliminary_characteristics_available_flag, FALSE) IS DISTINCT FROM COALESCE(all_extended_expected, FALSE) THEN 1 ELSE 0 END
              + CASE WHEN COALESCE(all_extended_preliminary_characteristics_quarterly_dtd_available_flag, FALSE) IS DISTINCT FROM COALESCE(all_extended_quarterly_expected, FALSE) THEN 1 ELSE 0 END
              + CASE WHEN COALESCE(annual_naive_dtd_available_flag, FALSE) IS DISTINCT FROM (annual_naive_dtd_candidate IS NOT NULL) THEN 1 ELSE 0 END
              + CASE WHEN COALESCE(quarterly_naive_dtd_available_flag, FALSE) IS DISTINCT FROM (quarterly_naive_dtd_candidate IS NOT NULL) THEN 1 ELSE 0 END
              + CASE WHEN COALESCE(daily_market_equity_available_flag, FALSE) IS DISTINCT FROM (daily_market_equity_asof_candidate IS NOT NULL) THEN 1 ELSE 0 END
              + CASE WHEN COALESCE(daily_volatility_252d_available_flag, FALSE) IS DISTINCT FROM (daily_equity_volatility_252d_candidate IS NOT NULL) THEN 1 ELSE 0 END
              + CASE WHEN COALESCE(daily_momentum_12_2_available_flag, FALSE) IS DISTINCT FROM (daily_equity_momentum_12_2_candidate IS NOT NULL) THEN 1 ELSE 0 END
              + CASE WHEN COALESCE(market_beta_252d_available_flag, FALSE) IS DISTINCT FROM (market_beta_252d_candidate IS NOT NULL) THEN 1 ELSE 0 END
              + CASE WHEN COALESCE(idiosyncratic_volatility_252d_available_flag, FALSE) IS DISTINCT FROM (idiosyncratic_volatility_252d_candidate IS NOT NULL) THEN 1 ELSE 0 END
              + CASE WHEN COALESCE(vix_beta_252d_available_flag, FALSE) IS DISTINCT FROM (vix_beta_252d_candidate IS NOT NULL) THEN 1 ELSE 0 END
              + CASE WHEN COALESCE(twofactor_vix_beta_252d_available_flag, FALSE) IS DISTINCT FROM (twofactor_vix_beta_252d_candidate IS NOT NULL) THEN 1 ELSE 0 END
            ) AS dtd_formula_mismatch_count,
            SUM(
                CASE WHEN daily_feature_asof_date IS NOT NULL AND daily_feature_asof_date > expected_daily_asof_date THEN 1 ELSE 0 END
              + CASE WHEN daily_feature_latest_daily_date_used IS NOT NULL AND daily_feature_asof_date IS NOT NULL
                       AND daily_feature_latest_daily_date_used > daily_feature_asof_date THEN 1 ELSE 0 END
              + CASE WHEN annual_datadate_used IS NOT NULL
                       AND NOT (
                           TRY_CAST(annual_datadate_used AS DATE) <= CAST(month_end - INTERVAL '6 months' AS DATE)
                       AND TRY_CAST(annual_datadate_used AS DATE) >= CAST(month_end - INTERVAL '24 months' AS DATE)
                       ) THEN 1 ELSE 0 END
              + CASE WHEN quarterly_datadate_used IS NOT NULL
                       AND NOT (
                           TRY_CAST(quarterly_datadate_used AS DATE) <= CAST(month_end - INTERVAL '3 months' AS DATE)
                       AND TRY_CAST(quarterly_datadate_used AS DATE) >= CAST(month_end - INTERVAL '12 months' AS DATE)
                       ) THEN 1 ELSE 0 END
            ) AS future_leakage_count
        FROM formula_checks
        GROUP BY year_month
        """
    )
    period_dict = {}
    result = con.execute(
        """
        SELECT
            ps.*,
            sm.source_excess_rows,
            ps.output_rows = sm.source_excess_rows AS row_count_match,
            sm.total_return_changed_count,
            sm.simple_rf1m_excess_return_changed_count,
            sm.treasury_tenor_matched_excess_return_changed_count,
            COALESCE(df.dtd_formula_mismatch_count, 0) AS dtd_formula_mismatch_count,
            COALESCE(df.future_leakage_count, 0) AS future_leakage_count
        FROM period_stats ps
        LEFT JOIN source_match_validation sm USING (year_month)
        LEFT JOIN dtd_formula_period df USING (year_month)
        ORDER BY ps.year_month
        """
    )
    names = [item[0] for item in result.description]
    for values in result.fetchall():
        row = dict(zip(names, values))
        period_dict[row["year_month"]] = row
    rows: list[dict[str, Any]] = []
    for schema_row in schema_rows:
        year_month = str(schema_row["year_month"])
        merged = {column: 0 for column in PERIOD_COLUMNS}
        merged.update(schema_row)
        merged.update(period_dict.get(year_month, {}))
        merged["row_count_match"] = bool(merged.get("row_count_match"))
        rows.append(merged)
    return rows


def write_totals(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    write_query_report(
        con,
        output_dir / "preliminary_characteristics_totals.csv",
        """
        SELECT
            COUNT(*) AS total_rows,
            COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
            COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id,
            COUNT(DISTINCT year_month) AS n_months,
            SUM(CASE WHEN bond_crsp_link_available_flag THEN 1 ELSE 0 END) AS n_bond_crsp_link_available,
            SUM(CASE WHEN crsp_monthly_available_flag THEN 1 ELSE 0 END) AS n_crsp_monthly_available,
            SUM(CASE WHEN ccm_link_available_flag THEN 1 ELSE 0 END) AS n_ccm_link_available,
            SUM(CASE WHEN annual_compustat_available_flag THEN 1 ELSE 0 END) AS n_annual_compustat_available,
            SUM(CASE WHEN quarterly_compustat_available_flag THEN 1 ELSE 0 END) AS n_quarterly_compustat_available,
            SUM(CASE WHEN market_equity_available_flag THEN 1 ELSE 0 END) AS n_market_equity_available,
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
            SUM(CASE WHEN all_preliminary_characteristics_available_flag THEN 1 ELSE 0 END) AS n_all_preliminary_characteristics_available,
            SUM(CASE WHEN all_extended_preliminary_characteristics_available_flag THEN 1 ELSE 0 END) AS n_all_extended_preliminary_characteristics_available,
            SUM(CASE WHEN all_extended_preliminary_characteristics_quarterly_dtd_available_flag THEN 1 ELSE 0 END) AS n_all_extended_preliminary_characteristics_quarterly_dtd_available,
            SUM(CASE WHEN unresolved_bond_crsp_multiple_flag THEN 1 ELSE 0 END) AS n_unresolved_bond_crsp_multiple,
            SUM(CASE WHEN unresolved_ccm_multiple_flag THEN 1 ELSE 0 END) AS n_unresolved_ccm_multiple,
            SUM(CASE WHEN COALESCE(annual_duplicate_candidate_flag, FALSE) OR COALESCE(quarterly_duplicate_candidate_flag, FALSE) THEN 1 ELSE 0 END) AS n_duplicate_compustat_candidates,
            SUM(CASE WHEN missing_or_nonpositive_market_equity_flag THEN 1 ELSE 0 END) AS n_missing_or_nonpositive_market_equity,
            SUM(CASE WHEN missing_or_nonpositive_annual_debt_proxy_flag THEN 1 ELSE 0 END) AS n_missing_or_nonpositive_annual_debt_proxy,
            SUM(CASE WHEN missing_or_nonpositive_quarterly_debt_proxy_flag THEN 1 ELSE 0 END) AS n_missing_or_nonpositive_quarterly_debt_proxy,
            SUM(CASE WHEN missing_or_nonpositive_sigma_e_flag THEN 1 ELSE 0 END) AS n_missing_or_nonpositive_sigma_e
        FROM prelim_layer
        """,
    )


def write_distribution(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    parts = []
    for feature in FEATURES_FOR_DISTRIBUTION:
        parts.append(
            f"""
            SELECT
                {qstr(feature)} AS feature,
                COUNT({feature}) AS n,
                COUNT(*) - COUNT({feature}) AS missing,
                MIN({feature}) AS min,
                quantile_cont({feature}, 0.01) AS p01,
                quantile_cont({feature}, 0.05) AS p05,
                quantile_cont({feature}, 0.50) AS median,
                AVG({feature}) AS mean,
                quantile_cont({feature}, 0.95) AS p95,
                quantile_cont({feature}, 0.99) AS p99,
                MAX({feature}) AS max,
                stddev_samp({feature}) AS std
            FROM prelim_layer
            """
        )
    write_query_report(
        con,
        output_dir / "preliminary_characteristics_distribution.csv",
        "\nUNION ALL\n".join(parts) + "\nORDER BY feature",
    )


def write_waterfall(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    steps = [
        ("baseline rows", "TRUE"),
        ("non-extreme total return", "NOT COALESCE(total_return_extreme_flag, FALSE)"),
        ("non-extreme simple RF1M excess", "NOT COALESCE(simple_rf1m_excess_return_extreme_flag, FALSE)"),
        ("non-extreme Treasury-matched excess", "NOT COALESCE(treasury_tenor_matched_excess_return_extreme_flag, FALSE)"),
        ("known grade", "COALESCE(begin_grade, '') NOT IN ('', 'UNKNOWN', 'Unknown', 'NA') AND COALESCE(end_grade, '') NOT IN ('', 'UNKNOWN', 'Unknown', 'NA')"),
        ("Bond CRSP linked", "bond_crsp_link_available_flag"),
        ("CRSP monthly available", "crsp_monthly_available_flag"),
        ("CCM/GVKEY linked", "ccm_link_available_flag"),
        ("annual Compustat available", "annual_compustat_available_flag"),
        ("quarterly Compustat available", "quarterly_compustat_available_flag"),
        ("original preliminary characteristics available", "all_preliminary_characteristics_available_flag"),
        ("daily equity features available", "daily_equity_features_available_flag"),
        ("daily market equity available", "daily_market_equity_available_flag"),
        ("252d daily volatility available", "daily_volatility_252d_available_flag"),
        ("12-2 daily momentum available", "daily_momentum_12_2_available_flag"),
        ("252d market beta available", "market_beta_252d_available_flag"),
        ("252d idiosyncratic volatility available", "idiosyncratic_volatility_252d_available_flag"),
        ("252d VIX beta available", "vix_beta_252d_available_flag"),
        ("annual naive DTD available", "annual_naive_dtd_available_flag"),
        ("all extended preliminary characteristics available", "all_extended_preliminary_characteristics_available_flag"),
        ("all extended preliminary with quarterly DTD available", "all_extended_preliminary_characteristics_quarterly_dtd_available_flag"),
    ]
    cumulative = "TRUE"
    rows_sql = []
    for idx, (label, condition) in enumerate(steps, start=1):
        cumulative = f"({cumulative}) AND ({condition})"
        rows_sql.append(
            f"""
            SELECT
                {idx} AS step_number,
                {qstr(label)} AS sample_step,
                COUNT(*) AS n_rows,
                COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
                COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id,
                COUNT(DISTINCT substr(cusip_id, 1, 6)) AS n_unique_cusip6,
                COUNT(DISTINCT permno) AS n_unique_permno,
                COUNT(DISTINCT gvkey) AS n_unique_gvkey,
                COUNT(*) - {PAPER_ROWS} AS difference_vs_paper_144933_rows,
                COUNT(DISTINCT bond_sym_id) - {PAPER_BONDS} AS difference_vs_paper_4380_bonds
            FROM prelim_layer
            WHERE {cumulative}
            """
        )
    write_query_report(
        con,
        output_dir / "preliminary_characteristics_sample_waterfall.csv",
        "\nUNION ALL\n".join(rows_sql) + "\nORDER BY step_number",
    )


def write_spotcheck(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    selected_months = ", ".join(qstr(month) for month in SPOTCHECK_MONTHS)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE dtd_spotcheck_sample AS
        WITH ranked AS (
            SELECT
                *,
                row_number() OVER (PARTITION BY year_month ORDER BY cusip_id, bond_sym_id) AS rn
            FROM formula_checks
            WHERE year_month IN ({selected_months})
              AND annual_naive_dtd_candidate IS NOT NULL
              AND quarterly_naive_dtd_candidate IS NOT NULL
        )
        SELECT *
        FROM ranked
        WHERE rn <= {SPOTCHECK_ROWS_PER_MONTH}
        """
    )
    checks = [
        ("market_equity_millions_candidate", "market_equity_millions_expected"),
        ("annual_default_boundary_candidate", "annual_default_boundary_expected"),
        ("quarterly_default_boundary_candidate", "quarterly_default_boundary_expected"),
        ("annual_sigma_v_naive_candidate", "annual_sigma_v_expected"),
        ("quarterly_sigma_v_naive_candidate", "quarterly_sigma_v_expected"),
        ("annual_naive_dtd_candidate", "annual_naive_dtd_expected"),
        ("quarterly_naive_dtd_candidate", "quarterly_naive_dtd_expected"),
    ]
    parts = []
    for stored, expected in checks:
        parts.append(
            f"""
            SELECT
                year_month,
                cusip_id,
                bond_sym_id,
                permno,
                gvkey,
                {qstr(stored)} AS field_name,
                {stored} AS stored_value,
                {expected} AS recomputed_value,
                abs({stored} - {expected}) AS abs_diff,
                greatest(1e-10, 1e-12 * greatest(abs(COALESCE({stored}, 0.0)), abs(COALESCE({expected}, 0.0)), 1.0)) AS tolerance,
                CASE
                    WHEN {stored} IS NULL AND {expected} IS NULL THEN FALSE
                    WHEN {stored} IS NULL OR {expected} IS NULL THEN TRUE
                    ELSE abs({stored} - {expected}) > greatest(1e-10, 1e-12 * greatest(abs({stored}), abs({expected}), 1.0))
                END AS mismatch_flag
            FROM dtd_spotcheck_sample
            """
        )
    write_query_report(
        con,
        output_dir / "preliminary_characteristics_dtd_formula_spotcheck.csv",
        "\nUNION ALL\n".join(parts) + "\nORDER BY year_month, cusip_id, bond_sym_id, field_name",
    )


def write_source_match(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    write_query_report(
        con,
        output_dir / "preliminary_characteristics_source_match_validation.csv",
        """
        SELECT
            year_month,
            source_excess_rows,
            preliminary_rows,
            row_count_match,
            total_return_changed_count,
            simple_rf1m_excess_return_changed_count,
            treasury_tenor_matched_excess_return_changed_count,
            key_mismatch_count AS source_output_key_mismatch_count
        FROM source_match_validation
        ORDER BY year_month
        """,
    )


def write_outlier_sample(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    write_query_report(
        con,
        output_dir / "preliminary_characteristics_outlier_sample.csv",
        """
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            permno,
            gvkey,
            total_return_candidate,
            simple_rf1m_excess_return_candidate,
            treasury_tenor_matched_excess_return_candidate,
            daily_equity_volatility_252d_candidate,
            market_beta_252d_candidate,
            vix_beta_252d_candidate,
            annual_naive_dtd_candidate,
            quarterly_naive_dtd_candidate,
            annual_datadate_used,
            quarterly_datadate_used,
            begin_grade,
            end_grade,
            begin_ind_144a,
            end_ind_144a,
            remaining_maturity_years,
            bond_crsp_link_available_flag,
            ccm_link_available_flag,
            annual_compustat_available_flag,
            quarterly_compustat_available_flag,
            daily_equity_features_available_flag,
            annual_duplicate_candidate_flag,
            quarterly_duplicate_candidate_flag,
            total_return_extreme_flag,
            simple_rf1m_excess_return_extreme_flag,
            treasury_tenor_matched_excess_return_extreme_flag,
            unresolved_bond_crsp_multiple_flag,
            unresolved_ccm_multiple_flag
        FROM prelim_layer
        WHERE NOT COALESCE(daily_equity_features_available_flag, FALSE)
           OR NOT COALESCE(annual_naive_dtd_available_flag, FALSE)
           OR NOT COALESCE(quarterly_naive_dtd_available_flag, FALSE)
           OR NOT COALESCE(annual_compustat_available_flag, FALSE)
           OR NOT COALESCE(quarterly_compustat_available_flag, FALSE)
           OR unresolved_bond_crsp_multiple_flag
           OR unresolved_ccm_multiple_flag
           OR annual_duplicate_candidate_flag
           OR quarterly_duplicate_candidate_flag
           OR total_return_extreme_flag
           OR simple_rf1m_excess_return_extreme_flag
           OR treasury_tenor_matched_excess_return_extreme_flag
           OR abs(COALESCE(market_beta_252d_candidate, 0)) > 3
           OR abs(COALESCE(vix_beta_252d_candidate, 0)) > 2
           OR abs(COALESCE(annual_naive_dtd_candidate, 0)) > 10
           OR COALESCE(annual_default_boundary_candidate, 1) <= 0
           OR COALESCE(quarterly_default_boundary_candidate, 1) <= 0
           OR COALESCE(annual_book_equity_candidate, 1) <= 0
           OR COALESCE(annual_leverage_candidate, 0) > 1
        ORDER BY year_month, cusip_id, bond_sym_id
        LIMIT 1000
        """,
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    con = connect(args)
    targets = month_targets()
    manifest_rows = read_csv_rows(args.manifest)
    manifest_keys = {
        (to_int(row.get("year")), to_int(row.get("month")), str(row.get("policy_variant", "")))
        for row in manifest_rows
    }
    duplicate_manifest_keys = len(manifest_rows) - len(manifest_keys)
    schema_rows, prelim_paths, excess_paths, daily_paths = validate_periods(con, args, targets)

    if prelim_paths:
        create_layers(con, prelim_paths, excess_paths, daily_paths, args)
        create_formula_and_match_tables(con)
        period_rows = build_period_report(con, schema_rows)
        write_distribution(con, args.output_dir)
        write_totals(con, args.output_dir)
        write_waterfall(con, args.output_dir)
        write_spotcheck(con, args.output_dir)
        write_source_match(con, args.output_dir)
        write_outlier_sample(con, args.output_dir)
    else:
        period_rows = schema_rows

    write_dict_report(
        args.output_dir / "preliminary_characteristics_period_validation.csv",
        period_rows,
        PERIOD_COLUMNS,
    )
    total_output_rows = sum(to_int(row.get("output_rows")) for row in period_rows)
    source_excess_rows = sum(to_int(row.get("source_excess_rows")) for row in period_rows)
    duplicate_output_keys = sum(to_int(row.get("duplicate_output_keys")) for row in period_rows)
    output_files_readable = sum(1 for row in period_rows if row.get("output_file_readable"))
    return_changed = sum(to_int(row.get("total_return_changed_count")) for row in period_rows)
    simple_changed = sum(to_int(row.get("simple_rf1m_excess_return_changed_count")) for row in period_rows)
    treasury_changed = sum(to_int(row.get("treasury_tenor_matched_excess_return_changed_count")) for row in period_rows)
    dtd_mismatches = sum(to_int(row.get("dtd_formula_mismatch_count")) for row in period_rows)
    future_leakage = sum(to_int(row.get("future_leakage_count")) for row in period_rows)
    required_missing = sum(to_int(row.get("required_column_missing_count")) for row in period_rows)
    scaled_present = any(str(row.get("accidental_scaled_return_column_present", "")).lower() == "true" for row in period_rows)
    final_present = any(str(row.get("accidental_final_return_column_present", "")).lower() == "true" for row in period_rows)
    cap_present = any(str(row.get("cap_or_winsor_column_present", "")).lower() == "true" for row in period_rows)
    rows_match_source = total_output_rows == source_excess_rows
    validation_pass = (
        len(manifest_rows) == EXPECTED_MONTHS
        and len(manifest_keys) == EXPECTED_MONTHS
        and duplicate_manifest_keys == 0
        and output_files_readable == EXPECTED_MONTHS
        and total_output_rows == EXPECTED_TOTAL_ROWS
        and rows_match_source
        and duplicate_output_keys == 0
        and return_changed == 0
        and simple_changed == 0
        and treasury_changed == 0
        and dtd_mismatches == 0
        and future_leakage == 0
        and required_missing == 0
        and not scaled_present
        and not final_present
        and not cap_present
    )
    write_dict_report(
        args.output_dir / "preliminary_characteristics_manifest_validation.csv",
        [{
            "manifest_rows": len(manifest_rows),
            "unique_year_month_policy_variant_keys": len(manifest_keys),
            "duplicate_manifest_keys": duplicate_manifest_keys,
            "expected_months": EXPECTED_MONTHS,
            "output_files_readable": output_files_readable,
            "total_output_rows": total_output_rows,
            "source_excess_rows": source_excess_rows,
            "rows_match_source_excess": rows_match_source,
            "duplicate_output_keys": duplicate_output_keys,
            "validation_pass": validation_pass,
        }],
        [
            "manifest_rows",
            "unique_year_month_policy_variant_keys",
            "duplicate_manifest_keys",
            "expected_months",
            "output_files_readable",
            "total_output_rows",
            "source_excess_rows",
            "rows_match_source_excess",
            "duplicate_output_keys",
            "validation_pass",
        ],
    )
    totals = {}
    if prelim_paths:
        totals = fetch_one(
            con,
            f"SELECT * FROM read_csv_auto({qstr(args.output_dir / 'preliminary_characteristics_totals.csv')})",
        )
    closest = {"sample_step": "", "n_rows": 0}
    waterfall_path = args.output_dir / "preliminary_characteristics_sample_waterfall.csv"
    if waterfall_path.exists():
        waterfall_rows = read_csv_rows(waterfall_path)
        if waterfall_rows:
            closest = min(
                waterfall_rows,
                key=lambda row: abs(to_int(row.get("n_rows")) - PAPER_ROWS),
            )
    summary = f"""Preliminary Characteristics Candidates Validation Summary

Validation status: {'PASS' if validation_pass else 'FAIL'}
Manifest rows: {len(manifest_rows):,}
Output files readable: {output_files_readable:,}
Total output rows: {total_output_rows:,}
Duplicate output keys: {duplicate_output_keys:,}
Source excess rows: {source_excess_rows:,}
Rows match source excess: {rows_match_source}

Return-field integrity:
- total_return_candidate changed: {return_changed:,}
- simple_rf1m_excess_return_candidate changed: {simple_changed:,}
- treasury_tenor_matched_excess_return_candidate changed: {treasury_changed:,}

Feature availability totals:
- Bond CRSP linked: {to_int(totals.get('n_bond_crsp_link_available')):,}
- CRSP monthly available: {to_int(totals.get('n_crsp_monthly_available')):,}
- CCM/GVKEY linked: {to_int(totals.get('n_ccm_link_available')):,}
- annual Compustat available: {to_int(totals.get('n_annual_compustat_available')):,}
- quarterly Compustat available: {to_int(totals.get('n_quarterly_compustat_available')):,}
- daily equity features available: {to_int(totals.get('n_daily_equity_features_available')):,}
- annual naive DTD available: {to_int(totals.get('n_annual_naive_dtd_available')):,}
- quarterly naive DTD available: {to_int(totals.get('n_quarterly_naive_dtd_available')):,}
- all extended preliminary characteristics available: {to_int(totals.get('n_all_extended_preliminary_characteristics_available')):,}

Checks:
- DTD formula mismatches: {dtd_mismatches:,}
- future-leakage rows: {future_leakage:,}
- required columns missing: {required_missing:,}
- accidental scaled_return column present: {scaled_present}
- accidental final_return column present: {final_present}
- cap/winsor column present: {cap_present}

Sample waterfall closest to paper anchor:
- step: {closest.get('sample_step', '')}
- rows: {to_int(closest.get('n_rows')):,}
- difference vs 144,933 rows: {to_int(closest.get('difference_vs_paper_144933_rows')):,}
- difference vs 4,380 bonds: {to_int(closest.get('difference_vs_paper_4380_bonds')):,}

Recommendation:
- If validation status is PASS, this candidate layer is ready for a subsequent final-sample design audit.
- No final panel, production row drops, scaled returns, caps, winsorization, final filters, return-candidate modifications, or full Merton solver were created.
"""
    write_text(args.output_dir / "preliminary_characteristics_validation_summary.txt", summary)
    print("Preliminary-characteristics validation complete.")
    print(f"Validation status: {'PASS' if validation_pass else 'FAIL'}")
    print(f"Manifest rows: {len(manifest_rows):,}")
    print(f"Output files readable: {output_files_readable:,}")
    print(f"Total rows: {total_output_rows:,}")
    print(f"Duplicate output keys: {duplicate_output_keys:,}")
    print(f"DTD formula mismatches: {dtd_mismatches:,}")
    print(f"Future-leakage rows: {future_leakage:,}")
    print(f"Output folder: {args.output_dir}")


if __name__ == "__main__":
    main()
