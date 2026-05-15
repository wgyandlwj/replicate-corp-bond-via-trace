#!/usr/bin/env python3
"""Construct one monthly PERMNO-level daily-equity feature candidate panel.

This script creates a reusable input/characteristic candidate layer with one
row per uploaded linked PERMNO for one year-month. It uses validated CRSP Daily
Stock, validated CRSP daily market index returns, and validated Cboe VIX
changes. It does not link to TRACE, create a final panel, drop production rows,
construct scaled returns, cap/winsorize, apply final filters, or construct
distance-to-default variables.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


STAT_COLUMNS = [
    "n_permno_universe",
    "n_rows",
    "n_daily_stock_available",
    "n_daily_market_equity_available",
    "n_volatility_21d_available",
    "n_volatility_63d_available",
    "n_volatility_126d_available",
    "n_volatility_252d_available",
    "n_momentum_12_2_available",
    "n_beta_63d_available",
    "n_beta_126d_available",
    "n_beta_252d_available",
    "n_idiosyncratic_volatility_252d_available",
    "n_vix_beta_63d_available",
    "n_vix_beta_126d_available",
    "n_vix_beta_252d_available",
    "n_twofactor_vix_beta_252d_available",
    "n_insufficient_daily_stock_history",
    "n_insufficient_market_index_history",
    "n_insufficient_vix_history",
    "n_insufficient_daily_stock_history_for_vix_beta",
    "n_duplicate_permno_month_keys",
    "n_duplicate_daily_source_cases",
]


@dataclass(frozen=True)
class Target:
    year: int
    month: int

    @property
    def year_month(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"

    @property
    def year_month_file(self) -> str:
        return f"{self.year:04d}_{self.month:02d}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Construct one monthly PERMNO-level daily-equity feature panel."
    )
    parser.add_argument("--year", type=int)
    parser.add_argument("--month", type=int)
    parser.add_argument("--target-year", type=int)
    parser.add_argument("--target-month", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--daily-stock",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/"
            "crsp_daily_stock_validated.parquet"
        ),
    )
    parser.add_argument(
        "--market-index",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_index/"
            "crsp_daily_market_index_validated.parquet"
        ),
    )
    parser.add_argument(
        "--vix-input",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/cboe/"
            "cboe_vix_validated.parquet"
        ),
    )
    parser.add_argument(
        "--permno-universe",
        type=Path,
        default=Path("data/inputs/crsp_stock/crsp_monthly_stock_permno_upload.txt"),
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
        "--output-root",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/monthly_daily_equity_features"
        ),
    )
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_monthly_daily_equity_features_duckdb"),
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
        return Target(args.target_year, args.target_month)
    if args.year is None or args.month is None:
        raise ValueError("Supply --year/--month or --target-year/--target-month")
    validate_month(args.year, args.month)
    return Target(args.year, args.month)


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


def output_path(root: Path, target: Target) -> Path:
    return (
        root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"crsp_monthly_daily_equity_features_{target.year_month_file}.parquet"
    )


def temp_output_path(path: Path) -> Path:
    return path.with_name(path.stem + ".tmp.parquet")


def duplicate_resolution_path(root: Path) -> Path:
    return root / "monthly_daily_equity_feature_duplicate_resolution.csv"


def connect(
    memory_limit: str = "12GB",
    temp_dir: Path = Path("/tmp/trace_phase2_monthly_daily_equity_features_duckdb"),
) -> duckdb.DuckDBPyConnection:
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = {qstr(memory_limit)}")
    con.execute(f"SET temp_directory = {qstr(temp_dir)}")
    con.execute("SET preserve_insertion_order = false")
    return con


def read_permno_universe(path: Path) -> list[int]:
    if not path.exists():
        raise FileNotFoundError(f"PERMNO universe file not found: {path}")
    permnos: set[int] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                value = int(text)
            except ValueError as exc:
                raise ValueError(f"Bad PERMNO on line {line_number}: {text}") from exc
            permnos.add(value)
    if not permnos:
        raise ValueError(f"No PERMNOs found in {path}")
    return sorted(permnos)


def load_permno_universe(con: duckdb.DuckDBPyConnection, permnos: list[int]) -> None:
    con.execute("CREATE OR REPLACE TEMP TABLE permno_universe(permno BIGINT)")
    con.executemany("INSERT INTO permno_universe VALUES (?)", [(permno,) for permno in permnos])


def ensure_inputs(args: argparse.Namespace) -> None:
    for path in [
        args.daily_stock,
        args.market_index,
        args.vix_input,
        args.permno_universe,
        args.crsp_monthly_stock,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")


def create_feature_tables(
    con: duckdb.DuckDBPyConnection,
    args: argparse.Namespace,
    target: Target,
    permnos: list[int],
) -> None:
    load_permno_universe(con, permnos)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE base_universe AS
        SELECT
            permno,
            {qstr(target.year_month)} AS year_month,
            CAST(strptime({qstr(target.year_month)} || '-01', '%Y-%m-%d') AS DATE) AS month_start,
            CAST(date_trunc('month', strptime({qstr(target.year_month)} || '-01', '%Y-%m-%d')) + INTERVAL 1 MONTH - INTERVAL 1 DAY AS DATE) AS month_end,
            CAST(date_trunc('month', strptime({qstr(target.year_month)} || '-01', '%Y-%m-%d')) - INTERVAL 1 DAY AS DATE) AS asof_date
        FROM permno_universe
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE daily_source AS
        SELECT d.*
        FROM read_parquet({qstr(args.daily_stock)}) d
        WHERE d.permno IN (SELECT permno FROM permno_universe)
          AND d.date BETWEEN (
                SELECT asof_date - INTERVAL 430 DAY FROM base_universe LIMIT 1
          )
          AND (
                SELECT asof_date FROM base_universe LIMIT 1
          )
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE market_source AS
        SELECT
            date,
            year_month,
            vwretd,
            vwretx,
            ewretd,
            ewretx,
            sprtrn
        FROM read_parquet({qstr(args.market_index)})
        WHERE date BETWEEN (
                SELECT asof_date - INTERVAL 430 DAY FROM base_universe LIMIT 1
          )
          AND (
                SELECT asof_date FROM base_universe LIMIT 1
          )
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE vix_source AS
        SELECT
            CAST(date AS DATE) AS date,
            TRY_CAST(vix_log_change AS DOUBLE) AS vix_log_change
        FROM read_parquet({qstr(args.vix_input)})
        WHERE CAST(date AS DATE) BETWEEN (
                SELECT asof_date - INTERVAL 430 DAY FROM base_universe LIMIT 1
          )
          AND (
                SELECT asof_date FROM base_universe LIMIT 1
          )
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE monthly_stock_raw AS
        SELECT
            TRY_CAST(permno AS BIGINT) AS permno,
            TRY_CAST(permco AS BIGINT) AS monthly_permco,
            year_month,
            TRY_CAST(ret AS DOUBLE) AS crsp_monthly_return,
            TRY_CAST(prc AS DOUBLE) AS crsp_monthly_price,
            TRY_CAST(shrout AS DOUBLE) AS crsp_monthly_shares_outstanding,
            TRY_CAST(market_equity_raw_prc_shrout AS DOUBLE) AS crsp_monthly_market_equity
        FROM read_csv_auto({qstr(args.crsp_monthly_stock)}, all_varchar=true)
        WHERE year_month = {qstr(target.year_month)}
          AND TRY_CAST(permno AS BIGINT) IS NOT NULL
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE monthly_stock_duplicate_groups AS
        SELECT
            permno,
            year_month,
            COUNT(*) AS n_source_rows
        FROM monthly_stock_raw
        GROUP BY permno, year_month
        HAVING COUNT(*) > 1
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE monthly_stock AS
        WITH ranked AS (
            SELECT
                r.*,
                COALESCE(g.n_source_rows, 1) AS monthly_stock_source_rows,
                row_number() OVER (
                    PARTITION BY r.permno, r.year_month
                    ORDER BY
                        r.crsp_monthly_market_equity IS NOT NULL DESC,
                        r.crsp_monthly_return IS NOT NULL DESC,
                        r.crsp_monthly_price IS NOT NULL DESC,
                        r.crsp_monthly_shares_outstanding IS NOT NULL DESC,
                        r.monthly_permco IS NOT NULL DESC,
                        r.monthly_permco,
                        r.crsp_monthly_market_equity DESC NULLS LAST
                ) AS rn
            FROM monthly_stock_raw r
            LEFT JOIN monthly_stock_duplicate_groups g USING (permno, year_month)
        )
        SELECT * EXCLUDE (rn)
        FROM ranked
        WHERE rn = 1
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE daily_duplicate_groups AS
        SELECT
            permno,
            date,
            COUNT(*) AS n_source_rows,
            COUNT(ret) AS n_parseable_return_rows,
            COUNT(market_equity_raw_prc_shrout) AS n_market_equity_rows
        FROM daily_source
        GROUP BY permno, date
        HAVING COUNT(*) > 1
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE daily_dedup AS
        WITH ranked AS (
            SELECT
                d.*,
                COALESCE(g.n_source_rows, 1) AS n_source_rows,
                COALESCE(g.n_parseable_return_rows, CASE WHEN d.ret IS NOT NULL THEN 1 ELSE 0 END) AS n_parseable_return_rows,
                COALESCE(g.n_market_equity_rows, CASE WHEN d.market_equity_raw_prc_shrout IS NOT NULL THEN 1 ELSE 0 END) AS n_market_equity_rows,
                COALESCE(g.n_source_rows, 1) > 1 AS duplicate_daily_source_row_flag,
                row_number() OVER (
                    PARTITION BY d.permno, d.date
                    ORDER BY
                        d.ret IS NOT NULL DESC,
                        d.market_equity_raw_prc_shrout IS NOT NULL DESC,
                        d.prc IS NOT NULL DESC,
                        d.shrout IS NOT NULL DESC,
                        d.source_file,
                        d.cusip,
                        d.ticker
                ) AS rn
            FROM daily_source d
            LEFT JOIN daily_duplicate_groups g USING (permno, date)
        )
        SELECT *
        FROM ranked
        WHERE rn = 1
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE latest_daily AS
        WITH ranked AS (
            SELECT
                b.permno,
                d.permco,
                d.date AS latest_daily_date_used,
                d.prc AS daily_price_asof,
                d.shrout AS daily_shares_asof,
                d.market_equity_raw_prc_shrout AS daily_market_equity_asof_candidate,
                row_number() OVER (
                    PARTITION BY b.permno
                    ORDER BY d.date DESC
                ) AS rn
            FROM base_universe b
            LEFT JOIN daily_dedup d
                ON b.permno = d.permno
                AND d.date <= b.asof_date
        )
        SELECT *
        FROM ranked
        WHERE rn = 1
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE previous_window_ranked AS
        SELECT
            b.permno,
            b.asof_date,
            d.date,
            d.ret,
            d.duplicate_daily_source_row_flag,
            m.vwretd,
            m.vwretx,
            m.ewretd,
            m.ewretx,
            v.vix_log_change,
            row_number() OVER (
                PARTITION BY b.permno
                ORDER BY d.date DESC
            ) AS trading_day_rank
        FROM base_universe b
        LEFT JOIN daily_dedup d
            ON b.permno = d.permno
            AND d.date <= b.asof_date
            AND d.date >= b.asof_date - INTERVAL 430 DAY
        LEFT JOIN market_source m
            ON d.date = m.date
        LEFT JOIN vix_source v
            ON d.date = v.date
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE momentum_window AS
        SELECT
            b.permno,
            b.asof_date,
            d.date,
            d.ret
        FROM base_universe b
        LEFT JOIN daily_dedup d
            ON b.permno = d.permno
            AND d.date >= b.asof_date - INTERVAL 12 MONTH
            AND d.date <= b.asof_date - INTERVAL 2 MONTH
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE return_features AS
        SELECT
            permno,
            COUNT(ret) FILTER (WHERE trading_day_rank <= 21) AS daily_equity_return_count_21d,
            COUNT(ret) FILTER (WHERE trading_day_rank <= 63) AS daily_equity_return_count_63d,
            COUNT(ret) FILTER (WHERE trading_day_rank <= 126) AS daily_equity_return_count_126d,
            COUNT(ret) FILTER (WHERE trading_day_rank <= 252) AS daily_equity_return_count_252d,
            stddev_samp(ret) FILTER (WHERE trading_day_rank <= 21) AS daily_equity_volatility_21d_candidate,
            stddev_samp(ret) FILTER (WHERE trading_day_rank <= 63) AS daily_equity_volatility_63d_candidate,
            stddev_samp(ret) FILTER (WHERE trading_day_rank <= 126) AS daily_equity_volatility_126d_candidate,
            stddev_samp(ret) FILTER (WHERE trading_day_rank <= 252) AS daily_equity_volatility_252d_candidate,
            CASE
                WHEN COUNT(ret) FILTER (WHERE trading_day_rank <= 21) > 0
                 AND MIN(ret) FILTER (WHERE trading_day_rank <= 21) <= -1 THEN -1
                WHEN COUNT(ret) FILTER (WHERE trading_day_rank <= 21) > 0
                THEN exp(SUM(ln(1 + ret)) FILTER (WHERE trading_day_rank <= 21 AND ret > -1)) - 1
                ELSE NULL
            END AS daily_equity_cumret_21d_candidate,
            CASE
                WHEN COUNT(ret) FILTER (WHERE trading_day_rank <= 63) > 0
                 AND MIN(ret) FILTER (WHERE trading_day_rank <= 63) <= -1 THEN -1
                WHEN COUNT(ret) FILTER (WHERE trading_day_rank <= 63) > 0
                THEN exp(SUM(ln(1 + ret)) FILTER (WHERE trading_day_rank <= 63 AND ret > -1)) - 1
                ELSE NULL
            END AS daily_equity_cumret_63d_candidate,
            CASE
                WHEN COUNT(ret) FILTER (WHERE trading_day_rank <= 126) > 0
                 AND MIN(ret) FILTER (WHERE trading_day_rank <= 126) <= -1 THEN -1
                WHEN COUNT(ret) FILTER (WHERE trading_day_rank <= 126) > 0
                THEN exp(SUM(ln(1 + ret)) FILTER (WHERE trading_day_rank <= 126 AND ret > -1)) - 1
                ELSE NULL
            END AS daily_equity_cumret_126d_candidate,
            CASE
                WHEN COUNT(ret) FILTER (WHERE trading_day_rank <= 252) > 0
                 AND MIN(ret) FILTER (WHERE trading_day_rank <= 252) <= -1 THEN -1
                WHEN COUNT(ret) FILTER (WHERE trading_day_rank <= 252) > 0
                THEN exp(SUM(ln(1 + ret)) FILTER (WHERE trading_day_rank <= 252 AND ret > -1)) - 1
                ELSE NULL
            END AS daily_equity_cumret_252d_candidate,
            SUM(CASE WHEN duplicate_daily_source_row_flag AND trading_day_rank <= 252 THEN 1 ELSE 0 END) AS duplicate_daily_source_case_count_252
        FROM previous_window_ranked
        GROUP BY permno
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE momentum_features AS
        SELECT
            permno,
            COUNT(ret) AS daily_equity_return_count_12_2,
            CASE
                WHEN COUNT(ret) >= 180 AND MIN(ret) <= -1 THEN -1
                WHEN COUNT(ret) >= 180 THEN exp(SUM(ln(1 + ret)) FILTER (WHERE ret > -1)) - 1
                ELSE NULL
            END AS daily_equity_momentum_12_2_candidate
        FROM momentum_window
        GROUP BY permno
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE market_asof_counts AS
        SELECT
            b.permno,
            COUNT(m.vwretd) FILTER (
                WHERE m.date <= b.asof_date
                  AND m.date >= b.asof_date - INTERVAL 430 DAY
            ) AS market_index_obs_count_252
        FROM base_universe b
        LEFT JOIN market_source m
            ON m.date <= b.asof_date
            AND m.date >= b.asof_date - INTERVAL 430 DAY
        GROUP BY b.permno
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE beta_obs_counts AS
        SELECT
            permno,
            COUNT(*) FILTER (
                WHERE trading_day_rank <= 63
                  AND ret IS NOT NULL
                  AND vwretd IS NOT NULL
            ) AS beta_obs_count_63d,
            COUNT(*) FILTER (
                WHERE trading_day_rank <= 126
                  AND ret IS NOT NULL
                  AND vwretd IS NOT NULL
            ) AS beta_obs_count_126d,
            COUNT(*) FILTER (
                WHERE trading_day_rank <= 252
                  AND ret IS NOT NULL
                  AND vwretd IS NOT NULL
            ) AS beta_obs_count_252d
        FROM previous_window_ranked
        GROUP BY permno
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE vw_windowed_pairs AS
        SELECT permno, 63 AS window_days, 40 AS min_obs, ret AS stock_daily_return, vwretd
        FROM previous_window_ranked
        WHERE trading_day_rank <= 63 AND ret IS NOT NULL AND vwretd IS NOT NULL
        UNION ALL
        SELECT permno, 126 AS window_days, 80 AS min_obs, ret AS stock_daily_return, vwretd
        FROM previous_window_ranked
        WHERE trading_day_rank <= 126 AND ret IS NOT NULL AND vwretd IS NOT NULL
        UNION ALL
        SELECT permno, 252 AS window_days, 180 AS min_obs, ret AS stock_daily_return, vwretd
        FROM previous_window_ranked
        WHERE trading_day_rank <= 252 AND ret IS NOT NULL AND vwretd IS NOT NULL
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE vw_beta_raw AS
        SELECT
            permno,
            window_days,
            COUNT(*) AS n_obs,
            regr_slope(stock_daily_return, vwretd) AS beta,
            regr_intercept(stock_daily_return, vwretd) AS alpha,
            power(corr(stock_daily_return, vwretd), 2) AS r2
        FROM vw_windowed_pairs
        GROUP BY permno, window_days, min_obs
        HAVING COUNT(*) >= min_obs
           AND var_samp(vwretd) > 0
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE vw_residual_vol AS
        SELECT
            p.permno,
            p.window_days,
            stddev_samp(p.stock_daily_return - b.alpha - b.beta * p.vwretd) AS idiosyncratic_volatility
        FROM vw_windowed_pairs p
        JOIN vw_beta_raw b
            ON p.permno = b.permno
            AND p.window_days = b.window_days
        GROUP BY p.permno, p.window_days
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE ew_windowed_pairs AS
        SELECT
            permno,
            ret AS stock_daily_return,
            ewretd
        FROM previous_window_ranked
        WHERE trading_day_rank <= 252
          AND ret IS NOT NULL
          AND ewretd IS NOT NULL
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE ew_beta_raw AS
        SELECT
            permno,
            COUNT(*) AS n_obs,
            regr_slope(stock_daily_return, ewretd) AS ew_beta,
            regr_intercept(stock_daily_return, ewretd) AS ew_alpha,
            power(corr(stock_daily_return, ewretd), 2) AS ew_r2
        FROM ew_windowed_pairs
        GROUP BY permno
        HAVING COUNT(*) >= 180
           AND var_samp(ewretd) > 0
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE ew_residual_vol AS
        SELECT
            p.permno,
            stddev_samp(p.stock_daily_return - b.ew_alpha - b.ew_beta * p.ewretd) AS ew_idiosyncratic_volatility
        FROM ew_windowed_pairs p
        JOIN ew_beta_raw b USING (permno)
        GROUP BY p.permno
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE beta_features AS
        SELECT
            o.permno,
            o.beta_obs_count_63d,
            o.beta_obs_count_126d,
            o.beta_obs_count_252d,
            COALESCE(m.market_index_obs_count_252, 0) AS market_index_obs_count_252,
            MAX(CASE WHEN b.window_days = 63 THEN b.beta END) AS market_beta_63d_candidate,
            MAX(CASE WHEN b.window_days = 126 THEN b.beta END) AS market_beta_126d_candidate,
            MAX(CASE WHEN b.window_days = 252 THEN b.beta END) AS market_beta_252d_candidate,
            MAX(CASE WHEN b.window_days = 63 THEN b.alpha END) AS market_alpha_63d_candidate,
            MAX(CASE WHEN b.window_days = 126 THEN b.alpha END) AS market_alpha_126d_candidate,
            MAX(CASE WHEN b.window_days = 252 THEN b.alpha END) AS market_alpha_252d_candidate,
            MAX(CASE WHEN b.window_days = 63 THEN b.r2 END) AS market_r2_63d_candidate,
            MAX(CASE WHEN b.window_days = 126 THEN b.r2 END) AS market_r2_126d_candidate,
            MAX(CASE WHEN b.window_days = 252 THEN b.r2 END) AS market_r2_252d_candidate,
            MAX(CASE WHEN r.window_days = 63 THEN r.idiosyncratic_volatility END) AS idiosyncratic_volatility_63d_candidate,
            MAX(CASE WHEN r.window_days = 126 THEN r.idiosyncratic_volatility END) AS idiosyncratic_volatility_126d_candidate,
            MAX(CASE WHEN r.window_days = 252 THEN r.idiosyncratic_volatility END) AS idiosyncratic_volatility_252d_candidate,
            eb.ew_beta AS ew_market_beta_252d_candidate,
            eb.ew_r2 AS ew_market_r2_252d_candidate,
            er.ew_idiosyncratic_volatility AS ew_idiosyncratic_volatility_252d_candidate
        FROM beta_obs_counts o
        LEFT JOIN market_asof_counts m USING (permno)
        LEFT JOIN vw_beta_raw b USING (permno)
        LEFT JOIN vw_residual_vol r
            ON o.permno = r.permno
            AND b.window_days = r.window_days
        LEFT JOIN ew_beta_raw eb USING (permno)
        LEFT JOIN ew_residual_vol er USING (permno)
        GROUP BY
            o.permno,
            o.beta_obs_count_63d,
            o.beta_obs_count_126d,
            o.beta_obs_count_252d,
            m.market_index_obs_count_252,
            eb.ew_beta,
            eb.ew_r2,
            er.ew_idiosyncratic_volatility
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE vix_obs_counts AS
        SELECT
            permno,
            COUNT(*) FILTER (
                WHERE trading_day_rank <= 63
                  AND ret IS NOT NULL
                  AND vix_log_change IS NOT NULL
            ) AS vix_beta_obs_count_63d,
            COUNT(*) FILTER (
                WHERE trading_day_rank <= 126
                  AND ret IS NOT NULL
                  AND vix_log_change IS NOT NULL
            ) AS vix_beta_obs_count_126d,
            COUNT(*) FILTER (
                WHERE trading_day_rank <= 252
                  AND ret IS NOT NULL
                  AND vix_log_change IS NOT NULL
            ) AS vix_beta_obs_count_252d
        FROM previous_window_ranked
        GROUP BY permno
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE vix_windowed_pairs AS
        SELECT permno, 63 AS window_days, 40 AS min_obs, ret AS stock_daily_return, vix_log_change
        FROM previous_window_ranked
        WHERE trading_day_rank <= 63 AND ret IS NOT NULL AND vix_log_change IS NOT NULL
        UNION ALL
        SELECT permno, 126 AS window_days, 80 AS min_obs, ret AS stock_daily_return, vix_log_change
        FROM previous_window_ranked
        WHERE trading_day_rank <= 126 AND ret IS NOT NULL AND vix_log_change IS NOT NULL
        UNION ALL
        SELECT permno, 252 AS window_days, 180 AS min_obs, ret AS stock_daily_return, vix_log_change
        FROM previous_window_ranked
        WHERE trading_day_rank <= 252 AND ret IS NOT NULL AND vix_log_change IS NOT NULL
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE onefactor_vix_beta_raw AS
        SELECT
            permno,
            window_days,
            COUNT(*) AS n_obs,
            regr_slope(stock_daily_return, vix_log_change) AS beta_vix,
            regr_intercept(stock_daily_return, vix_log_change) AS alpha_vix,
            power(corr(stock_daily_return, vix_log_change), 2) AS r2_vix
        FROM vix_windowed_pairs
        GROUP BY permno, window_days, min_obs
        HAVING COUNT(*) >= min_obs
           AND var_samp(vix_log_change) > 0
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE twofactor_agg AS
        SELECT
            permno,
            COUNT(*) AS n,
            SUM(ret) AS sy,
            SUM(vwretd) AS sx,
            SUM(vix_log_change) AS sz,
            SUM(ret * ret) AS syy,
            SUM(vwretd * vwretd) AS sxx,
            SUM(vix_log_change * vix_log_change) AS szz,
            SUM(vwretd * vix_log_change) AS sxz,
            SUM(vwretd * ret) AS sxy,
            SUM(vix_log_change * ret) AS szy
        FROM previous_window_ranked
        WHERE trading_day_rank <= 252
          AND ret IS NOT NULL
          AND vwretd IS NOT NULL
          AND vix_log_change IS NOT NULL
        GROUP BY permno
        HAVING COUNT(*) >= 180
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE twofactor_beta_raw AS
        WITH centered AS (
            SELECT
                *,
                sxx - sx * sx / n AS cxx,
                szz - sz * sz / n AS czz,
                sxz - sx * sz / n AS cxz,
                sxy - sx * sy / n AS cxy,
                szy - sz * sy / n AS czy,
                syy - sy * sy / n AS cyy
            FROM twofactor_agg
        ),
        betas AS (
            SELECT
                *,
                cxx * czz - cxz * cxz AS denom
            FROM centered
            WHERE cxx > 0 AND czz > 0 AND cyy > 0
        )
        SELECT
            permno,
            (cxy * czz - czy * cxz) / denom AS twofactor_market_beta_252d_candidate,
            (czy * cxx - cxy * cxz) / denom AS twofactor_vix_beta_252d_candidate,
            ((cxy * czz - czy * cxz) / denom * cxy
             + (czy * cxx - cxy * cxz) / denom * czy) / cyy AS twofactor_r2_252d_candidate
        FROM betas
        WHERE abs(denom) > 1e-18
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE vix_beta_features AS
        SELECT
            o.permno,
            o.vix_beta_obs_count_63d,
            o.vix_beta_obs_count_126d,
            o.vix_beta_obs_count_252d,
            MAX(CASE WHEN b.window_days = 63 THEN b.beta_vix END) AS vix_beta_63d_candidate,
            MAX(CASE WHEN b.window_days = 126 THEN b.beta_vix END) AS vix_beta_126d_candidate,
            MAX(CASE WHEN b.window_days = 252 THEN b.beta_vix END) AS vix_beta_252d_candidate,
            MAX(CASE WHEN b.window_days = 63 THEN b.alpha_vix END) AS vix_alpha_63d_candidate,
            MAX(CASE WHEN b.window_days = 126 THEN b.alpha_vix END) AS vix_alpha_126d_candidate,
            MAX(CASE WHEN b.window_days = 252 THEN b.alpha_vix END) AS vix_alpha_252d_candidate,
            MAX(CASE WHEN b.window_days = 63 THEN b.r2_vix END) AS vix_r2_63d_candidate,
            MAX(CASE WHEN b.window_days = 126 THEN b.r2_vix END) AS vix_r2_126d_candidate,
            MAX(CASE WHEN b.window_days = 252 THEN b.r2_vix END) AS vix_r2_252d_candidate,
            t.twofactor_market_beta_252d_candidate,
            t.twofactor_vix_beta_252d_candidate,
            t.twofactor_r2_252d_candidate
        FROM vix_obs_counts o
        LEFT JOIN onefactor_vix_beta_raw b USING (permno)
        LEFT JOIN twofactor_beta_raw t USING (permno)
        GROUP BY
            o.permno,
            o.vix_beta_obs_count_63d,
            o.vix_beta_obs_count_126d,
            o.vix_beta_obs_count_252d,
            t.twofactor_market_beta_252d_candidate,
            t.twofactor_vix_beta_252d_candidate,
            t.twofactor_r2_252d_candidate
        """
    )


def create_output_panel(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE output_pre_resolution AS
        SELECT
            b.permno,
            COALESCE(ld.permco, ms.monthly_permco) AS permco,
            b.year_month,
            b.asof_date,
            ld.latest_daily_date_used,
            ld.latest_daily_date_used IS NOT NULL AS daily_stock_available_flag,
            ld.daily_market_equity_asof_candidate IS NOT NULL AS daily_market_equity_available_flag,
            ld.daily_market_equity_asof_candidate,
            ld.daily_price_asof,
            ld.daily_shares_asof,
            rf.daily_equity_return_count_21d,
            rf.daily_equity_return_count_63d,
            rf.daily_equity_return_count_126d,
            rf.daily_equity_return_count_252d,
            mf.daily_equity_return_count_12_2,
            rf.daily_equity_volatility_21d_candidate,
            rf.daily_equity_volatility_63d_candidate,
            rf.daily_equity_volatility_126d_candidate,
            rf.daily_equity_volatility_252d_candidate,
            rf.daily_equity_volatility_21d_candidate * sqrt(252.0) AS daily_equity_volatility_21d_annualized_candidate,
            rf.daily_equity_volatility_63d_candidate * sqrt(252.0) AS daily_equity_volatility_63d_annualized_candidate,
            rf.daily_equity_volatility_126d_candidate * sqrt(252.0) AS daily_equity_volatility_126d_annualized_candidate,
            rf.daily_equity_volatility_252d_candidate * sqrt(252.0) AS daily_equity_volatility_252d_annualized_candidate,
            rf.daily_equity_cumret_21d_candidate,
            rf.daily_equity_cumret_63d_candidate,
            rf.daily_equity_cumret_126d_candidate,
            rf.daily_equity_cumret_252d_candidate,
            mf.daily_equity_momentum_12_2_candidate,
            bf.market_beta_63d_candidate,
            bf.market_beta_126d_candidate,
            bf.market_beta_252d_candidate,
            bf.market_alpha_63d_candidate,
            bf.market_alpha_126d_candidate,
            bf.market_alpha_252d_candidate,
            bf.market_r2_63d_candidate,
            bf.market_r2_126d_candidate,
            bf.market_r2_252d_candidate,
            bf.idiosyncratic_volatility_63d_candidate,
            bf.idiosyncratic_volatility_126d_candidate,
            bf.idiosyncratic_volatility_252d_candidate,
            bf.idiosyncratic_volatility_63d_candidate * sqrt(252.0) AS idiosyncratic_volatility_63d_annualized_candidate,
            bf.idiosyncratic_volatility_126d_candidate * sqrt(252.0) AS idiosyncratic_volatility_126d_annualized_candidate,
            bf.idiosyncratic_volatility_252d_candidate * sqrt(252.0) AS idiosyncratic_volatility_252d_annualized_candidate,
            bf.beta_obs_count_63d,
            bf.beta_obs_count_126d,
            bf.beta_obs_count_252d,
            bf.ew_market_beta_252d_candidate,
            bf.ew_market_r2_252d_candidate,
            bf.ew_idiosyncratic_volatility_252d_candidate,
            vf.vix_beta_63d_candidate,
            vf.vix_beta_126d_candidate,
            vf.vix_beta_252d_candidate,
            vf.vix_alpha_63d_candidate,
            vf.vix_alpha_126d_candidate,
            vf.vix_alpha_252d_candidate,
            vf.vix_r2_63d_candidate,
            vf.vix_r2_126d_candidate,
            vf.vix_r2_252d_candidate,
            vf.vix_beta_obs_count_63d,
            vf.vix_beta_obs_count_126d,
            vf.vix_beta_obs_count_252d,
            vf.twofactor_market_beta_252d_candidate,
            vf.twofactor_vix_beta_252d_candidate,
            vf.twofactor_r2_252d_candidate,
            rf.daily_equity_volatility_21d_candidate IS NOT NULL AS daily_volatility_21d_available_flag,
            rf.daily_equity_volatility_63d_candidate IS NOT NULL AS daily_volatility_63d_available_flag,
            rf.daily_equity_volatility_126d_candidate IS NOT NULL AS daily_volatility_126d_available_flag,
            rf.daily_equity_volatility_252d_candidate IS NOT NULL AS daily_volatility_252d_available_flag,
            mf.daily_equity_momentum_12_2_candidate IS NOT NULL AS daily_momentum_12_2_available_flag,
            bf.market_beta_63d_candidate IS NOT NULL AS market_beta_63d_available_flag,
            bf.market_beta_126d_candidate IS NOT NULL AS market_beta_126d_available_flag,
            bf.market_beta_252d_candidate IS NOT NULL AS market_beta_252d_available_flag,
            bf.idiosyncratic_volatility_252d_candidate IS NOT NULL AS idiosyncratic_volatility_252d_available_flag,
            vf.vix_beta_obs_count_252d >= 180 AS vix_input_available_flag,
            vf.vix_beta_63d_candidate IS NOT NULL AS vix_beta_63d_available_flag,
            vf.vix_beta_126d_candidate IS NOT NULL AS vix_beta_126d_available_flag,
            vf.vix_beta_252d_candidate IS NOT NULL AS vix_beta_252d_available_flag,
            vf.twofactor_vix_beta_252d_candidate IS NOT NULL AS twofactor_vix_beta_252d_available_flag,
            COALESCE(bf.beta_obs_count_252d, 0) < 180 AS insufficient_daily_stock_history_flag,
            COALESCE(bf.market_index_obs_count_252, 0) < 180 AS insufficient_market_index_history_flag,
            COALESCE(vf.vix_beta_obs_count_252d, 0) < 180 AS insufficient_vix_history_flag,
            COALESCE(vf.vix_beta_obs_count_252d, 0) < 180 AS insufficient_daily_stock_history_for_vix_beta_flag,
            COALESCE(rf.duplicate_daily_source_case_count_252, 0) AS duplicate_daily_source_case_count_252,
            COALESCE(rf.duplicate_daily_source_case_count_252, 0) > 0 AS duplicate_daily_source_row_flag,
            ms.permno IS NOT NULL AS crsp_monthly_stock_available_flag,
            ms.crsp_monthly_return,
            ms.crsp_monthly_price,
            ms.crsp_monthly_shares_outstanding,
            ms.crsp_monthly_market_equity
        FROM base_universe b
        LEFT JOIN latest_daily ld USING (permno)
        LEFT JOIN return_features rf USING (permno)
        LEFT JOIN momentum_features mf USING (permno)
        LEFT JOIN beta_features bf USING (permno)
        LEFT JOIN vix_beta_features vf USING (permno)
        LEFT JOIN monthly_stock ms
            ON b.permno = ms.permno
            AND b.year_month = ms.year_month
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE output_ranked AS
        SELECT
            p.*,
            (
                CASE WHEN daily_stock_available_flag THEN 1 ELSE 0 END
                + CASE WHEN daily_market_equity_available_flag THEN 1 ELSE 0 END
                + CASE WHEN daily_volatility_21d_available_flag THEN 1 ELSE 0 END
                + CASE WHEN daily_volatility_63d_available_flag THEN 1 ELSE 0 END
                + CASE WHEN daily_volatility_126d_available_flag THEN 1 ELSE 0 END
                + CASE WHEN daily_volatility_252d_available_flag THEN 1 ELSE 0 END
                + CASE WHEN daily_momentum_12_2_available_flag THEN 1 ELSE 0 END
                + CASE WHEN market_beta_63d_available_flag THEN 1 ELSE 0 END
                + CASE WHEN market_beta_126d_available_flag THEN 1 ELSE 0 END
                + CASE WHEN market_beta_252d_available_flag THEN 1 ELSE 0 END
                + CASE WHEN idiosyncratic_volatility_252d_available_flag THEN 1 ELSE 0 END
                + CASE WHEN vix_beta_63d_available_flag THEN 1 ELSE 0 END
                + CASE WHEN vix_beta_126d_available_flag THEN 1 ELSE 0 END
                + CASE WHEN vix_beta_252d_available_flag THEN 1 ELSE 0 END
                + CASE WHEN twofactor_vix_beta_252d_available_flag THEN 1 ELSE 0 END
                + CASE WHEN crsp_monthly_stock_available_flag THEN 1 ELSE 0 END
            ) AS feature_availability_score,
            COUNT(*) OVER (PARTITION BY permno, year_month) AS n_rows_before_resolution,
            row_number() OVER (
                PARTITION BY permno, year_month
                ORDER BY
                    (
                        CASE WHEN daily_stock_available_flag THEN 1 ELSE 0 END
                        + CASE WHEN daily_market_equity_available_flag THEN 1 ELSE 0 END
                        + CASE WHEN daily_volatility_21d_available_flag THEN 1 ELSE 0 END
                        + CASE WHEN daily_volatility_63d_available_flag THEN 1 ELSE 0 END
                        + CASE WHEN daily_volatility_126d_available_flag THEN 1 ELSE 0 END
                        + CASE WHEN daily_volatility_252d_available_flag THEN 1 ELSE 0 END
                        + CASE WHEN daily_momentum_12_2_available_flag THEN 1 ELSE 0 END
                        + CASE WHEN market_beta_63d_available_flag THEN 1 ELSE 0 END
                        + CASE WHEN market_beta_126d_available_flag THEN 1 ELSE 0 END
                        + CASE WHEN market_beta_252d_available_flag THEN 1 ELSE 0 END
                        + CASE WHEN idiosyncratic_volatility_252d_available_flag THEN 1 ELSE 0 END
                        + CASE WHEN vix_beta_63d_available_flag THEN 1 ELSE 0 END
                        + CASE WHEN vix_beta_126d_available_flag THEN 1 ELSE 0 END
                        + CASE WHEN vix_beta_252d_available_flag THEN 1 ELSE 0 END
                        + CASE WHEN twofactor_vix_beta_252d_available_flag THEN 1 ELSE 0 END
                        + CASE WHEN crsp_monthly_stock_available_flag THEN 1 ELSE 0 END
                    ) DESC,
                    latest_daily_date_used DESC NULLS LAST,
                    permco IS NOT NULL DESC,
                    permco,
                    crsp_monthly_market_equity DESC NULLS LAST
            ) AS output_resolution_rank
        FROM output_pre_resolution p
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE duplicate_resolution_cases AS
        SELECT
            year_month,
            permno,
            MAX(n_rows_before_resolution) AS n_rows_before_resolution,
            'max_feature_availability_then_latest_daily_date_then_deterministic_first' AS selected_rule,
            MIN(feature_availability_score) AS min_feature_availability_score,
            MAX(feature_availability_score) AS max_feature_availability_score,
            MIN(latest_daily_date_used) AS earliest_latest_daily_date_used,
            MAX(latest_daily_date_used) AS selected_latest_daily_date_used,
            trim(
                concat(
                    CASE WHEN COUNT(DISTINCT COALESCE(CAST(permco AS VARCHAR), '__NULL__')) > 1 THEN 'permco;' ELSE '' END,
                    CASE WHEN COUNT(DISTINCT COALESCE(CAST(latest_daily_date_used AS VARCHAR), '__NULL__')) > 1 THEN 'latest_daily_date_used;' ELSE '' END,
                    CASE WHEN COUNT(DISTINCT COALESCE(CAST(crsp_monthly_return AS VARCHAR), '__NULL__')) > 1 THEN 'crsp_monthly_return;' ELSE '' END,
                    CASE WHEN COUNT(DISTINCT COALESCE(CAST(crsp_monthly_market_equity AS VARCHAR), '__NULL__')) > 1 THEN 'crsp_monthly_market_equity;' ELSE '' END,
                    CASE WHEN COUNT(DISTINCT COALESCE(CAST(feature_availability_score AS VARCHAR), '__NULL__')) > 1 THEN 'feature_availability_score;' ELSE '' END
                )
            ) AS fields_that_differed
        FROM output_ranked
        WHERE n_rows_before_resolution > 1
        GROUP BY year_month, permno
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE output_panel AS
        SELECT * EXCLUDE (
            feature_availability_score,
            n_rows_before_resolution,
            output_resolution_rank
        )
        FROM output_ranked
        WHERE output_resolution_rank = 1
        """
    )


def write_output(
    con: duckdb.DuckDBPyConnection,
    out_path: Path,
    overwrite: bool,
) -> None:
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Output exists and --overwrite was not supplied: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = temp_output_path(out_path)
    if tmp_path.exists():
        tmp_path.unlink()
    con.execute(
        f"""
        COPY (
            SELECT *
            FROM output_panel
            ORDER BY permno
        )
        TO {qstr(tmp_path)}
        (FORMAT PARQUET)
        """
    )
    try:
        collect_stats(con, tmp_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    tmp_path.replace(out_path)


def write_duplicate_resolution_report(
    con: duckdb.DuckDBPyConnection,
    root: Path,
    target: Target,
) -> None:
    path = duplicate_resolution_path(root)
    columns = [
        "year",
        "month",
        "year_month",
        "permno",
        "n_rows_before_resolution",
        "selected_rule",
        "min_feature_availability_score",
        "max_feature_availability_score",
        "earliest_latest_daily_date_used",
        "selected_latest_daily_date_used",
        "fields_that_differed",
    ]
    existing: list[dict[str, Any]] = []
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as handle:
            existing = [
                row
                for row in csv.DictReader(handle)
                if str(row.get("year_month", "")) != target.year_month
            ]
    result = con.execute(
        """
        SELECT
            year_month,
            permno,
            n_rows_before_resolution,
            selected_rule,
            min_feature_availability_score,
            max_feature_availability_score,
            earliest_latest_daily_date_used,
            selected_latest_daily_date_used,
            fields_that_differed
        FROM duplicate_resolution_cases
        ORDER BY year_month, permno
        """
    )
    new_rows = []
    names = [item[0] for item in result.description]
    for values in result.fetchall():
        row = dict(zip(names, values))
        row["year"] = target.year
        row["month"] = f"{target.month:02d}"
        new_rows.append(row)
    all_rows = existing + new_rows
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in sorted(all_rows, key=lambda r: (str(r.get("year_month", "")), to_int(r.get("permno")))):
            writer.writerow({column: csv_value(row.get(column, "")) for column in columns})


def collect_stats(con: duckdb.DuckDBPyConnection, out_path: Path) -> dict[str, Any]:
    if not out_path.exists():
        raise FileNotFoundError(f"Missing output file: {out_path}")
    con.execute(f"CREATE OR REPLACE TEMP TABLE output_check AS SELECT * FROM read_parquet({qstr(out_path)})")
    row = con.execute(
        """
        SELECT
            (SELECT COUNT(*) FROM permno_universe) AS n_permno_universe,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT permno) AS n_unique_permno,
            SUM(CASE WHEN daily_stock_available_flag THEN 1 ELSE 0 END) AS n_daily_stock_available,
            SUM(CASE WHEN daily_market_equity_available_flag THEN 1 ELSE 0 END) AS n_daily_market_equity_available,
            SUM(CASE WHEN daily_volatility_21d_available_flag THEN 1 ELSE 0 END) AS n_volatility_21d_available,
            SUM(CASE WHEN daily_volatility_63d_available_flag THEN 1 ELSE 0 END) AS n_volatility_63d_available,
            SUM(CASE WHEN daily_volatility_126d_available_flag THEN 1 ELSE 0 END) AS n_volatility_126d_available,
            SUM(CASE WHEN daily_volatility_252d_available_flag THEN 1 ELSE 0 END) AS n_volatility_252d_available,
            SUM(CASE WHEN daily_momentum_12_2_available_flag THEN 1 ELSE 0 END) AS n_momentum_12_2_available,
            SUM(CASE WHEN market_beta_63d_available_flag THEN 1 ELSE 0 END) AS n_beta_63d_available,
            SUM(CASE WHEN market_beta_126d_available_flag THEN 1 ELSE 0 END) AS n_beta_126d_available,
            SUM(CASE WHEN market_beta_252d_available_flag THEN 1 ELSE 0 END) AS n_beta_252d_available,
            SUM(CASE WHEN idiosyncratic_volatility_252d_available_flag THEN 1 ELSE 0 END) AS n_idiosyncratic_volatility_252d_available,
            SUM(CASE WHEN vix_beta_63d_available_flag THEN 1 ELSE 0 END) AS n_vix_beta_63d_available,
            SUM(CASE WHEN vix_beta_126d_available_flag THEN 1 ELSE 0 END) AS n_vix_beta_126d_available,
            SUM(CASE WHEN vix_beta_252d_available_flag THEN 1 ELSE 0 END) AS n_vix_beta_252d_available,
            SUM(CASE WHEN twofactor_vix_beta_252d_available_flag THEN 1 ELSE 0 END) AS n_twofactor_vix_beta_252d_available,
            SUM(CASE WHEN insufficient_daily_stock_history_flag THEN 1 ELSE 0 END) AS n_insufficient_daily_stock_history,
            SUM(CASE WHEN insufficient_market_index_history_flag THEN 1 ELSE 0 END) AS n_insufficient_market_index_history,
            SUM(CASE WHEN insufficient_vix_history_flag THEN 1 ELSE 0 END) AS n_insufficient_vix_history,
            SUM(CASE WHEN insufficient_daily_stock_history_for_vix_beta_flag THEN 1 ELSE 0 END) AS n_insufficient_daily_stock_history_for_vix_beta,
            COUNT(*) - COUNT(DISTINCT permno || '|' || year_month) AS n_duplicate_permno_month_keys,
            SUM(CASE WHEN duplicate_daily_source_row_flag THEN 1 ELSE 0 END) AS n_duplicate_daily_source_cases
        FROM output_check
        """
    )
    columns = [item[0] for item in row.description]
    stats = dict(zip(columns, row.fetchone()))
    if to_int(stats["n_rows"]) != to_int(stats["n_permno_universe"]):
        raise ValueError(f"Output row count does not match PERMNO universe: {stats}")
    if to_int(stats["n_unique_permno"]) != to_int(stats["n_permno_universe"]):
        raise ValueError(f"Output unique PERMNO count does not match PERMNO universe: {stats}")
    if to_int(stats["n_duplicate_permno_month_keys"]) != 0:
        raise ValueError(f"Duplicate PERMNO-month keys found: {stats}")
    bad_cols = [
        row[0].lower()
        for row in con.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_name = 'output_check'
            """
        ).fetchall()
    ]
    forbidden = [
        col
        for col in bad_cols
        if "scaled_return" in col
        or "final_return" in col
        or "winsor" in col
        or "capped" in col
        or col in {"cap", "cap_flag"}
        or "_cap_" in col
    ]
    if forbidden:
        raise ValueError(f"Forbidden scaled/final/cap/winsor columns found: {forbidden}")
    return {column: stats.get(column, 0) for column in STAT_COLUMNS}


def construct_target(
    con: duckdb.DuckDBPyConnection,
    target: Target,
    args: argparse.Namespace,
) -> dict[str, Any]:
    ensure_inputs(args)
    permnos = read_permno_universe(args.permno_universe)
    create_feature_tables(con, args, target, permnos)
    create_output_panel(con)
    out_path = output_path(args.output_root, target)
    write_duplicate_resolution_report(con, args.output_root, target)
    write_output(con, out_path, args.overwrite)
    return collect_stats(con, out_path)


def main() -> None:
    args = parse_args()
    target = selected_target(args)
    con = connect(args.duckdb_memory_limit, args.duckdb_temp_dir)
    stats = construct_target(con, target, args)
    out_path = output_path(args.output_root, target)
    print("Monthly daily-equity feature construction complete.")
    print(f"Target: {target.year_month}")
    print(f"PERMNO universe: {to_int(stats['n_permno_universe']):,}")
    print(f"Rows: {to_int(stats['n_rows']):,}")
    print(f"252d beta available: {to_int(stats['n_beta_252d_available']):,}")
    print(f"252d VIX beta available: {to_int(stats['n_vix_beta_252d_available']):,}")
    print(f"Duplicate PERMNO-month keys: {to_int(stats['n_duplicate_permno_month_keys']):,}")
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()
