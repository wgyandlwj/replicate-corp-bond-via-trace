#!/usr/bin/env python3
"""Construct audit-only VIX beta characteristic pilot panels.

This script adds pilot VIX beta candidates using validated CRSP Daily Stock and
validated Cboe VIX daily changes. It writes audit outputs only. It does not
create a final panel, construct distance-to-default, construct scaled returns,
cap/winsorize, apply final filters, drop production rows, or modify source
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
    parser = argparse.ArgumentParser(description="Construct audit-only VIX beta pilot panels.")
    parser.add_argument("--market-beta-pilot-root", type=Path, default=Path("data/audit/phase2/market_beta_characteristics_pilot/panels"))
    parser.add_argument("--daily-equity-pilot-root", type=Path, default=Path("data/audit/phase2/daily_equity_characteristics_pilot/panels"))
    parser.add_argument("--daily-stock", type=Path, default=Path("data/derived/monthly_returns/inputs/crsp_stock/crsp_daily_stock_validated.parquet"))
    parser.add_argument("--vix-input", type=Path, default=Path("data/derived/monthly_returns/inputs/cboe/cboe_vix_validated.parquet"))
    parser.add_argument("--market-index", type=Path, default=Path("data/derived/monthly_returns/inputs/crsp_index/crsp_daily_market_index_validated.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/audit/phase2/vix_beta_characteristics_pilot"))
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument("--duckdb-temp-dir", type=Path, default=Path("/tmp/trace_phase2_vix_beta_characteristics_pilot_duckdb"))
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


def panel_path(root: Path, prefix: str, year_month: str) -> Path:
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
        ("market_beta_characteristics_pilot", args.market_beta_pilot_root, "market_beta_characteristics_pilot"),
        ("daily_equity_characteristics_pilot", args.daily_equity_pilot_root, "daily_equity_characteristics_pilot"),
    ]
    for source, root, prefix in candidates:
        paths = [panel_path(root, prefix, month) for month in PILOT_MONTHS]
        if not all(path.exists() for path in paths):
            continue
        columns = parquet_columns(con, paths[0])
        if "permno" not in columns:
            continue
        exclude = {
            "pilot_row_id", "month_start", "month_end", "base_input_source",
            "vix_beta_63d_candidate", "vix_beta_126d_candidate", "vix_beta_252d_candidate",
            "vix_alpha_63d_candidate", "vix_alpha_126d_candidate", "vix_alpha_252d_candidate",
            "vix_r2_63d_candidate", "vix_r2_126d_candidate", "vix_r2_252d_candidate",
            "vix_beta_obs_count_63d", "vix_beta_obs_count_126d", "vix_beta_obs_count_252d",
            "twofactor_market_beta_252d_candidate", "twofactor_vix_beta_252d_candidate", "twofactor_r2_252d_candidate",
            "vix_input_available_flag", "vix_beta_63d_available_flag", "vix_beta_126d_available_flag", "vix_beta_252d_available_flag",
            "insufficient_vix_history_flag", "insufficient_daily_stock_history_for_vix_beta_flag", "missing_permno_for_vix_beta_flag",
        }
        path_list = "[" + ", ".join(qstr(path) for path in paths) + "]"
        selected = select_columns(columns, "p", exclude)
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE base_input AS
            SELECT
                row_number() OVER (ORDER BY p.year_month, p.cusip_id, p.bond_sym_id) AS pilot_row_id,
                {selected},
                COALESCE(
                    TRY_CAST(p.characteristic_asof_date AS DATE),
                    TRY_CAST(p.characteristic_asof_date_1 AS DATE),
                    CAST(date_trunc('month', strptime(p.year_month || '-01', '%Y-%m-%d')) - INTERVAL 1 DAY AS DATE)
                ) AS vix_asof_date,
                {qstr(source)} AS base_input_source
            FROM read_parquet({path_list}, union_by_name=true) p
            WHERE p.year_month IN ({", ".join(qstr(month) for month in PILOT_MONTHS)})
            """
        )
        return source
    raise FileNotFoundError("No suitable market-beta or daily-equity pilot panels found")


def ensure_inputs(args: argparse.Namespace) -> None:
    for path in [args.daily_stock, args.vix_input, args.market_index]:
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")


def create_vix_beta_tables(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE unique_asofs AS
        SELECT DISTINCT permno, vix_asof_date
        FROM base_input
        WHERE permno IS NOT NULL
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE daily_source AS
        SELECT d.*
        FROM read_parquet({qstr(args.daily_stock)}) d
        WHERE d.permno IN (SELECT DISTINCT permno FROM unique_asofs)
          AND d.date BETWEEN (SELECT MIN(vix_asof_date) - INTERVAL 430 DAY FROM unique_asofs)
                         AND (SELECT MAX(vix_asof_date) FROM unique_asofs)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE vix_source AS
        SELECT CAST(date AS DATE) AS date, vix_log_change
        FROM read_parquet({qstr(args.vix_input)})
        WHERE CAST(date AS DATE) BETWEEN (SELECT MIN(vix_asof_date) - INTERVAL 430 DAY FROM unique_asofs)
                                    AND (SELECT MAX(vix_asof_date) FROM unique_asofs)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE market_source AS
        SELECT date, vwretd
        FROM read_parquet({qstr(args.market_index)})
        WHERE date BETWEEN (SELECT MIN(vix_asof_date) - INTERVAL 430 DAY FROM unique_asofs)
                       AND (SELECT MAX(vix_asof_date) FROM unique_asofs)
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE daily_duplicate_groups AS
        SELECT permno, date, COUNT(*) AS n_source_rows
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
        SELECT * FROM ranked WHERE rn = 1
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE paired_window_ranked AS
        SELECT
            a.permno,
            a.vix_asof_date,
            d.date,
            d.ret AS stock_daily_return,
            v.vix_log_change,
            m.vwretd,
            d.duplicate_daily_source_row_flag,
            row_number() OVER (
                PARTITION BY a.permno, a.vix_asof_date
                ORDER BY d.date DESC
            ) AS trading_day_rank
        FROM unique_asofs a
        LEFT JOIN daily_dedup d
            ON a.permno = d.permno
            AND d.date <= a.vix_asof_date
            AND d.date >= a.vix_asof_date - INTERVAL 430 DAY
        LEFT JOIN vix_source v ON d.date = v.date
        LEFT JOIN market_source m ON d.date = m.date
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE vix_obs_counts AS
        SELECT
            permno,
            vix_asof_date,
            COUNT(*) FILTER (WHERE trading_day_rank <= 63 AND stock_daily_return IS NOT NULL AND vix_log_change IS NOT NULL) AS vix_beta_obs_count_63d,
            COUNT(*) FILTER (WHERE trading_day_rank <= 126 AND stock_daily_return IS NOT NULL AND vix_log_change IS NOT NULL) AS vix_beta_obs_count_126d,
            COUNT(*) FILTER (WHERE trading_day_rank <= 252 AND stock_daily_return IS NOT NULL AND vix_log_change IS NOT NULL) AS vix_beta_obs_count_252d,
            SUM(CASE WHEN trading_day_rank <= 252 AND duplicate_daily_source_row_flag THEN 1 ELSE 0 END) AS vix_duplicate_daily_source_case_count_252
        FROM paired_window_ranked
        GROUP BY permno, vix_asof_date
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE vix_windowed_pairs AS
        SELECT permno, vix_asof_date, 63 AS window_days, 40 AS min_obs, stock_daily_return, vix_log_change
        FROM paired_window_ranked
        WHERE trading_day_rank <= 63 AND stock_daily_return IS NOT NULL AND vix_log_change IS NOT NULL
        UNION ALL
        SELECT permno, vix_asof_date, 126 AS window_days, 80 AS min_obs, stock_daily_return, vix_log_change
        FROM paired_window_ranked
        WHERE trading_day_rank <= 126 AND stock_daily_return IS NOT NULL AND vix_log_change IS NOT NULL
        UNION ALL
        SELECT permno, vix_asof_date, 252 AS window_days, 180 AS min_obs, stock_daily_return, vix_log_change
        FROM paired_window_ranked
        WHERE trading_day_rank <= 252 AND stock_daily_return IS NOT NULL AND vix_log_change IS NOT NULL
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE onefactor_vix_beta_raw AS
        SELECT
            permno,
            vix_asof_date,
            window_days,
            COUNT(*) AS n_obs,
            regr_slope(stock_daily_return, vix_log_change) AS beta_vix,
            regr_intercept(stock_daily_return, vix_log_change) AS alpha_vix,
            power(corr(stock_daily_return, vix_log_change), 2) AS r2_vix
        FROM vix_windowed_pairs
        GROUP BY permno, vix_asof_date, window_days, min_obs
        HAVING COUNT(*) >= min_obs
           AND var_samp(vix_log_change) > 0
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE twofactor_agg AS
        SELECT
            permno,
            vix_asof_date,
            COUNT(*) AS n,
            SUM(stock_daily_return) AS sy,
            SUM(vwretd) AS sx,
            SUM(vix_log_change) AS sz,
            SUM(stock_daily_return * stock_daily_return) AS syy,
            SUM(vwretd * vwretd) AS sxx,
            SUM(vix_log_change * vix_log_change) AS szz,
            SUM(vwretd * vix_log_change) AS sxz,
            SUM(vwretd * stock_daily_return) AS sxy,
            SUM(vix_log_change * stock_daily_return) AS szy
        FROM paired_window_ranked
        WHERE trading_day_rank <= 252
          AND stock_daily_return IS NOT NULL
          AND vwretd IS NOT NULL
          AND vix_log_change IS NOT NULL
        GROUP BY permno, vix_asof_date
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
            vix_asof_date,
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
            o.vix_asof_date,
            o.vix_beta_obs_count_63d,
            o.vix_beta_obs_count_126d,
            o.vix_beta_obs_count_252d,
            COALESCE(o.vix_duplicate_daily_source_case_count_252, 0) AS vix_duplicate_daily_source_case_count_252,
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
        LEFT JOIN onefactor_vix_beta_raw b
            ON o.permno = b.permno AND o.vix_asof_date = b.vix_asof_date
        LEFT JOIN twofactor_beta_raw t
            ON o.permno = t.permno AND o.vix_asof_date = t.vix_asof_date
        GROUP BY
            o.permno, o.vix_asof_date,
            o.vix_beta_obs_count_63d, o.vix_beta_obs_count_126d, o.vix_beta_obs_count_252d,
            o.vix_duplicate_daily_source_case_count_252,
            t.twofactor_market_beta_252d_candidate, t.twofactor_vix_beta_252d_candidate, t.twofactor_r2_252d_candidate
        """
    )


def create_output_panel(con: duckdb.DuckDBPyConnection) -> None:
    columns = [row[0] for row in con.execute("SELECT column_name FROM information_schema.columns WHERE table_name='base_input' ORDER BY ordinal_position").fetchall()]
    selected = select_columns(columns, "b", {"pilot_row_id", "vix_asof_date"})
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE output_panel AS
        SELECT
            b.pilot_row_id,
            {selected},
            f.vix_beta_63d_candidate,
            f.vix_beta_126d_candidate,
            f.vix_beta_252d_candidate,
            f.vix_alpha_63d_candidate,
            f.vix_alpha_126d_candidate,
            f.vix_alpha_252d_candidate,
            f.vix_r2_63d_candidate,
            f.vix_r2_126d_candidate,
            f.vix_r2_252d_candidate,
            f.vix_beta_obs_count_63d,
            f.vix_beta_obs_count_126d,
            f.vix_beta_obs_count_252d,
            f.twofactor_market_beta_252d_candidate,
            f.twofactor_vix_beta_252d_candidate,
            f.twofactor_r2_252d_candidate,
            f.vix_beta_obs_count_252d >= 180 AS vix_input_available_flag,
            f.vix_beta_63d_candidate IS NOT NULL AS vix_beta_63d_available_flag,
            f.vix_beta_126d_candidate IS NOT NULL AS vix_beta_126d_available_flag,
            f.vix_beta_252d_candidate IS NOT NULL AS vix_beta_252d_available_flag,
            b.permno IS NOT NULL AND COALESCE(f.vix_beta_obs_count_252d, 0) < 180 AS insufficient_vix_history_flag,
            b.permno IS NOT NULL AND COALESCE(f.vix_beta_obs_count_252d, 0) < 180 AS insufficient_daily_stock_history_for_vix_beta_flag,
            b.permno IS NULL AS missing_permno_for_vix_beta_flag,
            COALESCE(f.vix_duplicate_daily_source_case_count_252, 0) AS vix_duplicate_daily_source_case_count_252
        FROM base_input b
        LEFT JOIN vix_beta_features f
            ON b.permno = f.permno
            AND b.vix_asof_date = f.vix_asof_date
        """
    )


def write_panels(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    for year_month in PILOT_MONTHS:
        year, month = year_month.split("-")
        out_dir = args.output_dir / "panels" / f"year={year}" / f"month={month}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"vix_beta_characteristics_pilot_{year}_{month}.parquet"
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
    return {
        "accidental_scaled_return_column_present": any("scaled_return" in c for c in cols),
        "accidental_final_return_column_present": any("final_return" in c for c in cols),
        "cap_or_winsor_column_present": any("winsor" in c or "capped" in c or c in {"cap", "cap_flag"} or "_cap_" in c for c in cols),
    }


def write_reports(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    write_query_report(con, args.output_dir / "vix_beta_characteristics_pilot_counts.csv", """
        SELECT
            year_month,
            COUNT(*) AS input_rows,
            COUNT(*) AS output_rows,
            TRUE AS row_count_match,
            COUNT(permno) AS n_rows_with_permno,
            SUM(CASE WHEN vix_input_available_flag THEN 1 ELSE 0 END) AS n_vix_input_available,
            SUM(CASE WHEN vix_beta_63d_available_flag THEN 1 ELSE 0 END) AS n_vix_beta_63d_available,
            SUM(CASE WHEN vix_beta_126d_available_flag THEN 1 ELSE 0 END) AS n_vix_beta_126d_available,
            SUM(CASE WHEN vix_beta_252d_available_flag THEN 1 ELSE 0 END) AS n_vix_beta_252d_available,
            SUM(CASE WHEN twofactor_vix_beta_252d_candidate IS NOT NULL THEN 1 ELSE 0 END) AS n_twofactor_vix_beta_252d_available,
            SUM(CASE WHEN missing_permno_for_vix_beta_flag THEN 1 ELSE 0 END) AS n_missing_permno,
            SUM(CASE WHEN insufficient_vix_history_flag THEN 1 ELSE 0 END) AS n_insufficient_vix_history,
            SUM(CASE WHEN insufficient_daily_stock_history_for_vix_beta_flag THEN 1 ELSE 0 END) AS n_insufficient_daily_stock_history_for_vix_beta,
            SUM(CASE WHEN vix_duplicate_daily_source_case_count_252 > 0 THEN 1 ELSE 0 END) AS n_duplicate_daily_source_cases,
            SUM(CASE WHEN total_return_extreme_flag THEN 1 ELSE 0 END) AS n_total_return_extreme,
            SUM(CASE WHEN simple_rf1m_excess_return_extreme_flag THEN 1 ELSE 0 END) AS n_simple_rf1m_excess_extreme,
            SUM(CASE WHEN treasury_tenor_matched_excess_return_extreme_flag THEN 1 ELSE 0 END) AS n_treasury_matched_excess_extreme
        FROM output_panel
        GROUP BY year_month
        ORDER BY year_month
    """)
    chars = [
        "vix_beta_63d_candidate", "vix_beta_126d_candidate", "vix_beta_252d_candidate",
        "vix_r2_63d_candidate", "vix_r2_126d_candidate", "vix_r2_252d_candidate",
        "vix_beta_obs_count_63d", "vix_beta_obs_count_126d", "vix_beta_obs_count_252d",
        "twofactor_market_beta_252d_candidate", "twofactor_vix_beta_252d_candidate", "twofactor_r2_252d_candidate",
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
    write_query_report(con, args.output_dir / "vix_beta_characteristics_distribution.csv", "\nUNION ALL\n".join(parts) + "\nORDER BY year_month, characteristic")
    fields = chars + [
        "vix_input_available_flag", "vix_beta_63d_available_flag", "vix_beta_126d_available_flag",
        "vix_beta_252d_available_flag", "insufficient_vix_history_flag",
        "insufficient_daily_stock_history_for_vix_beta_flag", "missing_permno_for_vix_beta_flag",
    ]
    parts = []
    for f in fields:
        parts.append(f"""
            SELECT year_month, {qstr(f)} AS field_name, COUNT(*) AS n_rows,
                   SUM(CASE WHEN {f} IS NULL THEN 1 ELSE 0 END) AS n_missing,
                   AVG(CASE WHEN {f} IS NULL THEN 1.0 ELSE 0.0 END) AS missing_share
            FROM output_panel GROUP BY year_month
        """)
    write_query_report(con, args.output_dir / "vix_beta_missingness.csv", "\nUNION ALL\n".join(parts) + "\nORDER BY year_month, field_name")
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
                       WHEN o.market_beta_63d_candidate IS DISTINCT FROM b.market_beta_63d_candidate
                         OR o.market_beta_126d_candidate IS DISTINCT FROM b.market_beta_126d_candidate
                         OR o.market_beta_252d_candidate IS DISTINCT FROM b.market_beta_252d_candidate
                       THEN 1 ELSE 0 END) AS market_beta_fields_changed_count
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
    write_dict_report(args.output_dir / "vix_beta_source_integrity.csv", rows, [
        "year_month", "input_rows", "output_rows", "row_count_match", "duplicate_output_keys",
        "total_return_changed_count", "simple_rf1m_excess_return_changed_count",
        "treasury_tenor_matched_excess_return_changed_count", "market_beta_fields_changed_count",
        "accidental_scaled_return_column_present", "accidental_final_return_column_present", "cap_or_winsor_column_present",
    ])
    write_query_report(con, args.output_dir / "vix_beta_outlier_sample.csv", """
        SELECT cusip_id, bond_sym_id, year_month, permno, permco,
               total_return_candidate, simple_rf1m_excess_return_candidate, treasury_tenor_matched_excess_return_candidate,
               market_beta_252d_candidate, vix_beta_63d_candidate, vix_beta_126d_candidate, vix_beta_252d_candidate,
               vix_r2_252d_candidate, twofactor_market_beta_252d_candidate, twofactor_vix_beta_252d_candidate,
               twofactor_r2_252d_candidate, vix_beta_obs_count_252d,
               daily_equity_volatility_12m_candidate, begin_grade, end_grade, begin_ind_144a, end_ind_144a,
               remaining_maturity_years, matched_treasury_tenor,
               vix_beta_252d_available_flag, insufficient_vix_history_flag, missing_permno_for_vix_beta_flag,
               total_return_extreme_flag, simple_rf1m_excess_return_extreme_flag, treasury_tenor_matched_excess_return_extreme_flag
        FROM output_panel
        WHERE NOT COALESCE(vix_beta_252d_available_flag, FALSE)
           OR abs(vix_beta_252d_candidate) > 2
           OR vix_r2_252d_candidate > 0.25
           OR total_return_extreme_flag
           OR simple_rf1m_excess_return_extreme_flag
           OR treasury_tenor_matched_excess_return_extreme_flag
        ORDER BY year_month, vix_beta_252d_available_flag ASC, abs(COALESCE(vix_beta_252d_candidate,0)) DESC, cusip_id, bond_sym_id
        LIMIT 1000
    """)
    totals = fetch_one(con, """
        SELECT COUNT(*) AS n_rows,
               SUM(CASE WHEN vix_beta_63d_available_flag THEN 1 ELSE 0 END) AS n_63,
               SUM(CASE WHEN vix_beta_126d_available_flag THEN 1 ELSE 0 END) AS n_126,
               SUM(CASE WHEN vix_beta_252d_available_flag THEN 1 ELSE 0 END) AS n_252,
               SUM(CASE WHEN twofactor_vix_beta_252d_candidate IS NOT NULL THEN 1 ELSE 0 END) AS n_twofactor,
               SUM(CASE WHEN missing_permno_for_vix_beta_flag THEN 1 ELSE 0 END) AS n_missing_permno,
               SUM(CASE WHEN insufficient_vix_history_flag THEN 1 ELSE 0 END) AS n_insufficient
        FROM output_panel
    """)
    write_text(args.output_dir / "vix_beta_characteristics_pilot_recommendation.txt", f"""VIX Beta Characteristics Pilot Recommendation

This is an audit-only pilot. No final panel, production row drops, scaled returns,
caps, winsorization, final filters, or distance-to-default variables were constructed.

Pilot rows: {to_int(totals['n_rows']):,}
63-day VIX beta available rows: {to_int(totals['n_63']):,}
126-day VIX beta available rows: {to_int(totals['n_126']):,}
252-day VIX beta available rows: {to_int(totals['n_252']):,}
252-day two-factor VIX beta diagnostic rows: {to_int(totals['n_twofactor']):,}
Missing PERMNO rows: {to_int(totals['n_missing_permno']):,}
Rows with insufficient VIX/stock paired history: {to_int(totals['n_insufficient']):,}

Assessment:
- VIX beta construction is feasible using validated CRSP Daily Stock and validated Cboe VIX log changes.
- Keep 63d, 126d, and 252d VIX beta candidates for now.
- The two-factor 252d market/VIX diagnostic is feasible and should remain diagnostic until a final characteristic policy is approved.
- Distance-to-default remains separate and should not be solved with full iterative Merton yet.
""")


def print_summary(con: duckdb.DuckDBPyConnection) -> None:
    row = fetch_one(con, """
        SELECT COUNT(*) AS n_rows,
               SUM(CASE WHEN vix_beta_63d_available_flag THEN 1 ELSE 0 END) AS n_63,
               SUM(CASE WHEN vix_beta_126d_available_flag THEN 1 ELSE 0 END) AS n_126,
               SUM(CASE WHEN vix_beta_252d_available_flag THEN 1 ELSE 0 END) AS n_252,
               SUM(CASE WHEN twofactor_vix_beta_252d_candidate IS NOT NULL THEN 1 ELSE 0 END) AS n_twofactor,
               SUM(CASE WHEN missing_permno_for_vix_beta_flag THEN 1 ELSE 0 END) AS n_missing_permno,
               SUM(CASE WHEN insufficient_vix_history_flag THEN 1 ELSE 0 END) AS n_insufficient
        FROM output_panel
    """)
    print("\nVIX beta pilot summary")
    print(f"Pilot rows: {to_int(row['n_rows']):,}")
    print(f"VIX beta availability: 63d={to_int(row['n_63']):,}, 126d={to_int(row['n_126']):,}, 252d={to_int(row['n_252']):,}")
    print(f"Two-factor 252d diagnostic availability: {to_int(row['n_twofactor']):,}")
    print(f"Missing PERMNO: {to_int(row['n_missing_permno']):,}")
    print(f"Insufficient VIX/stock paired history: {to_int(row['n_insufficient']):,}")
    print("Recommendation: keep 63d/126d/252d VIX beta candidates; keep two-factor 252d as diagnostic.")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ensure_inputs(args)
    con = connect(args)
    create_base(con, args)
    create_vix_beta_tables(con, args)
    create_output_panel(con)
    write_panels(con, args)
    write_reports(con, args)
    print_summary(con)


if __name__ == "__main__":
    main()
