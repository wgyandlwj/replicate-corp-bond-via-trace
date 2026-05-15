#!/usr/bin/env python3
"""Construct audit-only daily equity characteristic pilot panels.

This script uses validated CRSP Daily Stock to add pilot daily-equity
characteristic candidates to selected preliminary-characteristic pilot months.
It writes audit outputs only. It does not link to TRACE production layers, create
a final panel, drop rows, construct scaled returns, cap/winsorize, apply final
filters, or modify source candidate files.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import duckdb


POLICY_VARIANT = "baseline_median_w5_10_200"
PILOT_MONTHS = ["2008-12", "2009-01", "2013-02", "2015-12", "2019-04", "2020-04"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Construct audit-only daily equity characteristic pilot panels."
    )
    parser.add_argument(
        "--preliminary-pilot-root",
        type=Path,
        default=Path("data/audit/phase2/preliminary_characteristics_pilot/panels"),
    )
    parser.add_argument(
        "--daily-stock",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/"
            "crsp_daily_stock_validated.parquet"
        ),
    )
    parser.add_argument(
        "--excess-return-root",
        type=Path,
        default=Path("data/derived/monthly_returns/trace/excess_return_candidates"),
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
        default=Path("data/audit/phase2/daily_equity_characteristics_pilot"),
    )
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_daily_equity_characteristics_pilot_duckdb"),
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


def pilot_panel_path(root: Path, year_month: str) -> Path:
    year, month = year_month.split("-")
    return root / f"year={year}" / f"month={month}" / f"preliminary_characteristics_pilot_{year}_{month}.parquet"


def create_base_from_pilot_panels(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> bool:
    paths = [pilot_panel_path(args.preliminary_pilot_root, month) for month in PILOT_MONTHS]
    if not all(path.exists() for path in paths):
        return False
    first_cols = [
        row[0]
        for row in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet({qstr(paths[0])})"
        ).fetchall()
    ]
    if "permno" not in first_cols:
        return False
    path_list = "[" + ", ".join(qstr(path) for path in paths) + "]"
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE base_input AS
        SELECT
            row_number() OVER (ORDER BY year_month, cusip_id, bond_sym_id) AS pilot_row_id,
            *,
            CAST(strptime(year_month || '-01', '%Y-%m-%d') AS DATE) AS month_start,
            CAST(date_trunc('month', strptime(year_month || '-01', '%Y-%m-%d')) + INTERVAL 1 MONTH - INTERVAL 1 DAY AS DATE) AS month_end,
            CAST(date_trunc('month', strptime(year_month || '-01', '%Y-%m-%d')) - INTERVAL 1 DAY AS DATE) AS characteristic_asof_date,
            CAST(date_trunc('month', strptime(year_month || '-01', '%Y-%m-%d')) + INTERVAL 1 MONTH - INTERVAL 1 DAY AS DATE) AS same_month_asof_date,
            'preliminary_characteristics_pilot_panel' AS base_input_source
        FROM read_parquet({path_list}, union_by_name=true)
        WHERE year_month IN ({", ".join(qstr(month) for month in PILOT_MONTHS)})
        """
    )
    return True


def create_base_fallback(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    """Fallback preferred-link mapping if preliminary pilot panels are unavailable."""
    excess_glob = (
        args.excess_return_root
        / "year=*"
        / "month=*"
        / f"policy_variant={POLICY_VARIANT}"
        / f"trace_excess_return_candidates_*_{POLICY_VARIANT}.parquet"
    )
    month_list = ", ".join(qstr(month) for month in PILOT_MONTHS)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE fallback_base AS
        SELECT
            row_number() OVER (ORDER BY year_month, cusip_id, bond_sym_id) AS pilot_row_id,
            *,
            CAST(strptime(year_month || '-01', '%Y-%m-%d') AS DATE) AS month_start,
            CAST(date_trunc('month', strptime(year_month || '-01', '%Y-%m-%d')) + INTERVAL 1 MONTH - INTERVAL 1 DAY AS DATE) AS month_end,
            CAST(date_trunc('month', strptime(year_month || '-01', '%Y-%m-%d')) - INTERVAL 1 DAY AS DATE) AS characteristic_asof_date,
            CAST(date_trunc('month', strptime(year_month || '-01', '%Y-%m-%d')) + INTERVAL 1 MONTH - INTERVAL 1 DAY AS DATE) AS same_month_asof_date,
            UPPER(TRIM(cusip_id)) AS join_cusip,
            'fallback_preferred_link_reconstruction' AS base_input_source
        FROM read_parquet({qstr(excess_glob)}, union_by_name=true, hive_partitioning=false)
        WHERE policy_variant = {qstr(POLICY_VARIANT)}
          AND year_month IN ({month_list})
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE bond_crsp_link AS
        SELECT
            UPPER(TRIM(cusip)) AS bond_cusip,
            TRY_CAST(permno AS BIGINT) AS permno,
            TRY_CAST(permco AS BIGINT) AS permco,
            TRY_CAST(link_startdt AS DATE) AS link_startdt,
            TRY_CAST(link_enddt AS DATE) AS link_enddt,
            TRY_CAST(source_row_number AS BIGINT) AS source_row_number
        FROM read_csv_auto({qstr(args.bond_crsp_link)}, all_varchar=true)
        WHERE TRY_CAST(permno AS BIGINT) IS NOT NULL
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE crsp_monthly AS
        SELECT
            TRY_CAST(permno AS BIGINT) AS permno,
            TRY_CAST(permco AS BIGINT) AS permco,
            year_month
        FROM read_csv_auto({qstr(args.crsp_monthly_stock)}, all_varchar=true)
        WHERE TRY_CAST(permno AS BIGINT) IS NOT NULL
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE active_bond_links AS
        SELECT
            b.pilot_row_id,
            l.permno,
            l.permco,
            l.link_startdt,
            l.link_enddt,
            l.source_row_number,
            m.permno IS NOT NULL AS has_crsp_monthly_same_month
        FROM fallback_base b
        JOIN bond_crsp_link l
            ON b.join_cusip = l.bond_cusip
            AND b.month_end BETWEEN l.link_startdt AND l.link_enddt
        LEFT JOIN crsp_monthly m
            ON l.permno = m.permno
            AND b.year_month = m.year_month
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE active_bond_counts AS
        SELECT
            pilot_row_id,
            COUNT(*) AS n_active_bond_links,
            COUNT(*) FILTER (WHERE has_crsp_monthly_same_month) AS n_active_bond_links_with_crsp
        FROM active_bond_links
        GROUP BY pilot_row_id
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE preferred_bond_link AS
        WITH ranked AS (
            SELECT
                a.*,
                c.n_active_bond_links,
                CASE
                    WHEN c.n_active_bond_links_with_crsp > 1 THEN TRUE
                    WHEN c.n_active_bond_links_with_crsp = 0 AND c.n_active_bond_links > 1 THEN TRUE
                    ELSE FALSE
                END AS unresolved_bond_crsp_multiple_flag,
                row_number() OVER (
                    PARTITION BY a.pilot_row_id
                    ORDER BY
                        a.has_crsp_monthly_same_month DESC,
                        a.link_enddt DESC,
                        a.link_startdt DESC,
                        a.permno,
                        a.permco,
                        a.source_row_number
                ) AS rn
            FROM active_bond_links a
            JOIN active_bond_counts c USING (pilot_row_id)
        )
        SELECT * FROM ranked WHERE rn = 1
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE ccm_link AS
        SELECT
            gvkey,
            TRY_CAST(permno AS BIGINT) AS permno,
            TRY_CAST(permco AS BIGINT) AS permco,
            linktype,
            linkprim,
            TRY_CAST(linkdt AS DATE) AS linkdt,
            TRY_CAST(linkenddt_filled AS DATE) AS linkenddt_filled,
            TRY_CAST(usable_ccm_link_flag AS BOOLEAN) AS usable_ccm_link_flag,
            TRY_CAST(source_row_number AS BIGINT) AS source_row_number
        FROM read_csv_auto({qstr(args.ccm_link)}, all_varchar=true)
        WHERE TRY_CAST(permno AS BIGINT) IS NOT NULL
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE active_ccm_links AS
        SELECT
            b.pilot_row_id,
            c.gvkey,
            c.linktype,
            c.linkprim,
            c.linkdt,
            c.linkenddt_filled,
            c.source_row_number,
            CASE WHEN c.linkprim = 'P' THEN 0 WHEN c.linkprim = 'C' THEN 1 ELSE 2 END AS linkprim_priority,
            CASE WHEN c.linktype = 'LC' THEN 0 WHEN c.linktype = 'LU' THEN 1 WHEN c.linktype = 'LS' THEN 2 ELSE 3 END AS linktype_priority
        FROM fallback_base b
        LEFT JOIN preferred_bond_link p USING (pilot_row_id)
        JOIN ccm_link c
            ON p.permno = c.permno
            AND c.usable_ccm_link_flag
            AND b.month_end BETWEEN c.linkdt AND c.linkenddt_filled
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE active_ccm_counts AS
        WITH min_priority AS (
            SELECT pilot_row_id, MIN(linkprim_priority) AS min_linkprim_priority
            FROM active_ccm_links
            GROUP BY pilot_row_id
        )
        SELECT
            a.pilot_row_id,
            COUNT(*) AS n_active_ccm_links,
            COUNT(DISTINCT a.gvkey) AS n_active_gvkey,
            COUNT(DISTINCT a.gvkey) FILTER (
                WHERE a.linkprim_priority = p.min_linkprim_priority
            ) AS n_top_priority_gvkey
        FROM active_ccm_links a
        JOIN min_priority p USING (pilot_row_id)
        GROUP BY a.pilot_row_id
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE preferred_ccm_link AS
        WITH ranked AS (
            SELECT
                a.*,
                c.n_active_ccm_links,
                c.n_active_gvkey,
                c.n_top_priority_gvkey > 1 AS unresolved_ccm_multiple_flag,
                row_number() OVER (
                    PARTITION BY a.pilot_row_id
                    ORDER BY
                        a.linkprim_priority,
                        a.linktype_priority,
                        a.linkdt DESC,
                        a.linkenddt_filled DESC,
                        a.gvkey,
                        a.source_row_number
                ) AS rn
            FROM active_ccm_links a
            JOIN active_ccm_counts c USING (pilot_row_id)
        )
        SELECT * FROM ranked WHERE rn = 1
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE base_input AS
        SELECT
            b.* EXCLUDE (join_cusip),
            p.permno,
            p.permco,
            c.gvkey,
            COALESCE(p.n_active_bond_links, 0) AS n_active_bond_links,
            COALESCE(c.n_active_ccm_links, 0) AS n_active_ccm_links,
            COALESCE(c.n_active_gvkey, 0) AS n_active_gvkey,
            COALESCE(p.unresolved_bond_crsp_multiple_flag, FALSE) AS unresolved_bond_crsp_multiple_flag,
            COALESCE(c.unresolved_ccm_multiple_flag, FALSE) AS unresolved_ccm_multiple_flag,
            p.permno IS NOT NULL AS bond_crsp_link_available_flag,
            p.has_crsp_monthly_same_month AS crsp_monthly_available_flag,
            c.gvkey IS NOT NULL AS ccm_link_available_flag
        FROM fallback_base b
        LEFT JOIN preferred_bond_link p USING (pilot_row_id)
        LEFT JOIN preferred_ccm_link c USING (pilot_row_id)
        """
    )


def create_base(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> str:
    if create_base_from_pilot_panels(con, args):
        return "preliminary_characteristics_pilot_panels"
    create_base_fallback(con, args)
    return "fallback_preferred_link_reconstruction"


def create_daily_feature_tables(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    if not args.daily_stock.exists():
        raise FileNotFoundError(f"Validated CRSP daily stock input not found: {args.daily_stock}")
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE unique_asofs AS
        SELECT DISTINCT
            permno,
            characteristic_asof_date,
            same_month_asof_date
        FROM base_input
        WHERE permno IS NOT NULL
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE daily_source AS
        SELECT
            d.*
        FROM read_parquet({qstr(args.daily_stock)}) d
        WHERE d.permno IN (SELECT DISTINCT permno FROM unique_asofs)
          AND d.date BETWEEN (
                SELECT MIN(characteristic_asof_date) - INTERVAL 430 DAY FROM unique_asofs
          )
          AND (
                SELECT MAX(same_month_asof_date) FROM unique_asofs
          )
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
        CREATE OR REPLACE TEMP TABLE previous_window_ranked AS
        SELECT
            a.permno,
            a.characteristic_asof_date,
            d.date,
            d.ret,
            d.market_equity_raw_prc_shrout,
            d.duplicate_daily_source_row_flag,
            row_number() OVER (
                PARTITION BY a.permno, a.characteristic_asof_date
                ORDER BY d.date DESC
            ) AS trading_day_rank
        FROM unique_asofs a
        LEFT JOIN daily_dedup d
            ON a.permno = d.permno
            AND d.date <= a.characteristic_asof_date
            AND d.date >= a.characteristic_asof_date - INTERVAL 430 DAY
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE same_month_window_ranked AS
        SELECT
            a.permno,
            a.same_month_asof_date,
            d.date,
            d.ret,
            row_number() OVER (
                PARTITION BY a.permno, a.same_month_asof_date
                ORDER BY d.date DESC
            ) AS trading_day_rank
        FROM unique_asofs a
        LEFT JOIN daily_dedup d
            ON a.permno = d.permno
            AND d.date <= a.same_month_asof_date
            AND d.date >= a.same_month_asof_date - INTERVAL 60 DAY
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE momentum_window AS
        SELECT
            a.permno,
            a.characteristic_asof_date,
            d.date,
            d.ret
        FROM unique_asofs a
        LEFT JOIN daily_dedup d
            ON a.permno = d.permno
            AND d.date >= a.characteristic_asof_date - INTERVAL 12 MONTH
            AND d.date <= a.characteristic_asof_date - INTERVAL 2 MONTH
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE latest_market_equity AS
        WITH ranked AS (
            SELECT
                a.permno,
                a.characteristic_asof_date,
                d.date AS daily_market_equity_asof_date,
                d.market_equity_raw_prc_shrout AS daily_market_equity_asof_candidate,
                row_number() OVER (
                    PARTITION BY a.permno, a.characteristic_asof_date
                    ORDER BY d.date DESC
                ) AS rn
            FROM unique_asofs a
            LEFT JOIN daily_dedup d
                ON a.permno = d.permno
                AND d.date <= a.characteristic_asof_date
                AND d.market_equity_raw_prc_shrout IS NOT NULL
        )
        SELECT *
        FROM ranked
        WHERE rn = 1
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE previous_features AS
        SELECT
            permno,
            characteristic_asof_date,
            COUNT(ret) FILTER (WHERE trading_day_rank <= 21) AS daily_equity_return_count_1m,
            COUNT(ret) FILTER (WHERE trading_day_rank <= 63) AS daily_equity_return_count_3m,
            COUNT(ret) FILTER (WHERE trading_day_rank <= 252) AS daily_equity_return_count_12m,
            stddev_samp(ret) FILTER (WHERE trading_day_rank <= 21) AS daily_equity_volatility_1m_candidate,
            stddev_samp(ret) FILTER (WHERE trading_day_rank <= 63) AS daily_equity_volatility_3m_candidate,
            stddev_samp(ret) FILTER (WHERE trading_day_rank <= 252) AS daily_equity_volatility_12m_candidate,
            CASE
                WHEN COUNT(ret) FILTER (WHERE trading_day_rank <= 21) > 0
                 AND MIN(ret) FILTER (WHERE trading_day_rank <= 21) <= -1 THEN -1
                WHEN COUNT(ret) FILTER (WHERE trading_day_rank <= 21) > 0
                THEN exp(SUM(ln(1 + ret)) FILTER (WHERE trading_day_rank <= 21 AND ret > -1)) - 1
                ELSE NULL
            END AS daily_equity_cumret_1m_candidate,
            CASE
                WHEN COUNT(ret) FILTER (WHERE trading_day_rank <= 63) > 0
                 AND MIN(ret) FILTER (WHERE trading_day_rank <= 63) <= -1 THEN -1
                WHEN COUNT(ret) FILTER (WHERE trading_day_rank <= 63) > 0
                THEN exp(SUM(ln(1 + ret)) FILTER (WHERE trading_day_rank <= 63 AND ret > -1)) - 1
                ELSE NULL
            END AS daily_equity_cumret_3m_candidate,
            CASE
                WHEN COUNT(ret) FILTER (WHERE trading_day_rank <= 252) > 0
                 AND MIN(ret) FILTER (WHERE trading_day_rank <= 252) <= -1 THEN -1
                WHEN COUNT(ret) FILTER (WHERE trading_day_rank <= 252) > 0
                THEN exp(SUM(ln(1 + ret)) FILTER (WHERE trading_day_rank <= 252 AND ret > -1)) - 1
                ELSE NULL
            END AS daily_equity_cumret_12m_candidate,
            SUM(CASE WHEN duplicate_daily_source_row_flag AND trading_day_rank <= 252 THEN 1 ELSE 0 END) AS daily_duplicate_source_case_count_252
        FROM previous_window_ranked
        GROUP BY permno, characteristic_asof_date
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE momentum_features AS
        SELECT
            permno,
            characteristic_asof_date,
            COUNT(ret) AS daily_equity_momentum_12_2_return_count,
            CASE
                WHEN COUNT(ret) >= 180 AND MIN(ret) <= -1 THEN -1
                WHEN COUNT(ret) >= 180 THEN exp(SUM(ln(1 + ret)) FILTER (WHERE ret > -1)) - 1
                ELSE NULL
            END AS daily_equity_momentum_12_2_candidate
        FROM momentum_window
        GROUP BY permno, characteristic_asof_date
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE same_month_diagnostics AS
        SELECT
            permno,
            same_month_asof_date,
            COUNT(ret) FILTER (WHERE trading_day_rank <= 21) AS same_month_daily_equity_return_count_1m_diagnostic,
            stddev_samp(ret) FILTER (WHERE trading_day_rank <= 21) AS same_month_daily_equity_volatility_1m_diagnostic
        FROM same_month_window_ranked
        GROUP BY permno, same_month_asof_date
        """
    )


def create_output_panel(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE output_panel AS
        SELECT
            b.pilot_row_id,
            b.* EXCLUDE (pilot_row_id, month_start, month_end),
            p.daily_equity_return_count_1m,
            p.daily_equity_return_count_3m,
            p.daily_equity_return_count_12m,
            p.daily_equity_volatility_1m_candidate,
            p.daily_equity_volatility_3m_candidate,
            p.daily_equity_volatility_12m_candidate,
            p.daily_equity_volatility_1m_candidate * sqrt(252.0) AS daily_equity_volatility_1m_annualized_candidate,
            p.daily_equity_volatility_3m_candidate * sqrt(252.0) AS daily_equity_volatility_3m_annualized_candidate,
            p.daily_equity_volatility_12m_candidate * sqrt(252.0) AS daily_equity_volatility_12m_annualized_candidate,
            p.daily_equity_cumret_1m_candidate,
            p.daily_equity_cumret_3m_candidate,
            p.daily_equity_cumret_12m_candidate,
            m.daily_equity_momentum_12_2_return_count,
            m.daily_equity_momentum_12_2_candidate,
            me.daily_market_equity_asof_date,
            me.daily_market_equity_asof_candidate,
            sm.same_month_daily_equity_return_count_1m_diagnostic,
            sm.same_month_daily_equity_volatility_1m_diagnostic,
            p.daily_equity_return_count_12m > 0 AS daily_stock_data_available_flag,
            p.daily_equity_volatility_1m_candidate IS NOT NULL AS daily_volatility_1m_available_flag,
            p.daily_equity_volatility_3m_candidate IS NOT NULL AS daily_volatility_3m_available_flag,
            p.daily_equity_volatility_12m_candidate IS NOT NULL AS daily_volatility_12m_available_flag,
            m.daily_equity_momentum_12_2_candidate IS NOT NULL AS daily_momentum_12_2_available_flag,
            me.daily_market_equity_asof_candidate IS NOT NULL AS daily_market_equity_available_flag,
            COALESCE(p.daily_duplicate_source_case_count_252, 0) AS daily_duplicate_source_case_count_252,
            COALESCE(p.daily_duplicate_source_case_count_252, 0) > 0 AS duplicate_daily_source_row_flag,
            FALSE AS market_beta_input_available_flag,
            FALSE AS vix_beta_input_available_flag,
            FALSE AS distance_to_default_input_available_flag,
            'market_index_vix_distance_to_default_inputs_not_validated' AS missing_daily_advanced_input_note
        FROM base_input b
        LEFT JOIN previous_features p
            ON b.permno = p.permno
            AND b.characteristic_asof_date = p.characteristic_asof_date
        LEFT JOIN momentum_features m
            ON b.permno = m.permno
            AND b.characteristic_asof_date = m.characteristic_asof_date
        LEFT JOIN latest_market_equity me
            ON b.permno = me.permno
            AND b.characteristic_asof_date = me.characteristic_asof_date
        LEFT JOIN same_month_diagnostics sm
            ON b.permno = sm.permno
            AND b.same_month_asof_date = sm.same_month_asof_date
        """
    )


def write_panels(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    for year_month in PILOT_MONTHS:
        year, month = year_month.split("-")
        out_dir = args.output_dir / "panels" / f"year={year}" / f"month={month}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"daily_equity_characteristics_pilot_{year}_{month}.parquet"
        con.execute(
            f"""
            COPY (
                SELECT * EXCLUDE (pilot_row_id)
                FROM output_panel
                WHERE year_month = {qstr(year_month)}
                ORDER BY cusip_id, bond_sym_id
            )
            TO {qstr(out_path)}
            (FORMAT PARQUET)
            """
        )
        print(f"Wrote {out_path}")


def write_counts(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    write_query_report(
        con,
        args.output_dir / "daily_equity_characteristics_pilot_counts.csv",
        """
        SELECT
            year_month,
            COUNT(*) AS input_rows,
            COUNT(*) AS output_rows,
            TRUE AS row_count_match,
            COUNT(permno) AS n_rows_with_permno,
            SUM(CASE WHEN daily_stock_data_available_flag THEN 1 ELSE 0 END) AS n_daily_stock_available,
            SUM(CASE WHEN daily_volatility_1m_available_flag THEN 1 ELSE 0 END) AS n_daily_volatility_1m_available,
            SUM(CASE WHEN daily_volatility_3m_available_flag THEN 1 ELSE 0 END) AS n_daily_volatility_3m_available,
            SUM(CASE WHEN daily_volatility_12m_available_flag THEN 1 ELSE 0 END) AS n_daily_volatility_12m_available,
            SUM(CASE WHEN daily_momentum_12_2_available_flag THEN 1 ELSE 0 END) AS n_daily_momentum_12_2_available,
            SUM(CASE WHEN daily_market_equity_available_flag THEN 1 ELSE 0 END) AS n_daily_market_equity_available,
            SUM(CASE WHEN permno IS NULL THEN 1 ELSE 0 END) AS n_missing_permno,
            SUM(CASE WHEN NOT COALESCE(daily_stock_data_available_flag, FALSE) THEN 1 ELSE 0 END) AS n_missing_daily_stock,
            SUM(CASE WHEN duplicate_daily_source_row_flag THEN 1 ELSE 0 END) AS n_duplicate_daily_source_cases,
            SUM(CASE WHEN total_return_extreme_flag THEN 1 ELSE 0 END) AS n_total_return_extreme,
            SUM(CASE WHEN simple_rf1m_excess_return_extreme_flag THEN 1 ELSE 0 END) AS n_simple_rf1m_excess_extreme,
            SUM(CASE WHEN treasury_tenor_matched_excess_return_extreme_flag THEN 1 ELSE 0 END) AS n_treasury_matched_excess_extreme
        FROM output_panel
        GROUP BY year_month
        ORDER BY year_month
        """,
    )


def write_distribution(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    characteristics = [
        "daily_equity_volatility_1m_candidate",
        "daily_equity_volatility_3m_candidate",
        "daily_equity_volatility_12m_candidate",
        "daily_equity_volatility_1m_annualized_candidate",
        "daily_equity_volatility_3m_annualized_candidate",
        "daily_equity_volatility_12m_annualized_candidate",
        "daily_equity_cumret_1m_candidate",
        "daily_equity_cumret_3m_candidate",
        "daily_equity_cumret_12m_candidate",
        "daily_equity_momentum_12_2_candidate",
        "daily_market_equity_asof_candidate",
    ]
    parts = []
    for column in characteristics:
        parts.append(
            f"""
            SELECT
                year_month,
                {qstr(column)} AS characteristic,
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
                stddev_samp({column}) AS std
            FROM output_panel
            GROUP BY year_month
            """
        )
    write_query_report(
        con,
        args.output_dir / "daily_equity_characteristics_distribution.csv",
        "\nUNION ALL\n".join(parts) + "\nORDER BY year_month, characteristic",
    )


def write_missingness(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    fields = [
        "permno",
        "daily_equity_return_count_1m",
        "daily_equity_return_count_3m",
        "daily_equity_return_count_12m",
        "daily_equity_volatility_1m_candidate",
        "daily_equity_volatility_3m_candidate",
        "daily_equity_volatility_12m_candidate",
        "daily_equity_volatility_1m_annualized_candidate",
        "daily_equity_volatility_3m_annualized_candidate",
        "daily_equity_volatility_12m_annualized_candidate",
        "daily_equity_cumret_1m_candidate",
        "daily_equity_cumret_3m_candidate",
        "daily_equity_cumret_12m_candidate",
        "daily_equity_momentum_12_2_candidate",
        "daily_market_equity_asof_candidate",
        "daily_stock_data_available_flag",
        "daily_volatility_1m_available_flag",
        "daily_volatility_3m_available_flag",
        "daily_volatility_12m_available_flag",
        "daily_momentum_12_2_available_flag",
        "daily_market_equity_available_flag",
    ]
    parts = []
    for field in fields:
        parts.append(
            f"""
            SELECT
                year_month,
                {qstr(field)} AS field_name,
                COUNT(*) AS n_rows,
                SUM(CASE WHEN {field} IS NULL THEN 1 ELSE 0 END) AS n_missing,
                AVG(CASE WHEN {field} IS NULL THEN 1.0 ELSE 0.0 END) AS missing_share
            FROM output_panel
            GROUP BY year_month
            """
        )
    write_query_report(
        con,
        args.output_dir / "daily_equity_characteristics_missingness.csv",
        "\nUNION ALL\n".join(parts) + "\nORDER BY year_month, field_name",
    )


def write_duplicate_diagnostics(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    write_query_report(
        con,
        args.output_dir / "daily_equity_duplicate_source_diagnostics.csv",
        """
        SELECT DISTINCT
            d.permno,
            d.date,
            d.n_source_rows AS n_rows,
            d.n_parseable_return_rows AS parseable_return_count,
            d.n_market_equity_rows AS market_equity_computable_count,
            'preferred_parseable_return_then_market_equity_then_source_file' AS chosen_row_rule_result
        FROM daily_dedup d
        JOIN unique_asofs a
            ON d.permno = a.permno
            AND d.date <= a.characteristic_asof_date
            AND d.date >= a.characteristic_asof_date - INTERVAL 430 DAY
        WHERE d.duplicate_daily_source_row_flag
        ORDER BY d.permno, d.date
        """,
    )


def bad_column_flags(con: duckdb.DuckDBPyConnection) -> dict[str, bool]:
    rows = con.execute(
        """
        SELECT lower(column_name) AS column_name
        FROM information_schema.columns
        WHERE table_name = 'output_panel'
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


def write_source_integrity(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    flags = bad_column_flags(con)
    rows = fetch_dicts(
        con,
        """
        WITH keyed AS (
            SELECT
                year_month,
                COUNT(*) AS output_rows,
                COUNT(*) - COUNT(DISTINCT cusip_id || '|' || bond_sym_id || '|' || year_month) AS duplicate_output_keys
            FROM output_panel
            GROUP BY year_month
        ),
        input_counts AS (
            SELECT year_month, COUNT(*) AS input_rows
            FROM base_input
            GROUP BY year_month
        ),
        changed AS (
            SELECT
                o.year_month,
                SUM(CASE WHEN o.total_return_candidate IS DISTINCT FROM b.total_return_candidate THEN 1 ELSE 0 END) AS total_return_changed_count,
                SUM(CASE WHEN o.simple_rf1m_excess_return_candidate IS DISTINCT FROM b.simple_rf1m_excess_return_candidate THEN 1 ELSE 0 END) AS simple_rf1m_excess_return_changed_count,
                SUM(CASE WHEN o.treasury_tenor_matched_excess_return_candidate IS DISTINCT FROM b.treasury_tenor_matched_excess_return_candidate THEN 1 ELSE 0 END) AS treasury_tenor_matched_excess_return_changed_count
            FROM output_panel o
            JOIN base_input b USING (pilot_row_id)
            GROUP BY o.year_month
        )
        SELECT
            i.year_month,
            i.input_rows,
            k.output_rows,
            i.input_rows = k.output_rows AS row_count_match,
            k.duplicate_output_keys,
            c.total_return_changed_count,
            c.simple_rf1m_excess_return_changed_count,
            c.treasury_tenor_matched_excess_return_changed_count
        FROM input_counts i
        JOIN keyed k USING (year_month)
        JOIN changed c USING (year_month)
        ORDER BY i.year_month
        """,
    )
    for row in rows:
        row.update(flags)
    write_dict_report(
        args.output_dir / "daily_equity_characteristics_source_integrity.csv",
        rows,
        [
            "year_month",
            "input_rows",
            "output_rows",
            "row_count_match",
            "duplicate_output_keys",
            "total_return_changed_count",
            "simple_rf1m_excess_return_changed_count",
            "treasury_tenor_matched_excess_return_changed_count",
            "accidental_scaled_return_column_present",
            "accidental_final_return_column_present",
            "cap_or_winsor_column_present",
        ],
    )


def write_outlier_sample(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    write_query_report(
        con,
        args.output_dir / "daily_equity_characteristics_outlier_sample.csv",
        """
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            permno,
            permco,
            total_return_candidate,
            simple_rf1m_excess_return_candidate,
            treasury_tenor_matched_excess_return_candidate,
            daily_equity_volatility_1m_candidate,
            daily_equity_volatility_3m_candidate,
            daily_equity_volatility_12m_candidate,
            daily_equity_volatility_1m_annualized_candidate,
            daily_equity_volatility_3m_annualized_candidate,
            daily_equity_volatility_12m_annualized_candidate,
            daily_equity_momentum_12_2_candidate,
            daily_market_equity_asof_candidate,
            market_equity_candidate AS monthly_market_equity_candidate,
            daily_duplicate_source_case_count_252,
            duplicate_daily_source_row_flag,
            daily_stock_data_available_flag,
            daily_volatility_1m_available_flag,
            daily_volatility_3m_available_flag,
            daily_volatility_12m_available_flag,
            daily_momentum_12_2_available_flag,
            total_return_extreme_flag,
            simple_rf1m_excess_return_extreme_flag,
            treasury_tenor_matched_excess_return_extreme_flag,
            begin_grade,
            end_grade,
            begin_ind_144a,
            end_ind_144a,
            remaining_maturity_years,
            matched_treasury_tenor
        FROM output_panel
        WHERE NOT COALESCE(daily_stock_data_available_flag, FALSE)
           OR NOT COALESCE(daily_volatility_12m_available_flag, FALSE)
           OR NOT COALESCE(daily_momentum_12_2_available_flag, FALSE)
           OR daily_equity_volatility_12m_annualized_candidate > 1
           OR total_return_extreme_flag
           OR simple_rf1m_excess_return_extreme_flag
           OR treasury_tenor_matched_excess_return_extreme_flag
           OR duplicate_daily_source_row_flag
        ORDER BY
            year_month,
            total_return_extreme_flag DESC,
            simple_rf1m_excess_return_extreme_flag DESC,
            treasury_tenor_matched_excess_return_extreme_flag DESC,
            duplicate_daily_source_row_flag DESC,
            daily_volatility_12m_available_flag ASC,
            daily_momentum_12_2_available_flag ASC,
            cusip_id,
            bond_sym_id
        LIMIT 1000
        """,
    )


def write_recommendation(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    totals = fetch_one(
        con,
        """
        SELECT
            COUNT(*) AS n_rows,
            SUM(CASE WHEN daily_stock_data_available_flag THEN 1 ELSE 0 END) AS n_daily_stock_available,
            SUM(CASE WHEN daily_volatility_1m_available_flag THEN 1 ELSE 0 END) AS n_vol_1m,
            SUM(CASE WHEN daily_volatility_3m_available_flag THEN 1 ELSE 0 END) AS n_vol_3m,
            SUM(CASE WHEN daily_volatility_12m_available_flag THEN 1 ELSE 0 END) AS n_vol_12m,
            SUM(CASE WHEN daily_momentum_12_2_available_flag THEN 1 ELSE 0 END) AS n_momentum,
            SUM(CASE WHEN duplicate_daily_source_row_flag THEN 1 ELSE 0 END) AS n_duplicate_cases
        FROM output_panel
        """,
    )
    text = f"""Daily Equity Characteristics Pilot Recommendation

This is an audit-only pilot. No final panel, production row drops, scaled
returns, caps, winsorization, final filters, TRACE production linkage, market
beta, VIX beta, or distance-to-default variables were constructed.

Pilot rows: {to_int(totals['n_rows']):,}
Daily stock available rows: {to_int(totals['n_daily_stock_available']):,}
1-month volatility available rows: {to_int(totals['n_vol_1m']):,}
3-month volatility available rows: {to_int(totals['n_vol_3m']):,}
12-month volatility available rows: {to_int(totals['n_vol_12m']):,}
12-2 daily momentum available rows: {to_int(totals['n_momentum']):,}
Rows with duplicate daily-source cases in the 252-day window: {to_int(totals['n_duplicate_cases']):,}

Assessment:
- Daily-equity volatility construction is feasible using the validated CRSP
  daily stock input.
- The daily-stock input is sufficient for audit-only 1m, 3m, and 12m
  volatility candidates.
- The daily-stock input is sufficient for audit-only 12-2 daily momentum where
  enough prior daily returns are available.
- Additional validated market-index, VIX, and balance-sheet/equity option inputs
  are still needed before beta, VIX beta, or distance-to-default variables can
  be constructed.

Recommended next step:
- Integrate daily-equity characteristic candidates into a full-sample
  preliminary-characteristics candidate layer under audit/production-style
  candidate locations, still without final filters or final panel creation.
"""
    write_text(args.output_dir / "daily_equity_characteristics_pilot_recommendation.txt", text)


def write_reports(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    write_counts(con, args)
    write_distribution(con, args)
    write_missingness(con, args)
    write_duplicate_diagnostics(con, args)
    write_source_integrity(con, args)
    write_outlier_sample(con, args)
    write_recommendation(con, args)


def validate_integrity(con: duckdb.DuckDBPyConnection) -> None:
    failures = fetch_one(
        con,
        """
        WITH keyed AS (
            SELECT
                COUNT(*) AS output_rows,
                COUNT(*) - COUNT(DISTINCT cusip_id || '|' || bond_sym_id || '|' || year_month) AS duplicate_keys
            FROM output_panel
        ),
        input_counts AS (
            SELECT COUNT(*) AS input_rows FROM base_input
        ),
        changed AS (
            SELECT
                SUM(CASE WHEN o.total_return_candidate IS DISTINCT FROM b.total_return_candidate THEN 1 ELSE 0 END) AS total_changed,
                SUM(CASE WHEN o.simple_rf1m_excess_return_candidate IS DISTINCT FROM b.simple_rf1m_excess_return_candidate THEN 1 ELSE 0 END) AS simple_changed,
                SUM(CASE WHEN o.treasury_tenor_matched_excess_return_candidate IS DISTINCT FROM b.treasury_tenor_matched_excess_return_candidate THEN 1 ELSE 0 END) AS treasury_changed
            FROM output_panel o
            JOIN base_input b USING (pilot_row_id)
        )
        SELECT *
        FROM keyed, input_counts, changed
        """
    )
    flags = bad_column_flags(con)
    if to_int(failures["output_rows"]) != to_int(failures["input_rows"]):
        raise ValueError(f"Row count mismatch: {failures}")
    if to_int(failures["duplicate_keys"]) != 0:
        raise ValueError(f"Duplicate output keys: {failures}")
    if (
        to_int(failures["total_changed"])
        + to_int(failures["simple_changed"])
        + to_int(failures["treasury_changed"])
    ) != 0:
        raise ValueError(f"Return fields changed: {failures}")
    if any(flags.values()):
        raise ValueError(f"Accidental prohibited columns present: {flags}")


def print_summary(con: duckdb.DuckDBPyConnection, args: argparse.Namespace, base_source: str) -> None:
    totals = fetch_one(
        con,
        """
        SELECT
            COUNT(*) AS pilot_rows,
            SUM(CASE WHEN daily_stock_data_available_flag THEN 1 ELSE 0 END) AS daily_available,
            SUM(CASE WHEN daily_volatility_1m_available_flag THEN 1 ELSE 0 END) AS vol_1m,
            SUM(CASE WHEN daily_volatility_3m_available_flag THEN 1 ELSE 0 END) AS vol_3m,
            SUM(CASE WHEN daily_volatility_12m_available_flag THEN 1 ELSE 0 END) AS vol_12m,
            SUM(CASE WHEN daily_momentum_12_2_available_flag THEN 1 ELSE 0 END) AS momentum,
            SUM(CASE WHEN duplicate_daily_source_row_flag THEN 1 ELSE 0 END) AS duplicate_cases,
            SUM(CASE WHEN total_return_extreme_flag THEN 1 ELSE 0 END) AS total_extreme,
            SUM(CASE WHEN simple_rf1m_excess_return_extreme_flag THEN 1 ELSE 0 END) AS simple_extreme,
            SUM(CASE WHEN treasury_tenor_matched_excess_return_extreme_flag THEN 1 ELSE 0 END) AS treasury_extreme
        FROM output_panel
        """
    )
    integrity = fetch_one(
        con,
        """
        SELECT
            COUNT(*) - COUNT(DISTINCT cusip_id || '|' || bond_sym_id || '|' || year_month) AS duplicate_keys
        FROM output_panel
        """
    )
    print("\nDaily equity characteristics pilot complete.")
    print(f"Base source: {base_source}")
    print(f"Pilot rows: {to_int(totals['pilot_rows']):,}")
    print(f"Daily stock available rows: {to_int(totals['daily_available']):,}")
    print(
        "Volatility availability: "
        f"1m {to_int(totals['vol_1m']):,}; "
        f"3m {to_int(totals['vol_3m']):,}; "
        f"12m {to_int(totals['vol_12m']):,}"
    )
    print(f"Momentum availability: {to_int(totals['momentum']):,}")
    print(f"Rows with duplicate daily-source cases: {to_int(totals['duplicate_cases']):,}")
    print(
        "Extreme return rows: "
        f"total {to_int(totals['total_extreme']):,}; "
        f"simple RF {to_int(totals['simple_extreme']):,}; "
        f"Treasury matched {to_int(totals['treasury_extreme']):,}"
    )
    print(f"Duplicate output keys: {to_int(integrity['duplicate_keys']):,}")
    print("Recommendation: integrate daily-equity candidates into the full preliminary-characteristics candidate layer next.")
    print(f"Reports: {args.output_dir}")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    con = connect(args)
    base_source = create_base(con, args)
    create_daily_feature_tables(con, args)
    create_output_panel(con)
    validate_integrity(con)
    write_panels(con, args)
    write_reports(con, args)
    print_summary(con, args, base_source)


if __name__ == "__main__":
    main()
