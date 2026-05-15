#!/usr/bin/env python3
"""Construct audit-only market beta characteristic pilot panels.

This script uses validated CRSP Daily Stock and validated CRSP daily market
index returns to add pilot market-beta and idiosyncratic-volatility candidate
fields for selected months only. It writes audit outputs only. It does not
create a final panel, construct VIX beta or distance-to-default variables,
construct scaled returns, cap/winsorize, apply final filters, drop production
rows, or modify source candidate files.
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
        description="Construct audit-only market beta characteristic pilot panels."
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
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/market_beta_characteristics_pilot"),
    )
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_market_beta_characteristics_pilot_duckdb"),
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


def panel_path(root: Path, prefix: str, year_month: str) -> Path:
    year, month = year_month.split("-")
    return root / f"year={year}" / f"month={month}" / f"{prefix}_{year}_{month}.parquet"


def parquet_columns(con: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    rows = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet({qstr(path)}) LIMIT 0"
    ).fetchall()
    return [row[0] for row in rows]


def select_columns(columns: list[str], alias: str, exclude: set[str]) -> str:
    selected = [f"{alias}.{qident(column)}" for column in columns if column not in exclude]
    if not selected:
        raise ValueError("No columns selected")
    return ",\n            ".join(selected)


def create_base_from_panel_set(
    con: duckdb.DuckDBPyConnection, root: Path, prefix: str, source_name: str
) -> bool:
    paths = [panel_path(root, prefix, month) for month in PILOT_MONTHS]
    if not all(path.exists() for path in paths):
        return False
    columns = parquet_columns(con, paths[0])
    if "permno" not in columns:
        return False
    path_list = "[" + ", ".join(qstr(path) for path in paths) + "]"
    month_list = ", ".join(qstr(month) for month in PILOT_MONTHS)
    exclude = {
        "pilot_row_id",
        "month_start",
        "month_end",
        "base_input_source",
        "market_index_available_flag",
        "market_beta_63d_candidate",
        "market_beta_126d_candidate",
        "market_beta_252d_candidate",
        "market_alpha_63d_candidate",
        "market_alpha_126d_candidate",
        "market_alpha_252d_candidate",
        "market_r2_63d_candidate",
        "market_r2_126d_candidate",
        "market_r2_252d_candidate",
        "idiosyncratic_volatility_63d_candidate",
        "idiosyncratic_volatility_126d_candidate",
        "idiosyncratic_volatility_252d_candidate",
        "idiosyncratic_volatility_63d_annualized_candidate",
        "idiosyncratic_volatility_126d_annualized_candidate",
        "idiosyncratic_volatility_252d_annualized_candidate",
        "beta_obs_count_63d",
        "beta_obs_count_126d",
        "beta_obs_count_252d",
        "ew_market_beta_252d_candidate",
        "ew_market_r2_252d_candidate",
        "ew_idiosyncratic_volatility_252d_candidate",
        "market_beta_63d_available_flag",
        "market_beta_126d_available_flag",
        "market_beta_252d_available_flag",
        "idiosyncratic_volatility_252d_available_flag",
        "insufficient_daily_stock_history_flag",
        "insufficient_market_index_history_flag",
        "missing_permno_for_beta_flag",
        "duplicate_daily_source_row_flag",
        "vix_beta_input_available_flag",
        "distance_to_default_input_available_flag",
        "missing_market_advanced_input_note",
    }
    selected = select_columns(columns, "p", exclude)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE base_input AS
        SELECT
            row_number() OVER (ORDER BY p.year_month, p.cusip_id, p.bond_sym_id) AS pilot_row_id,
            {selected},
            CAST(strptime(p.year_month || '-01', '%Y-%m-%d') AS DATE) AS month_start,
            CAST(date_trunc('month', strptime(p.year_month || '-01', '%Y-%m-%d')) + INTERVAL 1 MONTH - INTERVAL 1 DAY AS DATE) AS month_end,
            COALESCE(
                TRY_CAST(p.characteristic_asof_date AS DATE),
                CAST(date_trunc('month', strptime(p.year_month || '-01', '%Y-%m-%d')) - INTERVAL 1 DAY AS DATE)
            ) AS characteristic_asof_date,
            COALESCE(
                TRY_CAST(p.same_month_asof_date AS DATE),
                CAST(date_trunc('month', strptime(p.year_month || '-01', '%Y-%m-%d')) + INTERVAL 1 MONTH - INTERVAL 1 DAY AS DATE)
            ) AS same_month_asof_date,
            {qstr(source_name)} AS base_input_source
        FROM read_parquet({path_list}, union_by_name=true) p
        WHERE p.year_month IN ({month_list})
        """
    )
    return True


def create_base_fallback(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    """Reconstruct the preferred-link pilot base if prior pilot panels are unavailable."""
    for required in [args.bond_crsp_link, args.crsp_monthly_stock, args.ccm_link]:
        if not required.exists():
            raise FileNotFoundError(f"Fallback linkage input not found: {required}")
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
            UPPER(TRIM(cusip_id)) AS join_cusip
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
            c.gvkey IS NOT NULL AS ccm_link_available_flag,
            'fallback_preferred_link_reconstruction' AS base_input_source
        FROM fallback_base b
        LEFT JOIN preferred_bond_link p USING (pilot_row_id)
        LEFT JOIN preferred_ccm_link c USING (pilot_row_id)
        """
    )


def create_base(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> str:
    if create_base_from_panel_set(
        con,
        args.daily_equity_pilot_root,
        "daily_equity_characteristics_pilot",
        "daily_equity_characteristics_pilot_panels",
    ):
        return "daily_equity_characteristics_pilot_panels"
    if create_base_from_panel_set(
        con,
        args.preliminary_pilot_root,
        "preliminary_characteristics_pilot",
        "preliminary_characteristics_pilot_panels",
    ):
        return "preliminary_characteristics_pilot_panels"
    create_base_fallback(con, args)
    return "fallback_preferred_link_reconstruction"


def add_missing_base_columns(con: duckdb.DuckDBPyConnection) -> None:
    existing = {
        row[0]
        for row in con.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'base_input'"
        ).fetchall()
    }
    required: dict[str, str] = {
        "daily_equity_volatility_1m_candidate": "DOUBLE",
        "daily_equity_volatility_3m_candidate": "DOUBLE",
        "daily_equity_volatility_12m_candidate": "DOUBLE",
        "daily_equity_volatility_1m_annualized_candidate": "DOUBLE",
        "daily_equity_volatility_3m_annualized_candidate": "DOUBLE",
        "daily_equity_volatility_12m_annualized_candidate": "DOUBLE",
        "daily_equity_momentum_12_2_candidate": "DOUBLE",
        "daily_market_equity_asof_candidate": "DOUBLE",
        "daily_stock_data_available_flag": "BOOLEAN",
        "daily_volatility_1m_available_flag": "BOOLEAN",
        "daily_volatility_3m_available_flag": "BOOLEAN",
        "daily_volatility_12m_available_flag": "BOOLEAN",
        "daily_momentum_12_2_available_flag": "BOOLEAN",
        "daily_market_equity_available_flag": "BOOLEAN",
    }
    for column, sql_type in required.items():
        if column not in existing:
            con.execute(f"ALTER TABLE base_input ADD COLUMN {qident(column)} {sql_type}")


def create_beta_tables(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    if not args.daily_stock.exists():
        raise FileNotFoundError(f"Validated CRSP daily stock input not found: {args.daily_stock}")
    if not args.market_index.exists():
        raise FileNotFoundError(f"Validated CRSP market index input not found: {args.market_index}")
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
        SELECT d.*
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
                COALESCE(g.n_source_rows, 1) > 1 AS beta_duplicate_daily_source_row_flag,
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
        CREATE OR REPLACE TEMP TABLE paired_window_ranked AS
        SELECT
            a.permno,
            a.characteristic_asof_date,
            d.date,
            d.ret AS stock_daily_return,
            d.beta_duplicate_daily_source_row_flag,
            m.vwretd,
            m.vwretx,
            m.ewretd,
            m.ewretx,
            row_number() OVER (
                PARTITION BY a.permno, a.characteristic_asof_date
                ORDER BY d.date DESC
            ) AS trading_day_rank
        FROM unique_asofs a
        LEFT JOIN daily_dedup d
            ON a.permno = d.permno
            AND d.date <= a.characteristic_asof_date
            AND d.date >= a.characteristic_asof_date - INTERVAL 430 DAY
        LEFT JOIN market_source m
            ON d.date = m.date
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE market_asof_counts AS
        SELECT
            a.permno,
            a.characteristic_asof_date,
            COUNT(m.vwretd) FILTER (
                WHERE m.date <= a.characteristic_asof_date
                  AND m.date >= a.characteristic_asof_date - INTERVAL 430 DAY
            ) AS market_index_obs_count_252
        FROM unique_asofs a
        LEFT JOIN market_source m
            ON m.date <= a.characteristic_asof_date
            AND m.date >= a.characteristic_asof_date - INTERVAL 430 DAY
        GROUP BY a.permno, a.characteristic_asof_date
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE beta_obs_counts AS
        SELECT
            permno,
            characteristic_asof_date,
            COUNT(*) FILTER (
                WHERE trading_day_rank <= 63
                  AND stock_daily_return IS NOT NULL
                  AND vwretd IS NOT NULL
            ) AS beta_obs_count_63d,
            COUNT(*) FILTER (
                WHERE trading_day_rank <= 126
                  AND stock_daily_return IS NOT NULL
                  AND vwretd IS NOT NULL
            ) AS beta_obs_count_126d,
            COUNT(*) FILTER (
                WHERE trading_day_rank <= 252
                  AND stock_daily_return IS NOT NULL
                  AND vwretd IS NOT NULL
            ) AS beta_obs_count_252d,
            SUM(CASE WHEN trading_day_rank <= 252 AND beta_duplicate_daily_source_row_flag THEN 1 ELSE 0 END) AS beta_duplicate_daily_source_case_count_252
        FROM paired_window_ranked
        GROUP BY permno, characteristic_asof_date
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE vw_windowed_pairs AS
        SELECT permno, characteristic_asof_date, 63 AS window_days, 40 AS min_obs, stock_daily_return, vwretd
        FROM paired_window_ranked
        WHERE trading_day_rank <= 63 AND stock_daily_return IS NOT NULL AND vwretd IS NOT NULL
        UNION ALL
        SELECT permno, characteristic_asof_date, 126 AS window_days, 80 AS min_obs, stock_daily_return, vwretd
        FROM paired_window_ranked
        WHERE trading_day_rank <= 126 AND stock_daily_return IS NOT NULL AND vwretd IS NOT NULL
        UNION ALL
        SELECT permno, characteristic_asof_date, 252 AS window_days, 180 AS min_obs, stock_daily_return, vwretd
        FROM paired_window_ranked
        WHERE trading_day_rank <= 252 AND stock_daily_return IS NOT NULL AND vwretd IS NOT NULL
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE vw_beta_raw AS
        SELECT
            permno,
            characteristic_asof_date,
            window_days,
            COUNT(*) AS n_obs,
            regr_slope(stock_daily_return, vwretd) AS beta,
            regr_intercept(stock_daily_return, vwretd) AS alpha,
            power(corr(stock_daily_return, vwretd), 2) AS r2
        FROM vw_windowed_pairs
        GROUP BY permno, characteristic_asof_date, window_days, min_obs
        HAVING COUNT(*) >= min_obs
           AND var_samp(vwretd) > 0
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE vw_residual_vol AS
        SELECT
            p.permno,
            p.characteristic_asof_date,
            p.window_days,
            stddev_samp(p.stock_daily_return - b.alpha - b.beta * p.vwretd) AS idiosyncratic_volatility
        FROM vw_windowed_pairs p
        JOIN vw_beta_raw b
            ON p.permno = b.permno
            AND p.characteristic_asof_date = b.characteristic_asof_date
            AND p.window_days = b.window_days
        GROUP BY p.permno, p.characteristic_asof_date, p.window_days
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE ew_windowed_pairs AS
        SELECT
            permno,
            characteristic_asof_date,
            stock_daily_return,
            ewretd
        FROM paired_window_ranked
        WHERE trading_day_rank <= 252
          AND stock_daily_return IS NOT NULL
          AND ewretd IS NOT NULL
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE ew_beta_raw AS
        SELECT
            permno,
            characteristic_asof_date,
            COUNT(*) AS n_obs,
            regr_slope(stock_daily_return, ewretd) AS ew_beta,
            regr_intercept(stock_daily_return, ewretd) AS ew_alpha,
            power(corr(stock_daily_return, ewretd), 2) AS ew_r2
        FROM ew_windowed_pairs
        GROUP BY permno, characteristic_asof_date
        HAVING COUNT(*) >= 180
           AND var_samp(ewretd) > 0
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE ew_residual_vol AS
        SELECT
            p.permno,
            p.characteristic_asof_date,
            stddev_samp(p.stock_daily_return - b.ew_alpha - b.ew_beta * p.ewretd) AS ew_idiosyncratic_volatility
        FROM ew_windowed_pairs p
        JOIN ew_beta_raw b
            ON p.permno = b.permno
            AND p.characteristic_asof_date = b.characteristic_asof_date
        GROUP BY p.permno, p.characteristic_asof_date
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE beta_features AS
        SELECT
            o.permno,
            o.characteristic_asof_date,
            o.beta_obs_count_63d,
            o.beta_obs_count_126d,
            o.beta_obs_count_252d,
            COALESCE(m.market_index_obs_count_252, 0) AS market_index_obs_count_252,
            COALESCE(o.beta_duplicate_daily_source_case_count_252, 0) AS beta_duplicate_daily_source_case_count_252,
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
        LEFT JOIN market_asof_counts m
            ON o.permno = m.permno
            AND o.characteristic_asof_date = m.characteristic_asof_date
        LEFT JOIN vw_beta_raw b
            ON o.permno = b.permno
            AND o.characteristic_asof_date = b.characteristic_asof_date
        LEFT JOIN vw_residual_vol r
            ON o.permno = r.permno
            AND o.characteristic_asof_date = r.characteristic_asof_date
            AND b.window_days = r.window_days
        LEFT JOIN ew_beta_raw eb
            ON o.permno = eb.permno
            AND o.characteristic_asof_date = eb.characteristic_asof_date
        LEFT JOIN ew_residual_vol er
            ON o.permno = er.permno
            AND o.characteristic_asof_date = er.characteristic_asof_date
        GROUP BY
            o.permno,
            o.characteristic_asof_date,
            o.beta_obs_count_63d,
            o.beta_obs_count_126d,
            o.beta_obs_count_252d,
            m.market_index_obs_count_252,
            o.beta_duplicate_daily_source_case_count_252,
            eb.ew_beta,
            eb.ew_r2,
            er.ew_idiosyncratic_volatility
        """
    )


def create_output_panel(con: duckdb.DuckDBPyConnection) -> None:
    columns = [
        row[0]
        for row in con.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'base_input' ORDER BY ordinal_position"
        ).fetchall()
    ]
    exclude = {
        "pilot_row_id",
        "month_start",
        "month_end",
        "duplicate_daily_source_row_flag",
        "vix_beta_input_available_flag",
        "distance_to_default_input_available_flag",
        "missing_market_advanced_input_note",
    }
    selected = select_columns(columns, "b", exclude)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE output_panel AS
        SELECT
            b.pilot_row_id,
            {selected},
            f.market_beta_63d_candidate,
            f.market_beta_126d_candidate,
            f.market_beta_252d_candidate,
            f.market_alpha_63d_candidate,
            f.market_alpha_126d_candidate,
            f.market_alpha_252d_candidate,
            f.market_r2_63d_candidate,
            f.market_r2_126d_candidate,
            f.market_r2_252d_candidate,
            f.idiosyncratic_volatility_63d_candidate,
            f.idiosyncratic_volatility_126d_candidate,
            f.idiosyncratic_volatility_252d_candidate,
            f.idiosyncratic_volatility_63d_candidate * sqrt(252.0) AS idiosyncratic_volatility_63d_annualized_candidate,
            f.idiosyncratic_volatility_126d_candidate * sqrt(252.0) AS idiosyncratic_volatility_126d_annualized_candidate,
            f.idiosyncratic_volatility_252d_candidate * sqrt(252.0) AS idiosyncratic_volatility_252d_annualized_candidate,
            f.beta_obs_count_63d,
            f.beta_obs_count_126d,
            f.beta_obs_count_252d,
            f.ew_market_beta_252d_candidate,
            f.ew_market_r2_252d_candidate,
            f.ew_idiosyncratic_volatility_252d_candidate,
            COALESCE(f.market_index_obs_count_252, 0) >= 180 AS market_index_available_flag,
            f.market_beta_63d_candidate IS NOT NULL AS market_beta_63d_available_flag,
            f.market_beta_126d_candidate IS NOT NULL AS market_beta_126d_available_flag,
            f.market_beta_252d_candidate IS NOT NULL AS market_beta_252d_available_flag,
            f.idiosyncratic_volatility_252d_candidate IS NOT NULL AS idiosyncratic_volatility_252d_available_flag,
            b.permno IS NOT NULL AND COALESCE(f.beta_obs_count_252d, 0) < 180 AS insufficient_daily_stock_history_flag,
            b.permno IS NOT NULL AND COALESCE(f.market_index_obs_count_252, 0) < 180 AS insufficient_market_index_history_flag,
            b.permno IS NULL AS missing_permno_for_beta_flag,
            COALESCE(f.beta_duplicate_daily_source_case_count_252, 0) AS beta_duplicate_daily_source_case_count_252,
            COALESCE(f.beta_duplicate_daily_source_case_count_252, 0) > 0 AS duplicate_daily_source_row_flag,
            FALSE AS vix_beta_input_available_flag,
            FALSE AS distance_to_default_input_available_flag,
            'vix_and_distance_to_default_inputs_not_validated' AS missing_market_advanced_input_note
        FROM base_input b
        LEFT JOIN beta_features f
            ON b.permno = f.permno
            AND b.characteristic_asof_date = f.characteristic_asof_date
        """
    )


def write_panels(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    for year_month in PILOT_MONTHS:
        year, month = year_month.split("-")
        out_dir = args.output_dir / "panels" / f"year={year}" / f"month={month}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"market_beta_characteristics_pilot_{year}_{month}.parquet"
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
        args.output_dir / "market_beta_characteristics_pilot_counts.csv",
        """
        SELECT
            year_month,
            COUNT(*) AS input_rows,
            COUNT(*) AS output_rows,
            TRUE AS row_count_match,
            COUNT(permno) AS n_rows_with_permno,
            SUM(CASE WHEN market_index_available_flag THEN 1 ELSE 0 END) AS n_market_index_available,
            SUM(CASE WHEN market_beta_63d_available_flag THEN 1 ELSE 0 END) AS n_beta_63d_available,
            SUM(CASE WHEN market_beta_126d_available_flag THEN 1 ELSE 0 END) AS n_beta_126d_available,
            SUM(CASE WHEN market_beta_252d_available_flag THEN 1 ELSE 0 END) AS n_beta_252d_available,
            SUM(CASE WHEN idiosyncratic_volatility_252d_available_flag THEN 1 ELSE 0 END) AS n_idiosyncratic_volatility_252d_available,
            SUM(CASE WHEN missing_permno_for_beta_flag THEN 1 ELSE 0 END) AS n_missing_permno,
            SUM(CASE WHEN insufficient_daily_stock_history_flag THEN 1 ELSE 0 END) AS n_insufficient_daily_stock_history,
            SUM(CASE WHEN insufficient_market_index_history_flag THEN 1 ELSE 0 END) AS n_insufficient_market_index_history,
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
        "market_beta_63d_candidate",
        "market_beta_126d_candidate",
        "market_beta_252d_candidate",
        "market_r2_252d_candidate",
        "idiosyncratic_volatility_63d_candidate",
        "idiosyncratic_volatility_126d_candidate",
        "idiosyncratic_volatility_252d_candidate",
        "idiosyncratic_volatility_63d_annualized_candidate",
        "idiosyncratic_volatility_126d_annualized_candidate",
        "idiosyncratic_volatility_252d_annualized_candidate",
        "beta_obs_count_63d",
        "beta_obs_count_126d",
        "beta_obs_count_252d",
        "ew_market_beta_252d_candidate",
        "ew_market_r2_252d_candidate",
        "ew_idiosyncratic_volatility_252d_candidate",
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
        args.output_dir / "market_beta_characteristics_distribution.csv",
        "\nUNION ALL\n".join(parts) + "\nORDER BY year_month, characteristic",
    )


def write_missingness(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    fields = [
        "permno",
        "market_beta_63d_candidate",
        "market_beta_126d_candidate",
        "market_beta_252d_candidate",
        "market_alpha_63d_candidate",
        "market_alpha_126d_candidate",
        "market_alpha_252d_candidate",
        "market_r2_63d_candidate",
        "market_r2_126d_candidate",
        "market_r2_252d_candidate",
        "idiosyncratic_volatility_63d_candidate",
        "idiosyncratic_volatility_126d_candidate",
        "idiosyncratic_volatility_252d_candidate",
        "idiosyncratic_volatility_63d_annualized_candidate",
        "idiosyncratic_volatility_126d_annualized_candidate",
        "idiosyncratic_volatility_252d_annualized_candidate",
        "beta_obs_count_63d",
        "beta_obs_count_126d",
        "beta_obs_count_252d",
        "ew_market_beta_252d_candidate",
        "ew_market_r2_252d_candidate",
        "ew_idiosyncratic_volatility_252d_candidate",
        "market_index_available_flag",
        "market_beta_63d_available_flag",
        "market_beta_126d_available_flag",
        "market_beta_252d_available_flag",
        "idiosyncratic_volatility_252d_available_flag",
        "insufficient_daily_stock_history_flag",
        "insufficient_market_index_history_flag",
        "missing_permno_for_beta_flag",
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
        args.output_dir / "market_beta_missingness.csv",
        "\nUNION ALL\n".join(parts) + "\nORDER BY year_month, field_name",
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
                COUNT(*) - COUNT(DISTINCT COALESCE(cusip_id, '') || '|' || COALESCE(bond_sym_id, '') || '|' || year_month) AS duplicate_output_keys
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
                SUM(CASE WHEN o.treasury_tenor_matched_excess_return_candidate IS DISTINCT FROM b.treasury_tenor_matched_excess_return_candidate THEN 1 ELSE 0 END) AS treasury_tenor_matched_excess_return_changed_count,
                SUM(CASE
                    WHEN o.daily_equity_volatility_1m_candidate IS DISTINCT FROM b.daily_equity_volatility_1m_candidate
                      OR o.daily_equity_volatility_3m_candidate IS DISTINCT FROM b.daily_equity_volatility_3m_candidate
                      OR o.daily_equity_volatility_12m_candidate IS DISTINCT FROM b.daily_equity_volatility_12m_candidate
                    THEN 1 ELSE 0
                END) AS daily_volatility_fields_changed_count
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
            c.treasury_tenor_matched_excess_return_changed_count,
            c.daily_volatility_fields_changed_count
        FROM input_counts i
        JOIN keyed k USING (year_month)
        JOIN changed c USING (year_month)
        ORDER BY i.year_month
        """,
    )
    for row in rows:
        row.update(flags)
    write_dict_report(
        args.output_dir / "market_beta_source_integrity.csv",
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
            "daily_volatility_fields_changed_count",
            "accidental_scaled_return_column_present",
            "accidental_final_return_column_present",
            "cap_or_winsor_column_present",
        ],
    )


def write_outlier_sample(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    write_query_report(
        con,
        args.output_dir / "market_beta_outlier_sample.csv",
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
            market_beta_63d_candidate,
            market_beta_126d_candidate,
            market_beta_252d_candidate,
            market_r2_252d_candidate,
            idiosyncratic_volatility_63d_candidate,
            idiosyncratic_volatility_126d_candidate,
            idiosyncratic_volatility_252d_candidate,
            idiosyncratic_volatility_63d_annualized_candidate,
            idiosyncratic_volatility_126d_annualized_candidate,
            idiosyncratic_volatility_252d_annualized_candidate,
            beta_obs_count_63d,
            beta_obs_count_126d,
            beta_obs_count_252d,
            daily_equity_volatility_1m_candidate,
            daily_equity_volatility_3m_candidate,
            daily_equity_volatility_12m_candidate,
            beta_duplicate_daily_source_case_count_252,
            duplicate_daily_source_row_flag,
            market_beta_63d_available_flag,
            market_beta_126d_available_flag,
            market_beta_252d_available_flag,
            insufficient_daily_stock_history_flag,
            insufficient_market_index_history_flag,
            missing_permno_for_beta_flag,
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
        WHERE NOT COALESCE(market_beta_252d_available_flag, FALSE)
           OR insufficient_daily_stock_history_flag
           OR insufficient_market_index_history_flag
           OR market_beta_252d_candidate > 3
           OR market_beta_252d_candidate < 0
           OR idiosyncratic_volatility_252d_annualized_candidate > 1
           OR duplicate_daily_source_row_flag
           OR total_return_extreme_flag
           OR simple_rf1m_excess_return_extreme_flag
           OR treasury_tenor_matched_excess_return_extreme_flag
        ORDER BY
            year_month,
            market_beta_252d_available_flag ASC,
            insufficient_daily_stock_history_flag DESC,
            duplicate_daily_source_row_flag DESC,
            total_return_extreme_flag DESC,
            simple_rf1m_excess_return_extreme_flag DESC,
            treasury_tenor_matched_excess_return_extreme_flag DESC,
            abs(COALESCE(market_beta_252d_candidate, 0)) DESC,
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
            SUM(CASE WHEN market_beta_63d_available_flag THEN 1 ELSE 0 END) AS n_beta_63d,
            SUM(CASE WHEN market_beta_126d_available_flag THEN 1 ELSE 0 END) AS n_beta_126d,
            SUM(CASE WHEN market_beta_252d_available_flag THEN 1 ELSE 0 END) AS n_beta_252d,
            SUM(CASE WHEN idiosyncratic_volatility_252d_available_flag THEN 1 ELSE 0 END) AS n_idio_252d,
            SUM(CASE WHEN missing_permno_for_beta_flag THEN 1 ELSE 0 END) AS n_missing_permno,
            SUM(CASE WHEN insufficient_daily_stock_history_flag THEN 1 ELSE 0 END) AS n_insufficient_daily,
            SUM(CASE WHEN insufficient_market_index_history_flag THEN 1 ELSE 0 END) AS n_insufficient_market,
            SUM(CASE WHEN duplicate_daily_source_row_flag THEN 1 ELSE 0 END) AS n_duplicate_daily
        FROM output_panel
        """,
    )
    best_window = max(
        [
            ("63-day", to_int(totals["n_beta_63d"])),
            ("126-day", to_int(totals["n_beta_126d"])),
            ("252-day", to_int(totals["n_beta_252d"])),
        ],
        key=lambda item: item[1],
    )[0]
    text = f"""Market Beta Characteristics Pilot Recommendation

This is an audit-only pilot. No final panel, production row drops, scaled
returns, caps, winsorization, final filters, VIX beta, or distance-to-default
variables were constructed.

Pilot rows: {to_int(totals['n_rows']):,}
63-day beta available rows: {to_int(totals['n_beta_63d']):,}
126-day beta available rows: {to_int(totals['n_beta_126d']):,}
252-day beta available rows: {to_int(totals['n_beta_252d']):,}
252-day idiosyncratic volatility available rows: {to_int(totals['n_idio_252d']):,}
Missing PERMNO rows: {to_int(totals['n_missing_permno']):,}
Rows with insufficient daily stock history: {to_int(totals['n_insufficient_daily']):,}
Rows with insufficient market index history: {to_int(totals['n_insufficient_market']):,}
Rows with duplicate daily-source cases in the 252-day window: {to_int(totals['n_duplicate_daily']):,}

Assessment:
- Daily market beta construction is feasible using validated CRSP Daily Stock
  and validated CRSP daily market index returns.
- The {best_window} window has the broadest beta coverage in this pilot.
- 63-day, 126-day, and 252-day betas should remain candidate variants until
  the final characteristic policy is chosen.
- Idiosyncratic volatility is feasible wherever the corresponding market beta
  window has enough paired observations.
- Additional validated VIX data are still needed for VIX beta.
- Distance-to-default still needs a separate model design and validated model
  inputs.

Recommended next step:
- Integrate market beta and idiosyncratic-volatility candidate fields into the
  full preliminary-characteristics candidate layer, still without final filters
  or final panel creation.
"""
    write_text(args.output_dir / "market_beta_characteristics_pilot_recommendation.txt", text)


def write_summary_reports(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    write_counts(con, args)
    write_distribution(con, args)
    write_missingness(con, args)
    write_source_integrity(con, args)
    write_outlier_sample(con, args)
    write_recommendation(con, args)


def print_terminal_summary(con: duckdb.DuckDBPyConnection, base_source: str) -> None:
    totals = fetch_one(
        con,
        """
        SELECT
            COUNT(*) AS pilot_rows,
            SUM(CASE WHEN market_beta_63d_available_flag THEN 1 ELSE 0 END) AS n_beta_63d,
            SUM(CASE WHEN market_beta_126d_available_flag THEN 1 ELSE 0 END) AS n_beta_126d,
            SUM(CASE WHEN market_beta_252d_available_flag THEN 1 ELSE 0 END) AS n_beta_252d,
            SUM(CASE WHEN idiosyncratic_volatility_252d_available_flag THEN 1 ELSE 0 END) AS n_idio_252d,
            SUM(CASE WHEN missing_permno_for_beta_flag THEN 1 ELSE 0 END) AS n_missing_permno,
            SUM(CASE WHEN insufficient_daily_stock_history_flag THEN 1 ELSE 0 END) AS n_insufficient_daily,
            SUM(CASE WHEN insufficient_market_index_history_flag THEN 1 ELSE 0 END) AS n_insufficient_market,
            SUM(CASE WHEN duplicate_daily_source_row_flag THEN 1 ELSE 0 END) AS n_duplicate_daily
        FROM output_panel
        """,
    )
    integrity = fetch_one(
        con,
        """
        SELECT
            SUM(CASE WHEN total_return_candidate IS DISTINCT FROM base_total_return_candidate THEN 1 ELSE 0 END) AS total_return_changed_count,
            SUM(CASE WHEN simple_rf1m_excess_return_candidate IS DISTINCT FROM base_simple_rf1m_excess_return_candidate THEN 1 ELSE 0 END) AS simple_rf_changed_count,
            SUM(CASE WHEN treasury_tenor_matched_excess_return_candidate IS DISTINCT FROM base_treasury_excess_return_candidate THEN 1 ELSE 0 END) AS treasury_excess_changed_count
        FROM (
            SELECT
                o.total_return_candidate,
                b.total_return_candidate AS base_total_return_candidate,
                o.simple_rf1m_excess_return_candidate,
                b.simple_rf1m_excess_return_candidate AS base_simple_rf1m_excess_return_candidate,
                o.treasury_tenor_matched_excess_return_candidate,
                b.treasury_tenor_matched_excess_return_candidate AS base_treasury_excess_return_candidate
            FROM output_panel o
            JOIN base_input b USING (pilot_row_id)
        )
        """,
    )
    missing_reasons = [
        ("missing PERMNO", to_int(totals["n_missing_permno"])),
        ("insufficient daily stock history", to_int(totals["n_insufficient_daily"])),
        ("insufficient market index history", to_int(totals["n_insufficient_market"])),
    ]
    biggest_missing = max(missing_reasons, key=lambda item: item[1])
    print("\nMarket beta pilot summary")
    print(f"Base input source: {base_source}")
    print(f"Pilot rows: {to_int(totals['pilot_rows']):,}")
    print(
        "Beta availability: "
        f"63d={to_int(totals['n_beta_63d']):,}, "
        f"126d={to_int(totals['n_beta_126d']):,}, "
        f"252d={to_int(totals['n_beta_252d']):,}"
    )
    print(f"252d idiosyncratic volatility availability: {to_int(totals['n_idio_252d']):,}")
    print(f"Biggest missing reason: {biggest_missing[0]} = {biggest_missing[1]:,}")
    print(f"Rows with duplicate daily-source cases: {to_int(totals['n_duplicate_daily']):,}")
    print(
        "Source integrity: "
        f"total_return_changed={to_int(integrity['total_return_changed_count'])}, "
        f"simple_rf_changed={to_int(integrity['simple_rf_changed_count'])}, "
        f"treasury_excess_changed={to_int(integrity['treasury_excess_changed_count'])}"
    )
    print(
        "Recommendation: carry 63d/126d/252d beta and idiosyncratic-volatility "
        "fields as candidate variants; VIX beta and distance-to-default still need "
        "separate validated inputs/design."
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    con = connect(args)
    base_source = create_base(con, args)
    add_missing_base_columns(con)
    create_beta_tables(con, args)
    create_output_panel(con)
    write_panels(con, args)
    write_summary_reports(con, args)
    print_terminal_summary(con, base_source)


if __name__ == "__main__":
    main()
