#!/usr/bin/env python3
"""Audit link-resolution policies and characteristic sample waterfalls.

Read-only audit. This script writes feasibility reports only. It does not write
a final return panel, drop production rows, apply final filters, construct
scaled returns, cap/winsorize returns, or modify candidate files.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import duckdb


POLICY_VARIANT = "baseline_median_w5_10_200"
TARGET_START = "2003-08"
TARGET_END = "2020-09"
PAPER_ROWS = 144_933
PAPER_BONDS = 4_380


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit link-resolution and characteristic sample feasibility."
    )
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
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/link_resolution_characteristic_sample"),
    )
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_link_resolution_characteristic_duckdb"),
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


def configure_duckdb(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    args.duckdb_temp_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET memory_limit = {qstr(args.duckdb_memory_limit)}")
    con.execute(f"SET temp_directory = {qstr(args.duckdb_temp_dir)}")
    con.execute("SET preserve_insertion_order = false")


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


def metric_row(
    con: duckdb.DuckDBPyConnection,
    label: str,
    relation_sql: str,
    notes: str,
) -> dict[str, Any]:
    row = fetch_one(
        con,
        f"""
        SELECT
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
            COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id,
            COUNT(DISTINCT cusip6) AS n_unique_cusip6,
            COUNT(DISTINCT permno) AS n_unique_permno,
            COUNT(DISTINCT permco) AS n_unique_permco,
            COUNT(DISTINCT gvkey) AS n_unique_gvkey,
            SUM(CASE WHEN COALESCE(n_active_bond_links, 0) > 1 THEN 1 ELSE 0 END) AS n_multiple_bond_crsp_link_rows,
            SUM(CASE WHEN COALESCE(n_active_gvkey, 0) > 1 THEN 1 ELSE 0 END) AS n_multiple_ccm_link_rows,
            SUM(CASE WHEN COALESCE(unresolved_multiple_flag, FALSE) THEN 1 ELSE 0 END) AS n_unresolved_multiple_rows
        FROM ({relation_sql})
        """
    )
    row.update(
        {
            "policy_or_step": label,
            "difference_vs_paper_rows": to_int(row["n_rows"]) - PAPER_ROWS,
            "difference_vs_paper_bonds": to_int(row["n_unique_cusip_id"]) - PAPER_BONDS,
            "notes": notes,
        }
    )
    return row


def create_inputs(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    excess_glob = (
        args.excess_return_root
        / "year=*"
        / "month=*"
        / f"policy_variant={POLICY_VARIANT}"
        / f"trace_excess_return_candidates_*_{POLICY_VARIANT}.parquet"
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE baseline AS
        SELECT
            row_number() OVER (ORDER BY year_month, cusip_id, bond_sym_id) AS baseline_row_id,
            *,
            CAST(strptime(year_month || '-01', '%Y-%m-%d') AS DATE) AS month_start,
            CAST(
                date_trunc('month', strptime(year_month || '-01', '%Y-%m-%d'))
                + INTERVAL 1 MONTH - INTERVAL 1 DAY
                AS DATE
            ) AS month_end,
            UPPER(TRIM(cusip_id)) AS join_cusip,
            substr(UPPER(TRIM(cusip_id)), 1, 6) AS cusip6,
            COALESCE(NULLIF(TRIM(begin_grade), ''), NULLIF(TRIM(end_grade), '')) AS grade_for_audit,
            (
                COALESCE(NULLIF(TRIM(begin_grade), ''), NULLIF(TRIM(end_grade), '')) IS NOT NULL
                AND UPPER(COALESCE(NULLIF(TRIM(begin_grade), ''), NULLIF(TRIM(end_grade), '')))
                    NOT IN ('UNKNOWN', 'MISSING', 'NA', 'N/A', 'NULL')
            ) AS known_grade_flag,
            (
                begin_cpn_rt IS NOT NULL
                AND end_cpn_rt IS NOT NULL
                AND begin_cpn_type_cd IS NOT NULL
                AND end_cpn_type_cd IS NOT NULL
            ) AS coupon_fields_available_flag
        FROM read_parquet({qstr(excess_glob)}, union_by_name=true, hive_partitioning=false)
        WHERE policy_variant = {qstr(POLICY_VARIANT)}
          AND year_month BETWEEN {qstr(TARGET_START)} AND {qstr(TARGET_END)}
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
        CREATE OR REPLACE TEMP TABLE monthly_stock_raw AS
        SELECT
            TRY_CAST(permno AS BIGINT) AS permno,
            TRY_CAST(permco AS BIGINT) AS permco,
            year_month,
            CAST(strptime(year_month || '-01', '%Y-%m-%d') AS DATE) AS month_start,
            TRY_CAST(crsp_month_end_date AS DATE) AS crsp_month_end_date,
            TRY_CAST(ret AS DOUBLE) AS crsp_ret,
            TRY_CAST(prc AS DOUBLE) AS crsp_price,
            TRY_CAST(shrout AS DOUBLE) AS crsp_shrout,
            TRY_CAST(market_equity_raw_prc_shrout AS DOUBLE) AS market_equity,
            TRY_CAST(shrcd AS BIGINT) AS shrcd,
            TRY_CAST(exchcd AS BIGINT) AS exchcd,
            TRY_CAST(siccd AS BIGINT) AS siccd,
            UPPER(TRIM(cusip)) AS monthly_cusip,
            UPPER(TRIM(ncusip)) AS monthly_ncusip
        FROM read_csv_auto({qstr(args.crsp_monthly_stock)}, all_varchar=true)
        WHERE TRY_CAST(permno AS BIGINT) IS NOT NULL
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE monthly_stock AS
        SELECT
            permno,
            year_month,
            ANY_VALUE(permco) AS permco,
            MAX(month_start) AS month_start,
            MAX(crsp_ret) AS crsp_ret,
            MAX(crsp_price) AS crsp_price,
            MAX(crsp_shrout) AS crsp_shrout,
            MAX(market_equity) AS market_equity,
            MAX(shrcd) AS shrcd,
            MAX(exchcd) AS exchcd,
            MAX(siccd) AS siccd,
            string_agg(DISTINCT monthly_cusip, '|') FILTER (WHERE monthly_cusip IS NOT NULL AND monthly_cusip <> '') AS monthly_cusips,
            string_agg(DISTINCT monthly_ncusip, '|') FILTER (WHERE monthly_ncusip IS NOT NULL AND monthly_ncusip <> '') AS monthly_ncusips,
            COUNT(*) AS n_crsp_monthly_rows
        FROM monthly_stock_raw
        GROUP BY permno, year_month
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE stock_header AS
        SELECT * FROM read_csv_auto({qstr(args.crsp_stock_header)}, all_varchar=true)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE stock_events_names AS
        SELECT * FROM read_csv_auto({qstr(args.crsp_stock_events_names)}, all_varchar=true)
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
            TRY_CAST(sic AS BIGINT) AS ccm_sic,
            TRY_CAST(source_row_number AS BIGINT) AS source_row_number
        FROM read_csv_auto({qstr(args.ccm_link)}, all_varchar=true)
        WHERE TRY_CAST(permno AS BIGINT) IS NOT NULL
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE funda AS
        SELECT *
        FROM read_csv_auto({qstr(args.compustat_annual)}, all_varchar=true)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE fundq AS
        SELECT *
        FROM read_csv_auto({qstr(args.compustat_quarterly)}, all_varchar=true)
        """
    )


def create_link_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE active_bond_links AS
        SELECT
            b.baseline_row_id,
            b.year_month,
            b.month_start,
            b.month_end,
            b.cusip_id,
            b.bond_sym_id,
            b.cusip6,
            l.permno,
            l.permco,
            l.link_startdt,
            l.link_enddt,
            l.source_row_number,
            ms.permno IS NOT NULL AS has_crsp_monthly_same_month
        FROM baseline b
        JOIN bond_crsp_link l
            ON b.join_cusip = l.bond_cusip
            AND b.month_end BETWEEN l.link_startdt AND l.link_enddt
        LEFT JOIN monthly_stock ms
            ON l.permno = ms.permno
            AND b.year_month = ms.year_month
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE active_bond_counts AS
        SELECT
            baseline_row_id,
            COUNT(*) AS n_active_bond_links,
            COUNT(*) FILTER (WHERE has_crsp_monthly_same_month) AS n_active_bond_links_with_crsp,
            COUNT(DISTINCT permno) AS n_active_permno
        FROM active_bond_links
        GROUP BY baseline_row_id
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE singleton_bond_link AS
        SELECT a.*, c.n_active_bond_links, FALSE AS unresolved_multiple_flag
        FROM active_bond_links a
        JOIN active_bond_counts c USING (baseline_row_id)
        WHERE c.n_active_bond_links = 1
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE preferred_bond_link AS
        WITH ranked AS (
            SELECT
                a.*,
                c.n_active_bond_links,
                c.n_active_bond_links_with_crsp,
                CASE
                    WHEN c.n_active_bond_links_with_crsp > 1 THEN TRUE
                    WHEN c.n_active_bond_links_with_crsp = 0 AND c.n_active_bond_links > 1 THEN TRUE
                    ELSE FALSE
                END AS unresolved_multiple_flag,
                row_number() OVER (
                    PARTITION BY a.baseline_row_id
                    ORDER BY
                        a.has_crsp_monthly_same_month DESC,
                        a.link_enddt DESC,
                        a.link_startdt DESC,
                        a.permno,
                        a.permco,
                        a.source_row_number
                ) AS rn
            FROM active_bond_links a
            JOIN active_bond_counts c USING (baseline_row_id)
        )
        SELECT *
        FROM ranked
        WHERE rn = 1
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE preferred_permno_base AS
        SELECT
            b.*,
            p.permno,
            p.permco,
            COALESCE(p.n_active_bond_links, 0) AS n_active_bond_links,
            COALESCE(p.unresolved_multiple_flag, FALSE) AS unresolved_bond_multiple_flag,
            p.permno IS NOT NULL AS preferred_bond_link_available_flag,
            ms.crsp_ret,
            ms.crsp_price,
            ms.crsp_shrout,
            ms.market_equity,
            ms.shrcd,
            ms.exchcd,
            ms.siccd,
            ms.monthly_cusips,
            ms.monthly_ncusips,
            ms.permno IS NOT NULL AS crsp_monthly_available_flag
        FROM baseline b
        LEFT JOIN preferred_bond_link p USING (baseline_row_id)
        LEFT JOIN monthly_stock ms
            ON p.permno = ms.permno
            AND b.year_month = ms.year_month
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE active_ccm_links AS
        SELECT
            b.baseline_row_id,
            b.year_month,
            b.month_end,
            b.cusip_id,
            b.bond_sym_id,
            b.cusip6,
            b.permno,
            b.permco,
            c.gvkey,
            c.linktype,
            c.linkprim,
            c.linkdt,
            c.linkenddt_filled,
            c.ccm_sic,
            c.source_row_number,
            CASE WHEN c.linkprim = 'P' THEN 0 WHEN c.linkprim = 'C' THEN 1 ELSE 2 END AS linkprim_priority,
            CASE WHEN c.linktype = 'LC' THEN 0 WHEN c.linktype = 'LU' THEN 1 WHEN c.linktype = 'LS' THEN 2 ELSE 3 END AS linktype_priority
        FROM preferred_permno_base b
        JOIN ccm_link c
            ON b.permno = c.permno
            AND c.usable_ccm_link_flag
            AND b.month_end BETWEEN c.linkdt AND c.linkenddt_filled
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE active_ccm_counts AS
        WITH min_priority AS (
            SELECT baseline_row_id, MIN(linkprim_priority) AS min_linkprim_priority
            FROM active_ccm_links
            GROUP BY baseline_row_id
        )
        SELECT
            a.baseline_row_id,
            COUNT(*) AS n_active_ccm_links,
            COUNT(DISTINCT a.gvkey) AS n_active_gvkey,
            COUNT(DISTINCT a.gvkey) FILTER (
                WHERE a.linkprim_priority = p.min_linkprim_priority
            ) AS n_top_priority_gvkey
        FROM active_ccm_links a
        JOIN min_priority p USING (baseline_row_id)
        GROUP BY a.baseline_row_id
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE singleton_ccm_link AS
        SELECT a.*, c.n_active_ccm_links, c.n_active_gvkey, FALSE AS unresolved_multiple_flag
        FROM active_ccm_links a
        JOIN active_ccm_counts c USING (baseline_row_id)
        WHERE c.n_active_gvkey = 1
        QUALIFY row_number() OVER (
            PARTITION BY a.baseline_row_id
            ORDER BY a.linkprim_priority, a.linktype_priority, a.linkdt DESC, a.linkenddt_filled DESC, a.source_row_number
        ) = 1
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
                c.n_top_priority_gvkey > 1 AS unresolved_multiple_flag,
                row_number() OVER (
                    PARTITION BY a.baseline_row_id
                    ORDER BY
                        a.linkprim_priority,
                        a.linktype_priority,
                        a.linkdt DESC,
                        a.linkenddt_filled DESC,
                        a.gvkey,
                        a.source_row_number
                ) AS rn
            FROM active_ccm_links a
            JOIN active_ccm_counts c USING (baseline_row_id)
        )
        SELECT *
        FROM ranked
        WHERE rn = 1
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE linked_base AS
        SELECT
            b.*,
            c.gvkey,
            c.linktype AS ccm_linktype,
            c.linkprim AS ccm_linkprim,
            c.linkdt AS ccm_linkdt,
            c.linkenddt_filled AS ccm_linkenddt_filled,
            COALESCE(c.n_active_ccm_links, 0) AS n_active_ccm_links,
            COALESCE(c.n_active_gvkey, 0) AS n_active_gvkey,
            COALESCE(c.unresolved_multiple_flag, FALSE) AS unresolved_ccm_multiple_flag,
            (
                COALESCE(b.unresolved_bond_multiple_flag, FALSE)
                OR COALESCE(c.unresolved_multiple_flag, FALSE)
            ) AS unresolved_multiple_flag
        FROM preferred_permno_base b
        LEFT JOIN preferred_ccm_link c USING (baseline_row_id)
        """
    )


def create_compustat_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE annual_lag_policies AS
        SELECT * FROM (VALUES ('annual_3m_lag', 3), ('annual_6m_lag', 6))
            AS t(lag_policy, lag_months)
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE quarterly_lag_policies AS
        SELECT * FROM (
            VALUES ('quarterly_1m_lag', 1), ('quarterly_2m_lag', 2), ('quarterly_3m_lag', 3)
        ) AS t(lag_policy, lag_months)
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE annual_candidates AS
        SELECT
            b.baseline_row_id,
            b.year_month,
            b.month_end,
            b.gvkey,
            p.lag_policy,
            p.lag_months,
            TRY_CAST(f.datadate AS DATE) AS datadate,
            f.indfmt,
            f.datafmt,
            f.popsrc,
            f.consol,
            f.currency,
            f.company_status,
            TRY_CAST(f.sic AS BIGINT) AS comp_sic,
            TRY_CAST(f.assets AS DOUBLE) AS assets,
            TRY_CAST(f.liabilities AS DOUBLE) AS liabilities,
            TRY_CAST(f.debt_current AS DOUBLE) AS debt_current,
            TRY_CAST(f.debt_long_term AS DOUBLE) AS debt_long_term,
            TRY_CAST(f.debt_total_candidate AS DOUBLE) AS debt_total,
            TRY_CAST(f.sales AS DOUBLE) AS sales,
            TRY_CAST(f.ebitda AS DOUBLE) AS ebitda,
            TRY_CAST(f.oibdp AS DOUBLE) AS oibdp,
            TRY_CAST(f.income AS DOUBLE) AS income,
            TRY_CAST(f.book_equity AS DOUBLE) AS book_equity,
            TRY_CAST(f.shares AS DOUBLE) AS shares,
            TRY_CAST(f.price AS DOUBLE) AS price,
            TRY_CAST(f.market_value AS DOUBLE) AS market_value,
            TRY_CAST(f.market_equity_price_shares_candidate AS DOUBLE) AS market_equity_compustat,
            TRY_CAST(f.source_row_number AS BIGINT) AS source_row_number,
            (
                f.datafmt = 'STD'
                AND f.consol = 'C'
                AND (f.popsrc IS NULL OR f.popsrc = '' OR f.popsrc = 'D')
            ) AS standard_filter_flag,
            f.currency = 'USD' AS currency_usd_flag,
            f.indfmt = CASE WHEN TRY_CAST(f.sic AS BIGINT) BETWEEN 6000 AND 6999 THEN 'FS' ELSE 'INDL' END
                AS preferred_indfmt_by_sic_flag
        FROM linked_base b
        JOIN annual_lag_policies p ON TRUE
        JOIN funda f
            ON b.gvkey = f.gvkey
            AND TRY_CAST(f.datadate AS DATE) <= CAST(b.month_end - p.lag_months * INTERVAL '1 month' AS DATE)
            AND TRY_CAST(f.datadate AS DATE) >= CAST(b.month_end - INTERVAL '24 months' AS DATE)
        WHERE b.gvkey IS NOT NULL
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE quarterly_candidates AS
        SELECT
            b.baseline_row_id,
            b.year_month,
            b.month_end,
            b.gvkey,
            p.lag_policy,
            p.lag_months,
            TRY_CAST(q.datadate AS DATE) AS datadate,
            q.indfmt,
            q.datafmt,
            q.popsrc,
            q.consol,
            q.currency,
            q.company_status,
            TRY_CAST(q.sic AS BIGINT) AS comp_sic,
            TRY_CAST(q.assets AS DOUBLE) AS assets,
            TRY_CAST(q.liabilities AS DOUBLE) AS liabilities,
            TRY_CAST(q.debt_current AS DOUBLE) AS debt_current,
            TRY_CAST(q.debt_long_term AS DOUBLE) AS debt_long_term,
            TRY_CAST(q.debt_total_candidate AS DOUBLE) AS debt_total,
            TRY_CAST(q.sales AS DOUBLE) AS sales,
            CAST(NULL AS DOUBLE) AS ebitda,
            CAST(NULL AS DOUBLE) AS oibdp,
            TRY_CAST(q.income AS DOUBLE) AS income,
            TRY_CAST(q.book_equity AS DOUBLE) AS book_equity,
            TRY_CAST(q.shares AS DOUBLE) AS shares,
            TRY_CAST(q.price AS DOUBLE) AS price,
            TRY_CAST(q.market_value AS DOUBLE) AS market_value,
            TRY_CAST(q.market_equity_price_shares_candidate AS DOUBLE) AS market_equity_compustat,
            TRY_CAST(q.source_row_number AS BIGINT) AS source_row_number,
            (
                q.datafmt = 'STD'
                AND q.consol = 'C'
                AND (q.popsrc IS NULL OR q.popsrc = '' OR q.popsrc = 'D')
            ) AS standard_filter_flag,
            q.currency = 'USD' AS currency_usd_flag,
            q.indfmt = CASE WHEN TRY_CAST(q.sic AS BIGINT) BETWEEN 6000 AND 6999 THEN 'FS' ELSE 'INDL' END
                AS preferred_indfmt_by_sic_flag
        FROM linked_base b
        JOIN quarterly_lag_policies p ON TRUE
        JOIN fundq q
            ON b.gvkey = q.gvkey
            AND TRY_CAST(q.datadate AS DATE) <= CAST(b.month_end - p.lag_months * INTERVAL '1 month' AS DATE)
            AND TRY_CAST(q.datadate AS DATE) >= CAST(b.month_end - INTERVAL '12 months' AS DATE)
        WHERE b.gvkey IS NOT NULL
        """
    )
    for table, policy_table, prefix in [
        ("annual_candidates", "annual_lag_policies", "annual"),
        ("quarterly_candidates", "quarterly_lag_policies", "quarterly"),
    ]:
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE {prefix}_resolved AS
            WITH ranked AS (
                SELECT
                    c.*,
                    row_number() OVER (
                        PARTITION BY c.baseline_row_id, c.lag_policy
                        ORDER BY
                            c.datadate DESC,
                            c.standard_filter_flag DESC,
                            c.currency_usd_flag DESC,
                            c.preferred_indfmt_by_sic_flag DESC,
                            c.source_row_number
                    ) AS rn
                FROM {table} c
            )
            SELECT
                *,
                (
                    assets IS NOT NULL
                    AND liabilities IS NOT NULL
                    AND debt_long_term IS NOT NULL
                    AND debt_current IS NOT NULL
                    AND sales IS NOT NULL
                    AND income IS NOT NULL
                    AND book_equity IS NOT NULL
                    AND (market_value IS NOT NULL OR (shares IS NOT NULL AND price IS NOT NULL))
                ) AS core_fields_available_flag,
                (
                    assets IS NOT NULL
                    AND liabilities IS NOT NULL
                    AND debt_total IS NOT NULL
                    AND assets <> 0
                ) AS leverage_candidate_available_flag,
                (
                    debt_total IS NOT NULL
                    AND COALESCE(ebitda, oibdp) IS NOT NULL
                    AND COALESCE(ebitda, oibdp) <> 0
                ) AS debt_to_ebitda_candidate_available_flag,
                (
                    income IS NOT NULL
                    AND assets IS NOT NULL
                    AND assets <> 0
                ) AS profitability_candidate_available_flag
            FROM ranked
            WHERE rn = 1
            """
        )


def create_feature_table(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE crsp_history_features AS
        SELECT
            b.baseline_row_id,
            MAX(prev.market_equity) FILTER (
                WHERE prev.month_start = CAST(b.month_start - INTERVAL '1 month' AS DATE)
            ) AS prior_month_market_equity,
            COUNT(prev.crsp_ret) FILTER (
                WHERE prev.month_start >= CAST(b.month_start - INTERVAL '12 months' AS DATE)
                  AND prev.month_start < b.month_start
            ) AS n_prior_12m_returns,
            COUNT(prev.crsp_ret) FILTER (
                WHERE prev.month_start >= CAST(b.month_start - INTERVAL '12 months' AS DATE)
                  AND prev.month_start <= CAST(b.month_start - INTERVAL '2 months' AS DATE)
            ) AS n_prior_12_2_returns,
            CASE
                WHEN COUNT(prev.crsp_ret) FILTER (
                    WHERE prev.month_start >= CAST(b.month_start - INTERVAL '12 months' AS DATE)
                      AND prev.month_start <= CAST(b.month_start - INTERVAL '2 months' AS DATE)
                      AND prev.crsp_ret > -1
                ) >= 11
                THEN exp(SUM(ln(1 + prev.crsp_ret)) FILTER (
                    WHERE prev.month_start >= CAST(b.month_start - INTERVAL '12 months' AS DATE)
                      AND prev.month_start <= CAST(b.month_start - INTERVAL '2 months' AS DATE)
                      AND prev.crsp_ret > -1
                )) - 1
                ELSE NULL
            END AS momentum_12_2_candidate,
            CASE
                WHEN COUNT(prev.crsp_ret) FILTER (
                    WHERE prev.month_start >= CAST(b.month_start - INTERVAL '12 months' AS DATE)
                      AND prev.month_start < b.month_start
                ) >= 12
                THEN stddev_samp(prev.crsp_ret) FILTER (
                    WHERE prev.month_start >= CAST(b.month_start - INTERVAL '12 months' AS DATE)
                      AND prev.month_start < b.month_start
                )
                ELSE NULL
            END AS monthly_return_volatility_12m_candidate
        FROM linked_base b
        LEFT JOIN monthly_stock prev
            ON b.permno = prev.permno
            AND prev.month_start >= CAST(b.month_start - INTERVAL '12 months' AS DATE)
            AND prev.month_start < b.month_start
        GROUP BY b.baseline_row_id
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE feature_base AS
        SELECT
            b.*,
            h.prior_month_market_equity,
            h.n_prior_12m_returns,
            h.n_prior_12_2_returns,
            h.momentum_12_2_candidate,
            h.monthly_return_volatility_12m_candidate,
            a.datadate AS annual_6m_datadate,
            a.assets AS annual_assets,
            a.liabilities AS annual_liabilities,
            a.debt_total AS annual_debt_total,
            a.sales AS annual_sales,
            a.ebitda AS annual_ebitda,
            a.oibdp AS annual_oibdp,
            a.income AS annual_income,
            a.book_equity AS annual_book_equity,
            a.shares AS annual_shares,
            a.price AS annual_price,
            a.market_value AS annual_market_value,
            a.market_equity_compustat AS annual_market_equity_compustat,
            a.core_fields_available_flag AS annual_core_fields_available_flag,
            a.leverage_candidate_available_flag AS annual_leverage_candidate_available_flag,
            a.debt_to_ebitda_candidate_available_flag AS annual_debt_to_ebitda_candidate_available_flag,
            a.profitability_candidate_available_flag AS annual_profitability_candidate_available_flag,
            q.datadate AS quarterly_3m_datadate,
            q.assets AS quarterly_assets,
            q.liabilities AS quarterly_liabilities,
            q.debt_total AS quarterly_debt_total,
            q.sales AS quarterly_sales,
            q.income AS quarterly_income,
            q.book_equity AS quarterly_book_equity,
            q.shares AS quarterly_shares,
            q.price AS quarterly_price,
            q.market_value AS quarterly_market_value,
            q.market_equity_compustat AS quarterly_market_equity_compustat,
            q.core_fields_available_flag AS quarterly_core_fields_available_flag,
            q.leverage_candidate_available_flag AS quarterly_leverage_candidate_available_flag,
            q.profitability_candidate_available_flag AS quarterly_profitability_candidate_available_flag,
            CASE
                WHEN a.book_equity IS NOT NULL
                     AND COALESCE(b.market_equity, h.prior_month_market_equity) IS NOT NULL
                     AND COALESCE(b.market_equity, h.prior_month_market_equity) <> 0
                THEN a.book_equity / COALESCE(b.market_equity, h.prior_month_market_equity)
                ELSE NULL
            END AS annual_book_to_market_candidate,
            CASE
                WHEN a.debt_total IS NOT NULL AND a.assets IS NOT NULL AND a.assets <> 0
                THEN a.debt_total / a.assets
                ELSE NULL
            END AS annual_leverage_candidate,
            CASE
                WHEN a.debt_total IS NOT NULL AND COALESCE(a.ebitda, a.oibdp) IS NOT NULL
                     AND COALESCE(a.ebitda, a.oibdp) <> 0
                THEN a.debt_total / COALESCE(a.ebitda, a.oibdp)
                ELSE NULL
            END AS annual_debt_to_ebitda_candidate,
            CASE
                WHEN a.income IS NOT NULL AND a.assets IS NOT NULL AND a.assets <> 0
                THEN a.income / a.assets
                ELSE NULL
            END AS annual_profitability_candidate,
            CASE
                WHEN q.debt_total IS NOT NULL AND q.assets IS NOT NULL AND q.assets <> 0
                THEN q.debt_total / q.assets
                ELSE NULL
            END AS quarterly_leverage_candidate,
            CASE
                WHEN q.income IS NOT NULL AND q.assets IS NOT NULL AND q.assets <> 0
                THEN q.income / q.assets
                ELSE NULL
            END AS quarterly_profitability_candidate
        FROM linked_base b
        LEFT JOIN crsp_history_features h USING (baseline_row_id)
        LEFT JOIN annual_resolved a
            ON b.baseline_row_id = a.baseline_row_id
            AND a.lag_policy = 'annual_6m_lag'
        LEFT JOIN quarterly_resolved q
            ON b.baseline_row_id = q.baseline_row_id
            AND q.lag_policy = 'quarterly_3m_lag'
        """
    )


def write_link_resolution_policy_counts(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    rows = [
        metric_row(
            con,
            "active_bond_crsp_all",
            """
            SELECT
                b.cusip_id, b.bond_sym_id, b.cusip6,
                a.permno, a.permco,
                NULL::VARCHAR AS gvkey,
                c.n_active_bond_links,
                0 AS n_active_gvkey,
                c.n_active_bond_links > 1 AS unresolved_multiple_flag
            FROM active_bond_links a
            JOIN baseline b USING (baseline_row_id)
            JOIN active_bond_counts c USING (baseline_row_id)
            """,
            "All active Bond CRSP links; rows may exceed baseline rows if multiple links exist.",
        ),
        metric_row(
            con,
            "bond_crsp_singleton_only",
            """
            SELECT
                b.cusip_id, b.bond_sym_id, b.cusip6,
                a.permno, a.permco,
                NULL::VARCHAR AS gvkey,
                a.n_active_bond_links,
                0 AS n_active_gvkey,
                FALSE AS unresolved_multiple_flag
            FROM singleton_bond_link a
            JOIN baseline b USING (baseline_row_id)
            """,
            "Rows with exactly one active Bond CRSP link.",
        ),
        metric_row(
            con,
            "bond_crsp_preferred_with_crsp_monthly",
            """
            SELECT
                cusip_id, bond_sym_id, cusip6,
                permno, permco,
                NULL::VARCHAR AS gvkey,
                n_active_bond_links,
                0 AS n_active_gvkey,
                unresolved_bond_multiple_flag AS unresolved_multiple_flag
            FROM preferred_permno_base
            WHERE permno IS NOT NULL
            """,
            "Audit-only preferred active Bond CRSP link, prioritizing same-month CRSP monthly stock.",
        ),
        metric_row(
            con,
            "ccm_singleton_only",
            """
            SELECT
                b.cusip_id, b.bond_sym_id, b.cusip6,
                s.permno, s.permco, s.gvkey,
                b.n_active_bond_links,
                s.n_active_gvkey,
                FALSE AS unresolved_multiple_flag
            FROM singleton_ccm_link s
            JOIN preferred_permno_base b USING (baseline_row_id)
            """,
            "Audit-only rows with exactly one active usable GVKEY after preferred Bond CRSP link.",
        ),
        metric_row(
            con,
            "ccm_preferred",
            """
            SELECT
                cusip_id, bond_sym_id, cusip6,
                permno, permco, gvkey,
                n_active_bond_links,
                n_active_gvkey,
                unresolved_multiple_flag
            FROM linked_base
            WHERE gvkey IS NOT NULL
            """,
            "Audit-only preferred active usable CCM link, prioritizing linkprim P over C.",
        ),
    ]
    write_dict_report(
        args.output_dir / "link_resolution_policy_counts.csv",
        rows,
        [
            "policy_or_step",
            "n_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_unique_cusip6",
            "n_unique_permno",
            "n_unique_permco",
            "n_unique_gvkey",
            "n_multiple_bond_crsp_link_rows",
            "n_multiple_ccm_link_rows",
            "n_unresolved_multiple_rows",
            "difference_vs_paper_rows",
            "difference_vs_paper_bonds",
            "notes",
        ],
    )


def write_compustat_duplicate_resolution_audit(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    rows = []
    specs = [
        ("annual", "annual_candidates"),
        ("quarterly", "quarterly_candidates"),
    ]
    policy_filters = [
        ("raw_candidates", "TRUE"),
        ("standard_only", "standard_filter_flag"),
        (
            "prefer_usd_over_cad",
            """
            currency = 'USD'
            OR NOT EXISTS (
                SELECT 1
                FROM {table} x
                WHERE x.baseline_row_id = c.baseline_row_id
                  AND x.lag_policy = c.lag_policy
                  AND x.currency = 'USD'
            )
            """,
        ),
        (
            "prefer_most_recent_datadate",
            """
            datadate = (
                SELECT MAX(x.datadate)
                FROM {table} x
                WHERE x.baseline_row_id = c.baseline_row_id
                  AND x.lag_policy = c.lag_policy
            )
            """,
        ),
        (
            "prefer_indl_fs_by_sic",
            """
            datadate = (
                SELECT MAX(x.datadate)
                FROM {table} x
                WHERE x.baseline_row_id = c.baseline_row_id
                  AND x.lag_policy = c.lag_policy
            )
            AND (
                preferred_indfmt_by_sic_flag
                OR NOT EXISTS (
                    SELECT 1
                    FROM {table} x
                    WHERE x.baseline_row_id = c.baseline_row_id
                      AND x.lag_policy = c.lag_policy
                      AND x.datadate = c.datadate
                      AND x.preferred_indfmt_by_sic_flag
                )
            )
            """,
        ),
    ]
    for dataset, table in specs:
        lag_policies = [
            item[0]
            for item in con.execute(f"SELECT DISTINCT lag_policy FROM {table} ORDER BY lag_policy").fetchall()
        ]
        for lag_policy in lag_policies:
            for policy_name, condition_template in policy_filters:
                condition = condition_template.format(table=table)
                row = fetch_one(
                    con,
                    f"""
                    WITH filtered AS (
                        SELECT *
                        FROM {table} c
                        WHERE lag_policy = {qstr(lag_policy)}
                          AND ({condition})
                    ),
                    by_row AS (
                        SELECT baseline_row_id, COUNT(*) AS n_candidates
                        FROM filtered
                        GROUP BY baseline_row_id
                    )
                    SELECT
                        COUNT(*) AS n_rows_with_any_candidate,
                        SUM(n_candidates) AS n_candidate_rows,
                        SUM(CASE WHEN n_candidates > 1 THEN 1 ELSE 0 END) AS n_rows_with_duplicate_candidates_remaining,
                        COALESCE(SUM(CASE WHEN n_candidates > 1 THEN n_candidates - 1 ELSE 0 END), 0) AS n_duplicate_candidate_extra_rows_remaining
                    FROM by_row
                    """,
                )
                row.update(
                    {
                        "dataset": dataset,
                        "lag_policy": lag_policy,
                        "duplicate_resolution_policy": policy_name,
                    }
                )
                rows.append(row)
    write_dict_report(
        args.output_dir / "compustat_duplicate_resolution_audit.csv",
        rows,
        [
            "dataset",
            "lag_policy",
            "duplicate_resolution_policy",
            "n_rows_with_any_candidate",
            "n_candidate_rows",
            "n_rows_with_duplicate_candidates_remaining",
            "n_duplicate_candidate_extra_rows_remaining",
        ],
    )


def write_characteristic_reports(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    fields = [
        ("return_side", "total_return_candidate", "total_return_candidate IS NOT NULL"),
        ("return_side", "simple_rf1m_excess_return_candidate", "simple_rf1m_excess_return_candidate IS NOT NULL"),
        ("return_side", "treasury_tenor_matched_excess_return_candidate", "treasury_tenor_matched_excess_return_candidate IS NOT NULL"),
        ("bond_side", "remaining_maturity_years", "remaining_maturity_years IS NOT NULL"),
        ("bond_side", "matched_treasury_tenor", "matched_treasury_tenor IS NOT NULL"),
        ("bond_side", "coupon_rate_type", "coupon_fields_available_flag"),
        ("bond_side", "grade", "known_grade_flag"),
        ("bond_side", "144a_flag", "begin_ind_144a IS NOT NULL OR end_ind_144a IS NOT NULL"),
        ("bond_side", "total_excess_extreme_flags", "total_return_extreme_flag IS NOT NULL AND simple_rf1m_excess_return_extreme_flag IS NOT NULL AND treasury_tenor_matched_excess_return_extreme_flag IS NOT NULL"),
        ("crsp_monthly", "monthly_stock_return", "crsp_ret IS NOT NULL"),
        ("crsp_monthly", "price", "crsp_price IS NOT NULL"),
        ("crsp_monthly", "shares_outstanding", "crsp_shrout IS NOT NULL"),
        ("crsp_monthly", "market_equity", "market_equity IS NOT NULL"),
        ("crsp_monthly", "share_code", "shrcd IS NOT NULL"),
        ("crsp_monthly", "exchange_code", "exchcd IS NOT NULL"),
        ("crsp_monthly", "sic", "siccd IS NOT NULL"),
        ("crsp_monthly", "prior_month_market_equity", "prior_month_market_equity IS NOT NULL"),
        ("crsp_monthly", "12_month_return_history", "n_prior_12m_returns >= 12"),
        ("crsp_monthly", "12_2_momentum", "momentum_12_2_candidate IS NOT NULL"),
        ("crsp_monthly", "monthly_return_volatility_proxy", "monthly_return_volatility_12m_candidate IS NOT NULL"),
        ("compustat_annual", "total_assets", "annual_assets IS NOT NULL"),
        ("compustat_annual", "liabilities", "annual_liabilities IS NOT NULL"),
        ("compustat_annual", "total_debt", "annual_debt_total IS NOT NULL"),
        ("compustat_annual", "sales_revenue", "annual_sales IS NOT NULL"),
        ("compustat_annual", "ebitda_or_oibdp", "annual_ebitda IS NOT NULL OR annual_oibdp IS NOT NULL"),
        ("compustat_annual", "net_income", "annual_income IS NOT NULL"),
        ("compustat_annual", "book_equity", "annual_book_equity IS NOT NULL"),
        ("compustat_annual", "shares_price_market_value", "annual_market_value IS NOT NULL OR (annual_shares IS NOT NULL AND annual_price IS NOT NULL)"),
        ("compustat_annual", "book_to_market", "annual_book_to_market_candidate IS NOT NULL"),
        ("compustat_annual", "leverage", "annual_leverage_candidate IS NOT NULL"),
        ("compustat_annual", "debt_to_ebitda", "annual_debt_to_ebitda_candidate IS NOT NULL"),
        ("compustat_annual", "profitability", "annual_profitability_candidate IS NOT NULL"),
        ("compustat_quarterly", "total_assets", "quarterly_assets IS NOT NULL"),
        ("compustat_quarterly", "liabilities", "quarterly_liabilities IS NOT NULL"),
        ("compustat_quarterly", "debt", "quarterly_debt_total IS NOT NULL"),
        ("compustat_quarterly", "sales_revenue", "quarterly_sales IS NOT NULL"),
        ("compustat_quarterly", "net_income", "quarterly_income IS NOT NULL"),
        ("compustat_quarterly", "book_equity", "quarterly_book_equity IS NOT NULL"),
        ("compustat_quarterly", "shares_price", "quarterly_market_value IS NOT NULL OR (quarterly_shares IS NOT NULL AND quarterly_price IS NOT NULL)"),
        ("compustat_quarterly", "quarterly_leverage", "quarterly_leverage_candidate IS NOT NULL"),
        ("compustat_quarterly", "quarterly_profitability", "quarterly_profitability_candidate IS NOT NULL"),
    ]
    rows = []
    for category, field, condition in fields:
        row = fetch_one(
            con,
            f"""
            SELECT
                COUNT(*) AS n_rows,
                SUM(CASE WHEN {condition} THEN 1 ELSE 0 END) AS n_available,
                AVG(CASE WHEN {condition} THEN 1.0 ELSE 0.0 END) AS availability_share,
                COUNT(DISTINCT cusip_id) FILTER (WHERE {condition}) AS n_unique_cusip_id,
                COUNT(DISTINCT bond_sym_id) FILTER (WHERE {condition}) AS n_unique_bond_sym_id,
                COUNT(DISTINCT permno) FILTER (WHERE {condition}) AS n_unique_permno,
                COUNT(DISTINCT gvkey) FILTER (WHERE {condition}) AS n_unique_gvkey
            FROM feature_base
            """
        )
        row.update({"category": category, "field_or_characteristic": field})
        rows.append(row)
    write_dict_report(
        args.output_dir / "characteristic_availability_by_field.csv",
        rows,
        [
            "category",
            "field_or_characteristic",
            "n_rows",
            "n_available",
            "availability_share",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_unique_permno",
            "n_unique_gvkey",
        ],
    )

    year_rows = []
    for category, field, condition in fields:
        year_rows.extend(
            fetch_dicts(
                con,
                f"""
                SELECT
                    year::BIGINT AS year,
                    {qstr(category)} AS category,
                    {qstr(field)} AS field_or_characteristic,
                    COUNT(*) AS n_rows,
                    SUM(CASE WHEN {condition} THEN 1 ELSE 0 END) AS n_available,
                    AVG(CASE WHEN {condition} THEN 1.0 ELSE 0.0 END) AS availability_share,
                    COUNT(DISTINCT cusip_id) FILTER (WHERE {condition}) AS n_unique_cusip_id,
                    COUNT(DISTINCT gvkey) FILTER (WHERE {condition}) AS n_unique_gvkey
                FROM feature_base
                GROUP BY year
                ORDER BY year
                """
            )
        )
    write_dict_report(
        args.output_dir / "characteristic_availability_by_year.csv",
        year_rows,
        [
            "year",
            "category",
            "field_or_characteristic",
            "n_rows",
            "n_available",
            "availability_share",
            "n_unique_cusip_id",
            "n_unique_gvkey",
        ],
    )


def write_waterfalls(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> list[dict[str, Any]]:
    steps = [
        ("target_period_baseline", "TRUE", "Start from target-period baseline."),
        ("non_extreme_total_return", "NOT total_return_extreme_flag", "Remove total-return extremes for audit only."),
        ("non_extreme_simple_rf1m_excess", "NOT total_return_extreme_flag AND NOT simple_rf1m_excess_return_extreme_flag", "Also require non-extreme simple RF1M excess."),
        ("non_extreme_treasury_matched_excess", "NOT total_return_extreme_flag AND NOT simple_rf1m_excess_return_extreme_flag AND NOT treasury_tenor_matched_excess_return_extreme_flag", "Also require non-extreme Treasury-matched excess."),
        ("known_grade", "NOT total_return_extreme_flag AND NOT simple_rf1m_excess_return_extreme_flag AND NOT treasury_tenor_matched_excess_return_extreme_flag AND known_grade_flag", "Known TRACE grade."),
        ("active_bond_crsp_link", "NOT total_return_extreme_flag AND NOT simple_rf1m_excess_return_extreme_flag AND NOT treasury_tenor_matched_excess_return_extreme_flag AND known_grade_flag AND permno IS NOT NULL", "Audit-only preferred Bond CRSP link."),
        ("crsp_monthly_stock_available", "NOT total_return_extreme_flag AND NOT simple_rf1m_excess_return_extreme_flag AND NOT treasury_tenor_matched_excess_return_extreme_flag AND known_grade_flag AND permno IS NOT NULL AND crsp_monthly_available_flag", "CRSP monthly stock available."),
        ("usable_ccm_gvkey_link", "NOT total_return_extreme_flag AND NOT simple_rf1m_excess_return_extreme_flag AND NOT treasury_tenor_matched_excess_return_extreme_flag AND known_grade_flag AND permno IS NOT NULL AND crsp_monthly_available_flag AND gvkey IS NOT NULL", "Active usable CCM/GVKEY link."),
        ("annual_compustat_6m_lag", "NOT total_return_extreme_flag AND NOT simple_rf1m_excess_return_extreme_flag AND NOT treasury_tenor_matched_excess_return_extreme_flag AND known_grade_flag AND permno IS NOT NULL AND crsp_monthly_available_flag AND gvkey IS NOT NULL AND annual_6m_datadate IS NOT NULL", "Annual Compustat under 6-month lag."),
        ("quarterly_compustat_3m_lag", "NOT total_return_extreme_flag AND NOT simple_rf1m_excess_return_extreme_flag AND NOT treasury_tenor_matched_excess_return_extreme_flag AND known_grade_flag AND permno IS NOT NULL AND crsp_monthly_available_flag AND gvkey IS NOT NULL AND annual_6m_datadate IS NOT NULL AND quarterly_3m_datadate IS NOT NULL", "Quarterly Compustat under 3-month lag."),
        ("required_annual_core_fields", "NOT total_return_extreme_flag AND NOT simple_rf1m_excess_return_extreme_flag AND NOT treasury_tenor_matched_excess_return_extreme_flag AND known_grade_flag AND permno IS NOT NULL AND crsp_monthly_available_flag AND gvkey IS NOT NULL AND annual_6m_datadate IS NOT NULL AND quarterly_3m_datadate IS NOT NULL AND annual_core_fields_available_flag", "Annual core fields available."),
        ("required_quarterly_core_fields", "NOT total_return_extreme_flag AND NOT simple_rf1m_excess_return_extreme_flag AND NOT treasury_tenor_matched_excess_return_extreme_flag AND known_grade_flag AND permno IS NOT NULL AND crsp_monthly_available_flag AND gvkey IS NOT NULL AND annual_6m_datadate IS NOT NULL AND quarterly_3m_datadate IS NOT NULL AND annual_core_fields_available_flag AND quarterly_core_fields_available_flag", "Quarterly core fields available."),
        ("market_equity_available", "NOT total_return_extreme_flag AND NOT simple_rf1m_excess_return_extreme_flag AND NOT treasury_tenor_matched_excess_return_extreme_flag AND known_grade_flag AND permno IS NOT NULL AND crsp_monthly_available_flag AND gvkey IS NOT NULL AND annual_6m_datadate IS NOT NULL AND quarterly_3m_datadate IS NOT NULL AND annual_core_fields_available_flag AND quarterly_core_fields_available_flag AND market_equity IS NOT NULL", "CRSP market equity available."),
        ("book_equity_book_to_market", "NOT total_return_extreme_flag AND NOT simple_rf1m_excess_return_extreme_flag AND NOT treasury_tenor_matched_excess_return_extreme_flag AND known_grade_flag AND permno IS NOT NULL AND crsp_monthly_available_flag AND gvkey IS NOT NULL AND annual_6m_datadate IS NOT NULL AND quarterly_3m_datadate IS NOT NULL AND annual_core_fields_available_flag AND quarterly_core_fields_available_flag AND market_equity IS NOT NULL AND annual_book_to_market_candidate IS NOT NULL", "Book-to-market candidate available."),
        ("debt_leverage", "NOT total_return_extreme_flag AND NOT simple_rf1m_excess_return_extreme_flag AND NOT treasury_tenor_matched_excess_return_extreme_flag AND known_grade_flag AND permno IS NOT NULL AND crsp_monthly_available_flag AND gvkey IS NOT NULL AND annual_6m_datadate IS NOT NULL AND quarterly_3m_datadate IS NOT NULL AND annual_core_fields_available_flag AND quarterly_core_fields_available_flag AND market_equity IS NOT NULL AND annual_book_to_market_candidate IS NOT NULL AND annual_leverage_candidate IS NOT NULL", "Debt/leverage candidate available."),
        ("ebitda_debt_to_ebitda", "NOT total_return_extreme_flag AND NOT simple_rf1m_excess_return_extreme_flag AND NOT treasury_tenor_matched_excess_return_extreme_flag AND known_grade_flag AND permno IS NOT NULL AND crsp_monthly_available_flag AND gvkey IS NOT NULL AND annual_6m_datadate IS NOT NULL AND quarterly_3m_datadate IS NOT NULL AND annual_core_fields_available_flag AND quarterly_core_fields_available_flag AND market_equity IS NOT NULL AND annual_book_to_market_candidate IS NOT NULL AND annual_leverage_candidate IS NOT NULL AND annual_debt_to_ebitda_candidate IS NOT NULL", "Debt-to-EBITDA candidate available."),
        ("crsp_12m_return_history", "NOT total_return_extreme_flag AND NOT simple_rf1m_excess_return_extreme_flag AND NOT treasury_tenor_matched_excess_return_extreme_flag AND known_grade_flag AND permno IS NOT NULL AND crsp_monthly_available_flag AND gvkey IS NOT NULL AND annual_6m_datadate IS NOT NULL AND quarterly_3m_datadate IS NOT NULL AND annual_core_fields_available_flag AND quarterly_core_fields_available_flag AND market_equity IS NOT NULL AND annual_book_to_market_candidate IS NOT NULL AND annual_leverage_candidate IS NOT NULL AND annual_debt_to_ebitda_candidate IS NOT NULL AND n_prior_12m_returns >= 12", "Prior 12 monthly CRSP returns available."),
        ("crsp_12_2_momentum", "NOT total_return_extreme_flag AND NOT simple_rf1m_excess_return_extreme_flag AND NOT treasury_tenor_matched_excess_return_extreme_flag AND known_grade_flag AND permno IS NOT NULL AND crsp_monthly_available_flag AND gvkey IS NOT NULL AND annual_6m_datadate IS NOT NULL AND quarterly_3m_datadate IS NOT NULL AND annual_core_fields_available_flag AND quarterly_core_fields_available_flag AND market_equity IS NOT NULL AND annual_book_to_market_candidate IS NOT NULL AND annual_leverage_candidate IS NOT NULL AND annual_debt_to_ebitda_candidate IS NOT NULL AND n_prior_12m_returns >= 12 AND momentum_12_2_candidate IS NOT NULL", "12-2 momentum candidate available."),
        ("monthly_equity_volatility_proxy", "NOT total_return_extreme_flag AND NOT simple_rf1m_excess_return_extreme_flag AND NOT treasury_tenor_matched_excess_return_extreme_flag AND known_grade_flag AND permno IS NOT NULL AND crsp_monthly_available_flag AND gvkey IS NOT NULL AND annual_6m_datadate IS NOT NULL AND quarterly_3m_datadate IS NOT NULL AND annual_core_fields_available_flag AND quarterly_core_fields_available_flag AND market_equity IS NOT NULL AND annual_book_to_market_candidate IS NOT NULL AND annual_leverage_candidate IS NOT NULL AND annual_debt_to_ebitda_candidate IS NOT NULL AND n_prior_12m_returns >= 12 AND momentum_12_2_candidate IS NOT NULL AND monthly_return_volatility_12m_candidate IS NOT NULL", "Monthly equity-volatility proxy available."),
        ("all_preliminary_characteristic_candidates", "NOT total_return_extreme_flag AND NOT simple_rf1m_excess_return_extreme_flag AND NOT treasury_tenor_matched_excess_return_extreme_flag AND known_grade_flag AND permno IS NOT NULL AND crsp_monthly_available_flag AND gvkey IS NOT NULL AND annual_6m_datadate IS NOT NULL AND quarterly_3m_datadate IS NOT NULL AND annual_core_fields_available_flag AND quarterly_core_fields_available_flag AND market_equity IS NOT NULL AND annual_book_to_market_candidate IS NOT NULL AND annual_leverage_candidate IS NOT NULL AND annual_debt_to_ebitda_candidate IS NOT NULL AND annual_profitability_candidate IS NOT NULL AND quarterly_leverage_candidate IS NOT NULL AND quarterly_profitability_candidate IS NOT NULL AND n_prior_12m_returns >= 12 AND momentum_12_2_candidate IS NOT NULL AND monthly_return_volatility_12m_candidate IS NOT NULL", "All preliminary audit-only characteristic candidates available."),
    ]
    rows = []
    identifier_rows = []
    for step, condition, notes in steps:
        row = fetch_one(
            con,
            f"""
            SELECT
                COUNT(*) AS n_rows,
                COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
                COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id,
                COUNT(DISTINCT cusip6) AS n_unique_cusip6,
                COUNT(DISTINCT permno) AS n_unique_permno,
                COUNT(DISTINCT permco) AS n_unique_permco,
                COUNT(DISTINCT gvkey) AS n_unique_gvkey
            FROM feature_base
            WHERE {condition}
            """,
        )
        row.update(
            {
                "waterfall_step": step,
                "row_difference_vs_144933": to_int(row["n_rows"]) - PAPER_ROWS,
                "bond_difference_vs_4380": to_int(row["n_unique_cusip_id"]) - PAPER_BONDS,
                "notes": notes,
            }
        )
        rows.append(row)
        for identifier_name, expr in [
            ("cusip_id", "cusip_id"),
            ("bond_sym_id", "bond_sym_id"),
            ("cusip6", "cusip6"),
            ("permno", "CAST(permno AS VARCHAR)"),
            ("permco", "CAST(permco AS VARCHAR)"),
            ("gvkey", "gvkey"),
        ]:
            id_row = fetch_one(
                con,
                f"""
                WITH counts AS (
                    SELECT {expr} AS identifier_value, COUNT(*) AS n_rows
                    FROM feature_base
                    WHERE {condition} AND {expr} IS NOT NULL
                    GROUP BY 1
                )
                SELECT
                    COUNT(*) AS n_unique,
                    COALESCE(SUM(n_rows), 0) AS n_rows,
                    median(n_rows) AS median_rows_per_identifier,
                    quantile_cont(n_rows, 0.95) AS p95_rows_per_identifier
                FROM counts
                """,
            )
            id_row.update({"waterfall_step": step, "identifier_type": identifier_name})
            identifier_rows.append(id_row)
    write_dict_report(
        args.output_dir / "sample_waterfall_characteristic_readiness.csv",
        rows,
        [
            "waterfall_step",
            "n_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_unique_cusip6",
            "n_unique_permno",
            "n_unique_permco",
            "n_unique_gvkey",
            "row_difference_vs_144933",
            "bond_difference_vs_4380",
            "notes",
        ],
    )
    write_dict_report(
        args.output_dir / "identifier_counts_by_waterfall_step.csv",
        identifier_rows,
        [
            "waterfall_step",
            "identifier_type",
            "n_unique",
            "n_rows",
            "median_rows_per_identifier",
            "p95_rows_per_identifier",
        ],
    )
    return rows


def write_distribution_and_samples(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    write_query_report(
        con,
        args.output_dir / "preliminary_characteristic_distribution.csv",
        """
        WITH long_values AS (
            SELECT 'total_return_candidate' AS characteristic, total_return_candidate AS value FROM feature_base
            UNION ALL SELECT 'simple_rf1m_excess_return_candidate', simple_rf1m_excess_return_candidate FROM feature_base
            UNION ALL SELECT 'treasury_tenor_matched_excess_return_candidate', treasury_tenor_matched_excess_return_candidate FROM feature_base
            UNION ALL SELECT 'crsp_market_equity', market_equity FROM feature_base
            UNION ALL SELECT 'prior_month_market_equity', prior_month_market_equity FROM feature_base
            UNION ALL SELECT 'momentum_12_2_candidate', momentum_12_2_candidate FROM feature_base
            UNION ALL SELECT 'monthly_return_volatility_12m_candidate', monthly_return_volatility_12m_candidate FROM feature_base
            UNION ALL SELECT 'annual_book_to_market_candidate', annual_book_to_market_candidate FROM feature_base
            UNION ALL SELECT 'annual_leverage_candidate', annual_leverage_candidate FROM feature_base
            UNION ALL SELECT 'annual_debt_to_ebitda_candidate', annual_debt_to_ebitda_candidate FROM feature_base
            UNION ALL SELECT 'annual_profitability_candidate', annual_profitability_candidate FROM feature_base
            UNION ALL SELECT 'quarterly_leverage_candidate', quarterly_leverage_candidate FROM feature_base
            UNION ALL SELECT 'quarterly_profitability_candidate', quarterly_profitability_candidate FROM feature_base
        )
        SELECT
            characteristic,
            COUNT(value) AS n,
            SUM(CASE WHEN value IS NULL THEN 1 ELSE 0 END) AS n_missing,
            MIN(value) AS min,
            quantile_cont(value, 0.01) AS p01,
            quantile_cont(value, 0.05) AS p05,
            median(value) AS median,
            AVG(value) AS mean,
            quantile_cont(value, 0.95) AS p95,
            quantile_cont(value, 0.99) AS p99,
            MAX(value) AS max,
            STDDEV_SAMP(value) AS std
        FROM long_values
        GROUP BY characteristic
        ORDER BY characteristic
        """,
    )
    write_query_report(
        con,
        args.output_dir / "unresolved_link_cases_sample.csv",
        """
        WITH cases AS (
            SELECT
                baseline_row_id,
                cusip_id,
                bond_sym_id,
                year_month,
                permno,
                permco,
                gvkey,
                n_active_bond_links,
                n_active_ccm_links,
                n_active_gvkey,
                unresolved_bond_multiple_flag,
                unresolved_ccm_multiple_flag,
                unresolved_multiple_flag,
                total_return_candidate,
                simple_rf1m_excess_return_candidate,
                treasury_tenor_matched_excess_return_candidate
            FROM linked_base
            WHERE unresolved_bond_multiple_flag
               OR unresolved_ccm_multiple_flag
               OR unresolved_multiple_flag
               OR n_active_bond_links = 0
               OR (permno IS NOT NULL AND n_active_ccm_links = 0)
        )
        SELECT *
        FROM cases
        ORDER BY
            unresolved_multiple_flag DESC,
            unresolved_bond_multiple_flag DESC,
            unresolved_ccm_multiple_flag DESC,
            n_active_bond_links DESC,
            n_active_gvkey DESC,
            year_month,
            cusip_id
        LIMIT 1000
        """,
    )
    write_query_report(
        con,
        args.output_dir / "characteristic_missingness_sample.csv",
        """
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            permno,
            permco,
            gvkey,
            total_return_candidate,
            simple_rf1m_excess_return_candidate,
            treasury_tenor_matched_excess_return_candidate,
            begin_grade,
            end_grade,
            begin_ind_144a,
            end_ind_144a,
            remaining_maturity_years,
            matched_treasury_tenor,
            crsp_monthly_available_flag,
            market_equity IS NOT NULL AS market_equity_available_flag,
            annual_6m_datadate,
            quarterly_3m_datadate,
            annual_core_fields_available_flag,
            quarterly_core_fields_available_flag,
            annual_book_to_market_candidate IS NOT NULL AS book_to_market_available_flag,
            annual_leverage_candidate IS NOT NULL AS leverage_available_flag,
            annual_debt_to_ebitda_candidate IS NOT NULL AS debt_to_ebitda_available_flag,
            n_prior_12m_returns,
            momentum_12_2_candidate IS NOT NULL AS momentum_available_flag,
            monthly_return_volatility_12m_candidate IS NOT NULL AS volatility_available_flag,
            CONCAT_WS(
                '|',
                CASE WHEN permno IS NULL THEN 'missing_permno' END,
                CASE WHEN gvkey IS NULL THEN 'missing_gvkey' END,
                CASE WHEN NOT crsp_monthly_available_flag THEN 'missing_crsp_monthly' END,
                CASE WHEN market_equity IS NULL THEN 'missing_market_equity' END,
                CASE WHEN annual_6m_datadate IS NULL THEN 'missing_annual_6m' END,
                CASE WHEN quarterly_3m_datadate IS NULL THEN 'missing_quarterly_3m' END,
                CASE WHEN NOT COALESCE(annual_core_fields_available_flag, FALSE) THEN 'missing_annual_core' END,
                CASE WHEN NOT COALESCE(quarterly_core_fields_available_flag, FALSE) THEN 'missing_quarterly_core' END,
                CASE WHEN annual_book_to_market_candidate IS NULL THEN 'missing_book_to_market' END,
                CASE WHEN annual_debt_to_ebitda_candidate IS NULL THEN 'missing_debt_to_ebitda' END,
                CASE WHEN n_prior_12m_returns < 12 OR n_prior_12m_returns IS NULL THEN 'missing_12m_return_history' END,
                CASE WHEN momentum_12_2_candidate IS NULL THEN 'missing_momentum' END,
                CASE WHEN monthly_return_volatility_12m_candidate IS NULL THEN 'missing_volatility' END
            ) AS missingness_reason
        FROM feature_base
        WHERE permno IS NULL
           OR gvkey IS NULL
           OR NOT crsp_monthly_available_flag
           OR market_equity IS NULL
           OR annual_6m_datadate IS NULL
           OR quarterly_3m_datadate IS NULL
           OR NOT COALESCE(annual_core_fields_available_flag, FALSE)
           OR NOT COALESCE(quarterly_core_fields_available_flag, FALSE)
           OR annual_book_to_market_candidate IS NULL
           OR annual_debt_to_ebitda_candidate IS NULL
           OR n_prior_12m_returns < 12
           OR momentum_12_2_candidate IS NULL
           OR monthly_return_volatility_12m_candidate IS NULL
           OR total_return_extreme_flag
           OR simple_rf1m_excess_return_extreme_flag
           OR treasury_tenor_matched_excess_return_extreme_flag
        ORDER BY
            permno IS NULL DESC,
            gvkey IS NULL DESC,
            annual_debt_to_ebitda_candidate IS NULL DESC,
            n_prior_12m_returns NULLS FIRST,
            year_month,
            cusip_id
        LIMIT 1000
        """,
    )


def write_design_memo(
    args: argparse.Namespace,
    link_counts: list[dict[str, Any]],
    waterfall: list[dict[str, Any]],
) -> None:
    closest = min(waterfall, key=lambda row: abs(to_int(row["n_rows"]) - PAPER_ROWS))
    link_lines = "\n".join(
        f"- {row['policy_or_step']}: {to_int(row['n_rows']):,} rows; "
        f"{to_int(row['n_unique_cusip_id']):,} CUSIPs; "
        f"{to_int(row['n_unique_gvkey']):,} GVKEYs; "
        f"{to_int(row['n_unresolved_multiple_rows']):,} unresolved multiples"
        for row in link_counts
    )
    waterfall_lines = "\n".join(
        f"- {row['waterfall_step']}: {to_int(row['n_rows']):,} rows; "
        f"{to_int(row['n_unique_cusip_id']):,} CUSIPs; "
        f"{to_int(row['n_unique_gvkey']):,} GVKEYs"
        for row in waterfall
    )
    memo = f"""# Link Resolution And Characteristic Sample Design Memo

This is a read-only audit. No final return panel, production row drops, final
filters, caps, winsorization, scaled returns, or candidate-file modifications
were created.

## Link Resolution Feasibility

Date-aware link resolution is feasible using the canonical Bond CRSP Link file,
CRSP monthly stock, CCM, and Compustat. Singleton-only policies are cleaner but
can be restrictive or shift the sample definition. Preferred-link policies keep
coverage higher, but unresolved multiple cases remain audit flags rather than
final decisions.

## Link Policy Counts

{link_lines}

## Characteristic Waterfall

{waterfall_lines}

The closest audited sample to the paper row anchor is
`{closest['waterfall_step']}` with {to_int(closest['n_rows']):,} rows and
{to_int(closest['n_unique_cusip_id']):,} CUSIPs.

## Largest Drops

The largest drops are from broad TRACE return coverage to active Bond CRSP
links, and then from broad Compustat linkage to required preliminary accounting
characteristics, especially EBITDA/debt-to-EBITDA and CRSP return-history based
equity characteristics.

## Additional Data

Monthly CRSP stock is enough for monthly momentum and a coarse monthly
volatility proxy. Daily CRSP stock or additional option/equity inputs would be
needed for richer daily volatility, beta, or distance-to-default style
characteristics.

## Recommended Next Step

Implement a read-only preliminary characteristic construction pilot using the
preferred-link audit tables, annual 6-month and quarterly 3-month lag variants,
and explicit duplicate-resolution diagnostics. Do not create a final panel or
choose final filters yet.
"""
    write_text(args.output_dir / "link_resolution_characteristic_design_memo.md", memo)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path, label in [
        (args.excess_return_manifest, "excess-return manifest"),
        (args.bond_crsp_link, "canonical Bond CRSP Link normalized input"),
        (args.crsp_monthly_stock, "CRSP monthly stock"),
        (args.crsp_stock_header, "CRSP stock header"),
        (args.crsp_stock_events_names, "CRSP stock events/names"),
        (args.ccm_link, "CCM link history"),
        (args.compustat_annual, "Compustat annual"),
        (args.compustat_quarterly, "Compustat quarterly"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")

    con = duckdb.connect()
    configure_duckdb(con, args)
    create_inputs(con, args)
    create_link_tables(con)
    create_compustat_tables(con)
    create_feature_table(con)
    write_link_resolution_policy_counts(con, args)
    link_counts = fetch_dicts(
        con,
        f"SELECT * FROM read_csv_auto({qstr(args.output_dir / 'link_resolution_policy_counts.csv')}, all_varchar=true)",
    )
    write_compustat_duplicate_resolution_audit(con, args)
    write_characteristic_reports(con, args)
    waterfall = write_waterfalls(con, args)
    write_distribution_and_samples(con, args)
    write_design_memo(args, link_counts, waterfall)

    baseline = fetch_one(
        con,
        "SELECT COUNT(*) AS n_rows, COUNT(DISTINCT cusip_id) AS n_bonds FROM baseline",
    )
    preferred = fetch_one(
        con,
        "SELECT COUNT(*) AS n_rows, COUNT(DISTINCT cusip_id) AS n_bonds FROM preferred_permno_base WHERE permno IS NOT NULL",
    )
    gvkey = fetch_one(
        con,
        "SELECT COUNT(*) AS n_rows, COUNT(DISTINCT cusip_id) AS n_bonds, COUNT(DISTINCT gvkey) AS n_gvkey FROM linked_base WHERE gvkey IS NOT NULL",
    )
    core = fetch_one(
        con,
        """
        SELECT
            COUNT(*) FILTER (WHERE annual_core_fields_available_flag) AS annual_core_rows,
            COUNT(*) FILTER (WHERE quarterly_core_fields_available_flag) AS quarterly_core_rows
        FROM feature_base
        """,
    )
    all_prelim = next(
        row for row in waterfall if row["waterfall_step"] == "all_preliminary_characteristic_candidates"
    )
    closest = min(waterfall, key=lambda row: abs(to_int(row["n_rows"]) - PAPER_ROWS))
    print("\nLink resolution and characteristic sample audit complete.")
    print(
        "Target baseline rows/bonds: "
        f"{to_int(baseline['n_rows']):,} / {to_int(baseline['n_bonds']):,}"
    )
    print(
        "Preferred linked rows/bonds: "
        f"{to_int(preferred['n_rows']):,} / {to_int(preferred['n_bonds']):,}"
    )
    print(
        "CCM/GVKEY rows/bonds/GVKEYs: "
        f"{to_int(gvkey['n_rows']):,} / {to_int(gvkey['n_bonds']):,} / {to_int(gvkey['n_gvkey']):,}"
    )
    print(
        "Annual/quarterly core-field rows: "
        f"{to_int(core['annual_core_rows']):,} / {to_int(core['quarterly_core_rows']):,}"
    )
    print(
        "All preliminary characteristic rows/bonds/GVKEYs: "
        f"{to_int(all_prelim['n_rows']):,} / "
        f"{to_int(all_prelim['n_unique_cusip_id']):,} / "
        f"{to_int(all_prelim['n_unique_gvkey']):,}"
    )
    print(
        "Closest count to paper anchor: "
        f"{closest['waterfall_step']} = {to_int(closest['n_rows']):,} rows"
    )
    print("Recommendation: run a read-only preliminary characteristic construction pilot next.")
    print(f"Reports: {args.output_dir}")


if __name__ == "__main__":
    main()
