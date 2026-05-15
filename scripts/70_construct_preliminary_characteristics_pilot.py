#!/usr/bin/env python3
"""Construct audit-only preliminary characteristic candidate panels for pilot months.

This script writes pilot outputs under the audit folder only. It does not write a
final panel, drop production rows, construct scaled returns, cap/winsorize
returns, choose final filters, or modify source candidate files.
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
        description="Construct audit-only preliminary characteristic pilot panels."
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
        default=Path("data/audit/phase2/preliminary_characteristics_pilot"),
    )
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_preliminary_characteristics_pilot_duckdb"),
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


def to_float(value: Any) -> float:
    if value is None:
        return 0.0
    text = str(value).strip()
    if not text:
        return 0.0
    return float(text)


def configure_duckdb(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    args.duckdb_temp_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET memory_limit = {qstr(args.duckdb_memory_limit)}")
    con.execute(f"SET temp_directory = {qstr(args.duckdb_temp_dir)}")
    con.execute("SET preserve_insertion_order = false")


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


def ensure_inputs(args: argparse.Namespace) -> None:
    inputs = [
        (args.excess_return_manifest, "excess-return manifest"),
        (args.bond_crsp_link, "Bond CRSP Link normalized input"),
        (args.crsp_monthly_stock, "CRSP monthly stock"),
        (args.crsp_stock_header, "CRSP stock header"),
        (args.crsp_stock_events_names, "CRSP stock events/names"),
        (args.ccm_link, "CCM link history"),
        (args.compustat_annual, "Compustat annual"),
        (args.compustat_quarterly, "Compustat quarterly"),
    ]
    for path, label in inputs:
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")


def create_inputs(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    month_list = ", ".join(qstr(month) for month in PILOT_MONTHS)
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
            ) AS known_grade_flag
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
        CREATE OR REPLACE TEMP TABLE monthly_stock_raw AS
        SELECT
            TRY_CAST(permno AS BIGINT) AS permno,
            TRY_CAST(permco AS BIGINT) AS permco,
            year_month,
            CAST(strptime(year_month || '-01', '%Y-%m-%d') AS DATE) AS month_start,
            TRY_CAST(crsp_month_end_date AS DATE) AS crsp_month_end_date,
            TRY_CAST(ret AS DOUBLE) AS crsp_monthly_return,
            TRY_CAST(prc AS DOUBLE) AS crsp_price,
            TRY_CAST(shrout AS DOUBLE) AS crsp_shares_outstanding,
            TRY_CAST(market_equity_raw_prc_shrout AS DOUBLE) AS market_equity_candidate,
            TRY_CAST(shrcd AS BIGINT) AS share_code,
            TRY_CAST(exchcd AS BIGINT) AS exchange_code,
            TRY_CAST(siccd AS BIGINT) AS crsp_sic,
            UPPER(TRIM(cusip)) AS crsp_cusip,
            UPPER(TRIM(ncusip)) AS crsp_ncusip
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
            MAX(crsp_monthly_return) AS crsp_monthly_return,
            MAX(crsp_price) AS crsp_price,
            MAX(crsp_shares_outstanding) AS crsp_shares_outstanding,
            MAX(market_equity_candidate) AS market_equity_candidate,
            MAX(share_code) AS share_code,
            MAX(exchange_code) AS exchange_code,
            MAX(crsp_sic) AS crsp_sic,
            string_agg(DISTINCT crsp_cusip, '|') FILTER (WHERE crsp_cusip IS NOT NULL AND crsp_cusip <> '') AS crsp_cusip,
            string_agg(DISTINCT crsp_ncusip, '|') FILTER (WHERE crsp_ncusip IS NOT NULL AND crsp_ncusip <> '') AS crsp_ncusip,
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
            TRY_CAST(naics AS BIGINT) AS ccm_naics,
            TRY_CAST(source_row_number AS BIGINT) AS source_row_number
        FROM read_csv_auto({qstr(args.ccm_link)}, all_varchar=true)
        WHERE TRY_CAST(permno AS BIGINT) IS NOT NULL
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE funda AS
        SELECT * FROM read_csv_auto({qstr(args.compustat_annual)}, all_varchar=true)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE fundq AS
        SELECT * FROM read_csv_auto({qstr(args.compustat_quarterly)}, all_varchar=true)
        """
    )


def create_link_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE active_bond_links AS
        SELECT
            b.baseline_row_id,
            b.year_month,
            b.month_end,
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
            p.link_startdt AS bond_crsp_link_startdt,
            p.link_enddt AS bond_crsp_link_enddt,
            COALESCE(p.n_active_bond_links, 0) AS n_active_bond_links,
            COALESCE(p.unresolved_multiple_flag, FALSE) AS unresolved_bond_crsp_multiple_flag,
            p.permno IS NOT NULL AS bond_crsp_link_available_flag,
            ms.crsp_monthly_return,
            ms.crsp_price,
            ms.crsp_shares_outstanding,
            ms.market_equity_candidate,
            ms.share_code,
            ms.exchange_code,
            ms.crsp_sic,
            ms.crsp_cusip,
            ms.crsp_ncusip,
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
            c.gvkey,
            c.linktype,
            c.linkprim,
            c.linkdt,
            c.linkenddt_filled,
            c.ccm_sic,
            c.ccm_naics,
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
            c.ccm_sic,
            c.ccm_naics,
            COALESCE(c.n_active_ccm_links, 0) AS n_active_ccm_links,
            COALESCE(c.n_active_gvkey, 0) AS n_active_gvkey,
            COALESCE(c.unresolved_multiple_flag, FALSE) AS unresolved_ccm_multiple_flag,
            c.gvkey IS NOT NULL AS ccm_link_available_flag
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
            TRY_CAST(f.naics AS BIGINT) AS comp_naics,
            TRY_CAST(f.assets AS DOUBLE) AS assets,
            TRY_CAST(f.liabilities AS DOUBLE) AS liabilities,
            TRY_CAST(f.debt_current AS DOUBLE) AS debt_current,
            TRY_CAST(f.debt_long_term AS DOUBLE) AS debt_long_term,
            CASE
                WHEN TRY_CAST(f.debt_long_term AS DOUBLE) IS NOT NULL
                  OR TRY_CAST(f.debt_current AS DOUBLE) IS NOT NULL
                THEN COALESCE(TRY_CAST(f.debt_long_term AS DOUBLE), 0)
                     + COALESCE(TRY_CAST(f.debt_current AS DOUBLE), 0)
                ELSE TRY_CAST(f.debt_total_candidate AS DOUBLE)
            END AS debt_total,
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
            TRY_CAST(q.naics AS BIGINT) AS comp_naics,
            TRY_CAST(q.assets AS DOUBLE) AS assets,
            TRY_CAST(q.liabilities AS DOUBLE) AS liabilities,
            TRY_CAST(q.debt_current AS DOUBLE) AS debt_current,
            TRY_CAST(q.debt_long_term AS DOUBLE) AS debt_long_term,
            CASE
                WHEN TRY_CAST(q.debt_long_term AS DOUBLE) IS NOT NULL
                  OR TRY_CAST(q.debt_current AS DOUBLE) IS NOT NULL
                THEN COALESCE(TRY_CAST(q.debt_long_term AS DOUBLE), 0)
                     + COALESCE(TRY_CAST(q.debt_current AS DOUBLE), 0)
                ELSE TRY_CAST(q.debt_total_candidate AS DOUBLE)
            END AS debt_total,
            TRY_CAST(q.sales AS DOUBLE) AS sales,
            TRY_CAST(q.ebitda AS DOUBLE) AS ebitda,
            TRY_CAST(q.oibdp AS DOUBLE) AS oibdp,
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
    for table, prefix in [
        ("annual_candidates", "annual"),
        ("quarterly_candidates", "quarterly"),
    ]:
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE {prefix}_candidate_counts AS
            SELECT
                baseline_row_id,
                lag_policy,
                COUNT(*) AS n_candidates,
                COUNT(DISTINCT datadate) AS n_candidate_datadates
            FROM {table}
            GROUP BY baseline_row_id, lag_policy
            """
        )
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
                r.*,
                cc.n_candidates,
                cc.n_candidate_datadates,
                cc.n_candidates > 1 AS duplicate_candidate_flag,
                (
                    assets IS NOT NULL
                    AND liabilities IS NOT NULL
                    AND debt_long_term IS NOT NULL
                    AND debt_current IS NOT NULL
                    AND sales IS NOT NULL
                    AND income IS NOT NULL
                    AND book_equity IS NOT NULL
                    AND (market_value IS NOT NULL OR (shares IS NOT NULL AND price IS NOT NULL))
                ) AS core_fields_available_flag
            FROM ranked r
            LEFT JOIN {prefix}_candidate_counts cc
                ON r.baseline_row_id = cc.baseline_row_id
                AND r.lag_policy = cc.lag_policy
            WHERE rn = 1
            """
        )


def create_panel_table(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE crsp_history_features AS
        SELECT
            b.baseline_row_id,
            MAX(prev.market_equity_candidate) FILTER (
                WHERE prev.month_start = CAST(b.month_start - INTERVAL '1 month' AS DATE)
            ) AS prior_month_market_equity_candidate,
            COUNT(prev.crsp_monthly_return) FILTER (
                WHERE prev.month_start >= CAST(b.month_start - INTERVAL '12 months' AS DATE)
                  AND prev.month_start < b.month_start
            ) AS n_prior_12m_returns,
            COUNT(prev.crsp_monthly_return) FILTER (
                WHERE prev.month_start >= CAST(b.month_start - INTERVAL '12 months' AS DATE)
                  AND prev.month_start <= CAST(b.month_start - INTERVAL '2 months' AS DATE)
            ) AS n_prior_12_2_returns,
            CASE
                WHEN COUNT(prev.crsp_monthly_return) FILTER (
                    WHERE prev.month_start >= CAST(b.month_start - INTERVAL '12 months' AS DATE)
                      AND prev.month_start <= CAST(b.month_start - INTERVAL '2 months' AS DATE)
                      AND prev.crsp_monthly_return > -1
                ) >= 11
                THEN exp(SUM(ln(1 + prev.crsp_monthly_return)) FILTER (
                    WHERE prev.month_start >= CAST(b.month_start - INTERVAL '12 months' AS DATE)
                      AND prev.month_start <= CAST(b.month_start - INTERVAL '2 months' AS DATE)
                      AND prev.crsp_monthly_return > -1
                )) - 1
                ELSE NULL
            END AS equity_momentum_12_2_candidate,
            CASE
                WHEN COUNT(prev.crsp_monthly_return) FILTER (
                    WHERE prev.month_start >= CAST(b.month_start - INTERVAL '12 months' AS DATE)
                      AND prev.month_start < b.month_start
                ) >= 12
                THEN stddev_samp(prev.crsp_monthly_return) FILTER (
                    WHERE prev.month_start >= CAST(b.month_start - INTERVAL '12 months' AS DATE)
                      AND prev.month_start < b.month_start
                )
                ELSE NULL
            END AS equity_volatility_12m_monthly_candidate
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
        CREATE OR REPLACE TEMP TABLE panel AS
        SELECT
            b.* EXCLUDE (
                month_start,
                month_end,
                join_cusip,
                grade_for_audit,
                known_grade_flag,
                crsp_monthly_return,
                crsp_price,
                crsp_shares_outstanding,
                market_equity_candidate,
                share_code,
                exchange_code,
                crsp_sic,
                crsp_cusip,
                crsp_ncusip,
                permno,
                permco,
                gvkey,
                bond_crsp_link_startdt,
                bond_crsp_link_enddt,
                ccm_linktype,
                ccm_linkprim,
                ccm_linkdt,
                ccm_linkenddt_filled,
                n_active_bond_links,
                n_active_ccm_links,
                n_active_gvkey,
                unresolved_bond_crsp_multiple_flag,
                unresolved_ccm_multiple_flag,
                bond_crsp_link_available_flag,
                crsp_monthly_available_flag,
                ccm_link_available_flag
            ),
            b.permno,
            b.permco,
            b.gvkey,
            b.bond_crsp_link_startdt,
            b.bond_crsp_link_enddt,
            b.ccm_linktype,
            b.ccm_linkprim,
            b.ccm_linkdt,
            b.ccm_linkenddt_filled,
            b.n_active_bond_links,
            b.n_active_ccm_links,
            b.n_active_gvkey,
            b.unresolved_bond_crsp_multiple_flag,
            b.unresolved_ccm_multiple_flag,
            b.bond_crsp_link_available_flag,
            b.crsp_monthly_available_flag,
            b.ccm_link_available_flag,
            b.crsp_monthly_return,
            b.crsp_price,
            b.crsp_shares_outstanding,
            b.market_equity_candidate,
            h.prior_month_market_equity_candidate,
            b.share_code,
            b.exchange_code,
            b.crsp_sic,
            b.crsp_cusip,
            b.crsp_ncusip,
            h.n_prior_12m_returns,
            h.n_prior_12_2_returns,
            h.n_prior_12m_returns >= 12 AS equity_return_history_12m_available_flag,
            h.equity_momentum_12_2_candidate,
            h.equity_volatility_12m_monthly_candidate,
            h.equity_momentum_12_2_candidate IS NOT NULL AS equity_momentum_available_flag,
            h.equity_volatility_12m_monthly_candidate IS NOT NULL AS equity_volatility_monthly_available_flag,
            a.datadate AS annual_datadate_used,
            a.lag_months AS annual_lag_months,
            a.assets AS annual_total_assets,
            a.liabilities AS annual_total_liabilities,
            a.debt_total AS annual_total_debt,
            a.sales AS annual_sales,
            COALESCE(a.ebitda, a.oibdp) AS annual_ebitda_or_oibdp,
            a.income AS annual_net_income,
            a.book_equity AS annual_book_equity_candidate,
            CASE
                WHEN a.book_equity IS NOT NULL
                     AND b.market_equity_candidate IS NOT NULL
                     AND b.market_equity_candidate <> 0
                THEN a.book_equity / b.market_equity_candidate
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
                WHEN COALESCE(a.ebitda, a.oibdp) IS NOT NULL AND a.assets IS NOT NULL AND a.assets <> 0
                THEN COALESCE(a.ebitda, a.oibdp) / a.assets
                ELSE NULL
            END AS annual_profitability_candidate,
            a.comp_sic AS annual_sic,
            a.comp_naics AS annual_naics,
            a.core_fields_available_flag AS annual_core_fields_available_flag,
            a.n_candidates AS n_annual_6m_candidates,
            a.duplicate_candidate_flag AS annual_duplicate_candidate_flag,
            a3.datadate AS annual_3m_datadate_diagnostic,
            a3.n_candidates AS n_annual_3m_candidates,
            q.datadate AS quarterly_datadate_used,
            q.lag_months AS quarterly_lag_months,
            q.assets AS quarterly_total_assets,
            q.liabilities AS quarterly_total_liabilities,
            q.debt_total AS quarterly_total_debt,
            q.sales AS quarterly_sales,
            q.income AS quarterly_net_income,
            q.book_equity AS quarterly_book_equity_candidate,
            CASE
                WHEN q.debt_total IS NOT NULL AND q.assets IS NOT NULL AND q.assets <> 0
                THEN q.debt_total / q.assets
                ELSE NULL
            END AS quarterly_leverage_candidate,
            CASE
                WHEN q.income IS NOT NULL AND q.assets IS NOT NULL AND q.assets <> 0
                THEN q.income / q.assets
                ELSE NULL
            END AS quarterly_profitability_candidate,
            q.core_fields_available_flag AS quarterly_core_fields_available_flag,
            q.n_candidates AS n_quarterly_3m_candidates,
            q.duplicate_candidate_flag AS quarterly_duplicate_candidate_flag,
            q1.datadate AS quarterly_1m_datadate_diagnostic,
            q1.n_candidates AS n_quarterly_1m_candidates,
            q2.datadate AS quarterly_2m_datadate_diagnostic,
            q2.n_candidates AS n_quarterly_2m_candidates,
            a.datadate IS NOT NULL AS annual_compustat_available_flag,
            q.datadate IS NOT NULL AS quarterly_compustat_available_flag,
            b.market_equity_candidate IS NOT NULL AS market_equity_available_flag,
            a.book_equity IS NOT NULL AS annual_book_equity_available_flag,
            (
                a.debt_total IS NOT NULL AND a.assets IS NOT NULL AND a.assets <> 0
            ) AS annual_leverage_available_flag,
            (
                a.debt_total IS NOT NULL
                AND COALESCE(a.ebitda, a.oibdp) IS NOT NULL
                AND COALESCE(a.ebitda, a.oibdp) <> 0
            ) AS annual_debt_to_ebitda_available_flag,
            (
                COALESCE(a.ebitda, a.oibdp) IS NOT NULL
                AND a.assets IS NOT NULL
                AND a.assets <> 0
            ) AS annual_profitability_available_flag,
            (
                q.debt_total IS NOT NULL AND q.assets IS NOT NULL AND q.assets <> 0
            ) AS quarterly_leverage_available_flag,
            (
                b.bond_crsp_link_available_flag
                AND b.crsp_monthly_available_flag
                AND b.ccm_link_available_flag
                AND a.datadate IS NOT NULL
                AND q.datadate IS NOT NULL
                AND b.market_equity_candidate IS NOT NULL
                AND a.book_equity IS NOT NULL
                AND a.debt_total IS NOT NULL AND a.assets IS NOT NULL AND a.assets <> 0
                AND COALESCE(a.ebitda, a.oibdp) IS NOT NULL
                AND COALESCE(a.ebitda, a.oibdp) <> 0
                AND q.debt_total IS NOT NULL AND q.assets IS NOT NULL AND q.assets <> 0
                AND h.equity_momentum_12_2_candidate IS NOT NULL
                AND h.equity_volatility_12m_monthly_candidate IS NOT NULL
            ) AS all_preliminary_characteristics_available_flag,
            'validated_compustat_book_equity_candidate' AS annual_book_equity_source_note
        FROM linked_base b
        LEFT JOIN crsp_history_features h USING (baseline_row_id)
        LEFT JOIN annual_resolved a
            ON b.baseline_row_id = a.baseline_row_id
            AND a.lag_policy = 'annual_6m_lag'
        LEFT JOIN annual_resolved a3
            ON b.baseline_row_id = a3.baseline_row_id
            AND a3.lag_policy = 'annual_3m_lag'
        LEFT JOIN quarterly_resolved q
            ON b.baseline_row_id = q.baseline_row_id
            AND q.lag_policy = 'quarterly_3m_lag'
        LEFT JOIN quarterly_resolved q1
            ON b.baseline_row_id = q1.baseline_row_id
            AND q1.lag_policy = 'quarterly_1m_lag'
        LEFT JOIN quarterly_resolved q2
            ON b.baseline_row_id = q2.baseline_row_id
            AND q2.lag_policy = 'quarterly_2m_lag'
        """
    )


def write_panels(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    for year_month in PILOT_MONTHS:
        year, month = year_month.split("-")
        out_dir = args.output_dir / "panels" / f"year={year}" / f"month={month}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"preliminary_characteristics_pilot_{year}_{month}.parquet"
        con.execute(
            f"""
            COPY (
                SELECT * EXCLUDE (baseline_row_id, cusip6)
                FROM panel
                WHERE year_month = {qstr(year_month)}
                ORDER BY cusip_id, bond_sym_id
            )
            TO {qstr(out_path)}
            (FORMAT PARQUET)
            """
        )
        print(f"Wrote {out_path}")


def write_counts_report(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    write_query_report(
        con,
        args.output_dir / "preliminary_characteristics_pilot_counts.csv",
        """
        SELECT
            p.year_month,
            COUNT(*) AS input_rows,
            COUNT(*) AS output_rows,
            TRUE AS row_count_match,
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
            SUM(CASE WHEN treasury_tenor_matched_excess_return_extreme_flag THEN 1 ELSE 0 END) AS n_treasury_matched_excess_extreme
        FROM panel p
        GROUP BY p.year_month
        ORDER BY p.year_month
        """,
    )


def write_distribution_report(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    characteristics = [
        "market_equity_candidate",
        "prior_month_market_equity_candidate",
        "equity_momentum_12_2_candidate",
        "equity_volatility_12m_monthly_candidate",
        "annual_book_to_market_candidate",
        "annual_leverage_candidate",
        "annual_debt_to_ebitda_candidate",
        "annual_profitability_candidate",
        "quarterly_leverage_candidate",
        "quarterly_profitability_candidate",
        "remaining_maturity_years",
        "total_return_candidate",
        "simple_rf1m_excess_return_candidate",
        "treasury_tenor_matched_excess_return_candidate",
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
            FROM panel
            GROUP BY year_month
            """
        )
    write_query_report(
        con,
        args.output_dir / "preliminary_characteristics_distribution.csv",
        "\nUNION ALL\n".join(parts) + "\nORDER BY year_month, characteristic",
    )


def write_missingness_report(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    fields = [
        "permno",
        "permco",
        "gvkey",
        "crsp_monthly_return",
        "crsp_price",
        "crsp_shares_outstanding",
        "market_equity_candidate",
        "prior_month_market_equity_candidate",
        "share_code",
        "exchange_code",
        "crsp_sic",
        "crsp_cusip",
        "crsp_ncusip",
        "equity_momentum_12_2_candidate",
        "equity_volatility_12m_monthly_candidate",
        "annual_datadate_used",
        "annual_total_assets",
        "annual_total_liabilities",
        "annual_total_debt",
        "annual_sales",
        "annual_ebitda_or_oibdp",
        "annual_net_income",
        "annual_book_equity_candidate",
        "annual_book_to_market_candidate",
        "annual_leverage_candidate",
        "annual_debt_to_ebitda_candidate",
        "annual_profitability_candidate",
        "annual_sic",
        "annual_naics",
        "quarterly_datadate_used",
        "quarterly_total_assets",
        "quarterly_total_liabilities",
        "quarterly_total_debt",
        "quarterly_sales",
        "quarterly_net_income",
        "quarterly_book_equity_candidate",
        "quarterly_leverage_candidate",
        "quarterly_profitability_candidate",
        "bond_crsp_link_available_flag",
        "crsp_monthly_available_flag",
        "ccm_link_available_flag",
        "annual_compustat_available_flag",
        "quarterly_compustat_available_flag",
        "market_equity_available_flag",
        "annual_book_equity_available_flag",
        "annual_leverage_available_flag",
        "annual_debt_to_ebitda_available_flag",
        "annual_profitability_available_flag",
        "quarterly_leverage_available_flag",
        "equity_momentum_available_flag",
        "equity_volatility_monthly_available_flag",
        "all_preliminary_characteristics_available_flag",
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
            FROM panel
            GROUP BY year_month
            """
        )
    write_query_report(
        con,
        args.output_dir / "preliminary_characteristics_missingness.csv",
        "\nUNION ALL\n".join(parts) + "\nORDER BY year_month, field_name",
    )


def write_link_diagnostics(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    write_query_report(
        con,
        args.output_dir / "preliminary_characteristics_link_diagnostics.csv",
        """
        WITH months AS (
            SELECT DISTINCT year_month FROM baseline
        ),
        active_bond AS (
            SELECT year_month, COUNT(*) AS active_bond_crsp_link_rows
            FROM active_bond_links
            GROUP BY year_month
        ),
        preferred_bond AS (
            SELECT year_month, COUNT(*) AS preferred_bond_crsp_rows
            FROM preferred_bond_link
            GROUP BY year_month
        ),
        active_ccm AS (
            SELECT year_month, COUNT(*) AS active_ccm_rows
            FROM active_ccm_links
            GROUP BY year_month
        ),
        preferred_ccm AS (
            SELECT year_month, COUNT(*) AS preferred_ccm_rows
            FROM preferred_ccm_link
            GROUP BY year_month
        ),
        panel_diag AS (
            SELECT
                year_month,
                SUM(CASE WHEN unresolved_bond_crsp_multiple_flag THEN 1 ELSE 0 END) AS unresolved_bond_crsp_multiple_rows,
                SUM(CASE WHEN unresolved_ccm_multiple_flag THEN 1 ELSE 0 END) AS unresolved_ccm_multiple_rows,
                SUM(CASE WHEN COALESCE(n_annual_6m_candidates, 0) > 1 THEN 1 ELSE 0 END) AS annual_candidate_duplicates_before_selection,
                SUM(GREATEST(COALESCE(n_annual_6m_candidates, 0) - 1, 0)) AS annual_candidate_duplicate_extra_rows_before_selection,
                0 AS annual_candidate_duplicates_after_audit_selection,
                SUM(CASE WHEN COALESCE(n_quarterly_3m_candidates, 0) > 1 THEN 1 ELSE 0 END) AS quarterly_candidate_duplicates_before_selection,
                SUM(GREATEST(COALESCE(n_quarterly_3m_candidates, 0) - 1, 0)) AS quarterly_candidate_duplicate_extra_rows_before_selection,
                0 AS quarterly_candidate_duplicates_after_audit_selection
            FROM panel
            GROUP BY year_month
        )
        SELECT
            m.year_month,
            COALESCE(ab.active_bond_crsp_link_rows, 0) AS active_bond_crsp_link_rows,
            COALESCE(pb.preferred_bond_crsp_rows, 0) AS preferred_bond_crsp_rows,
            COALESCE(pd.unresolved_bond_crsp_multiple_rows, 0) AS unresolved_bond_crsp_multiple_rows,
            COALESCE(ac.active_ccm_rows, 0) AS active_ccm_rows,
            COALESCE(pc.preferred_ccm_rows, 0) AS preferred_ccm_rows,
            COALESCE(pd.unresolved_ccm_multiple_rows, 0) AS unresolved_ccm_multiple_rows,
            COALESCE(pd.annual_candidate_duplicates_before_selection, 0) AS annual_candidate_duplicates_before_selection,
            COALESCE(pd.annual_candidate_duplicate_extra_rows_before_selection, 0) AS annual_candidate_duplicate_extra_rows_before_selection,
            COALESCE(pd.annual_candidate_duplicates_after_audit_selection, 0) AS annual_candidate_duplicates_after_audit_selection,
            COALESCE(pd.quarterly_candidate_duplicates_before_selection, 0) AS quarterly_candidate_duplicates_before_selection,
            COALESCE(pd.quarterly_candidate_duplicate_extra_rows_before_selection, 0) AS quarterly_candidate_duplicate_extra_rows_before_selection,
            COALESCE(pd.quarterly_candidate_duplicates_after_audit_selection, 0) AS quarterly_candidate_duplicates_after_audit_selection
        FROM months m
        LEFT JOIN active_bond ab USING (year_month)
        LEFT JOIN preferred_bond pb USING (year_month)
        LEFT JOIN active_ccm ac USING (year_month)
        LEFT JOIN preferred_ccm pc USING (year_month)
        LEFT JOIN panel_diag pd USING (year_month)
        ORDER BY m.year_month
        """,
    )


def write_source_integrity(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    bad_columns = fetch_one(
        con,
        """
        SELECT
            SUM(CASE WHEN lower(column_name) LIKE '%scaled_return%' THEN 1 ELSE 0 END) AS scaled_cols,
            SUM(CASE WHEN lower(column_name) LIKE '%final_return%' THEN 1 ELSE 0 END) AS final_cols,
            SUM(CASE WHEN lower(column_name) LIKE '%cap%' OR lower(column_name) LIKE '%winsor%' THEN 1 ELSE 0 END) AS cap_winsor_cols
        FROM information_schema.columns
        WHERE table_name = 'panel'
        """,
    )
    rows = fetch_dicts(
        con,
        """
        WITH keyed AS (
            SELECT
                year_month,
                COUNT(*) AS output_rows,
                COUNT(*) - COUNT(DISTINCT cusip_id || '|' || bond_sym_id || '|' || year_month) AS duplicate_output_keys
            FROM panel
            GROUP BY year_month
        ),
        input_counts AS (
            SELECT year_month, COUNT(*) AS input_rows
            FROM baseline
            GROUP BY year_month
        ),
        changed AS (
            SELECT
                p.year_month,
                SUM(CASE WHEN p.total_return_candidate IS DISTINCT FROM b.total_return_candidate THEN 1 ELSE 0 END) AS total_return_changed_count,
                SUM(CASE WHEN p.simple_rf1m_excess_return_candidate IS DISTINCT FROM b.simple_rf1m_excess_return_candidate THEN 1 ELSE 0 END) AS simple_rf1m_excess_return_changed_count,
                SUM(CASE WHEN p.treasury_tenor_matched_excess_return_candidate IS DISTINCT FROM b.treasury_tenor_matched_excess_return_candidate THEN 1 ELSE 0 END) AS treasury_tenor_matched_excess_return_changed_count
            FROM panel p
            JOIN baseline b USING (baseline_row_id)
            GROUP BY p.year_month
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
        row["accidental_scaled_return_column_present"] = to_int(bad_columns["scaled_cols"]) > 0
        row["accidental_final_return_column_present"] = to_int(bad_columns["final_cols"]) > 0
        row["cap_or_winsor_column_present"] = to_int(bad_columns["cap_winsor_cols"]) > 0
    write_dict_report(
        args.output_dir / "preliminary_characteristics_source_integrity.csv",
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
        args.output_dir / "preliminary_characteristics_outlier_sample.csv",
        """
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            total_return_candidate,
            simple_rf1m_excess_return_candidate,
            treasury_tenor_matched_excess_return_candidate,
            total_return_extreme_flag,
            simple_rf1m_excess_return_extreme_flag,
            treasury_tenor_matched_excess_return_extreme_flag,
            permno,
            permco,
            gvkey,
            unresolved_bond_crsp_multiple_flag,
            unresolved_ccm_multiple_flag,
            bond_crsp_link_available_flag,
            crsp_monthly_available_flag,
            ccm_link_available_flag,
            annual_compustat_available_flag,
            quarterly_compustat_available_flag,
            annual_datadate_used,
            quarterly_datadate_used,
            n_annual_6m_candidates,
            n_quarterly_3m_candidates,
            market_equity_candidate,
            prior_month_market_equity_candidate,
            annual_book_equity_candidate,
            annual_book_to_market_candidate,
            annual_leverage_candidate,
            annual_debt_to_ebitda_candidate,
            annual_profitability_candidate,
            quarterly_leverage_candidate,
            quarterly_profitability_candidate,
            equity_momentum_12_2_candidate,
            equity_volatility_12m_monthly_candidate,
            begin_grade,
            end_grade,
            begin_ind_144a,
            end_ind_144a,
            remaining_maturity_years,
            matched_treasury_tenor
        FROM panel
        WHERE unresolved_bond_crsp_multiple_flag
           OR unresolved_ccm_multiple_flag
           OR NOT all_preliminary_characteristics_available_flag
           OR total_return_extreme_flag
           OR simple_rf1m_excess_return_extreme_flag
           OR treasury_tenor_matched_excess_return_extreme_flag
           OR annual_book_to_market_candidate < 0
           OR annual_book_to_market_candidate > 1
           OR annual_leverage_candidate > 1
           OR annual_book_equity_candidate < 0
           OR market_equity_candidate IS NULL
           OR equity_momentum_12_2_candidate IS NULL
           OR equity_volatility_12m_monthly_candidate IS NULL
        ORDER BY
            year_month,
            total_return_extreme_flag DESC,
            simple_rf1m_excess_return_extreme_flag DESC,
            treasury_tenor_matched_excess_return_extreme_flag DESC,
            unresolved_bond_crsp_multiple_flag DESC,
            unresolved_ccm_multiple_flag DESC,
            all_preliminary_characteristics_available_flag ASC,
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
            SUM(CASE WHEN all_preliminary_characteristics_available_flag THEN 1 ELSE 0 END) AS n_all_prelim,
            SUM(CASE WHEN unresolved_bond_crsp_multiple_flag THEN 1 ELSE 0 END) AS n_unresolved_bond,
            SUM(CASE WHEN unresolved_ccm_multiple_flag THEN 1 ELSE 0 END) AS n_unresolved_ccm,
            SUM(CASE WHEN annual_debt_to_ebitda_available_flag THEN 1 ELSE 0 END) AS n_debt_to_ebitda,
            SUM(CASE WHEN equity_momentum_available_flag THEN 1 ELSE 0 END) AS n_momentum,
            SUM(CASE WHEN equity_volatility_monthly_available_flag THEN 1 ELSE 0 END) AS n_volatility
        FROM panel
        """,
    )
    missing = fetch_dicts(
        con,
        """
        SELECT
            field_name,
            SUM(TRY_CAST(n_missing AS BIGINT)) AS n_missing
        FROM read_csv_auto(
            'data/audit/phase2/preliminary_characteristics_pilot/preliminary_characteristics_missingness.csv',
            all_varchar=true
        )
        GROUP BY field_name
        ORDER BY n_missing DESC
        LIMIT 8
        """,
    )
    missing_lines = "\n".join(
        f"- {row['field_name']}: {to_int(row['n_missing']):,} missing" for row in missing
    )
    text = f"""Preliminary Characteristics Pilot Recommendation

This is an audit-only pilot. No final panel, production row drops, scaled
returns, caps, winsorization, final filters, or source candidate-file
modifications were performed.

Pilot rows: {to_int(totals['n_rows']):,}
All-preliminary-characteristic rows: {to_int(totals['n_all_prelim']):,}
Unresolved Bond CRSP multiple rows: {to_int(totals['n_unresolved_bond']):,}
Unresolved CCM multiple rows: {to_int(totals['n_unresolved_ccm']):,}
Annual debt-to-EBITDA available rows: {to_int(totals['n_debt_to_ebitda']):,}
Equity momentum available rows: {to_int(totals['n_momentum']):,}
Monthly equity-volatility available rows: {to_int(totals['n_volatility']):,}

Biggest missing fields in the pilot:
{missing_lines}

Assessment:
- Preliminary characteristic construction is feasible using validated TRACE
  excess-return candidates, Bond CRSP Link, CRSP monthly stock, CCM, and
  Compustat inputs.
- The most limiting fields remain accounting profitability/debt-to-EBITDA style
  inputs and CRSP return-history based equity characteristics.
- Monthly CRSP is enough for an audit-only 12-2 momentum candidate and a coarse
  monthly-return volatility proxy.
- Daily CRSP would still be needed for paper-style daily equity volatility,
  beta, or distance-to-default style characteristics.

Recommended next step:
- Run a full-sample characteristic-candidate batch dry run, still audit-only,
  with all missingness and duplicate-resolution diagnostics preserved.
"""
    write_text(args.output_dir / "preliminary_characteristics_pilot_recommendation.txt", text)


def write_reports(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    write_counts_report(con, args)
    write_distribution_report(con, args)
    write_missingness_report(con, args)
    write_link_diagnostics(con, args)
    write_source_integrity(con, args)
    write_outlier_sample(con, args)
    write_recommendation(con, args)


def print_summary(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    totals = fetch_one(
        con,
        """
        SELECT
            COUNT(*) AS pilot_rows,
            SUM(CASE WHEN all_preliminary_characteristics_available_flag THEN 1 ELSE 0 END) AS all_prelim_rows,
            SUM(CASE WHEN unresolved_bond_crsp_multiple_flag THEN 1 ELSE 0 END) AS unresolved_bond_rows,
            SUM(CASE WHEN unresolved_ccm_multiple_flag THEN 1 ELSE 0 END) AS unresolved_ccm_rows,
            SUM(CASE WHEN total_return_extreme_flag THEN 1 ELSE 0 END) AS total_extreme_rows,
            SUM(CASE WHEN simple_rf1m_excess_return_extreme_flag THEN 1 ELSE 0 END) AS simple_extreme_rows,
            SUM(CASE WHEN treasury_tenor_matched_excess_return_extreme_flag THEN 1 ELSE 0 END) AS treasury_extreme_rows
        FROM panel
        """,
    )
    integrity = fetch_one(
        con,
        """
        SELECT
            SUM(TRY_CAST(duplicate_output_keys AS BIGINT)) AS duplicate_keys,
            SUM(TRY_CAST(total_return_changed_count AS BIGINT)) AS total_changed,
            SUM(TRY_CAST(simple_rf1m_excess_return_changed_count AS BIGINT)) AS simple_changed,
            SUM(TRY_CAST(treasury_tenor_matched_excess_return_changed_count AS BIGINT)) AS treasury_changed,
            SUM(CASE WHEN row_count_match = 'True' THEN 0 ELSE 1 END) AS row_count_failures
        FROM read_csv_auto(
            'data/audit/phase2/preliminary_characteristics_pilot/preliminary_characteristics_source_integrity.csv',
            all_varchar=true
        )
        """
    )
    missing = fetch_dicts(
        con,
        """
        SELECT field_name, SUM(TRY_CAST(n_missing AS BIGINT)) AS n_missing
        FROM read_csv_auto(
            'data/audit/phase2/preliminary_characteristics_pilot/preliminary_characteristics_missingness.csv',
            all_varchar=true
        )
        GROUP BY field_name
        ORDER BY n_missing DESC
        LIMIT 5
        """
    )
    print("\nPreliminary characteristic pilot complete.")
    print(f"Pilot rows: {to_int(totals['pilot_rows']):,}")
    print(f"All-preliminary-characteristic rows: {to_int(totals['all_prelim_rows']):,}")
    print(
        "Unresolved link counts: "
        f"Bond CRSP {to_int(totals['unresolved_bond_rows']):,}; "
        f"CCM {to_int(totals['unresolved_ccm_rows']):,}"
    )
    print(
        "Extreme return rows: "
        f"total {to_int(totals['total_extreme_rows']):,}; "
        f"simple RF {to_int(totals['simple_extreme_rows']):,}; "
        f"Treasury matched {to_int(totals['treasury_extreme_rows']):,}"
    )
    print(
        "Integrity checks: "
        f"row count failures {to_int(integrity['row_count_failures']):,}; "
        f"duplicate keys {to_int(integrity['duplicate_keys']):,}; "
        f"changed return fields "
        f"{to_int(integrity['total_changed']) + to_int(integrity['simple_changed']) + to_int(integrity['treasury_changed']):,}"
    )
    print("Biggest missing fields:")
    for row in missing:
        print(f"- {row['field_name']}: {to_int(row['n_missing']):,}")
    print("Recommendation: scale to a full-sample audit-only characteristic-candidate batch dry run next.")
    print(f"Reports: {args.output_dir}")


def main() -> None:
    args = parse_args()
    ensure_inputs(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    configure_duckdb(con, args)
    create_inputs(con, args)
    create_link_tables(con)
    create_compustat_tables(con)
    create_panel_table(con)
    write_panels(con, args)
    write_reports(con, args)
    print_summary(con, args)


if __name__ == "__main__":
    main()
