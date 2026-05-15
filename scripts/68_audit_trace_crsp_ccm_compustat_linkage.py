#!/usr/bin/env python3
"""Audit date-aware linkage from TRACE excess returns to CRSP/CCM/Compustat.

Read-only audit. This script writes linkage feasibility reports only. It does
not write a final return panel, drop production rows, apply final filters,
construct scaled returns, cap/winsorize returns, or modify candidate files.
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
OPEN_END_DATE = "9999-12-31"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit TRACE to CRSP/CCM/Compustat date-aware linkage feasibility."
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
        "--bond-crsp-link-fallback",
        type=Path,
        default=Path("data/inputs/firm_linkage/bond_crsp_link_target_baseline_normalized.csv"),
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
        default=Path("data/audit/phase2/trace_crsp_ccm_compustat_linkage"),
    )
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_linkage_audit_duckdb"),
    )
    return parser.parse_args()


def qstr(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def to_int(value: Any) -> int:
    if value is None:
        return 0
    text = str(value).strip()
    if not text:
        return 0
    return int(float(text))


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    return value


def configure_duckdb(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    args.duckdb_temp_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET memory_limit = {qstr(args.duckdb_memory_limit)}")
    con.execute(f"SET temp_directory = {qstr(args.duckdb_temp_dir)}")
    con.execute("SET preserve_insertion_order = false")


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
        raise ValueError(f"Expected one row, got {len(rows)} for query:\n{sql}")
    return rows[0]


def fetch_dicts(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, Any]]:
    result = con.execute(sql)
    columns = [item[0] for item in result.description]
    return [dict(zip(columns, row)) for row in result.fetchall()]


def count_rows(con: duckdb.DuckDBPyConnection, relation_sql: str) -> int:
    return to_int(fetch_one(con, f"SELECT COUNT(*) AS n_rows FROM ({relation_sql})")["n_rows"])


def resolve_bond_link_path(args: argparse.Namespace) -> tuple[Path, str]:
    if args.bond_crsp_link.exists():
        return args.bond_crsp_link, "requested derived path"
    if args.bond_crsp_link_fallback.exists():
        return args.bond_crsp_link_fallback, "fallback validated input path"
    raise FileNotFoundError(
        f"Bond CRSP Link normalized file not found at {args.bond_crsp_link} "
        f"or {args.bond_crsp_link_fallback}"
    )


def create_base_views(con: duckdb.DuckDBPyConnection, args: argparse.Namespace, bond_link_path: Path) -> None:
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
            (
                COALESCE(NULLIF(TRIM(begin_grade), ''), NULLIF(TRIM(end_grade), '')) IS NOT NULL
                AND UPPER(COALESCE(NULLIF(TRIM(begin_grade), ''), NULLIF(TRIM(end_grade), '')))
                    NOT IN ('UNKNOWN', 'MISSING', 'NA', 'N/A', 'NULL')
            ) AS known_grade_flag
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
            TRY_CAST(trace_startdt AS DATE) AS trace_startdt,
            TRY_CAST(trace_enddt AS DATE) AS trace_enddt,
            TRY_CAST(crsp_startdt AS DATE) AS crsp_startdt,
            TRY_CAST(crsp_enddt AS DATE) AS crsp_enddt,
            TRY_CAST(link_startdt AS DATE) AS link_startdt,
            TRY_CAST(link_enddt AS DATE) AS link_enddt,
            source_file,
            TRY_CAST(source_row_number AS BIGINT) AS source_row_number
        FROM read_csv_auto({qstr(bond_link_path)}, all_varchar=true)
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
            TRY_CAST(crsp_month_end_date AS DATE) AS crsp_month_end_date,
            TRY_CAST(ret AS DOUBLE) AS crsp_ret,
            NULLIF(TRIM(ret_raw), '') AS crsp_ret_raw,
            TRY_CAST(prc AS DOUBLE) AS crsp_price,
            TRY_CAST(shrout AS DOUBLE) AS crsp_shrout,
            TRY_CAST(market_equity_raw_prc_shrout AS DOUBLE) AS market_equity_raw_prc_shrout,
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
            COUNT(*) AS n_crsp_monthly_rows,
            ANY_VALUE(permco) AS permco,
            MAX(crsp_month_end_date) AS crsp_month_end_date,
            MAX(crsp_ret) AS crsp_ret,
            MAX(crsp_ret_raw) AS crsp_ret_raw,
            MAX(crsp_price) AS crsp_price,
            MAX(crsp_shrout) AS crsp_shrout,
            MAX(market_equity_raw_prc_shrout) AS market_equity_raw_prc_shrout,
            MAX(shrcd) AS shrcd,
            MAX(exchcd) AS exchcd,
            MAX(siccd) AS siccd,
            string_agg(DISTINCT monthly_cusip, '|') FILTER (WHERE monthly_cusip IS NOT NULL AND monthly_cusip <> '') AS monthly_cusips,
            string_agg(DISTINCT monthly_ncusip, '|') FILTER (WHERE monthly_ncusip IS NOT NULL AND monthly_ncusip <> '') AS monthly_ncusips
        FROM monthly_stock_raw
        GROUP BY permno, year_month
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE stock_header AS
        SELECT *
        FROM read_csv_auto({qstr(args.crsp_stock_header)}, all_varchar=true)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE stock_events_names AS
        SELECT *
        FROM read_csv_auto({qstr(args.crsp_stock_events_names)}, all_varchar=true)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE ccm_link AS
        SELECT
            gvkey,
            TRY_CAST(permno AS BIGINT) AS permno,
            TRY_CAST(permco AS BIGINT) AS permco,
            liid,
            linktype,
            linkprim,
            TRY_CAST(linkdt AS DATE) AS linkdt,
            COALESCE(TRY_CAST(linkenddt_filled AS DATE), DATE '{OPEN_END_DATE}') AS linkenddt_filled,
            TRY_CAST(usable_ccm_link_flag AS BOOLEAN) AS usable_ccm_link_flag,
            TRY_CAST(overlaps_target_period_flag AS BOOLEAN) AS overlaps_target_period_flag,
            company_name AS ccm_company_name,
            ticker AS ccm_ticker,
            company_cusip,
            TRY_CAST(sic AS BIGINT) AS ccm_sic,
            source_row_number AS ccm_source_row_number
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


def create_linkage_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE active_bond_links AS
        SELECT
            b.baseline_row_id,
            b.year_month,
            b.month_end,
            b.cusip_id,
            b.bond_sym_id,
            l.bond_cusip,
            l.permno,
            l.permco,
            l.link_startdt,
            l.link_enddt,
            l.trace_startdt,
            l.trace_enddt,
            l.crsp_startdt,
            l.crsp_enddt,
            l.source_file,
            l.source_row_number,
            ms.permno IS NOT NULL AS permno_has_monthly_stock_flag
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
        CREATE OR REPLACE TEMP TABLE active_bond_link_counts AS
        SELECT
            baseline_row_id,
            COUNT(*) AS n_active_bond_links,
            COUNT(DISTINCT permno) AS n_active_permno,
            COUNT(DISTINCT permco) AS n_active_permco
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
                row_number() OVER (
                    PARTITION BY a.baseline_row_id
                    ORDER BY
                        a.permno_has_monthly_stock_flag DESC,
                        a.link_enddt DESC,
                        a.link_startdt DESC,
                        a.permno,
                        a.permco,
                        a.source_row_number
                ) AS preferred_rank
            FROM active_bond_links a
            JOIN active_bond_link_counts c USING (baseline_row_id)
        )
        SELECT *
        FROM ranked
        WHERE preferred_rank = 1
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE baseline_with_preferred_permno AS
        SELECT
            b.*,
            p.permno AS preferred_permno,
            p.permco AS preferred_permco,
            p.link_startdt AS preferred_bond_link_startdt,
            p.link_enddt AS preferred_bond_link_enddt,
            COALESCE(p.n_active_bond_links, 0) AS n_active_bond_links,
            COALESCE(p.n_active_bond_links, 0) > 1 AS multiple_active_bond_link_flag,
            p.permno IS NOT NULL AS preferred_bond_link_available_flag
        FROM baseline b
        LEFT JOIN preferred_bond_link p USING (baseline_row_id)
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE baseline_with_crsp AS
        SELECT
            b.*,
            ms.n_crsp_monthly_rows,
            ms.crsp_ret,
            ms.crsp_ret_raw,
            ms.crsp_price,
            ms.crsp_shrout,
            ms.market_equity_raw_prc_shrout,
            ms.shrcd AS crsp_shrcd,
            ms.exchcd AS crsp_exchcd,
            ms.siccd AS crsp_siccd,
            ms.monthly_cusips,
            ms.monthly_ncusips,
            ms.permno IS NOT NULL AS crsp_monthly_available_flag,
            ms.crsp_ret IS NOT NULL AS crsp_return_available_flag,
            ms.crsp_price IS NOT NULL AS crsp_price_available_flag,
            ms.crsp_shrout IS NOT NULL AS crsp_shrout_available_flag,
            ms.market_equity_raw_prc_shrout IS NOT NULL AS market_equity_available_flag,
            ms.shrcd IS NOT NULL AS share_code_available_flag,
            ms.exchcd IS NOT NULL AS exchange_code_available_flag
        FROM baseline_with_preferred_permno b
        LEFT JOIN monthly_stock ms
            ON b.preferred_permno = ms.permno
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
            b.preferred_permno,
            b.preferred_permco,
            c.gvkey,
            c.permno AS ccm_permno,
            c.permco AS ccm_permco,
            c.liid,
            c.linktype,
            c.linkprim,
            c.linkdt,
            c.linkenddt_filled,
            c.ccm_company_name,
            c.ccm_ticker,
            c.company_cusip,
            c.ccm_sic,
            c.ccm_source_row_number
        FROM baseline_with_crsp b
        JOIN ccm_link c
            ON b.preferred_permno = c.permno
            AND c.usable_ccm_link_flag
            AND b.month_end BETWEEN c.linkdt AND c.linkenddt_filled
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE active_ccm_counts AS
        SELECT
            baseline_row_id,
            COUNT(*) AS n_active_ccm_links,
            COUNT(DISTINCT gvkey) AS n_active_gvkey
        FROM active_ccm_links
        GROUP BY baseline_row_id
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
                row_number() OVER (
                    PARTITION BY a.baseline_row_id
                    ORDER BY
                        CASE WHEN a.linkprim = 'P' THEN 0 WHEN a.linkprim = 'C' THEN 1 ELSE 2 END,
                        CASE WHEN a.linktype = 'LC' THEN 0 WHEN a.linktype = 'LU' THEN 1 WHEN a.linktype = 'LS' THEN 2 ELSE 3 END,
                        a.linkdt DESC,
                        a.linkenddt_filled DESC,
                        a.gvkey,
                        a.ccm_source_row_number
                ) AS preferred_ccm_rank
            FROM active_ccm_links a
            JOIN active_ccm_counts c USING (baseline_row_id)
        )
        SELECT *
        FROM ranked
        WHERE preferred_ccm_rank = 1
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
            COALESCE(c.n_active_gvkey, 0) > 1 AS multiple_gvkey_flag,
            c.gvkey IS NOT NULL AS gvkey_available_flag
        FROM baseline_with_crsp b
        LEFT JOIN preferred_ccm_link c USING (baseline_row_id)
        """
    )


def create_compustat_match_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE annual_lag_policies AS
        SELECT * FROM (VALUES ('annual_lag_3m', 3), ('annual_lag_6m', 6))
            AS t(lag_policy, lag_months)
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE quarterly_lag_policies AS
        SELECT * FROM (VALUES ('quarterly_lag_1m', 1), ('quarterly_lag_2m', 2), ('quarterly_lag_3m', 3))
            AS t(lag_policy, lag_months)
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
            f.fiscal_year,
            f.indfmt,
            f.datafmt,
            f.popsrc,
            f.consol,
            f.currency,
            f.company_status,
            TRY_CAST(f.sic AS BIGINT) AS comp_sic,
            TRY_CAST(f.assets AS DOUBLE) AS assets,
            TRY_CAST(f.liabilities AS DOUBLE) AS liabilities,
            TRY_CAST(f.debt_long_term AS DOUBLE) AS debt_long_term,
            TRY_CAST(f.debt_current AS DOUBLE) AS debt_current,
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
                f.indfmt = CASE WHEN TRY_CAST(f.sic AS BIGINT) BETWEEN 6000 AND 6999 THEN 'FS' ELSE 'INDL' END
            ) AS preferred_indfmt_by_sic_flag,
            (
                f.datafmt = 'STD'
                AND f.consol = 'C'
                AND (f.popsrc IS NULL OR f.popsrc = '' OR f.popsrc = 'D')
            ) AS standard_filter_flag,
            f.currency = 'USD' AS currency_usd_flag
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
        CREATE OR REPLACE TEMP TABLE annual_candidate_counts AS
        SELECT
            baseline_row_id,
            lag_policy,
            COUNT(*) AS n_annual_candidates,
            COUNT(DISTINCT datadate) AS n_annual_candidate_datadates
        FROM annual_candidates
        GROUP BY 1, 2
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE annual_duplicate_candidate_counts AS
        SELECT
            baseline_row_id,
            year_month,
            lag_policy,
            SUM(n_rows - 1) AS n_duplicate_candidate_extra_rows
        FROM (
            SELECT baseline_row_id, year_month, lag_policy, datadate, COUNT(*) AS n_rows
            FROM annual_candidates
            GROUP BY 1, 2, 3, 4
            HAVING COUNT(*) > 1
        )
        GROUP BY 1, 2, 3
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE annual_resolved AS
        WITH ranked AS (
            SELECT
                a.*,
                c.n_annual_candidates,
                c.n_annual_candidate_datadates,
                row_number() OVER (
                    PARTITION BY a.baseline_row_id, a.lag_policy
                    ORDER BY
                        a.datadate DESC,
                        a.standard_filter_flag DESC,
                        a.currency_usd_flag DESC,
                        a.preferred_indfmt_by_sic_flag DESC,
                        a.source_row_number
                ) AS rn
            FROM annual_candidates a
            JOIN annual_candidate_counts c USING (baseline_row_id, lag_policy)
        )
        SELECT
            *,
            (
                assets IS NOT NULL
                AND liabilities IS NOT NULL
                AND debt_long_term IS NOT NULL
                AND debt_current IS NOT NULL
                AND sales IS NOT NULL
                AND (ebitda IS NOT NULL OR oibdp IS NOT NULL)
                AND income IS NOT NULL
                AND book_equity IS NOT NULL
                AND (market_value IS NOT NULL OR (shares IS NOT NULL AND price IS NOT NULL))
            ) AS annual_core_fields_available_flag
        FROM ranked
        WHERE rn = 1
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
            q.fiscal_year,
            q.fiscal_quarter,
            q.indfmt,
            q.datafmt,
            q.popsrc,
            q.consol,
            q.currency,
            q.company_status,
            TRY_CAST(q.sic AS BIGINT) AS comp_sic,
            TRY_CAST(q.assets AS DOUBLE) AS assets,
            TRY_CAST(q.liabilities AS DOUBLE) AS liabilities,
            TRY_CAST(q.debt_long_term AS DOUBLE) AS debt_long_term,
            TRY_CAST(q.debt_current AS DOUBLE) AS debt_current,
            TRY_CAST(q.sales AS DOUBLE) AS sales,
            TRY_CAST(q.income AS DOUBLE) AS income,
            TRY_CAST(q.book_equity AS DOUBLE) AS book_equity,
            TRY_CAST(q.shares AS DOUBLE) AS shares,
            TRY_CAST(q.price AS DOUBLE) AS price,
            TRY_CAST(q.market_value AS DOUBLE) AS market_value,
            TRY_CAST(q.market_equity_price_shares_candidate AS DOUBLE) AS market_equity_compustat,
            TRY_CAST(q.source_row_number AS BIGINT) AS source_row_number,
            (
                q.indfmt = CASE WHEN TRY_CAST(q.sic AS BIGINT) BETWEEN 6000 AND 6999 THEN 'FS' ELSE 'INDL' END
            ) AS preferred_indfmt_by_sic_flag,
            (
                q.datafmt = 'STD'
                AND q.consol = 'C'
                AND (q.popsrc IS NULL OR q.popsrc = '' OR q.popsrc = 'D')
            ) AS standard_filter_flag,
            q.currency = 'USD' AS currency_usd_flag
        FROM linked_base b
        JOIN quarterly_lag_policies p ON TRUE
        JOIN fundq q
            ON b.gvkey = q.gvkey
            AND TRY_CAST(q.datadate AS DATE) <= CAST(b.month_end - p.lag_months * INTERVAL '1 month' AS DATE)
            AND TRY_CAST(q.datadate AS DATE) >= CAST(b.month_end - INTERVAL '12 months' AS DATE)
        WHERE b.gvkey IS NOT NULL
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE quarterly_candidate_counts AS
        SELECT
            baseline_row_id,
            lag_policy,
            COUNT(*) AS n_quarterly_candidates,
            COUNT(DISTINCT datadate) AS n_quarterly_candidate_datadates
        FROM quarterly_candidates
        GROUP BY 1, 2
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE quarterly_duplicate_candidate_counts AS
        SELECT
            baseline_row_id,
            year_month,
            lag_policy,
            SUM(n_rows - 1) AS n_duplicate_candidate_extra_rows
        FROM (
            SELECT baseline_row_id, year_month, lag_policy, datadate, COUNT(*) AS n_rows
            FROM quarterly_candidates
            GROUP BY 1, 2, 3, 4
            HAVING COUNT(*) > 1
        )
        GROUP BY 1, 2, 3
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE quarterly_resolved AS
        WITH ranked AS (
            SELECT
                q.*,
                c.n_quarterly_candidates,
                c.n_quarterly_candidate_datadates,
                row_number() OVER (
                    PARTITION BY q.baseline_row_id, q.lag_policy
                    ORDER BY
                        q.datadate DESC,
                        q.standard_filter_flag DESC,
                        q.currency_usd_flag DESC,
                        q.preferred_indfmt_by_sic_flag DESC,
                        q.source_row_number
                ) AS rn
            FROM quarterly_candidates q
            JOIN quarterly_candidate_counts c USING (baseline_row_id, lag_policy)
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
            ) AS quarterly_core_fields_available_flag
        FROM ranked
        WHERE rn = 1
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE enriched_for_waterfall AS
        SELECT
            b.*,
            a6.datadate AS annual_6m_datadate,
            a6.annual_core_fields_available_flag,
            q3.datadate AS quarterly_3m_datadate,
            q3.quarterly_core_fields_available_flag
        FROM linked_base b
        LEFT JOIN annual_resolved a6
            ON b.baseline_row_id = a6.baseline_row_id
            AND a6.lag_policy = 'annual_lag_6m'
        LEFT JOIN quarterly_resolved q3
            ON b.baseline_row_id = q3.baseline_row_id
            AND q3.lag_policy = 'quarterly_lag_3m'
        """
    )


def metric_row(
    con: duckdb.DuckDBPyConnection,
    step_name: str,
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
            COUNT(DISTINCT preferred_permno) AS n_unique_permno,
            COUNT(DISTINCT preferred_permco) AS n_unique_permco,
            COUNT(DISTINCT gvkey) AS n_unique_gvkey
        FROM ({relation_sql})
        """
    )
    row.update(
        {
            "step": step_name,
            "difference_vs_paper_144933_rows": to_int(row["n_rows"]) - PAPER_ROWS,
            "difference_vs_paper_4380_bonds": to_int(row["n_unique_cusip_id"]) - PAPER_BONDS,
            "notes": notes,
        }
    )
    return row


def write_input_manifest(
    con: duckdb.DuckDBPyConnection,
    args: argparse.Namespace,
    bond_link_path: Path,
    bond_link_note: str,
) -> None:
    rows = []
    specs = [
        (
            "excess_return_candidates_manifest",
            args.excess_return_manifest,
            "year, month, policy_variant",
            "manifest range",
            "validated upstream",
            "Full excess-return candidate manifest.",
            f"SELECT COUNT(*) AS n_rows, MIN(year || '-' || month) AS first_date, MAX(year || '-' || month) AS last_date FROM read_csv_auto({qstr(args.excess_return_manifest)}, all_varchar=true)",
        ),
        (
            "target_baseline_excess_return_candidates",
            args.excess_return_root,
            "cusip_id, bond_sym_id, year_month, policy_variant",
            "2003-08 through 2020-09",
            "validated upstream",
            "Focus policy baseline_median_w5_10_200.",
            "SELECT COUNT(*) AS n_rows, MIN(year_month) AS first_date, MAX(year_month) AS last_date FROM baseline",
        ),
        (
            "bond_crsp_link",
            bond_link_path,
            "cusip, permno, permco, link_startdt, link_enddt",
            "link_startdt/link_enddt",
            "validated upstream",
            bond_link_note,
            "SELECT COUNT(*) AS n_rows, MIN(link_startdt)::VARCHAR AS first_date, MAX(link_enddt)::VARCHAR AS last_date FROM bond_crsp_link",
        ),
        (
            "crsp_monthly_stock",
            args.crsp_monthly_stock,
            "permno, year_month",
            "year_month",
            "validated upstream",
            "Validated CRSP monthly stock input.",
            "SELECT COUNT(*) AS n_rows, MIN(year_month) AS first_date, MAX(year_month) AS last_date FROM monthly_stock_raw",
        ),
        (
            "crsp_stock_header",
            args.crsp_stock_header,
            "permno",
            "begdat/enddat",
            "validated upstream",
            "Schema/reference input only for this audit.",
            "SELECT COUNT(*) AS n_rows, MIN(begdat) AS first_date, MAX(enddat) AS last_date FROM stock_header",
        ),
        (
            "crsp_stock_events_names",
            args.crsp_stock_events_names,
            "permno, name_start_date, name_end_date",
            "name_start_date/name_end_date",
            "validated upstream",
            "Schema/reference input only for this audit.",
            "SELECT COUNT(*) AS n_rows, MIN(name_start_date) AS first_date, MAX(name_end_date) AS last_date FROM stock_events_names",
        ),
        (
            "ccm_link_history",
            args.ccm_link,
            "permno, gvkey, linkdt, linkenddt_filled",
            "linkdt/linkenddt_filled",
            "validated upstream",
            "Usable link flags retained from validation.",
            "SELECT COUNT(*) AS n_rows, MIN(linkdt)::VARCHAR AS first_date, MAX(linkenddt_filled)::VARCHAR AS last_date FROM ccm_link",
        ),
        (
            "compustat_annual",
            args.compustat_annual,
            "gvkey, datadate",
            "datadate",
            "validated upstream",
            "Normalized annual fundamentals; duplicates retained.",
            "SELECT COUNT(*) AS n_rows, MIN(datadate) AS first_date, MAX(datadate) AS last_date FROM funda",
        ),
        (
            "compustat_quarterly",
            args.compustat_quarterly,
            "gvkey, datadate",
            "datadate",
            "validated upstream",
            "Normalized quarterly fundamentals; duplicates retained.",
            "SELECT COUNT(*) AS n_rows, MIN(datadate) AS first_date, MAX(datadate) AS last_date FROM fundq",
        ),
    ]
    for input_name, path, key_fields, date_range_label, status, notes, sql in specs:
        stats = fetch_one(con, sql)
        rows.append(
            {
                "input_name": input_name,
                "path": str(path),
                "exists": path.exists() if path.is_file() else path.exists(),
                "rows": stats["n_rows"],
                "key_fields": key_fields,
                "date_range": f"{stats.get('first_date', '')} through {stats.get('last_date', '')}",
                "validation_status_if_known": status,
                "notes": notes if date_range_label else notes,
            }
        )
    write_dict_report(
        args.output_dir / "linkage_input_manifest.csv",
        rows,
        [
            "input_name",
            "path",
            "exists",
            "rows",
            "key_fields",
            "date_range",
            "validation_status_if_known",
            "notes",
        ],
    )


def write_reports(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> dict[str, Any]:
    waterfall_rows = [
        metric_row(
            con,
            "baseline target-period rows",
            "SELECT *, NULL::BIGINT AS preferred_permno, NULL::BIGINT AS preferred_permco, NULL::VARCHAR AS gvkey FROM baseline",
            "Target-period baseline policy rows before firm linkage.",
        ),
        metric_row(
            con,
            "active Bond CRSP link rows",
            """
            SELECT b.*, p.preferred_permno, p.preferred_permco, NULL::VARCHAR AS gvkey
            FROM baseline b
            JOIN baseline_with_preferred_permno p USING (baseline_row_id)
            WHERE p.n_active_bond_links > 0
            """,
            "Rows with at least one active Bond CRSP Link in month; multiple active links are flagged elsewhere.",
        ),
        metric_row(
            con,
            "preferred Bond CRSP link rows",
            """
            SELECT *, NULL::VARCHAR AS gvkey
            FROM baseline_with_preferred_permno
            WHERE preferred_bond_link_available_flag
            """,
            "Audit-only preferred PERMNO selected for feasibility counts; not a final rule.",
        ),
        metric_row(
            con,
            "CRSP monthly stock available rows",
            """
            SELECT *, NULL::VARCHAR AS gvkey
            FROM baseline_with_crsp
            WHERE crsp_monthly_available_flag
            """,
            "Preferred PERMNO has CRSP monthly stock in the same year_month.",
        ),
        metric_row(
            con,
            "CCM active usable link rows",
            "SELECT * FROM linked_base WHERE n_active_ccm_links > 0",
            "Preferred PERMNO has active usable CCM link using LC/LU/LS and P/C.",
        ),
        metric_row(
            con,
            "GVKEY assigned rows",
            "SELECT * FROM linked_base WHERE gvkey_available_flag",
            "Audit-only preferred GVKEY selected when active usable CCM link exists.",
        ),
        metric_row(
            con,
            "annual Compustat available with 3-month lag",
            """
            SELECT b.*
            FROM linked_base b
            JOIN annual_resolved a
                ON b.baseline_row_id = a.baseline_row_id
                AND a.lag_policy = 'annual_lag_3m'
            """,
            "Most recent annual DATADATE after 3-month lag, within 24 months.",
        ),
        metric_row(
            con,
            "annual Compustat available with 6-month lag",
            """
            SELECT b.*
            FROM linked_base b
            JOIN annual_resolved a
                ON b.baseline_row_id = a.baseline_row_id
                AND a.lag_policy = 'annual_lag_6m'
            """,
            "Most recent annual DATADATE after 6-month lag, within 24 months.",
        ),
        metric_row(
            con,
            "quarterly Compustat available with 1-month lag",
            """
            SELECT b.*
            FROM linked_base b
            JOIN quarterly_resolved q
                ON b.baseline_row_id = q.baseline_row_id
                AND q.lag_policy = 'quarterly_lag_1m'
            """,
            "Most recent quarterly DATADATE after 1-month lag, within 12 months.",
        ),
        metric_row(
            con,
            "quarterly Compustat available with 2-month lag",
            """
            SELECT b.*
            FROM linked_base b
            JOIN quarterly_resolved q
                ON b.baseline_row_id = q.baseline_row_id
                AND q.lag_policy = 'quarterly_lag_2m'
            """,
            "Most recent quarterly DATADATE after 2-month lag, within 12 months.",
        ),
        metric_row(
            con,
            "quarterly Compustat available with 3-month lag",
            """
            SELECT b.*
            FROM linked_base b
            JOIN quarterly_resolved q
                ON b.baseline_row_id = q.baseline_row_id
                AND q.lag_policy = 'quarterly_lag_3m'
            """,
            "Most recent quarterly DATADATE after 3-month lag, within 12 months.",
        ),
    ]
    write_dict_report(
        args.output_dir / "linkage_waterfall_target_baseline.csv",
        waterfall_rows,
        [
            "step",
            "n_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_unique_permno",
            "n_unique_permco",
            "n_unique_gvkey",
            "difference_vs_paper_144933_rows",
            "difference_vs_paper_4380_bonds",
            "notes",
        ],
    )
    write_query_report(
        con,
        args.output_dir / "bond_crsp_link_active_monthly_audit.csv",
        """
        SELECT
            b.year_month,
            COUNT(*) AS baseline_rows,
            SUM(CASE WHEN COALESCE(c.n_active_bond_links, 0) > 0 THEN 1 ELSE 0 END) AS rows_with_active_bond_crsp_link,
            SUM(CASE WHEN COALESCE(c.n_active_bond_links, 0) = 0 THEN 1 ELSE 0 END) AS rows_with_no_bond_crsp_link,
            SUM(CASE WHEN COALESCE(c.n_active_bond_links, 0) > 1 THEN 1 ELSE 0 END) AS rows_with_multiple_active_bond_crsp_links,
            COUNT(DISTINCT b.cusip_id) FILTER (WHERE COALESCE(c.n_active_bond_links, 0) > 0) AS unique_cusips_linked,
            COUNT(DISTINCT p.preferred_permno) AS unique_permnos,
            COUNT(DISTINCT p.preferred_permco) AS unique_permcos
        FROM baseline b
        LEFT JOIN active_bond_link_counts c USING (baseline_row_id)
        LEFT JOIN baseline_with_preferred_permno p USING (baseline_row_id)
        GROUP BY b.year_month
        ORDER BY b.year_month
        """,
    )
    write_query_report(
        con,
        args.output_dir / "crsp_monthly_stock_link_audit.csv",
        """
        SELECT
            year_month,
            SUM(CASE WHEN preferred_permno IS NOT NULL THEN 1 ELSE 0 END) AS rows_with_preferred_permno,
            SUM(CASE WHEN crsp_monthly_available_flag THEN 1 ELSE 0 END) AS rows_with_crsp_monthly_stock,
            SUM(CASE WHEN preferred_permno IS NOT NULL AND NOT crsp_monthly_available_flag THEN 1 ELSE 0 END) AS rows_missing_crsp_monthly_stock,
            SUM(CASE WHEN crsp_return_available_flag THEN 1 ELSE 0 END) AS rows_with_crsp_return,
            SUM(CASE WHEN market_equity_available_flag THEN 1 ELSE 0 END) AS rows_with_market_equity,
            SUM(CASE WHEN share_code_available_flag THEN 1 ELSE 0 END) AS rows_with_share_code,
            SUM(CASE WHEN exchange_code_available_flag THEN 1 ELSE 0 END) AS rows_with_exchange_code
        FROM baseline_with_crsp
        GROUP BY year_month
        ORDER BY year_month
        """,
    )
    write_query_report(
        con,
        args.output_dir / "ccm_link_audit.csv",
        """
        SELECT
            b.year_month,
            SUM(CASE WHEN COALESCE(c.n_active_ccm_links, 0) > 0 THEN 1 ELSE 0 END) AS rows_with_active_usable_ccm_link,
            SUM(CASE WHEN b.preferred_permno IS NOT NULL AND COALESCE(c.n_active_ccm_links, 0) = 0 THEN 1 ELSE 0 END) AS rows_missing_ccm_link,
            SUM(CASE WHEN COALESCE(c.n_active_gvkey, 0) > 1 THEN 1 ELSE 0 END) AS rows_with_multiple_gvkeys,
            COUNT(DISTINCT p.gvkey) AS unique_gvkeys,
            COUNT(DISTINCT b.preferred_permno) FILTER (WHERE COALESCE(c.n_active_ccm_links, 0) > 0) AS unique_permnos,
            COUNT(DISTINCT b.preferred_permco) FILTER (WHERE COALESCE(c.n_active_ccm_links, 0) > 0) AS unique_permcos
        FROM baseline_with_crsp b
        LEFT JOIN active_ccm_counts c USING (baseline_row_id)
        LEFT JOIN preferred_ccm_link p USING (baseline_row_id)
        GROUP BY b.year_month
        ORDER BY b.year_month
        """,
    )
    write_query_report(
        con,
        args.output_dir / "compustat_annual_link_audit.csv",
        """
        WITH base_by_month AS (
            SELECT year_month, COUNT(*) AS rows_with_gvkey
            FROM linked_base
            WHERE gvkey IS NOT NULL
            GROUP BY year_month
        ),
        resolved AS (
            SELECT
                year_month,
                lag_policy,
                COUNT(*) AS rows_with_annual_compustat_match,
                SUM(CASE WHEN annual_core_fields_available_flag THEN 1 ELSE 0 END) AS rows_with_required_core_annual_fields
            FROM annual_resolved
            GROUP BY 1, 2
        ),
        dup_candidates AS (
            SELECT
                year_month,
                lag_policy,
                COALESCE(SUM(n_duplicate_candidate_extra_rows), 0) AS duplicate_candidate_rows
            FROM annual_duplicate_candidate_counts
            GROUP BY 1, 2
        )
        SELECT
            m.year_month,
            p.lag_policy,
            COALESCE(b.rows_with_gvkey, 0) AS rows_with_gvkey,
            COALESCE(r.rows_with_annual_compustat_match, 0) AS rows_with_annual_compustat_match,
            COALESCE(b.rows_with_gvkey, 0) - COALESCE(r.rows_with_annual_compustat_match, 0) AS rows_missing_annual_match,
            COALESCE(r.rows_with_required_core_annual_fields, 0) AS rows_with_required_core_annual_fields,
            COALESCE(d.duplicate_candidate_rows, 0) AS duplicate_candidate_rows,
            0 AS duplicate_resolved_rows_under_audit_selection_policy
        FROM (SELECT DISTINCT year_month FROM baseline) m
        CROSS JOIN annual_lag_policies p
        LEFT JOIN base_by_month b ON m.year_month = b.year_month
        LEFT JOIN resolved r ON m.year_month = r.year_month AND p.lag_policy = r.lag_policy
        LEFT JOIN dup_candidates d ON m.year_month = d.year_month AND p.lag_policy = d.lag_policy
        ORDER BY m.year_month, p.lag_policy
        """,
    )
    write_query_report(
        con,
        args.output_dir / "compustat_quarterly_link_audit.csv",
        """
        WITH base_by_month AS (
            SELECT year_month, COUNT(*) AS rows_with_gvkey
            FROM linked_base
            WHERE gvkey IS NOT NULL
            GROUP BY year_month
        ),
        resolved AS (
            SELECT
                year_month,
                lag_policy,
                COUNT(*) AS rows_with_quarterly_compustat_match,
                SUM(CASE WHEN quarterly_core_fields_available_flag THEN 1 ELSE 0 END) AS rows_with_required_core_quarterly_fields
            FROM quarterly_resolved
            GROUP BY 1, 2
        ),
        dup_candidates AS (
            SELECT
                year_month,
                lag_policy,
                COALESCE(SUM(n_duplicate_candidate_extra_rows), 0) AS duplicate_candidate_rows
            FROM quarterly_duplicate_candidate_counts
            GROUP BY 1, 2
        )
        SELECT
            m.year_month,
            p.lag_policy,
            COALESCE(b.rows_with_gvkey, 0) AS rows_with_gvkey,
            COALESCE(r.rows_with_quarterly_compustat_match, 0) AS rows_with_quarterly_compustat_match,
            COALESCE(b.rows_with_gvkey, 0) - COALESCE(r.rows_with_quarterly_compustat_match, 0) AS rows_missing_quarterly_match,
            COALESCE(r.rows_with_required_core_quarterly_fields, 0) AS rows_with_required_core_quarterly_fields,
            COALESCE(d.duplicate_candidate_rows, 0) AS duplicate_candidate_rows,
            0 AS duplicate_resolved_rows_under_audit_selection_policy
        FROM (SELECT DISTINCT year_month FROM baseline) m
        CROSS JOIN quarterly_lag_policies p
        LEFT JOIN base_by_month b ON m.year_month = b.year_month
        LEFT JOIN resolved r ON m.year_month = r.year_month AND p.lag_policy = r.lag_policy
        LEFT JOIN dup_candidates d ON m.year_month = d.year_month AND p.lag_policy = d.lag_policy
        ORDER BY m.year_month, p.lag_policy
        """,
    )

    characteristic_steps = [
        ("baseline target rows", "TRUE", "Target baseline candidate rows."),
        ("linked PERMNO", "preferred_permno IS NOT NULL", "Audit-only preferred Bond CRSP PERMNO present."),
        ("CRSP monthly stock available", "preferred_permno IS NOT NULL AND crsp_monthly_available_flag", "Same-month CRSP monthly stock present."),
        ("market equity available", "preferred_permno IS NOT NULL AND crsp_monthly_available_flag AND market_equity_available_flag", "CRSP market equity computable."),
        ("CCM GVKEY available", "preferred_permno IS NOT NULL AND crsp_monthly_available_flag AND market_equity_available_flag AND gvkey_available_flag", "Active usable CCM GVKEY present."),
        ("annual accounting available under 6-month lag", "preferred_permno IS NOT NULL AND crsp_monthly_available_flag AND market_equity_available_flag AND gvkey_available_flag AND annual_6m_datadate IS NOT NULL", "Annual Compustat match under 6-month lag."),
        ("quarterly accounting available under 3-month lag", "preferred_permno IS NOT NULL AND crsp_monthly_available_flag AND market_equity_available_flag AND gvkey_available_flag AND annual_6m_datadate IS NOT NULL AND quarterly_3m_datadate IS NOT NULL", "Quarterly Compustat match under 3-month lag."),
        ("required annual core fields available", "preferred_permno IS NOT NULL AND crsp_monthly_available_flag AND market_equity_available_flag AND gvkey_available_flag AND annual_6m_datadate IS NOT NULL AND quarterly_3m_datadate IS NOT NULL AND annual_core_fields_available_flag", "Annual core fields present."),
        ("required quarterly core fields available", "preferred_permno IS NOT NULL AND crsp_monthly_available_flag AND market_equity_available_flag AND gvkey_available_flag AND annual_6m_datadate IS NOT NULL AND quarterly_3m_datadate IS NOT NULL AND annual_core_fields_available_flag AND quarterly_core_fields_available_flag", "Quarterly core fields present."),
        ("known grade", "preferred_permno IS NOT NULL AND crsp_monthly_available_flag AND market_equity_available_flag AND gvkey_available_flag AND annual_6m_datadate IS NOT NULL AND quarterly_3m_datadate IS NOT NULL AND annual_core_fields_available_flag AND quarterly_core_fields_available_flag AND known_grade_flag", "Known TRACE grade."),
        ("non-extreme total/simple/Treasury excess", "preferred_permno IS NOT NULL AND crsp_monthly_available_flag AND market_equity_available_flag AND gvkey_available_flag AND annual_6m_datadate IS NOT NULL AND quarterly_3m_datadate IS NOT NULL AND annual_core_fields_available_flag AND quarterly_core_fields_available_flag AND known_grade_flag AND NOT total_return_extreme_flag AND NOT simple_rf1m_excess_return_extreme_flag AND NOT treasury_tenor_matched_excess_return_extreme_flag", "Non-extreme total and excess-return flags."),
    ]
    readiness_rows = []
    for step, condition, notes in characteristic_steps:
        row = fetch_one(
            con,
            f"""
            SELECT
                COUNT(*) AS n_rows,
                COUNT(DISTINCT cusip_id) AS n_unique_bonds,
                COUNT(DISTINCT gvkey) AS n_unique_gvkey
            FROM enriched_for_waterfall
            WHERE {condition}
            """,
        )
        row.update(
            {
                "step": step,
                "row_difference_vs_144933": to_int(row["n_rows"]) - PAPER_ROWS,
                "bond_difference_vs_4380": to_int(row["n_unique_bonds"]) - PAPER_BONDS,
                "notes": notes,
            }
        )
        readiness_rows.append(row)
    write_dict_report(
        args.output_dir / "characteristic_readiness_waterfall.csv",
        readiness_rows,
        [
            "step",
            "n_rows",
            "n_unique_bonds",
            "n_unique_gvkey",
            "row_difference_vs_144933",
            "bond_difference_vs_4380",
            "notes",
        ],
    )

    identifier_rows = []
    for name, expr, relation in [
        ("cusip_id", "cusip_id", "baseline"),
        ("bond_sym_id", "bond_sym_id", "baseline"),
        ("cusip_id + bond_sym_id", "cusip_id || '|' || bond_sym_id", "baseline"),
        ("CUSIP6 issuer", "cusip6", "baseline"),
        ("PERMNO", "CAST(preferred_permno AS VARCHAR)", "linked_base"),
        ("PERMCO", "CAST(preferred_permco AS VARCHAR)", "linked_base"),
        ("GVKEY", "gvkey", "linked_base"),
    ]:
        row = fetch_one(
            con,
            f"""
            WITH counts AS (
                SELECT {expr} AS identifier_value, COUNT(*) AS n_rows
                FROM {relation}
                WHERE {expr} IS NOT NULL
                GROUP BY 1
            )
            SELECT
                COUNT(*) AS n_unique,
                SUM(n_rows) AS n_rows,
                median(n_rows) AS median_rows_per_identifier,
                quantile_cont(n_rows, 0.95) AS p95_rows_per_identifier
            FROM counts
            """,
        )
        row.update(
            {
                "identifier_definition": name,
                "comparison_to_paper_4380_bonds": to_int(row["n_unique"]) - PAPER_BONDS,
                "notes": "Unique count from target-period baseline and audit-only preferred links where applicable.",
            }
        )
        identifier_rows.append(row)
    write_dict_report(
        args.output_dir / "identifier_comparison_to_paper_anchor.csv",
        identifier_rows,
        [
            "identifier_definition",
            "n_unique",
            "n_rows",
            "median_rows_per_identifier",
            "p95_rows_per_identifier",
            "comparison_to_paper_4380_bonds",
            "notes",
        ],
    )

    write_query_report(
        con,
        args.output_dir / "linkage_multiple_match_cases.csv",
        """
        WITH bond_cases AS (
            SELECT
                'multiple_active_bond_crsp_links' AS case_type,
                b.baseline_row_id,
                b.cusip_id,
                b.bond_sym_id,
                b.year_month,
                CAST(NULL AS VARCHAR) AS gvkey,
                string_agg(DISTINCT CAST(a.permno AS VARCHAR), '|') AS permnos,
                string_agg(DISTINCT CAST(a.permco AS VARCHAR), '|') AS permcos,
                COUNT(*) AS n_candidate_rows,
                MIN(a.link_startdt)::VARCHAR AS first_candidate_start,
                MAX(a.link_enddt)::VARCHAR AS last_candidate_end
            FROM baseline b
            JOIN active_bond_links a USING (baseline_row_id)
            GROUP BY b.baseline_row_id, b.cusip_id, b.bond_sym_id, b.year_month
            HAVING COUNT(*) > 1
        ),
        ccm_cases AS (
            SELECT
                'multiple_active_ccm_gvkeys' AS case_type,
                b.baseline_row_id,
                b.cusip_id,
                b.bond_sym_id,
                b.year_month,
                string_agg(DISTINCT a.gvkey, '|') AS gvkey,
                string_agg(DISTINCT CAST(a.preferred_permno AS VARCHAR), '|') AS permnos,
                string_agg(DISTINCT CAST(a.preferred_permco AS VARCHAR), '|') AS permcos,
                COUNT(*) AS n_candidate_rows,
                MIN(a.linkdt)::VARCHAR AS first_candidate_start,
                MAX(a.linkenddt_filled)::VARCHAR AS last_candidate_end
            FROM baseline b
            JOIN active_ccm_links a USING (baseline_row_id)
            GROUP BY b.baseline_row_id, b.cusip_id, b.bond_sym_id, b.year_month
            HAVING COUNT(DISTINCT a.gvkey) > 1
        ),
        annual_dup AS (
            SELECT
                'duplicate_annual_compustat_candidates' AS case_type,
                b.baseline_row_id,
                b.cusip_id,
                b.bond_sym_id,
                b.year_month,
                b.gvkey,
                CAST(b.preferred_permno AS VARCHAR) AS permnos,
                CAST(b.preferred_permco AS VARCHAR) AS permcos,
                COUNT(*) AS n_candidate_rows,
                MIN(a.datadate)::VARCHAR AS first_candidate_start,
                MAX(a.datadate)::VARCHAR AS last_candidate_end
            FROM linked_base b
            JOIN annual_candidates a USING (baseline_row_id)
            GROUP BY b.baseline_row_id, b.cusip_id, b.bond_sym_id, b.year_month, b.gvkey, b.preferred_permno, b.preferred_permco, a.lag_policy, a.datadate
            HAVING COUNT(*) > 1
        ),
        quarterly_dup AS (
            SELECT
                'duplicate_quarterly_compustat_candidates' AS case_type,
                b.baseline_row_id,
                b.cusip_id,
                b.bond_sym_id,
                b.year_month,
                b.gvkey,
                CAST(b.preferred_permno AS VARCHAR) AS permnos,
                CAST(b.preferred_permco AS VARCHAR) AS permcos,
                COUNT(*) AS n_candidate_rows,
                MIN(q.datadate)::VARCHAR AS first_candidate_start,
                MAX(q.datadate)::VARCHAR AS last_candidate_end
            FROM linked_base b
            JOIN quarterly_candidates q USING (baseline_row_id)
            GROUP BY b.baseline_row_id, b.cusip_id, b.bond_sym_id, b.year_month, b.gvkey, b.preferred_permno, b.preferred_permco, q.lag_policy, q.datadate
            HAVING COUNT(*) > 1
        ),
        all_cases AS (
            SELECT * FROM bond_cases
            UNION ALL SELECT * FROM ccm_cases
            UNION ALL SELECT * FROM annual_dup
            UNION ALL SELECT * FROM quarterly_dup
        )
        SELECT *
        FROM (
            SELECT
                *,
                row_number() OVER (PARTITION BY case_type ORDER BY n_candidate_rows DESC, year_month, cusip_id) AS sample_rank
            FROM all_cases
        )
        WHERE sample_rank <= 500
        ORDER BY case_type, sample_rank
        """,
    )
    write_query_report(
        con,
        args.output_dir / "linked_sample_outlier_sample.csv",
        """
        WITH outliers AS (
            SELECT
                e.baseline_row_id,
                e.cusip_id,
                e.bond_sym_id,
                e.year_month,
                e.total_return_candidate,
                e.simple_rf1m_excess_return_candidate,
                e.treasury_tenor_matched_excess_return_candidate,
                e.preferred_permno AS permno,
                e.preferred_permco AS permco,
                e.gvkey,
                e.annual_6m_datadate AS compustat_annual_datadate_6m,
                e.quarterly_3m_datadate AS compustat_quarterly_datadate_3m,
                e.begin_grade,
                e.end_grade,
                e.begin_ind_144a,
                e.end_ind_144a,
                e.remaining_maturity_years,
                e.matched_treasury_tenor,
                e.total_return_extreme_flag,
                e.simple_rf1m_excess_return_extreme_flag,
                e.treasury_tenor_matched_excess_return_extreme_flag,
                e.n_active_bond_links = 0 AS missing_bond_crsp_link_flag,
                e.n_active_bond_links > 1 AS multiple_bond_crsp_link_flag,
                NOT e.crsp_monthly_available_flag AND e.preferred_permno IS NOT NULL AS missing_crsp_monthly_stock_flag,
                e.n_active_ccm_links = 0 AND e.preferred_permno IS NOT NULL AS missing_ccm_link_flag,
                e.n_active_gvkey > 1 AS multiple_ccm_gvkey_flag,
                e.annual_6m_datadate IS NULL AND e.gvkey IS NOT NULL AS missing_compustat_annual_6m_flag,
                e.quarterly_3m_datadate IS NULL AND e.gvkey IS NOT NULL AS missing_compustat_quarterly_3m_flag
            FROM enriched_for_waterfall e
            WHERE e.n_active_bond_links = 0
               OR e.n_active_bond_links > 1
               OR (NOT e.crsp_monthly_available_flag AND e.preferred_permno IS NOT NULL)
               OR (e.n_active_ccm_links = 0 AND e.preferred_permno IS NOT NULL)
               OR e.n_active_gvkey > 1
               OR (e.annual_6m_datadate IS NULL AND e.gvkey IS NOT NULL)
               OR e.total_return_extreme_flag
               OR e.simple_rf1m_excess_return_extreme_flag
               OR e.treasury_tenor_matched_excess_return_extreme_flag
        )
        SELECT *
        FROM outliers
        ORDER BY
            missing_bond_crsp_link_flag DESC,
            missing_ccm_link_flag DESC,
            missing_compustat_annual_6m_flag DESC,
            multiple_bond_crsp_link_flag DESC,
            multiple_ccm_gvkey_flag DESC,
            total_return_extreme_flag DESC,
            year_month,
            cusip_id
        LIMIT 1000
        """,
    )
    return {
        "baseline": fetch_one(con, "SELECT COUNT(*) AS n_rows, COUNT(DISTINCT cusip_id) AS n_bonds FROM baseline"),
        "active_bond": fetch_one(con, "SELECT COUNT(*) AS n_rows FROM baseline_with_preferred_permno WHERE n_active_bond_links > 0"),
        "crsp": fetch_one(con, "SELECT COUNT(*) AS n_rows FROM baseline_with_crsp WHERE crsp_monthly_available_flag"),
        "gvkey": fetch_one(con, "SELECT COUNT(*) AS n_rows FROM linked_base WHERE gvkey_available_flag"),
        "annual_6m": fetch_one(con, "SELECT COUNT(*) AS n_rows FROM annual_resolved WHERE lag_policy = 'annual_lag_6m'"),
        "quarterly_3m": fetch_one(con, "SELECT COUNT(*) AS n_rows FROM quarterly_resolved WHERE lag_policy = 'quarterly_lag_3m'"),
        "closest": min(
            readiness_rows,
            key=lambda row: abs(to_int(row["n_rows"]) - PAPER_ROWS),
        ),
    }


def write_design_memo(con: duckdb.DuckDBPyConnection, args: argparse.Namespace, summary: dict[str, Any]) -> None:
    waterfall = fetch_dicts(
        con,
        f"SELECT * FROM read_csv_auto({qstr(args.output_dir / 'linkage_waterfall_target_baseline.csv')}, all_varchar=true)",
    )
    readiness = fetch_dicts(
        con,
        f"SELECT * FROM read_csv_auto({qstr(args.output_dir / 'characteristic_readiness_waterfall.csv')}, all_varchar=true)",
    )
    waterfall_lines = "\n".join(
        f"- {row['step']}: {int(float(row['n_rows'])):,} rows; "
        f"{int(float(row['n_unique_cusip_id'])):,} CUSIPs; "
        f"{int(float(row['n_unique_gvkey'] or 0)):,} GVKEYs"
        for row in waterfall
    )
    readiness_lines = "\n".join(
        f"- {row['step']}: {int(float(row['n_rows'])):,} rows; "
        f"{int(float(row['n_unique_bonds'])):,} CUSIPs"
        for row in readiness
    )
    closest = summary["closest"]
    memo = f"""# TRACE CRSP CCM Compustat Linkage Design Memo

This is a read-only date-aware linkage feasibility audit. No final return panel,
production row drops, final filters, caps, winsorization, or scaled returns were
created.

## Feasibility

Date-aware firm linkage is feasible with the available local files:

- Bond CRSP Link provides CUSIP-to-PERMNO/PERMCO windows.
- CRSP monthly stock provides same-month PERMNO observations and market equity inputs.
- CCM provides usable PERMNO-to-GVKEY windows using linktype LC/LU/LS and linkprim P/C.
- Compustat annual and quarterly files provide lagged accounting candidate matches.

Multiple-link cases and duplicate Compustat candidate records still require an
explicit selection policy before a final analysis-ready panel can be created.

## Linkage Waterfall

{waterfall_lines}

## Characteristic Readiness

{readiness_lines}

Closest count to the paper row anchor is `{closest['step']}` with
{to_int(closest['n_rows']):,} rows, a difference of
{to_int(closest['row_difference_vs_144933']):,} versus 144,933 rows.

## Interpretation

The linked sample remains larger than the paper anchor after broad firm linkage.
That suggests the remaining gap is likely driven by characteristic construction
requirements, characteristic availability screens, bond definition choices, and
future explicit sample filters rather than by the basic return construction.

## Recommended Next Step

Implement a read-only characteristic-construction feasibility audit using the
audit-only preferred PERMNO/GVKEY links and both Compustat lag policies. That
audit should compare candidate characteristics and duplicate-resolution policies
without creating a final panel or choosing final filters.
"""
    write_text(args.output_dir / "trace_crsp_ccm_compustat_linkage_design_memo.md", memo)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bond_link_path, bond_link_note = resolve_bond_link_path(args)
    for path, label in [
        (args.excess_return_manifest, "excess-return manifest"),
        (args.crsp_monthly_stock, "CRSP monthly stock"),
        (args.crsp_stock_header, "CRSP stock header"),
        (args.crsp_stock_events_names, "CRSP events/names"),
        (args.ccm_link, "CCM link history"),
        (args.compustat_annual, "Compustat annual"),
        (args.compustat_quarterly, "Compustat quarterly"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")

    con = duckdb.connect()
    configure_duckdb(con, args)
    create_base_views(con, args, bond_link_path)
    create_linkage_tables(con)
    create_compustat_match_tables(con)
    write_input_manifest(con, args, bond_link_path, bond_link_note)
    summary = write_reports(con, args)
    write_design_memo(con, args, summary)

    print("\nTRACE CRSP CCM Compustat linkage audit complete.")
    print(
        "Baseline target rows/bonds: "
        f"{to_int(summary['baseline']['n_rows']):,} / {to_int(summary['baseline']['n_bonds']):,}"
    )
    print(f"Active Bond CRSP linked rows: {to_int(summary['active_bond']['n_rows']):,}")
    print(f"CRSP monthly available rows: {to_int(summary['crsp']['n_rows']):,}")
    print(f"CCM/GVKEY linked rows: {to_int(summary['gvkey']['n_rows']):,}")
    print(f"Annual Compustat 6-month lag rows: {to_int(summary['annual_6m']['n_rows']):,}")
    print(f"Quarterly Compustat 3-month lag rows: {to_int(summary['quarterly_3m']['n_rows']):,}")
    closest = summary["closest"]
    print(
        "Closest characteristic-readiness count to paper anchor: "
        f"{closest['step']} = {to_int(closest['n_rows']):,} rows"
    )
    print("Recommendation: run a read-only characteristic construction feasibility audit next.")
    print(f"Reports: {args.output_dir}")


if __name__ == "__main__":
    main()
