#!/usr/bin/env python3
"""Audit cleaned TRACE trade linkage to TRACE master as-of intervals.

This script is intentionally read-only. It does not modify approved Phase 1
scripts, does not modify cleaned transaction files, does not create a linked
production panel, and does not construct prices or returns. It compresses each
cleaned period to unique CUSIP-symbol-trade-date keys and audits master linkage
on those keys.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


MASTER_CATEGORY_FIELDS = [
    "sub_prdct_type",
    "debt_type_cd",
    "scrty_type_cd",
    "scrty_sbtp_cd",
    "cpn_type_cd",
    "ind_144a",
    "cnvrb_fl",
    "grade",
    "dissem",
]

PRICE_CATEGORY_FIELDS = [
    "sub_prdct_type",
    "debt_type_cd",
    "scrty_type_cd",
    "scrty_sbtp_cd",
    "cnvrb_fl",
    "ind_144a",
    "grade",
]

CONFLICT_FIELDS = [
    "sym_cd",
    "sub_prdct_type",
    "debt_type_cd",
    "scrty_type_cd",
    "scrty_sbtp_cd",
    "cpn_rt",
    "cpn_type_cd",
    "mtrty_dt",
    "ind_144a",
    "cnvrb_fl",
    "grade",
]

PERIOD_SUMMARY_COLUMNS = [
    "period",
    "n_trade_rows",
    "n_unique_cusip_trade_dates",
    "n_unique_cusip_sym_trade_dates",
    "n_unique_cusip_id",
    "n_unique_bond_sym_id",
    "n_keys_with_no_master_cusip",
    "n_keys_with_master_cusip_but_no_asof_match",
    "n_keys_with_one_asof_match_by_cusip",
    "n_keys_with_multiple_asof_matches_by_cusip",
    "n_keys_with_one_asof_match_after_sym_tiebreak",
    "n_keys_with_multiple_asof_matches_after_sym_tiebreak",
    "n_keys_resolved_by_sym_tiebreak",
    "n_trade_rows_no_master_cusip",
    "n_trade_rows_no_asof_match",
    "n_trade_rows_one_asof_match",
    "n_trade_rows_multiple_asof_match",
    "n_trade_rows_resolved_by_sym_tiebreak",
]

MONTHLY_SUMMARY_COLUMNS = ["year_month"] + PERIOD_SUMMARY_COLUMNS[1:]

NO_ASOF_SAMPLE_COLUMNS = [
    "cusip_id",
    "bond_sym_id",
    "trd_exctn_dt",
    "n_trades",
    "closest_master_stdt",
    "closest_master_enddt",
    "master_sym_cd_values",
]

MULTI_MATCH_SAMPLE_COLUMNS = [
    "cusip_id",
    "bond_sym_id",
    "trd_exctn_dt",
    "n_trades",
    "number_of_asof_matches",
    "number_of_matches_with_sym_cd_eq_bond_sym_id",
    "sym_cd",
    "company_symbol",
    "issuer_nm",
    "scrty_ds",
    "sub_prdct_type",
    "debt_type_cd",
    "scrty_type_cd",
    "scrty_sbtp_cd",
    "cpn_rt",
    "cpn_type_cd",
    "mtrty_dt",
    "ind_144a",
    "cnvrb_fl",
    "grade",
    "stdt",
    "enddt",
]

WATERFALL_STEPS = [
    ("cleaned trade rows", "TRUE"),
    ("nonblank CUSIP rows", "cusip_id IS NOT NULL AND cusip_id <> ''"),
    ("CUSIP found in master", "master_cusip_found"),
    ("CUSIP as-of matched", "asof_match_count > 0"),
    ("exactly one as-of match", "asof_match_count = 1"),
    ("multiple as-of matches", "asof_match_count > 1"),
    (
        "multiple as-of matches resolved uniquely by bond_sym_id = sym_cd",
        "asof_match_count > 1 AND sym_match_count = 1",
    ),
    (
        "still ambiguous after sym_cd tie-break",
        "asof_match_count > 1 AND sym_match_count <> 1",
    ),
    ("no as-of match", "master_cusip_found AND asof_match_count = 0"),
    ("no master CUSIP", "NOT master_cusip_found"),
]


@dataclass(frozen=True)
class PeriodFile:
    period: str
    path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit cleaned TRACE trade linkage to TRACE master as-of dates."
    )
    parser.add_argument("--cleaned-dir", type=Path, default=Path("data/cleaned/btds"))
    parser.add_argument(
        "--canonical-manifest",
        type=Path,
        default=None,
        help=(
            "Canonical cleaned-output manifest. Defaults to "
            "<cleaned-dir>/_dick_nielsen_cleaning_manifest_canonical.csv."
        ),
    )
    parser.add_argument(
        "--master-parquet",
        type=Path,
        default=Path("data/parquet_raw/master/trace_master_file.parquet"),
        help="TRACE master Parquet file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/master_linkage"),
        help="Output directory for cleaned-trade/master linkage audit CSVs.",
    )
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_master_linkage_duckdb"),
    )
    parser.add_argument(
        "--periods",
        nargs="*",
        default=None,
        help="Optional manifest period labels to audit, such as 2002-07 2007.",
    )
    parser.add_argument("--sample-size", type=int, default=500)
    return parser.parse_args()


def qstr(value: str | Path) -> str:
    text = str(value)
    return "'" + text.replace("'", "''") + "'"


def read_manifest(path: Path, periods: list[str] | None) -> list[PeriodFile]:
    selected = set(periods or [])
    period_files: list[PeriodFile] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            period = row["period_label"]
            if selected and period not in selected:
                continue
            raw_path = row.get("actual_output_path") or row.get("expected_output_path")
            if not raw_path:
                raise ValueError(f"Manifest row for {period} has no cleaned output path")
            period_files.append(PeriodFile(period=period, path=Path(raw_path)))

    if selected:
        found = {item.period for item in period_files}
        missing = sorted(selected - found)
        if missing:
            raise ValueError(f"Requested periods not found in manifest: {', '.join(missing)}")

    if not period_files:
        raise ValueError(f"No cleaned output periods found in manifest {path}")
    return period_files


def configure_duckdb(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    args.duckdb_temp_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET memory_limit = {qstr(args.duckdb_memory_limit)}")
    con.execute(f"SET temp_directory = {qstr(args.duckdb_temp_dir)}")
    con.execute("SET preserve_insertion_order = false")


def fetch_dicts(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, Any]]:
    result = con.execute(sql)
    columns = [item[0] for item in result.description]
    return [dict(zip(columns, row)) for row in result.fetchall()]


def fetch_one_dict(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    rows = fetch_dicts(con, sql)
    if len(rows) != 1:
        raise ValueError(f"Expected one row, got {len(rows)} rows for query:\n{sql}")
    return rows[0]


def normalized_value_sql(field: str, table_alias: str = "") -> str:
    prefix = f"{table_alias}." if table_alias else ""
    col = f"{prefix}{field}"
    return (
        f"CASE WHEN {col} IS NULL THEN '<NULL>' "
        f"WHEN CAST({col} AS VARCHAR) = '' THEN '<BLANK>' "
        f"ELSE CAST({col} AS VARCHAR) END"
    )


def write_dict_report(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path}")


def create_master_tables(con: duckdb.DuckDBPyConnection, master_path: Path) -> None:
    con.execute("DROP TABLE IF EXISTS master")
    con.execute(
        f"""
        CREATE TEMP TABLE master AS
        SELECT
            row_number() OVER () AS master_row_id,
            cusip_id,
            sym_cd,
            COMPANY_SYMBOL AS company_symbol,
            issuer_nm,
            scrty_ds,
            sub_prdct_type,
            debt_type_cd,
            scrty_type_cd,
            scrty_sbtp_cd,
            cpn_rt,
            cpn_type_cd,
            mtrty_dt,
            ind_144a,
            cnvrb_fl,
            grade,
            dissem,
            STDT AS stdt_raw,
            ENDDT AS enddt_raw,
            try_cast(NULLIF(STDT, '') AS DATE) AS stdt,
            try_cast(NULLIF(ENDDT, '') AS DATE) AS enddt,
            (ENDDT IS NULL OR ENDDT = '') AS enddt_is_open
        FROM read_parquet({qstr(master_path)})
        """
    )
    con.execute("DROP TABLE IF EXISTS master_cusips")
    con.execute(
        """
        CREATE TEMP TABLE master_cusips AS
        SELECT DISTINCT cusip_id
        FROM master
        WHERE cusip_id IS NOT NULL AND cusip_id <> ''
        """
    )


def create_period_tables(
    con: duckdb.DuckDBPyConnection, item: PeriodFile
) -> None:
    for table in [
        "trade_keys",
        "asof_matches",
        "asof_counts",
        "key_status",
        "no_asof_sample_keys",
        "multi_sample_keys",
    ]:
        con.execute(f"DROP TABLE IF EXISTS {table}")

    con.execute(
        f"""
        CREATE TEMP TABLE trade_keys AS
        SELECT
            row_number() OVER () AS key_id,
            cusip_id,
            bond_sym_id,
            trd_exctn_dt,
            strftime(trd_exctn_dt, '%Y-%m') AS year_month,
            count(*)::BIGINT AS n_trades,
            sum(CASE WHEN price IS NOT NULL THEN 1 ELSE 0 END)::BIGINT AS n_price_parseable,
            sum(CASE WHEN price <= 0 THEN 1 ELSE 0 END)::BIGINT AS n_price_nonpositive,
            sum(CASE WHEN price > 200 THEN 1 ELSE 0 END)::BIGINT AS n_price_gt_200,
            sum(CASE WHEN price > 500 THEN 1 ELSE 0 END)::BIGINT AS n_price_gt_500,
            sum(CASE WHEN price > 1000 THEN 1 ELSE 0 END)::BIGINT AS n_price_gt_1000
        FROM (
            SELECT
                cusip_id,
                bond_sym_id,
                try_cast(trd_exctn_dt AS DATE) AS trd_exctn_dt,
                try_cast(rptd_pr AS DOUBLE) AS price
            FROM read_parquet({qstr(item.path)})
        ) trades
        WHERE trd_exctn_dt IS NOT NULL
        GROUP BY cusip_id, bond_sym_id, trd_exctn_dt
        """
    )

    con.execute(
        """
        CREATE TEMP TABLE asof_matches AS
        SELECT
            tk.key_id,
            tk.cusip_id,
            tk.bond_sym_id,
            tk.trd_exctn_dt,
            tk.year_month,
            tk.n_trades,
            tk.n_price_parseable,
            tk.n_price_nonpositive,
            tk.n_price_gt_200,
            tk.n_price_gt_500,
            tk.n_price_gt_1000,
            m.master_row_id,
            m.sym_cd,
            m.company_symbol,
            m.issuer_nm,
            m.scrty_ds,
            m.sub_prdct_type,
            m.debt_type_cd,
            m.scrty_type_cd,
            m.scrty_sbtp_cd,
            m.cpn_rt,
            m.cpn_type_cd,
            m.mtrty_dt,
            m.ind_144a,
            m.cnvrb_fl,
            m.grade,
            m.dissem,
            m.stdt,
            m.enddt
        FROM trade_keys tk
        JOIN master m
          ON tk.cusip_id = m.cusip_id
         AND m.stdt IS NOT NULL
         AND tk.trd_exctn_dt >= m.stdt
         AND tk.trd_exctn_dt <= coalesce(m.enddt, DATE '9999-12-31')
        """
    )

    con.execute(
        """
        CREATE TEMP TABLE asof_counts AS
        SELECT
            key_id,
            count(*)::BIGINT AS asof_match_count,
            sum(CASE WHEN sym_cd = bond_sym_id THEN 1 ELSE 0 END)::BIGINT
                AS sym_match_count
        FROM asof_matches
        GROUP BY key_id
        """
    )

    con.execute(
        """
        CREATE TEMP TABLE key_status AS
        SELECT
            tk.*,
            (mc.cusip_id IS NOT NULL) AS master_cusip_found,
            coalesce(ac.asof_match_count, 0)::BIGINT AS asof_match_count,
            coalesce(ac.sym_match_count, 0)::BIGINT AS sym_match_count
        FROM trade_keys tk
        LEFT JOIN master_cusips mc
          ON tk.cusip_id = mc.cusip_id
        LEFT JOIN asof_counts ac
          ON tk.key_id = ac.key_id
        """
    )


def period_summary(con: duckdb.DuckDBPyConnection, period: str) -> dict[str, Any]:
    row = fetch_one_dict(
        con,
        f"""
        SELECT
            {qstr(period)} AS period,
            sum(n_trades)::BIGINT AS n_trade_rows,
            count(DISTINCT CASE
                WHEN cusip_id IS NOT NULL AND cusip_id <> ''
                THEN cusip_id || '|' || CAST(trd_exctn_dt AS VARCHAR)
            END)::BIGINT AS n_unique_cusip_trade_dates,
            count(*)::BIGINT AS n_unique_cusip_sym_trade_dates,
            count(DISTINCT CASE
                WHEN cusip_id IS NOT NULL AND cusip_id <> '' THEN cusip_id
            END)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT CASE
                WHEN bond_sym_id IS NOT NULL AND bond_sym_id <> '' THEN bond_sym_id
            END)::BIGINT AS n_unique_bond_sym_id,
            sum(CASE WHEN NOT master_cusip_found THEN 1 ELSE 0 END)::BIGINT
                AS n_keys_with_no_master_cusip,
            sum(CASE WHEN master_cusip_found AND asof_match_count = 0 THEN 1 ELSE 0 END)::BIGINT
                AS n_keys_with_master_cusip_but_no_asof_match,
            sum(CASE WHEN asof_match_count = 1 THEN 1 ELSE 0 END)::BIGINT
                AS n_keys_with_one_asof_match_by_cusip,
            sum(CASE WHEN asof_match_count > 1 THEN 1 ELSE 0 END)::BIGINT
                AS n_keys_with_multiple_asof_matches_by_cusip,
            sum(CASE WHEN sym_match_count = 1 THEN 1 ELSE 0 END)::BIGINT
                AS n_keys_with_one_asof_match_after_sym_tiebreak,
            sum(CASE WHEN sym_match_count > 1 THEN 1 ELSE 0 END)::BIGINT
                AS n_keys_with_multiple_asof_matches_after_sym_tiebreak,
            sum(CASE WHEN asof_match_count > 1 AND sym_match_count = 1 THEN 1 ELSE 0 END)::BIGINT
                AS n_keys_resolved_by_sym_tiebreak,
            sum(CASE WHEN NOT master_cusip_found THEN n_trades ELSE 0 END)::BIGINT
                AS n_trade_rows_no_master_cusip,
            sum(CASE WHEN master_cusip_found AND asof_match_count = 0 THEN n_trades ELSE 0 END)::BIGINT
                AS n_trade_rows_no_asof_match,
            sum(CASE WHEN asof_match_count = 1 THEN n_trades ELSE 0 END)::BIGINT
                AS n_trade_rows_one_asof_match,
            sum(CASE WHEN asof_match_count > 1 THEN n_trades ELSE 0 END)::BIGINT
                AS n_trade_rows_multiple_asof_match,
            sum(CASE WHEN asof_match_count > 1 AND sym_match_count = 1 THEN n_trades ELSE 0 END)::BIGINT
                AS n_trade_rows_resolved_by_sym_tiebreak
        FROM key_status
        """,
    )
    return row


def monthly_summary(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        """
        SELECT
            year_month,
            sum(n_trades)::BIGINT AS n_trade_rows,
            count(DISTINCT CASE
                WHEN cusip_id IS NOT NULL AND cusip_id <> ''
                THEN cusip_id || '|' || CAST(trd_exctn_dt AS VARCHAR)
            END)::BIGINT AS n_unique_cusip_trade_dates,
            count(*)::BIGINT AS n_unique_cusip_sym_trade_dates,
            count(DISTINCT CASE
                WHEN cusip_id IS NOT NULL AND cusip_id <> '' THEN cusip_id
            END)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT CASE
                WHEN bond_sym_id IS NOT NULL AND bond_sym_id <> '' THEN bond_sym_id
            END)::BIGINT AS n_unique_bond_sym_id,
            sum(CASE WHEN NOT master_cusip_found THEN 1 ELSE 0 END)::BIGINT
                AS n_keys_with_no_master_cusip,
            sum(CASE WHEN master_cusip_found AND asof_match_count = 0 THEN 1 ELSE 0 END)::BIGINT
                AS n_keys_with_master_cusip_but_no_asof_match,
            sum(CASE WHEN asof_match_count = 1 THEN 1 ELSE 0 END)::BIGINT
                AS n_keys_with_one_asof_match_by_cusip,
            sum(CASE WHEN asof_match_count > 1 THEN 1 ELSE 0 END)::BIGINT
                AS n_keys_with_multiple_asof_matches_by_cusip,
            sum(CASE WHEN sym_match_count = 1 THEN 1 ELSE 0 END)::BIGINT
                AS n_keys_with_one_asof_match_after_sym_tiebreak,
            sum(CASE WHEN sym_match_count > 1 THEN 1 ELSE 0 END)::BIGINT
                AS n_keys_with_multiple_asof_matches_after_sym_tiebreak,
            sum(CASE WHEN asof_match_count > 1 AND sym_match_count = 1 THEN 1 ELSE 0 END)::BIGINT
                AS n_keys_resolved_by_sym_tiebreak,
            sum(CASE WHEN NOT master_cusip_found THEN n_trades ELSE 0 END)::BIGINT
                AS n_trade_rows_no_master_cusip,
            sum(CASE WHEN master_cusip_found AND asof_match_count = 0 THEN n_trades ELSE 0 END)::BIGINT
                AS n_trade_rows_no_asof_match,
            sum(CASE WHEN asof_match_count = 1 THEN n_trades ELSE 0 END)::BIGINT
                AS n_trade_rows_one_asof_match,
            sum(CASE WHEN asof_match_count > 1 THEN n_trades ELSE 0 END)::BIGINT
                AS n_trade_rows_multiple_asof_match,
            sum(CASE WHEN asof_match_count > 1 AND sym_match_count = 1 THEN n_trades ELSE 0 END)::BIGINT
                AS n_trade_rows_resolved_by_sym_tiebreak
        FROM key_status
        GROUP BY year_month
        ORDER BY year_month
        """,
    )


def add_unmatched_cusip_stats(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        INSERT INTO all_unmatched_cusip_sym
        SELECT
            cusip_id,
            bond_sym_id,
            sum(n_trades)::BIGINT AS n_trade_rows,
            min(trd_exctn_dt) AS first_trade_date,
            max(trd_exctn_dt) AS last_trade_date
        FROM key_status
        WHERE NOT master_cusip_found
        GROUP BY cusip_id, bond_sym_id
        """
    )


def collect_no_asof_sample(
    con: duckdb.DuckDBPyConnection, remaining: int
) -> list[dict[str, Any]]:
    if remaining <= 0:
        return []
    con.execute("DROP TABLE IF EXISTS no_asof_sample_keys")
    con.execute(
        f"""
        CREATE TEMP TABLE no_asof_sample_keys AS
        SELECT *
        FROM key_status
        WHERE master_cusip_found AND asof_match_count = 0
        ORDER BY n_trades DESC, cusip_id, bond_sym_id, trd_exctn_dt
        LIMIT {remaining}
        """
    )
    return fetch_dicts(
        con,
        """
        WITH sym_values AS (
            SELECT
                cusip_id,
                substr(string_agg(DISTINCT
                    CASE
                        WHEN sym_cd IS NULL THEN '<NULL>'
                        WHEN sym_cd = '' THEN '<BLANK>'
                        ELSE sym_cd
                    END, '|'), 1, 1000) AS master_sym_cd_values
            FROM master
            GROUP BY cusip_id
        ),
        closest AS (
            SELECT
                sk.key_id,
                m.stdt,
                m.enddt,
                row_number() OVER (
                    PARTITION BY sk.key_id
                    ORDER BY least(
                        coalesce(abs(date_diff('day', sk.trd_exctn_dt, m.stdt)), 999999999),
                        coalesce(abs(date_diff('day', sk.trd_exctn_dt, m.enddt)), 999999999)
                    ),
                    m.stdt,
                    m.enddt
                ) AS rn
            FROM no_asof_sample_keys sk
            JOIN master m
              ON sk.cusip_id = m.cusip_id
        )
        SELECT
            sk.cusip_id,
            sk.bond_sym_id,
            CAST(sk.trd_exctn_dt AS VARCHAR) AS trd_exctn_dt,
            sk.n_trades,
            CAST(c.stdt AS VARCHAR) AS closest_master_stdt,
            CAST(c.enddt AS VARCHAR) AS closest_master_enddt,
            sv.master_sym_cd_values
        FROM no_asof_sample_keys sk
        LEFT JOIN closest c
          ON sk.key_id = c.key_id
         AND c.rn = 1
        LEFT JOIN sym_values sv
          ON sk.cusip_id = sv.cusip_id
        ORDER BY sk.n_trades DESC, sk.cusip_id, sk.bond_sym_id, sk.trd_exctn_dt
        """,
    )


def collect_multi_match_sample(
    con: duckdb.DuckDBPyConnection, remaining_keys: int
) -> tuple[list[dict[str, Any]], int]:
    if remaining_keys <= 0:
        return [], 0
    con.execute("DROP TABLE IF EXISTS multi_sample_keys")
    con.execute(
        f"""
        CREATE TEMP TABLE multi_sample_keys AS
        SELECT key_id
        FROM key_status
        WHERE asof_match_count > 1
        ORDER BY n_trades DESC, cusip_id, bond_sym_id, trd_exctn_dt
        LIMIT {remaining_keys}
        """
    )
    sampled_keys = fetch_one_dict(
        con, "SELECT count(*)::BIGINT AS n FROM multi_sample_keys"
    )["n"]
    rows = fetch_dicts(
        con,
        """
        SELECT
            ks.cusip_id,
            ks.bond_sym_id,
            CAST(ks.trd_exctn_dt AS VARCHAR) AS trd_exctn_dt,
            ks.n_trades,
            ks.asof_match_count AS number_of_asof_matches,
            ks.sym_match_count AS number_of_matches_with_sym_cd_eq_bond_sym_id,
            am.sym_cd,
            am.company_symbol,
            am.issuer_nm,
            am.scrty_ds,
            am.sub_prdct_type,
            am.debt_type_cd,
            am.scrty_type_cd,
            am.scrty_sbtp_cd,
            am.cpn_rt,
            am.cpn_type_cd,
            am.mtrty_dt,
            am.ind_144a,
            am.cnvrb_fl,
            am.grade,
            CAST(am.stdt AS VARCHAR) AS stdt,
            CAST(am.enddt AS VARCHAR) AS enddt
        FROM multi_sample_keys sample
        JOIN key_status ks
          ON sample.key_id = ks.key_id
        JOIN asof_matches am
          ON sample.key_id = am.key_id
        ORDER BY ks.n_trades DESC, ks.cusip_id, ks.bond_sym_id, ks.trd_exctn_dt,
                 am.stdt, am.enddt, am.sym_cd
        """,
    )
    return rows, int(sampled_keys)


def add_category_distribution(
    con: duckdb.DuckDBPyConnection,
    totals: dict[tuple[str, str], dict[str, int]],
) -> None:
    for field in MASTER_CATEGORY_FIELDS:
        value_expr = normalized_value_sql(field)
        rows = fetch_dicts(
            con,
            f"""
            WITH key_values AS (
                SELECT DISTINCT
                    key_id,
                    cusip_id,
                    trd_exctn_dt,
                    n_trades,
                    {value_expr} AS value
                FROM asof_matches
            )
            SELECT
                {qstr(field)} AS variable,
                value,
                count(DISTINCT cusip_id || '|' || CAST(trd_exctn_dt AS VARCHAR))::BIGINT
                    AS n_unique_cusip_trade_date_keys,
                sum(n_trades)::BIGINT AS n_trade_rows
            FROM key_values
            GROUP BY value
            """,
        )
        for row in rows:
            key = (row["variable"], row["value"])
            totals[key]["n_unique_cusip_trade_date_keys"] += int(
                row["n_unique_cusip_trade_date_keys"] or 0
            )
            totals[key]["n_trade_rows"] += int(row["n_trade_rows"] or 0)


def add_price_outliers_by_category(
    con: duckdb.DuckDBPyConnection,
    totals: dict[tuple[str, str], dict[str, int]],
) -> None:
    for field in PRICE_CATEGORY_FIELDS:
        value_expr = normalized_value_sql(field)
        rows = fetch_dicts(
            con,
            f"""
            WITH key_values AS (
                SELECT DISTINCT
                    key_id,
                    n_trades,
                    n_price_parseable,
                    n_price_nonpositive,
                    n_price_gt_200,
                    n_price_gt_500,
                    n_price_gt_1000,
                    {value_expr} AS value
                FROM asof_matches
            )
            SELECT
                {qstr(field)} AS category_variable,
                value,
                sum(n_trades)::BIGINT AS n_trade_rows,
                sum(n_price_parseable)::BIGINT AS n_price_parseable,
                sum(n_price_nonpositive)::BIGINT AS n_price_nonpositive,
                sum(n_price_gt_200)::BIGINT AS n_price_gt_200,
                sum(n_price_gt_500)::BIGINT AS n_price_gt_500,
                sum(n_price_gt_1000)::BIGINT AS n_price_gt_1000
            FROM key_values
            GROUP BY value
            """,
        )
        for row in rows:
            key = (row["category_variable"], row["value"])
            for column in [
                "n_trade_rows",
                "n_price_parseable",
                "n_price_nonpositive",
                "n_price_gt_200",
                "n_price_gt_500",
                "n_price_gt_1000",
            ]:
                totals[key][column] += int(row[column] or 0)


def add_conflict_summary(
    con: duckdb.DuckDBPyConnection,
    totals: dict[str, dict[str, int]],
) -> None:
    for field in CONFLICT_FIELDS:
        value_expr = normalized_value_sql(field)
        row = fetch_one_dict(
            con,
            f"""
            WITH key_conflicts AS (
                SELECT
                    key_id,
                    max(n_trades)::BIGINT AS n_trades,
                    count(DISTINCT {value_expr}) AS n_values
                FROM asof_matches
                WHERE key_id IN (
                    SELECT key_id
                    FROM key_status
                    WHERE asof_match_count > 1
                )
                GROUP BY key_id
            )
            SELECT
                count(*)::BIGINT AS n_multimatch_keys_with_conflict,
                coalesce(sum(n_trades), 0)::BIGINT AS n_trade_rows_affected
            FROM key_conflicts
            WHERE n_values > 1
            """,
        )
        totals[field]["n_multimatch_keys_with_conflict"] += int(
            row["n_multimatch_keys_with_conflict"] or 0
        )
        totals[field]["n_trade_rows_affected"] += int(
            row["n_trade_rows_affected"] or 0
        )


def update_waterfall(
    con: duckdb.DuckDBPyConnection,
    totals: dict[str, dict[str, Any]],
) -> None:
    for step, condition in WATERFALL_STEPS:
        row = fetch_one_dict(
            con,
            f"""
            SELECT
                coalesce(sum(n_trades), 0)::BIGINT AS n_trade_rows,
                count(DISTINCT CASE
                    WHEN cusip_id IS NOT NULL AND cusip_id <> '' THEN cusip_id
                END)::BIGINT AS n_unique_cusip_id,
                count(DISTINCT CASE
                    WHEN cusip_id IS NOT NULL AND cusip_id <> ''
                    THEN cusip_id || '|' || CAST(trd_exctn_dt AS VARCHAR)
                END)::BIGINT AS n_unique_cusip_trade_date_keys
            FROM key_status
            WHERE {condition}
            """,
        )
        totals[step]["n_trade_rows"] += int(row["n_trade_rows"] or 0)
        totals[step]["n_unique_cusip_trade_date_keys"] += int(
            row["n_unique_cusip_trade_date_keys"] or 0
        )
        cusip_rows = fetch_dicts(
            con,
            f"""
            SELECT DISTINCT cusip_id
            FROM key_status
            WHERE {condition}
              AND cusip_id IS NOT NULL
              AND cusip_id <> ''
            """,
        )
        totals[step]["cusips"].update(row["cusip_id"] for row in cusip_rows)


def aggregate_monthly_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        ym = row["year_month"]
        if ym not in grouped:
            grouped[ym] = {column: 0 for column in MONTHLY_SUMMARY_COLUMNS}
            grouped[ym]["year_month"] = ym
        for column in MONTHLY_SUMMARY_COLUMNS[1:]:
            grouped[ym][column] += int(row[column] or 0)
    return [grouped[key] for key in sorted(grouped)]


def final_unmatched_cusip_sample(
    con: duckdb.DuckDBPyConnection, sample_size: int
) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            cusip_id,
            sum(n_trade_rows)::BIGINT AS n_trade_rows,
            CAST(min(first_trade_date) AS VARCHAR) AS first_trade_date,
            CAST(max(last_trade_date) AS VARCHAR) AS last_trade_date,
            count(DISTINCT CASE
                WHEN bond_sym_id IS NOT NULL AND bond_sym_id <> '' THEN bond_sym_id
            END)::BIGINT AS n_bond_sym_id,
            substr(string_agg(DISTINCT
                CASE
                    WHEN bond_sym_id IS NULL THEN '<NULL>'
                    WHEN bond_sym_id = '' THEN '<BLANK>'
                    ELSE bond_sym_id
                END, '|'), 1, 1000) AS sample_bond_sym_id_values
        FROM all_unmatched_cusip_sym
        GROUP BY cusip_id
        ORDER BY n_trade_rows DESC, cusip_id
        LIMIT {sample_size}
        """,
    )


def dict_totals_to_rows(
    totals: dict[tuple[str, str], dict[str, int]], columns: list[str]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for (variable, value), counts in sorted(totals.items()):
        row = {columns[0]: variable, "value": value}
        row.update(counts)
        rows.append(row)
    return rows


def waterfall_rows(totals: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for step, _ in WATERFALL_STEPS:
        rows.append(
            {
                "waterfall_step": step,
                "n_trade_rows": totals[step]["n_trade_rows"],
                "n_unique_cusip_id": len(totals[step]["cusips"]),
                "n_unique_cusip_trade_date_keys": totals[step][
                    "n_unique_cusip_trade_date_keys"
                ],
            }
        )
    return rows


def print_terminal_summary(
    period_rows: list[dict[str, Any]],
    waterfall: list[dict[str, Any]],
    code_rows: list[dict[str, Any]],
    price_category_rows: list[dict[str, Any]],
) -> None:
    total_rows = sum(int(row["n_trade_rows"]) for row in period_rows)

    wf = {row["waterfall_step"]: row for row in waterfall}
    found_rows = int(wf["CUSIP found in master"]["n_trade_rows"])
    asof_rows = int(wf["CUSIP as-of matched"]["n_trade_rows"])
    multiple_rows = int(wf["multiple as-of matches"]["n_trade_rows"])
    resolved_rows = int(
        wf["multiple as-of matches resolved uniquely by bond_sym_id = sym_cd"][
            "n_trade_rows"
        ]
    )
    ambiguous_rows = int(wf["still ambiguous after sym_cd tie-break"]["n_trade_rows"])
    no_asof_rows = int(wf["no as-of match"]["n_trade_rows"])

    subprdct = [
        row
        for row in code_rows
        if row["variable"] == "sub_prdct_type"
    ]
    subprdct = sorted(subprdct, key=lambda row: row["n_trade_rows"], reverse=True)[:5]
    price_subprdct = [
        row
        for row in price_category_rows
        if row["category_variable"] == "sub_prdct_type"
    ]
    price_subprdct = sorted(
        price_subprdct, key=lambda row: row["n_price_gt_200"], reverse=True
    )[:5]

    print("")
    print("Phase 2 cleaned trade/master linkage audit summary")
    print(f"  total cleaned trade rows audited: {total_rows:,}")
    print(
        "  total unique CUSIPs: "
        f"{wf['cleaned trade rows']['n_unique_cusip_id']:,}"
    )
    print(f"  CUSIP master match rate by trade rows: {found_rows / total_rows:.6%}")
    print(f"  as-of match rate by trade rows: {asof_rows / total_rows:.6%}")
    print(f"  share with multiple as-of matches: {multiple_rows / total_rows:.6%}")
    if multiple_rows:
        print(
            "  share of multiple-match rows resolved by sym_cd: "
            f"{resolved_rows / multiple_rows:.6%}"
        )
    print(f"  remaining ambiguous share: {ambiguous_rows / total_rows:.6%}")
    print(f"  no-asof-match share: {no_asof_rows / total_rows:.6%}")
    print("  top sub_prdct_type among matched rows:")
    for row in subprdct:
        print(f"    {row['value']}: {int(row['n_trade_rows']):,}")
    print("  price > 200 by sub_prdct_type among matched rows:")
    for row in price_subprdct:
        print(f"    {row['value']}: {int(row['n_price_gt_200']):,}")


def main() -> int:
    args = parse_args()
    manifest = args.canonical_manifest or (
        args.cleaned_dir / "_dick_nielsen_cleaning_manifest_canonical.csv"
    )
    period_files = read_manifest(manifest, args.periods)
    for item in period_files:
        if not item.path.exists():
            raise FileNotFoundError(f"Cleaned period file does not exist: {item.path}")
    if not args.master_parquet.exists():
        raise FileNotFoundError(f"TRACE master file does not exist: {args.master_parquet}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    configure_duckdb(con, args)
    create_master_tables(con, args.master_parquet)
    con.execute(
        """
        CREATE TEMP TABLE all_unmatched_cusip_sym (
            cusip_id VARCHAR,
            bond_sym_id VARCHAR,
            n_trade_rows BIGINT,
            first_trade_date DATE,
            last_trade_date DATE
        )
        """
    )

    period_rows: list[dict[str, Any]] = []
    monthly_rows_all: list[dict[str, Any]] = []
    no_asof_sample_rows: list[dict[str, Any]] = []
    multi_match_sample_rows: list[dict[str, Any]] = []
    multi_match_sampled_keys = 0

    code_distribution_totals: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {
            "n_unique_cusip_trade_date_keys": 0,
            "n_trade_rows": 0,
        }
    )
    price_category_totals: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {
            "n_trade_rows": 0,
            "n_price_parseable": 0,
            "n_price_nonpositive": 0,
            "n_price_gt_200": 0,
            "n_price_gt_500": 0,
            "n_price_gt_1000": 0,
        }
    )
    conflict_totals: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "n_multimatch_keys_with_conflict": 0,
            "n_trade_rows_affected": 0,
        }
    )
    waterfall_totals: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "n_trade_rows": 0,
            "n_unique_cusip_trade_date_keys": 0,
            "cusips": set(),
        }
    )

    for item in period_files:
        print(f"Auditing linkage for {item.period}: {item.path}", flush=True)
        create_period_tables(con, item)

        period_rows.append(period_summary(con, item.period))
        monthly_rows_all.extend(monthly_summary(con))
        add_unmatched_cusip_stats(con)

        remaining_no_asof = args.sample_size - len(no_asof_sample_rows)
        no_asof_sample_rows.extend(collect_no_asof_sample(con, remaining_no_asof))

        remaining_multi_keys = args.sample_size - multi_match_sampled_keys
        multi_rows, sampled_keys = collect_multi_match_sample(con, remaining_multi_keys)
        multi_match_sample_rows.extend(multi_rows)
        multi_match_sampled_keys += sampled_keys

        add_category_distribution(con, code_distribution_totals)
        add_price_outliers_by_category(con, price_category_totals)
        add_conflict_summary(con, conflict_totals)
        update_waterfall(con, waterfall_totals)

    unmatched_cusip_rows = final_unmatched_cusip_sample(con, args.sample_size)
    monthly_rows = aggregate_monthly_rows(monthly_rows_all)
    code_rows = dict_totals_to_rows(
        code_distribution_totals,
        ["variable", "value", "n_unique_cusip_trade_date_keys", "n_trade_rows"],
    )
    price_category_rows = dict_totals_to_rows(
        price_category_totals,
        [
            "category_variable",
            "value",
            "n_trade_rows",
            "n_price_parseable",
            "n_price_nonpositive",
            "n_price_gt_200",
            "n_price_gt_500",
            "n_price_gt_1000",
        ],
    )
    conflict_rows = [
        {
            "conflict_field": field,
            "n_multimatch_keys_with_conflict": conflict_totals[field][
                "n_multimatch_keys_with_conflict"
            ],
            "n_trade_rows_affected": conflict_totals[field]["n_trade_rows_affected"],
        }
        for field in CONFLICT_FIELDS
    ]
    waterfall_report_rows = waterfall_rows(waterfall_totals)

    write_dict_report(
        args.output_dir / "master_linkage_period_summary.csv",
        period_rows,
        PERIOD_SUMMARY_COLUMNS,
    )
    write_dict_report(
        args.output_dir / "master_linkage_monthly_summary.csv",
        monthly_rows,
        MONTHLY_SUMMARY_COLUMNS,
    )
    write_dict_report(
        args.output_dir / "master_linkage_unmatched_cusip_sample.csv",
        unmatched_cusip_rows,
        [
            "cusip_id",
            "n_trade_rows",
            "first_trade_date",
            "last_trade_date",
            "n_bond_sym_id",
            "sample_bond_sym_id_values",
        ],
    )
    write_dict_report(
        args.output_dir / "master_linkage_no_asof_match_sample.csv",
        no_asof_sample_rows,
        NO_ASOF_SAMPLE_COLUMNS,
    )
    write_dict_report(
        args.output_dir / "master_linkage_multi_match_sample.csv",
        multi_match_sample_rows,
        MULTI_MATCH_SAMPLE_COLUMNS,
    )
    write_dict_report(
        args.output_dir / "master_linkage_code_distribution_among_matches.csv",
        code_rows,
        ["variable", "value", "n_unique_cusip_trade_date_keys", "n_trade_rows"],
    )
    write_dict_report(
        args.output_dir / "master_linkage_multimatch_conflict_summary.csv",
        conflict_rows,
        [
            "conflict_field",
            "n_multimatch_keys_with_conflict",
            "n_trade_rows_affected",
        ],
    )
    write_dict_report(
        args.output_dir / "master_linkage_price_outliers_by_master_category.csv",
        price_category_rows,
        [
            "category_variable",
            "value",
            "n_trade_rows",
            "n_price_parseable",
            "n_price_nonpositive",
            "n_price_gt_200",
            "n_price_gt_500",
            "n_price_gt_1000",
        ],
    )
    write_dict_report(
        args.output_dir / "master_linkage_candidate_resolution_waterfall.csv",
        waterfall_report_rows,
        [
            "waterfall_step",
            "n_trade_rows",
            "n_unique_cusip_id",
            "n_unique_cusip_trade_date_keys",
        ],
    )

    print_terminal_summary(
        period_rows,
        waterfall_report_rows,
        code_rows,
        price_category_rows,
    )
    print(f"  output dir: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
