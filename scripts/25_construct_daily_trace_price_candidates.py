#!/usr/bin/env python3
"""Construct daily TRACE price candidates for approved pilot months.

This script constructs a daily price-candidate panel only. It uses the approved
conservative master-linkage policy and the approved daily price-candidate
universe. It does not construct monthly endpoint prices, returns, final price
bounds, or a full production linked trade-master panel.
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


RETURN_CRITICAL_FIELDS = [
    "sub_prdct_type",
    "debt_type_cd",
    "scrty_type_cd",
    "scrty_sbtp_cd",
    "cpn_rt",
    "cpn_type_cd",
    "mtrty_dt",
    "ind_144a",
    "cnvrb_fl",
]

SAFE_RESOLUTION_METHODS = [
    "unique_asof_match",
    "unique_symbol_tiebreak",
    "multi_match_economically_identical_excluding_grade_sym",
]

DAILY_COLUMNS = [
    "cusip_id",
    "bond_sym_id",
    "trade_date",
    "year_month",
    "n_trades",
    "n_customer_trades",
    "n_interdealer_trades",
    "n_other_counterparty_trades",
    "total_volume",
    "min_price",
    "max_price",
    "mean_price",
    "median_price",
    "vwap_price",
    "first_trade_time",
    "first_price",
    "last_trade_time",
    "last_price",
    "last_customer_price",
    "last_interdealer_price",
    "n_price_gt_200",
    "n_price_gt_500",
    "n_price_gt_1000",
    "any_price_gt_200",
    "any_price_gt_500",
    "any_price_gt_1000",
    "any_price_lt_1",
    "any_price_lt_10",
    "last_price_lt_1",
    "last_price_lt_10",
    "median_price_lt_1",
    "median_price_lt_10",
    "vwap_price_lt_1",
    "vwap_price_lt_10",
    "master_resolution_method",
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
    "grade_conflict_flag",
    "sym_cd_conflict_flag",
    "valid_coupon_rate",
    "valid_coupon_type",
    "return_ready_flag",
]


@dataclass(frozen=True)
class PeriodFile:
    period: str
    path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Construct daily TRACE price candidates for one pilot month."
    )
    parser.add_argument("--target-year", type=int, required=True)
    parser.add_argument("--target-month", type=int, required=True)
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
    )
    parser.add_argument(
        "--master-checkpoint",
        type=Path,
        default=Path(
            "data/audit/phase2/master_linkage_resolution/"
            "master_linkage_resolution_approved_checkpoint.md"
        ),
    )
    parser.add_argument(
        "--universe-checkpoint",
        type=Path,
        default=Path(
            "data/audit/phase2/corporate_universe/"
            "corporate_universe_approved_checkpoint.md"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/derived/daily_prices/trace"),
    )
    parser.add_argument(
        "--audit-root",
        type=Path,
        default=Path("data/audit/phase2/daily_price_candidates"),
    )
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_daily_price_candidates_duckdb"),
    )
    parser.add_argument("--outlier-sample-size", type=int, default=200)
    return parser.parse_args()


def qstr(value: str | Path) -> str:
    text = str(value)
    return "'" + text.replace("'", "''") + "'"


def month_bounds(year: int, month: int) -> tuple[str, str, str]:
    if month < 1 or month > 12:
        raise ValueError("--target-month must be between 1 and 12")
    start = f"{year:04d}-{month:02d}-01"
    if month == 12:
        next_month = f"{year + 1:04d}-01-01"
    else:
        next_month = f"{year:04d}-{month + 1:02d}-01"
    year_month = f"{year:04d}-{month:02d}"
    return start, next_month, year_month


def read_manifest(path: Path) -> list[PeriodFile]:
    period_files: list[PeriodFile] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw_path = row.get("actual_output_path") or row.get("expected_output_path")
            if not raw_path:
                continue
            period_files.append(
                PeriodFile(period=row["period_label"], path=Path(raw_path))
            )
    if not period_files:
        raise ValueError(f"No cleaned output periods found in manifest {path}")
    return period_files


def find_period_file(period_files: list[PeriodFile], year: int, month: int) -> PeriodFile:
    month_label = f"{year:04d}-{month:02d}"
    year_label = f"{year:04d}"
    for item in period_files:
        if item.period == month_label:
            return item
    for item in period_files:
        if item.period == year_label:
            return item
    raise ValueError(
        f"No cleaned manifest period found for target month {month_label}"
    )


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


def write_dict_report(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path}")


def normalized_value_sql(field: str, table_alias: str = "") -> str:
    prefix = f"{table_alias}." if table_alias else ""
    col = f"{prefix}{field}"
    if field == "cpn_rt":
        return (
            f"CASE WHEN {col} IS NULL THEN '<NULL>' "
            f"WHEN CAST({col} AS VARCHAR) = '' THEN '<BLANK>' "
            f"WHEN try_cast({col} AS DOUBLE) IS NOT NULL "
            f"THEN CAST(try_cast({col} AS DOUBLE) AS VARCHAR) "
            f"ELSE CAST({col} AS VARCHAR) END"
        )
    return (
        f"CASE WHEN {col} IS NULL THEN '<NULL>' "
        f"WHEN CAST({col} AS VARCHAR) = '' THEN '<BLANK>' "
        f"ELSE CAST({col} AS VARCHAR) END"
    )


def aggregate_value_sql(field: str) -> str:
    norm = normalized_value_sql(field)
    return (
        f"CASE WHEN count(DISTINCT {norm}) > 1 THEN '<CONFLICT>' "
        f"ELSE max({norm}) END AS {field}"
    )


def create_master_tables(con: duckdb.DuckDBPyConnection, master_path: Path) -> None:
    con.execute("DROP TABLE IF EXISTS master")
    con.execute(
        f"""
        CREATE TEMP TABLE master AS
        SELECT
            row_number() OVER () AS master_row_id,
            cusip_id,
            sym_cd,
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
            try_cast(NULLIF(CAST(STDT AS VARCHAR), '') AS DATE) AS stdt,
            try_cast(NULLIF(CAST(ENDDT AS VARCHAR), '') AS DATE) AS enddt
        FROM read_parquet({qstr(master_path)})
        """
    )
    con.execute(
        """
        CREATE TEMP TABLE master_cusips AS
        SELECT DISTINCT cusip_id
        FROM master
        WHERE cusip_id IS NOT NULL AND cusip_id <> ''
        """
    )


def create_month_tables(
    con: duckdb.DuckDBPyConnection,
    input_path: Path,
    start_date: str,
    next_month_date: str,
    year_month: str,
) -> None:
    for table in [
        "month_trades",
        "trade_keys",
        "asof_matches",
        "asof_counts",
        "key_status",
        "multi_flags",
        "resolved_keys",
        "selected_matches",
        "safe_keys",
        "eligible_trades",
        "daily_candidates",
    ]:
        con.execute(f"DROP TABLE IF EXISTS {table}")

    con.execute(
        f"""
        CREATE TEMP TABLE month_trades AS
        SELECT
            row_number() OVER () AS trade_row_id,
            cusip_id,
            bond_sym_id,
            try_cast(CAST(trd_exctn_dt AS VARCHAR) AS DATE) AS trade_date,
            {qstr(year_month)} AS year_month,
            trd_exctn_tm,
            try_cast(CAST(trd_exctn_tm AS VARCHAR) AS TIME) AS trade_time,
            rpt_side_cd,
            rpt_side_cd_clean,
            cntra_mp_id,
            try_cast(rptd_pr AS DOUBLE) AS price,
            try_cast(entrd_vol_qt AS DOUBLE) AS volume
        FROM read_parquet({qstr(input_path)})
        WHERE try_cast(CAST(trd_exctn_dt AS VARCHAR) AS DATE) >= DATE {qstr(start_date)}
          AND try_cast(CAST(trd_exctn_dt AS VARCHAR) AS DATE) < DATE {qstr(next_month_date)}
        """
    )

    con.execute(
        """
        CREATE TEMP TABLE trade_keys AS
        SELECT
            row_number() OVER () AS key_id,
            cusip_id,
            bond_sym_id,
            trade_date,
            max(year_month) AS year_month,
            count(*)::BIGINT AS n_trades
        FROM month_trades
        WHERE trade_date IS NOT NULL
        GROUP BY cusip_id, bond_sym_id, trade_date
        """
    )

    con.execute(
        """
        CREATE TEMP TABLE asof_matches AS
        SELECT
            tk.key_id,
            tk.cusip_id,
            tk.bond_sym_id,
            tk.trade_date,
            tk.year_month,
            tk.n_trades,
            m.master_row_id,
            m.sym_cd,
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
            m.stdt,
            m.enddt
        FROM trade_keys tk
        JOIN master m
          ON tk.cusip_id = m.cusip_id
         AND m.stdt IS NOT NULL
         AND tk.trade_date >= m.stdt
         AND tk.trade_date <= coalesce(m.enddt, DATE '9999-12-31')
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

    conflict_exprs = []
    for field in RETURN_CRITICAL_FIELDS + ["grade", "sym_cd"]:
        conflict_exprs.append(
            f"""
            (count(DISTINCT {normalized_value_sql(field)}) > 1)
                AS conflict_{field}
            """
        )
    con.execute(
        f"""
        CREATE TEMP TABLE multi_flags AS
        SELECT
            key_id,
            {', '.join(conflict_exprs)}
        FROM asof_matches
        WHERE key_id IN (
            SELECT key_id
            FROM key_status
            WHERE asof_match_count > 1
        )
        GROUP BY key_id
        """
    )

    return_conflict_expr = " OR ".join(
        [f"coalesce(mf.conflict_{field}, false)" for field in RETURN_CRITICAL_FIELDS]
    )
    con.execute(
        f"""
        CREATE TEMP TABLE resolved_keys AS
        SELECT
            ks.*,
            coalesce(mf.conflict_grade, false) AS conflict_grade,
            coalesce(mf.conflict_sym_cd, false) AS conflict_sym_cd,
            ({return_conflict_expr}) AS return_critical_conflict,
            CASE
                WHEN NOT ks.master_cusip_found THEN 'no_master_cusip'
                WHEN ks.master_cusip_found AND ks.asof_match_count = 0 THEN 'no_asof_match'
                WHEN ks.asof_match_count = 1 THEN 'unique_asof_match'
                WHEN ks.asof_match_count > 1 AND ks.sym_match_count = 1
                    THEN 'unique_symbol_tiebreak'
                WHEN ks.asof_match_count > 1 AND ks.sym_match_count <> 1
                     AND NOT ({return_conflict_expr})
                    THEN 'multi_match_economically_identical_excluding_grade_sym'
                WHEN ks.asof_match_count > 1 AND ks.sym_match_count <> 1
                     AND ({return_conflict_expr})
                    THEN 'multi_match_conflict_return_critical'
                ELSE 'other'
            END AS master_resolution_method
        FROM key_status ks
        LEFT JOIN multi_flags mf
          ON ks.key_id = mf.key_id
        """
    )

    con.execute(
        """
        CREATE TEMP TABLE selected_matches AS
        SELECT am.*, rk.master_resolution_method
        FROM asof_matches am
        JOIN resolved_keys rk
          ON am.key_id = rk.key_id
        WHERE rk.master_resolution_method = 'unique_asof_match'
           OR (
                rk.master_resolution_method = 'unique_symbol_tiebreak'
                AND am.sym_cd = am.bond_sym_id
           )
           OR rk.master_resolution_method =
                'multi_match_economically_identical_excluding_grade_sym'
        """
    )

    value_exprs = [
        aggregate_value_sql(field)
        for field in [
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
    ]
    con.execute(
        f"""
        CREATE TEMP TABLE safe_keys AS
        SELECT
            key_id,
            max(cusip_id) AS cusip_id,
            max(bond_sym_id) AS bond_sym_id,
            max(trade_date) AS trade_date,
            max(year_month) AS year_month,
            max(n_trades)::BIGINT AS input_key_trade_rows,
            max(master_resolution_method) AS master_resolution_method,
            {', '.join(value_exprs)},
            (count(DISTINCT {normalized_value_sql('grade')}) > 1)
                AS grade_conflict_flag,
            (count(DISTINCT {normalized_value_sql('sym_cd')}) > 1)
                AS sym_cd_conflict_flag,
            max(try_cast(cpn_rt AS DOUBLE)) AS cpn_rt_num,
            max(try_cast(NULLIF(CAST(mtrty_dt AS VARCHAR), '') AS DATE))
                AS mtrty_dt_parsed
        FROM selected_matches
        GROUP BY key_id
        """
    )

    con.execute(
        """
        CREATE TEMP TABLE eligible_trades AS
        SELECT
            mt.*,
            sk.key_id,
            sk.master_resolution_method,
            sk.sub_prdct_type,
            sk.debt_type_cd,
            sk.scrty_type_cd,
            sk.scrty_sbtp_cd,
            sk.cpn_rt,
            sk.cpn_type_cd,
            sk.mtrty_dt,
            sk.ind_144a,
            sk.cnvrb_fl,
            sk.grade,
            sk.grade_conflict_flag,
            sk.sym_cd_conflict_flag,
            (sk.cpn_rt_num IS NOT NULL) AS valid_coupon_rate,
            (sk.cpn_type_cd NOT IN ('<NULL>', '<BLANK>', '')) AS valid_coupon_type,
            (
                sk.cpn_rt_num IS NOT NULL
                AND sk.cpn_type_cd NOT IN ('<NULL>', '<BLANK>', '')
            ) AS return_ready_flag
        FROM month_trades mt
        JOIN safe_keys sk
          ON mt.cusip_id = sk.cusip_id
         AND mt.bond_sym_id = sk.bond_sym_id
         AND mt.trade_date = sk.trade_date
        WHERE sk.sub_prdct_type = 'CORP'
          AND sk.cnvrb_fl <> 'Y'
          AND sk.mtrty_dt_parsed IS NOT NULL
          AND mt.trade_date < sk.mtrty_dt_parsed
          AND mt.price IS NOT NULL
          AND mt.price > 0
        """
    )

    con.execute(
        """
        CREATE TEMP TABLE daily_candidates AS
        WITH daily_base AS (
        SELECT
            cusip_id,
            bond_sym_id,
            trade_date,
            max(year_month) AS year_month,
            count(*)::BIGINT AS n_trades,
            sum(CASE WHEN rpt_side_cd_clean IN ('B', 'S') THEN 1 ELSE 0 END)::BIGINT
                AS n_customer_trades,
            sum(CASE WHEN rpt_side_cd_clean = 'D' THEN 1 ELSE 0 END)::BIGINT
                AS n_interdealer_trades,
            sum(CASE
                WHEN rpt_side_cd_clean NOT IN ('B', 'S', 'D')
                  OR rpt_side_cd_clean IS NULL
                THEN 1 ELSE 0 END)::BIGINT AS n_other_counterparty_trades,
            sum(CASE WHEN volume > 0 THEN volume ELSE 0 END) AS total_volume,
            min(price) AS min_price,
            max(price) AS max_price,
            avg(price) AS mean_price,
            quantile_cont(price, 0.5) AS median_price,
            CASE
                WHEN sum(CASE WHEN volume > 0 THEN volume ELSE 0 END) > 0
                THEN sum(CASE WHEN volume > 0 THEN price * volume ELSE 0 END)
                   / sum(CASE WHEN volume > 0 THEN volume ELSE 0 END)
                ELSE NULL
            END AS vwap_price,
            CAST(first(trade_time ORDER BY trade_time ASC NULLS LAST, trade_row_id ASC)
                AS VARCHAR) AS first_trade_time,
            first(price ORDER BY trade_time ASC NULLS LAST, trade_row_id ASC)
                AS first_price,
            CAST(first(trade_time ORDER BY trade_time DESC NULLS LAST, trade_row_id DESC)
                AS VARCHAR) AS last_trade_time,
            first(price ORDER BY trade_time DESC NULLS LAST, trade_row_id DESC)
                AS last_price,
            first(price ORDER BY trade_time DESC NULLS LAST, trade_row_id DESC)
                FILTER (WHERE rpt_side_cd_clean IN ('B', 'S'))
                AS last_customer_price,
            first(price ORDER BY trade_time DESC NULLS LAST, trade_row_id DESC)
                FILTER (WHERE rpt_side_cd_clean = 'D')
                AS last_interdealer_price,
            sum(CASE WHEN price > 200 THEN 1 ELSE 0 END)::BIGINT AS n_price_gt_200,
            sum(CASE WHEN price > 500 THEN 1 ELSE 0 END)::BIGINT AS n_price_gt_500,
            sum(CASE WHEN price > 1000 THEN 1 ELSE 0 END)::BIGINT AS n_price_gt_1000,
            bool_or(price > 200) AS any_price_gt_200,
            bool_or(price > 500) AS any_price_gt_500,
            bool_or(price > 1000) AS any_price_gt_1000,
            max(master_resolution_method) AS master_resolution_method,
            max(sub_prdct_type) AS sub_prdct_type,
            max(debt_type_cd) AS debt_type_cd,
            max(scrty_type_cd) AS scrty_type_cd,
            max(scrty_sbtp_cd) AS scrty_sbtp_cd,
            max(cpn_rt) AS cpn_rt,
            max(cpn_type_cd) AS cpn_type_cd,
            max(mtrty_dt) AS mtrty_dt,
            max(ind_144a) AS ind_144a,
            max(cnvrb_fl) AS cnvrb_fl,
            max(grade) AS grade,
            bool_or(grade_conflict_flag) AS grade_conflict_flag,
            bool_or(sym_cd_conflict_flag) AS sym_cd_conflict_flag,
            bool_or(valid_coupon_rate) AS valid_coupon_rate,
            bool_or(valid_coupon_type) AS valid_coupon_type,
            bool_or(return_ready_flag) AS return_ready_flag
        FROM eligible_trades
        GROUP BY cusip_id, bond_sym_id, trade_date
        )
        SELECT
            *,
            min_price < 1 AS any_price_lt_1,
            min_price < 10 AS any_price_lt_10,
            last_price < 1 AS last_price_lt_1,
            last_price < 10 AS last_price_lt_10,
            median_price < 1 AS median_price_lt_1,
            median_price < 10 AS median_price_lt_10,
            vwap_price < 1 AS vwap_price_lt_1,
            vwap_price < 10 AS vwap_price_lt_10
        FROM daily_base
        """
    )


def output_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    year = args.target_year
    month = args.target_month
    daily_dir = args.output_root / f"year={year:04d}" / f"month={month:02d}"
    daily_path = daily_dir / f"trace_daily_price_candidates_{year:04d}_{month:02d}.parquet"
    audit_dir = args.audit_root / f"year={year:04d}" / f"month={month:02d}"
    return daily_path, audit_dir


def write_daily_parquet(con: duckdb.DuckDBPyConnection, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"""
        COPY (
            SELECT {', '.join(DAILY_COLUMNS)}
            FROM daily_candidates
            ORDER BY trade_date, cusip_id, bond_sym_id
        )
        TO {qstr(path)}
        (FORMAT PARQUET)
        """
    )
    print(f"Wrote {path}")


def summary_rows(
    con: duckdb.DuckDBPyConnection,
    year: int,
    month: int,
    input_path: Path,
    output_path: Path,
    runtime_seconds: float,
) -> list[dict[str, Any]]:
    input_rows = fetch_one_dict(
        con, "SELECT count(*)::BIGINT AS n FROM month_trades"
    )["n"]
    safe_rows = fetch_one_dict(
        con,
        f"""
        SELECT coalesce(sum(n_trades), 0)::BIGINT AS n
        FROM resolved_keys
        WHERE master_resolution_method IN (
            {', '.join(qstr(step) for step in SAFE_RESOLUTION_METHODS)}
        )
        """,
    )["n"]
    candidate_rows = fetch_one_dict(
        con, "SELECT count(*)::BIGINT AS n FROM eligible_trades"
    )["n"]
    daily = fetch_one_dict(
        con,
        """
        SELECT
            count(*)::BIGINT AS daily_price_rows_output,
            count(DISTINCT cusip_id)::BIGINT AS unique_cusips,
            count(DISTINCT bond_sym_id)::BIGINT AS unique_bond_symbols,
            count(DISTINCT trade_date)::BIGINT AS unique_trade_dates,
            sum(CASE WHEN return_ready_flag THEN 1 ELSE 0 END)::BIGINT
                AS return_ready_daily_rows,
            sum(CASE WHEN any_price_gt_200 THEN 1 ELSE 0 END)::BIGINT
                AS rows_with_any_price_gt_200,
            sum(CASE WHEN any_price_gt_500 THEN 1 ELSE 0 END)::BIGINT
                AS rows_with_any_price_gt_500,
            sum(CASE WHEN any_price_gt_1000 THEN 1 ELSE 0 END)::BIGINT
                AS rows_with_any_price_gt_1000,
            sum(CASE WHEN any_price_lt_1 THEN 1 ELSE 0 END)::BIGINT
                AS rows_with_any_price_lt_1,
            sum(CASE WHEN any_price_lt_10 THEN 1 ELSE 0 END)::BIGINT
                AS rows_with_any_price_lt_10
        FROM daily_candidates
        """,
    )
    return [
        {
            "target_year": year,
            "target_month": month,
            "input_file": str(input_path),
            "output_file": str(output_path),
            "input_cleaned_trade_rows_scanned": int(input_rows or 0),
            "safe_master_resolved_rows": int(safe_rows or 0),
            "daily_price_candidate_universe_rows": int(candidate_rows or 0),
            "runtime_seconds": runtime_seconds,
            **daily,
        }
    ]


def price_distribution_rows(
    con: duckdb.DuckDBPyConnection, year: int, month: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for method in ["last_price", "median_price", "vwap_price", "mean_price"]:
        row = fetch_one_dict(
            con,
            f"""
            SELECT
                {year} AS target_year,
                {month} AS target_month,
                {qstr(method)} AS price_method,
                count({method})::BIGINT AS n,
                min({method}) AS min,
                quantile_cont({method}, 0.01) AS p01,
                quantile_cont({method}, 0.05) AS p05,
                quantile_cont({method}, 0.5) AS median,
                quantile_cont({method}, 0.95) AS p95,
                quantile_cont({method}, 0.99) AS p99,
                max({method}) AS max,
                sum(CASE WHEN {method} > 200 THEN 1 ELSE 0 END)::BIGINT AS n_gt_200,
                sum(CASE WHEN {method} > 500 THEN 1 ELSE 0 END)::BIGINT AS n_gt_500,
                sum(CASE WHEN {method} > 1000 THEN 1 ELSE 0 END)::BIGINT AS n_gt_1000,
                sum(CASE WHEN {method} < 1 THEN 1 ELSE 0 END)::BIGINT AS n_lt_1,
                sum(CASE WHEN {method} < 10 THEN 1 ELSE 0 END)::BIGINT AS n_lt_10
            FROM daily_candidates
            WHERE {method} IS NOT NULL
            """,
        )
        rows.append(row)
    return rows


def comparison_rows(con: duckdb.DuckDBPyConnection, year: int, month: int) -> list[dict[str, Any]]:
    specs = [
        ("abs(last_price - median_price)", "abs(last_price - median_price)"),
        ("abs(last_price - vwap_price)", "abs(last_price - vwap_price)"),
        ("abs(median_price - vwap_price)", "abs(median_price - vwap_price)"),
    ]
    rows = []
    for label, expr in specs:
        rows.append(
            fetch_one_dict(
                con,
                f"""
                SELECT
                    {year} AS target_year,
                    {month} AS target_month,
                    {qstr(label)} AS comparison,
                    count(diff)::BIGINT AS n,
                    quantile_cont(diff, 0.5) AS p50,
                    quantile_cont(diff, 0.95) AS p95,
                    quantile_cont(diff, 0.99) AS p99,
                    max(diff) AS max
                FROM (
                    SELECT {expr} AS diff
                    FROM daily_candidates
                    WHERE {expr} IS NOT NULL
                )
                """
            )
        )
    return rows


def outlier_sample_rows(
    con: duckdb.DuckDBPyConnection,
    year: int,
    month: int,
    sample_size: int,
) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            {year} AS target_year,
            {month} AS target_month,
            cusip_id,
            bond_sym_id,
            CAST(trade_date AS VARCHAR) AS trade_date,
            n_trades,
            n_customer_trades,
            n_interdealer_trades,
            total_volume,
            min_price,
            max_price,
            mean_price,
            median_price,
            vwap_price,
            last_price,
            n_price_gt_200,
            n_price_gt_500,
            n_price_gt_1000,
            master_resolution_method,
            any_price_lt_1,
            any_price_lt_10,
            last_price_lt_1,
            last_price_lt_10,
            median_price_lt_1,
            median_price_lt_10,
            vwap_price_lt_1,
            vwap_price_lt_10,
            any_price_gt_200,
            any_price_gt_500,
            any_price_gt_1000,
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
            grade_conflict_flag,
            sym_cd_conflict_flag,
            valid_coupon_rate,
            valid_coupon_type,
            return_ready_flag
        FROM daily_candidates
        WHERE last_price > 200
           OR median_price > 200
           OR vwap_price > 200
           OR max_price > 500
           OR last_price < 1
           OR median_price < 1
           OR vwap_price < 1
           OR min_price < 1
        ORDER BY
        CASE
            WHEN last_price > 200
              OR median_price > 200
              OR vwap_price > 200
              OR max_price > 500
            THEN 0 ELSE 1
        END,
        greatest(
            coalesce(last_price, 0),
            coalesce(median_price, 0),
            coalesce(vwap_price, 0),
            coalesce(max_price, 0)
        ) DESC,
        least(
            coalesce(last_price, 999999999),
            coalesce(median_price, 999999999),
            coalesce(vwap_price, 999999999),
            coalesce(min_price, 999999999)
        ) ASC,
        n_trades DESC, trade_date, cusip_id, bond_sym_id
        LIMIT {sample_size}
        """
    )


def coverage_by_day_rows(
    con: duckdb.DuckDBPyConnection, year: int, month: int
) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            {year} AS target_year,
            {month} AS target_month,
            CAST(trade_date AS VARCHAR) AS trade_date,
            count(*)::BIGINT AS n_daily_price_rows,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
            sum(n_trades)::BIGINT AS n_trades_used
        FROM daily_candidates
        GROUP BY trade_date
        ORDER BY trade_date
        """
    )


def master_resolution_count_rows(
    con: duckdb.DuckDBPyConnection, year: int, month: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variable in [
        "master_resolution_method",
        "grade_conflict_flag",
        "sym_cd_conflict_flag",
        "ind_144a",
        "grade",
        "cpn_type_cd",
    ]:
        rows.extend(
            fetch_dicts(
                con,
                f"""
                SELECT
                    {year} AS target_year,
                    {month} AS target_month,
                    {qstr(variable)} AS variable,
                    coalesce(CAST({variable} AS VARCHAR), '<NULL>') AS value,
                    count(*)::BIGINT AS n_daily_rows,
                    sum(n_trades)::BIGINT AS n_trade_rows
                FROM daily_candidates
                GROUP BY value
                ORDER BY variable, n_daily_rows DESC, value
                """
            )
        )
    return rows


def return_ready_rows(
    con: duckdb.DuckDBPyConnection, year: int, month: int
) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            {year} AS target_year,
            {month} AS target_month,
            return_ready_flag,
            valid_coupon_rate,
            valid_coupon_type,
            count(*)::BIGINT AS n_daily_rows,
            sum(n_trades)::BIGINT AS n_trade_rows
        FROM daily_candidates
        GROUP BY return_ready_flag, valid_coupon_rate, valid_coupon_type
        ORDER BY return_ready_flag DESC, valid_coupon_rate DESC, valid_coupon_type DESC
        """
    )


def write_audits(
    con: duckdb.DuckDBPyConnection,
    audit_dir: Path,
    year: int,
    month: int,
    input_path: Path,
    output_path: Path,
    runtime_seconds: float,
    sample_size: int,
) -> None:
    audit_dir.mkdir(parents=True, exist_ok=True)
    write_dict_report(
        audit_dir / "daily_price_candidate_summary.csv",
        summary_rows(con, year, month, input_path, output_path, runtime_seconds),
        [
            "target_year",
            "target_month",
            "input_file",
            "output_file",
            "input_cleaned_trade_rows_scanned",
            "safe_master_resolved_rows",
            "daily_price_candidate_universe_rows",
            "daily_price_rows_output",
            "unique_cusips",
            "unique_bond_symbols",
            "unique_trade_dates",
            "return_ready_daily_rows",
            "rows_with_any_price_gt_200",
            "rows_with_any_price_gt_500",
            "rows_with_any_price_gt_1000",
            "rows_with_any_price_lt_1",
            "rows_with_any_price_lt_10",
            "runtime_seconds",
        ],
    )
    write_dict_report(
        audit_dir / "daily_price_distribution.csv",
        price_distribution_rows(con, year, month),
        [
            "target_year",
            "target_month",
            "price_method",
            "n",
            "min",
            "p01",
            "p05",
            "median",
            "p95",
            "p99",
            "max",
            "n_gt_200",
            "n_gt_500",
            "n_gt_1000",
            "n_lt_1",
            "n_lt_10",
        ],
    )
    write_dict_report(
        audit_dir / "daily_price_aggregation_method_comparison.csv",
        comparison_rows(con, year, month),
        ["target_year", "target_month", "comparison", "n", "p50", "p95", "p99", "max"],
    )
    write_dict_report(
        audit_dir / "daily_price_candidate_outlier_sample.csv",
        outlier_sample_rows(con, year, month, sample_size),
        [
            "target_year",
            "target_month",
            "cusip_id",
            "bond_sym_id",
            "trade_date",
            "n_trades",
            "n_customer_trades",
            "n_interdealer_trades",
            "total_volume",
            "min_price",
            "max_price",
            "mean_price",
            "median_price",
            "vwap_price",
            "last_price",
            "n_price_gt_200",
            "n_price_gt_500",
            "n_price_gt_1000",
            "master_resolution_method",
            "any_price_lt_1",
            "any_price_lt_10",
            "last_price_lt_1",
            "last_price_lt_10",
            "median_price_lt_1",
            "median_price_lt_10",
            "vwap_price_lt_1",
            "vwap_price_lt_10",
            "any_price_gt_200",
            "any_price_gt_500",
            "any_price_gt_1000",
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
            "grade_conflict_flag",
            "sym_cd_conflict_flag",
            "valid_coupon_rate",
            "valid_coupon_type",
            "return_ready_flag",
        ],
    )
    write_dict_report(
        audit_dir / "daily_price_candidate_coverage_by_day.csv",
        coverage_by_day_rows(con, year, month),
        [
            "target_year",
            "target_month",
            "trade_date",
            "n_daily_price_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_trades_used",
        ],
    )
    write_dict_report(
        audit_dir / "daily_price_candidate_master_resolution_counts.csv",
        master_resolution_count_rows(con, year, month),
        [
            "target_year",
            "target_month",
            "variable",
            "value",
            "n_daily_rows",
            "n_trade_rows",
        ],
    )
    write_dict_report(
        audit_dir / "daily_price_candidate_return_ready_counts.csv",
        return_ready_rows(con, year, month),
        [
            "target_year",
            "target_month",
            "return_ready_flag",
            "valid_coupon_rate",
            "valid_coupon_type",
            "n_daily_rows",
            "n_trade_rows",
        ],
    )


def main() -> int:
    args = parse_args()
    manifest = args.canonical_manifest or (
        args.cleaned_dir / "_dick_nielsen_cleaning_manifest_canonical.csv"
    )
    for required_path in [
        manifest,
        args.master_parquet,
        args.master_checkpoint,
        args.universe_checkpoint,
    ]:
        if not required_path.exists():
            raise FileNotFoundError(f"Required input does not exist: {required_path}")

    start_date, next_month_date, year_month = month_bounds(
        args.target_year, args.target_month
    )
    period_file = find_period_file(
        read_manifest(manifest), args.target_year, args.target_month
    )
    if not period_file.path.exists():
        raise FileNotFoundError(f"Cleaned period file does not exist: {period_file.path}")

    output_path, audit_dir = output_paths(args)
    start_clock = time.perf_counter()

    con = duckdb.connect()
    configure_duckdb(con, args)
    create_master_tables(con, args.master_parquet)
    create_month_tables(con, period_file.path, start_date, next_month_date, year_month)
    write_daily_parquet(con, output_path)
    runtime_seconds = time.perf_counter() - start_clock
    write_audits(
        con,
        audit_dir,
        args.target_year,
        args.target_month,
        period_file.path,
        output_path,
        runtime_seconds,
        args.outlier_sample_size,
    )

    summary = summary_rows(
        con,
        args.target_year,
        args.target_month,
        period_file.path,
        output_path,
        runtime_seconds,
    )[0]
    print("")
    print("Daily TRACE price-candidate construction summary")
    print(f"  target month: {year_month}")
    print(
        "  input rows scanned: "
        f"{summary['input_cleaned_trade_rows_scanned']:,}"
    )
    print(
        "  rows passing daily price-candidate universe: "
        f"{summary['daily_price_candidate_universe_rows']:,}"
    )
    print(
        "  daily price rows output: "
        f"{summary['daily_price_rows_output']:,}"
    )
    print(
        "  unique CUSIPs / symbols: "
        f"{summary['unique_cusips']:,} / {summary['unique_bond_symbols']:,}"
    )
    print(
        "  daily rows with any price > 200 / > 500 / > 1000: "
        f"{summary['rows_with_any_price_gt_200']:,} / "
        f"{summary['rows_with_any_price_gt_500']:,} / "
        f"{summary['rows_with_any_price_gt_1000']:,}"
    )
    print(
        "  daily rows with any price < 1 / < 10: "
        f"{summary['rows_with_any_price_lt_1']:,} / "
        f"{summary['rows_with_any_price_lt_10']:,}"
    )
    print(f"  return-ready daily rows: {summary['return_ready_daily_rows']:,}")
    print(f"  runtime seconds: {runtime_seconds:.2f}")
    print(f"  output parquet: {output_path}")
    print(f"  audit dir: {audit_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
