#!/usr/bin/env python3
"""Audit candidate corporate-bond universe filters for cleaned TRACE trades.

This script is read-only. It audits candidate universe filters on compressed
cleaned trade-date keys using the approved conservative master-resolution
policy. It does not create a production linked panel, construct daily/monthly
prices, construct returns, or apply final universe filters.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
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

SAFE_RESOLUTION_STEPS = {
    "unique_asof_match",
    "unique_symbol_tiebreak",
    "multi_match_economically_identical_excluding_grade_sym",
}

CODE_DISTRIBUTION_FIELDS = [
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

LINKAGE_WATERFALL_STEPS = [
    "cleaned_trade_rows",
    "safe_master_resolved_rows",
    "excluded_no_master_cusip",
    "excluded_no_asof_match",
    "excluded_return_critical_master_conflict",
]

FILTER_STEP_COLUMNS = [
    "step",
    "n_trade_rows",
    "n_keys",
    "n_unique_cusip_id",
    "n_unique_bond_sym_id",
    "share_of_safe_resolved_rows",
    "rows_removed_from_previous_step",
]

VARIANT_COLUMNS = [
    "variant",
    "n_trade_rows",
    "n_keys",
    "n_unique_cusip_id",
    "n_unique_bond_sym_id",
    "n_year_months",
    "price_nonpositive",
    "price_gt_200",
    "price_gt_500",
    "price_gt_1000",
]

UNRESOLVED_SAMPLE_COLUMNS = [
    "cusip_id",
    "bond_sym_id",
    "trd_exctn_dt",
    "n_trades",
    "reason_deferred",
    "no_asof_reason",
    "asof_match_count",
    "sym_match_count",
    "conflict_fields",
    "master_n_rows",
    "master_first_stdt",
    "master_last_enddt",
    "master_sym_cd_values",
    "master_sub_prdct_type_values",
    "master_scrty_type_cd_values",
    "master_scrty_sbtp_cd_values",
    "master_cpn_rt_values",
    "master_cpn_type_cd_values",
    "master_mtrty_dt_values",
]


@dataclass(frozen=True)
class PeriodFile:
    period: str
    path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit candidate corporate-bond universe filters."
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
    )
    parser.add_argument(
        "--linkage-resolution-dir",
        type=Path,
        default=Path("data/audit/phase2/master_linkage_resolution"),
        help="Approved master-linkage resolution audit directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/corporate_universe"),
    )
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_corporate_universe_duckdb"),
    )
    parser.add_argument(
        "--periods",
        nargs="*",
        default=None,
        help="Optional manifest period labels to audit, such as 2002-07 2007.",
    )
    parser.add_argument("--sample-size-per-reason", type=int, default=200)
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


def conflict_field_concat_sql(table_alias: str = "") -> str:
    prefix = f"{table_alias}." if table_alias else ""
    parts = [
        f"CASE WHEN {prefix}conflict_{field} THEN {qstr(field)} ELSE NULL END"
        for field in RETURN_CRITICAL_FIELDS
    ]
    return f"concat_ws(' + ', {', '.join(parts)})"


def create_master_tables(con: duckdb.DuckDBPyConnection, master_path: Path) -> None:
    con.execute("DROP TABLE IF EXISTS master")
    con.execute(
        f"""
        CREATE TEMP TABLE master AS
        SELECT
            row_number() OVER () AS master_row_id,
            cusip_id,
            sym_cd,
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
    con.execute(
        """
        CREATE TEMP TABLE master_interval_summary AS
        SELECT
            cusip_id,
            sum(CASE WHEN stdt IS NULL THEN 1 ELSE 0 END)::BIGINT
                AS n_missing_stdt_rows,
            sum(CASE WHEN enddt_raw IS NULL OR CAST(enddt_raw AS VARCHAR) = ''
                THEN 1 ELSE 0 END)::BIGINT AS n_blank_enddt_rows,
            sum(CASE WHEN stdt IS NOT NULL THEN 1 ELSE 0 END)::BIGINT
                AS n_rows_with_parseable_stdt,
            min(stdt) AS first_stdt,
            max(coalesce(enddt, DATE '9999-12-31')) AS last_enddt
        FROM master
        WHERE cusip_id IS NOT NULL AND cusip_id <> ''
        GROUP BY cusip_id
        """
    )


def create_period_tables(con: duckdb.DuckDBPyConnection, item: PeriodFile) -> None:
    for table in [
        "trade_keys",
        "asof_matches",
        "asof_counts",
        "key_status",
        "multi_flags",
        "resolved_keys",
        "no_asof_keys",
        "selected_matches",
        "safe_keys",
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
            sum(CASE WHEN price IS NOT NULL THEN 1 ELSE 0 END)::BIGINT
                AS n_price_parseable,
            sum(CASE WHEN price <= 0 THEN 1 ELSE 0 END)::BIGINT
                AS n_price_nonpositive,
            sum(CASE WHEN price > 0 THEN 1 ELSE 0 END)::BIGINT
                AS n_price_positive,
            sum(CASE WHEN price > 0 AND price <= 200 THEN 1 ELSE 0 END)::BIGINT
                AS n_price_0_200,
            sum(CASE WHEN price > 0 AND price <= 500 THEN 1 ELSE 0 END)::BIGINT
                AS n_price_0_500,
            sum(CASE WHEN price > 200 THEN 1 ELSE 0 END)::BIGINT
                AS n_price_gt_200,
            sum(CASE WHEN price > 500 THEN 1 ELSE 0 END)::BIGINT
                AS n_price_gt_500,
            sum(CASE WHEN price > 1000 THEN 1 ELSE 0 END)::BIGINT
                AS n_price_gt_1000
        FROM (
            SELECT
                cusip_id,
                bond_sym_id,
                try_cast(CAST(trd_exctn_dt AS VARCHAR) AS DATE) AS trd_exctn_dt,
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
            tk.n_price_positive,
            tk.n_price_0_200,
            tk.n_price_0_500,
            tk.n_price_gt_200,
            tk.n_price_gt_500,
            tk.n_price_gt_1000,
            m.master_row_id,
            m.sym_cd,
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

    conflict_exprs = []
    for field in RETURN_CRITICAL_FIELDS + ["grade", "sym_cd", "dissem"]:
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
            max(n_trades)::BIGINT AS n_trades,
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
            coalesce(mf.conflict_dissem, false) AS conflict_dissem,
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
            END AS resolution_step
        FROM key_status ks
        LEFT JOIN multi_flags mf
          ON ks.key_id = mf.key_id
        """
    )

    con.execute(
        """
        CREATE TEMP TABLE no_asof_keys AS
        SELECT
            rk.*,
            CASE
                WHEN mis.n_rows_with_parseable_stdt IS NULL
                  OR mis.n_rows_with_parseable_stdt = 0
                  OR mis.n_missing_stdt_rows > 0
                    THEN 'master_interval_dates_missing'
                WHEN rk.trd_exctn_dt < mis.first_stdt
                    THEN 'trade_date_before_first_stdt'
                WHEN rk.trd_exctn_dt > mis.last_enddt
                    THEN 'trade_date_after_last_enddt'
                WHEN rk.trd_exctn_dt BETWEEN mis.first_stdt AND mis.last_enddt
                    THEN 'trade_date_in_interval_gap'
                ELSE 'other'
            END AS no_asof_reason
        FROM resolved_keys rk
        LEFT JOIN master_interval_summary mis
          ON rk.cusip_id = mis.cusip_id
        WHERE rk.resolution_step = 'no_asof_match'
        """
    )

    con.execute(
        """
        CREATE TEMP TABLE selected_matches AS
        SELECT am.*, rk.resolution_step
        FROM asof_matches am
        JOIN resolved_keys rk
          ON am.key_id = rk.key_id
        WHERE rk.resolution_step = 'unique_asof_match'
           OR (
                rk.resolution_step = 'unique_symbol_tiebreak'
                AND am.sym_cd = am.bond_sym_id
           )
           OR rk.resolution_step =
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
            "dissem",
        ]
    ]
    con.execute(
        f"""
        CREATE TEMP TABLE safe_keys AS
        SELECT
            key_id,
            max(cusip_id) AS cusip_id,
            max(bond_sym_id) AS bond_sym_id,
            max(trd_exctn_dt) AS trd_exctn_dt,
            max(year_month) AS year_month,
            max(n_trades)::BIGINT AS n_trades,
            max(n_price_parseable)::BIGINT AS n_price_parseable,
            max(n_price_nonpositive)::BIGINT AS n_price_nonpositive,
            max(n_price_positive)::BIGINT AS n_price_positive,
            max(n_price_0_200)::BIGINT AS n_price_0_200,
            max(n_price_0_500)::BIGINT AS n_price_0_500,
            max(n_price_gt_200)::BIGINT AS n_price_gt_200,
            max(n_price_gt_500)::BIGINT AS n_price_gt_500,
            max(n_price_gt_1000)::BIGINT AS n_price_gt_1000,
            max(resolution_step) AS resolution_step,
            {', '.join(value_exprs)},
            (count(DISTINCT {normalized_value_sql('grade')}) > 1)
                AS grade_conflict_flag,
            (count(DISTINCT {normalized_value_sql('sym_cd')}) > 1)
                AS sym_cd_conflict_flag,
            (count(DISTINCT {normalized_value_sql('dissem')}) > 1)
                AS dissem_conflict_flag,
            max(try_cast(cpn_rt AS DOUBLE)) AS cpn_rt_num,
            max(try_cast(NULLIF(CAST(mtrty_dt AS VARCHAR), '') AS DATE))
                AS mtrty_dt_parsed
        FROM selected_matches
        GROUP BY key_id
        """
    )


def collect_metric(
    con: duckdb.DuckDBPyConnection,
    table: str,
    condition: str,
    row_expr: str = "n_trades",
) -> dict[str, Any]:
    return fetch_one_dict(
        con,
        f"""
        SELECT
            coalesce(sum({row_expr}), 0)::BIGINT AS n_trade_rows,
            count(*)::BIGINT AS n_keys,
            count(DISTINCT CASE
                WHEN cusip_id IS NOT NULL AND cusip_id <> '' THEN cusip_id
            END)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT CASE
                WHEN bond_sym_id IS NOT NULL AND bond_sym_id <> '' THEN bond_sym_id
            END)::BIGINT AS n_unique_bond_sym_id
        FROM {table}
        WHERE ({condition})
          AND ({row_expr}) > 0
        """,
    )


def collect_distinct_values(
    con: duckdb.DuckDBPyConnection,
    table: str,
    column: str,
    condition: str,
    row_expr: str = "n_trades",
) -> set[str]:
    rows = fetch_dicts(
        con,
        f"""
        SELECT DISTINCT {column} AS value
        FROM {table}
        WHERE ({condition})
          AND ({row_expr}) > 0
          AND {column} IS NOT NULL
          AND {column} <> ''
        """,
    )
    return {str(row["value"]) for row in rows}


def add_global_metric(
    totals: dict[str, dict[str, Any]],
    step: str,
    metric: dict[str, Any],
    cusips: set[str],
    symbols: set[str],
) -> None:
    totals[step]["n_trade_rows"] += int(metric["n_trade_rows"] or 0)
    totals[step]["n_keys"] += int(metric["n_keys"] or 0)
    totals[step]["cusips"].update(cusips)
    totals[step]["symbols"].update(symbols)


def add_linkage_waterfall(con: duckdb.DuckDBPyConnection, totals: dict[str, dict[str, Any]]) -> None:
    specs = [
        ("cleaned_trade_rows", "TRUE", "key_status"),
        (
            "safe_master_resolved_rows",
            "resolution_step IN ('unique_asof_match', 'unique_symbol_tiebreak', "
            "'multi_match_economically_identical_excluding_grade_sym')",
            "resolved_keys",
        ),
        ("excluded_no_master_cusip", "resolution_step = 'no_master_cusip'", "resolved_keys"),
        ("excluded_no_asof_match", "resolution_step = 'no_asof_match'", "resolved_keys"),
        (
            "excluded_return_critical_master_conflict",
            "resolution_step = 'multi_match_conflict_return_critical'",
            "resolved_keys",
        ),
    ]
    for step, condition, table in specs:
        metric = collect_metric(con, table, condition)
        cusips = collect_distinct_values(con, table, "cusip_id", condition)
        symbols = collect_distinct_values(con, table, "bond_sym_id", condition)
        add_global_metric(totals, step, metric, cusips, symbols)


def filter_step_specs() -> list[dict[str, str]]:
    nonblank = "cusip_id IS NOT NULL AND cusip_id <> ''"
    valid_dt = f"{nonblank} AND trd_exctn_dt IS NOT NULL"
    corp = f"{valid_dt} AND sub_prdct_type = 'CORP'"
    nonconvertible = f"{corp} AND cnvrb_fl <> 'Y'"
    valid_maturity = f"{nonconvertible} AND mtrty_dt_parsed IS NOT NULL"
    prematurity = f"{valid_maturity} AND trd_exctn_dt < mtrty_dt_parsed"
    valid_coupon = f"{prematurity} AND cpn_rt_num IS NOT NULL"
    valid_coupon_type = (
        f"{valid_coupon} AND cpn_type_cd NOT IN ('<NULL>', '<BLANK>', '')"
    )
    return [
        {"step": "safe_master_resolved_rows", "condition": "TRUE", "row_expr": "n_trades"},
        {"step": "nonblank resolved CUSIP", "condition": nonblank, "row_expr": "n_trades"},
        {"step": "valid execution date", "condition": valid_dt, "row_expr": "n_trades"},
        {
            "step": "resolved sub_prdct_type = CORP",
            "condition": corp,
            "row_expr": "n_trades",
        },
        {"step": "exclude cnvrb_fl = Y", "condition": nonconvertible, "row_expr": "n_trades"},
        {"step": "valid maturity date", "condition": valid_maturity, "row_expr": "n_trades"},
        {"step": "trade date < maturity date", "condition": prematurity, "row_expr": "n_trades"},
        {"step": "valid coupon rate", "condition": valid_coupon, "row_expr": "n_trades"},
        {"step": "valid coupon type", "condition": valid_coupon_type, "row_expr": "n_trades"},
        {"step": "price parseable", "condition": valid_coupon_type, "row_expr": "n_price_parseable"},
        {"step": "price > 0", "condition": valid_coupon_type, "row_expr": "n_price_positive"},
        {"step": "price <= 200", "condition": valid_coupon_type, "row_expr": "n_price_0_200"},
        {"step": "price <= 500", "condition": valid_coupon_type, "row_expr": "n_price_0_500"},
        {
            "step": "audit 144A flag, but do not exclude yet",
            "condition": valid_coupon_type,
            "row_expr": "n_price_0_500",
        },
        {
            "step": "audit grade H/I/N/blank, but do not exclude yet",
            "condition": valid_coupon_type,
            "row_expr": "n_price_0_500",
        },
    ]


def add_filter_waterfall(con: duckdb.DuckDBPyConnection, totals: dict[str, dict[str, Any]]) -> None:
    for spec in filter_step_specs():
        metric = collect_metric(con, "safe_keys", spec["condition"], spec["row_expr"])
        cusips = collect_distinct_values(
            con, "safe_keys", "cusip_id", spec["condition"], spec["row_expr"]
        )
        symbols = collect_distinct_values(
            con, "safe_keys", "bond_sym_id", spec["condition"], spec["row_expr"]
        )
        add_global_metric(totals, spec["step"], metric, cusips, symbols)


def variant_specs() -> list[dict[str, str]]:
    base = (
        "sub_prdct_type = 'CORP' "
        "AND cnvrb_fl <> 'Y' "
        "AND mtrty_dt_parsed IS NOT NULL "
        "AND trd_exctn_dt < mtrty_dt_parsed"
    )
    return [
        {
            "variant": "base_corp_nonconvertible_prematurity",
            "condition": base,
            "row_expr": "n_trades",
            "outlier_mode": "raw",
        },
        {
            "variant": "base_plus_non144a",
            "condition": f"{base} AND ind_144a <> 'Y'",
            "row_expr": "n_trades",
            "outlier_mode": "raw",
        },
        {
            "variant": "base_plus_grade_hi",
            "condition": f"{base} AND grade IN ('H', 'I')",
            "row_expr": "n_trades",
            "outlier_mode": "raw",
        },
        {
            "variant": "base_plus_price_0_200",
            "condition": base,
            "row_expr": "n_price_0_200",
            "outlier_mode": "price_0_200",
        },
        {
            "variant": "base_plus_price_0_500",
            "condition": base,
            "row_expr": "n_price_0_500",
            "outlier_mode": "price_0_500",
        },
    ]


def add_variant_rows(con: duckdb.DuckDBPyConnection, totals: dict[str, dict[str, Any]]) -> None:
    for spec in variant_specs():
        metric = collect_metric(con, "safe_keys", spec["condition"], spec["row_expr"])
        cusips = collect_distinct_values(
            con, "safe_keys", "cusip_id", spec["condition"], spec["row_expr"]
        )
        symbols = collect_distinct_values(
            con, "safe_keys", "bond_sym_id", spec["condition"], spec["row_expr"]
        )
        add_global_metric(totals, spec["variant"], metric, cusips, symbols)

        ym_rows = fetch_dicts(
            con,
            f"""
            SELECT DISTINCT year_month
            FROM safe_keys
            WHERE ({spec['condition']})
              AND ({spec['row_expr']}) > 0
              AND year_month IS NOT NULL
            """,
        )
        totals[spec["variant"]]["year_months"].update(
            row["year_month"] for row in ym_rows
        )

        if spec["outlier_mode"] == "price_0_200":
            outliers = {
                "price_nonpositive": 0,
                "price_gt_200": 0,
                "price_gt_500": 0,
                "price_gt_1000": 0,
            }
        elif spec["outlier_mode"] == "price_0_500":
            row = fetch_one_dict(
                con,
                f"""
                SELECT
                    coalesce(sum(n_price_gt_200 - n_price_gt_500), 0)::BIGINT
                        AS price_gt_200
                FROM safe_keys
                WHERE ({spec['condition']})
                  AND ({spec['row_expr']}) > 0
                """,
            )
            outliers = {
                "price_nonpositive": 0,
                "price_gt_200": int(row["price_gt_200"] or 0),
                "price_gt_500": 0,
                "price_gt_1000": 0,
            }
        else:
            row = fetch_one_dict(
                con,
                f"""
                SELECT
                    coalesce(sum(n_price_nonpositive), 0)::BIGINT AS price_nonpositive,
                    coalesce(sum(n_price_gt_200), 0)::BIGINT AS price_gt_200,
                    coalesce(sum(n_price_gt_500), 0)::BIGINT AS price_gt_500,
                    coalesce(sum(n_price_gt_1000), 0)::BIGINT AS price_gt_1000
                FROM safe_keys
                WHERE ({spec['condition']})
                  AND ({spec['row_expr']}) > 0
                """,
            )
            outliers = {key: int(value or 0) for key, value in row.items()}

        for key, value in outliers.items():
            totals[spec["variant"]][key] += value


def add_code_distributions(
    con: duckdb.DuckDBPyConnection,
    totals: dict[tuple[str, str, str], dict[str, int]],
    denominators: dict[str, dict[str, int]],
) -> None:
    universes = [
        ("safe_master_resolved_rows", "TRUE"),
        (
            "base_corp_nonconvertible_prematurity",
            "sub_prdct_type = 'CORP' "
            "AND cnvrb_fl <> 'Y' "
            "AND mtrty_dt_parsed IS NOT NULL "
            "AND trd_exctn_dt < mtrty_dt_parsed",
        ),
    ]
    for universe, condition in universes:
        denominator_row = fetch_one_dict(
            con,
            f"""
            SELECT
                coalesce(sum(n_trades), 0)::BIGINT AS total_trade_rows,
                count(*)::BIGINT AS total_keys
            FROM safe_keys
            WHERE ({condition})
            """,
        )
        denominators[universe]["total_trade_rows"] += int(
            denominator_row["total_trade_rows"] or 0
        )
        denominators[universe]["total_keys"] += int(
            denominator_row["total_keys"] or 0
        )
        for field in CODE_DISTRIBUTION_FIELDS:
            value_rows = fetch_dicts(
                con,
                f"""
                SELECT
                    {qstr(universe)} AS universe,
                    {qstr(field)} AS variable,
                    coalesce(CAST({field} AS VARCHAR), '<NULL>') AS value,
                    sum(n_trades)::BIGINT AS n_trade_rows,
                    count(*)::BIGINT AS n_keys
                FROM safe_keys
                WHERE ({condition})
                GROUP BY value
                """
            )
            for row in value_rows:
                key = (row["universe"], row["variable"], row["value"])
                totals[key]["n_trade_rows"] += int(row["n_trade_rows"] or 0)
                totals[key]["n_keys"] += int(row["n_keys"] or 0)


def price_outlier_step_specs() -> list[tuple[str, str]]:
    corp = "sub_prdct_type = 'CORP'"
    nonconv = f"{corp} AND cnvrb_fl <> 'Y'"
    prematurity = (
        f"{nonconv} AND mtrty_dt_parsed IS NOT NULL "
        "AND trd_exctn_dt < mtrty_dt_parsed"
    )
    non144a = f"{prematurity} AND ind_144a <> 'Y'"
    return [
        ("safe resolved", "TRUE"),
        ("CORP", corp),
        ("CORP nonconvertible", nonconv),
        ("CORP nonconvertible prematurity", prematurity),
        ("base excluding 144A", non144a),
    ]


def add_price_outlier_steps(
    con: duckdb.DuckDBPyConnection, totals: dict[str, dict[str, int]]
) -> None:
    for step, condition in price_outlier_step_specs():
        row = fetch_one_dict(
            con,
            f"""
            SELECT
                coalesce(sum(n_price_parseable), 0)::BIGINT AS n_price_parseable,
                coalesce(sum(n_price_nonpositive), 0)::BIGINT AS n_price_nonpositive,
                coalesce(sum(n_price_gt_200), 0)::BIGINT AS n_price_gt_200,
                coalesce(sum(n_price_gt_500), 0)::BIGINT AS n_price_gt_500,
                coalesce(sum(n_price_gt_1000), 0)::BIGINT AS n_price_gt_1000
            FROM safe_keys
            WHERE ({condition})
            """
        )
        for key, value in row.items():
            totals[step][key] += int(value or 0)


def add_monthly_coverage(
    con: duckdb.DuckDBPyConnection, totals: dict[tuple[str, str], dict[str, int]]
) -> None:
    universes = [
        ("safe_master_resolved_rows", "TRUE"),
        (
            "base_corp_nonconvertible_prematurity",
            "sub_prdct_type = 'CORP' "
            "AND cnvrb_fl <> 'Y' "
            "AND mtrty_dt_parsed IS NOT NULL "
            "AND trd_exctn_dt < mtrty_dt_parsed",
        ),
    ]
    for universe, condition in universes:
        rows = fetch_dicts(
            con,
            f"""
            SELECT
                {qstr(universe)} AS universe,
                year_month,
                sum(n_trades)::BIGINT AS n_trade_rows,
                count(*)::BIGINT AS n_keys,
                count(DISTINCT CASE
                    WHEN cusip_id IS NOT NULL AND cusip_id <> '' THEN cusip_id
                END)::BIGINT AS n_unique_cusip_id,
                count(DISTINCT CASE
                    WHEN bond_sym_id IS NOT NULL AND bond_sym_id <> '' THEN bond_sym_id
                END)::BIGINT AS n_unique_bond_sym_id,
                count(DISTINCT trd_exctn_dt)::BIGINT AS n_trade_dates,
                count(DISTINCT CASE
                    WHEN cusip_id IS NOT NULL AND cusip_id <> ''
                    THEN cusip_id || '|' || year_month
                END)::BIGINT AS n_cusip_months
            FROM safe_keys
            WHERE ({condition})
            GROUP BY year_month
            """
        )
        for row in rows:
            key = (row["universe"], row["year_month"])
            for field in [
                "n_trade_rows",
                "n_keys",
                "n_unique_cusip_id",
                "n_unique_bond_sym_id",
                "n_trade_dates",
                "n_cusip_months",
            ]:
                totals[key][field] += int(row[field] or 0)


def add_conflict_summary(
    con: duckdb.DuckDBPyConnection, totals: dict[str, dict[str, int]]
) -> None:
    for field in RETURN_CRITICAL_FIELDS:
        row = fetch_one_dict(
            con,
            f"""
            SELECT
                count(*)::BIGINT AS n_keys,
                coalesce(sum(rk.n_trades), 0)::BIGINT AS n_trade_rows
            FROM resolved_keys rk
            JOIN multi_flags mf
              ON rk.key_id = mf.key_id
            WHERE rk.resolution_step = 'multi_match_conflict_return_critical'
              AND mf.conflict_{field}
            """
        )
        totals[field]["n_keys"] += int(row["n_keys"] or 0)
        totals[field]["n_trade_rows"] += int(row["n_trade_rows"] or 0)


def sample_query(reason: str, limit: int) -> str:
    if reason == "no_master_cusip":
        where_clause = "rk.resolution_step = 'no_master_cusip'"
        no_asof_reason = "''"
        conflict_fields = "''"
    elif reason == "no_asof_match":
        where_clause = "rk.resolution_step = 'no_asof_match'"
        no_asof_reason = "coalesce(nak.no_asof_reason, '')"
        conflict_fields = "''"
    elif reason == "return_critical_conflict":
        where_clause = "rk.resolution_step = 'multi_match_conflict_return_critical'"
        no_asof_reason = "''"
        conflict_fields = f"coalesce({conflict_field_concat_sql('mf')}, '')"
    else:
        raise ValueError(f"Unknown sample reason: {reason}")

    return f"""
        WITH candidates AS (
            SELECT
                rk.key_id,
                rk.cusip_id,
                rk.bond_sym_id,
                rk.trd_exctn_dt,
                rk.n_trades,
                {qstr(reason)} AS reason_deferred,
                {no_asof_reason} AS no_asof_reason,
                rk.asof_match_count,
                rk.sym_match_count,
                {conflict_fields} AS conflict_fields
            FROM resolved_keys rk
            LEFT JOIN no_asof_keys nak
              ON rk.key_id = nak.key_id
            LEFT JOIN multi_flags mf
              ON rk.key_id = mf.key_id
            WHERE {where_clause}
            ORDER BY rk.n_trades DESC, rk.cusip_id, rk.bond_sym_id, rk.trd_exctn_dt
            LIMIT {limit}
        ),
        master_summary AS (
            SELECT
                m.cusip_id,
                count(*)::BIGINT AS master_n_rows,
                CAST(min(m.stdt) AS VARCHAR) AS master_first_stdt,
                CAST(max(coalesce(m.enddt, DATE '9999-12-31')) AS VARCHAR)
                    AS master_last_enddt,
                left(string_agg(DISTINCT CAST(m.sym_cd AS VARCHAR), '|'), 500)
                    AS master_sym_cd_values,
                left(string_agg(DISTINCT CAST(m.sub_prdct_type AS VARCHAR), '|'), 500)
                    AS master_sub_prdct_type_values,
                left(string_agg(DISTINCT CAST(m.scrty_type_cd AS VARCHAR), '|'), 500)
                    AS master_scrty_type_cd_values,
                left(string_agg(DISTINCT CAST(m.scrty_sbtp_cd AS VARCHAR), '|'), 500)
                    AS master_scrty_sbtp_cd_values,
                left(string_agg(DISTINCT CAST(m.cpn_rt AS VARCHAR), '|'), 500)
                    AS master_cpn_rt_values,
                left(string_agg(DISTINCT CAST(m.cpn_type_cd AS VARCHAR), '|'), 500)
                    AS master_cpn_type_cd_values,
                left(string_agg(DISTINCT CAST(m.mtrty_dt AS VARCHAR), '|'), 500)
                    AS master_mtrty_dt_values
            FROM master m
            JOIN (SELECT DISTINCT cusip_id FROM candidates) c
              ON m.cusip_id = c.cusip_id
            GROUP BY m.cusip_id
        )
        SELECT
            c.cusip_id,
            c.bond_sym_id,
            CAST(c.trd_exctn_dt AS VARCHAR) AS trd_exctn_dt,
            c.n_trades,
            c.reason_deferred,
            c.no_asof_reason,
            c.asof_match_count,
            c.sym_match_count,
            c.conflict_fields,
            ms.master_n_rows,
            ms.master_first_stdt,
            ms.master_last_enddt,
            ms.master_sym_cd_values,
            ms.master_sub_prdct_type_values,
            ms.master_scrty_type_cd_values,
            ms.master_scrty_sbtp_cd_values,
            ms.master_cpn_rt_values,
            ms.master_cpn_type_cd_values,
            ms.master_mtrty_dt_values
        FROM candidates c
        LEFT JOIN master_summary ms
          ON c.cusip_id = ms.cusip_id
        ORDER BY c.reason_deferred, c.n_trades DESC, c.cusip_id,
                 c.bond_sym_id, c.trd_exctn_dt
    """


def collect_unresolved_samples(
    con: duckdb.DuckDBPyConnection, remaining_by_reason: dict[str, int]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for reason, remaining in list(remaining_by_reason.items()):
        if remaining <= 0:
            continue
        sample_rows = fetch_dicts(con, sample_query(reason, remaining))
        rows.extend(sample_rows)
        remaining_by_reason[reason] -= len(
            {
                (
                    row["cusip_id"],
                    row["bond_sym_id"],
                    row["trd_exctn_dt"],
                    row["reason_deferred"],
                )
                for row in sample_rows
            }
        )
    return rows


def linkage_waterfall_rows(totals: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned_rows = totals["cleaned_trade_rows"]["n_trade_rows"]
    rows = []
    for step in LINKAGE_WATERFALL_STEPS:
        rows.append(
            {
                "step": step,
                "n_trade_rows": totals[step]["n_trade_rows"],
                "n_keys": totals[step]["n_keys"],
                "n_unique_cusip_id": len(totals[step]["cusips"]),
                "share_of_cleaned_trade_rows": (
                    totals[step]["n_trade_rows"] / cleaned_rows if cleaned_rows else None
                ),
            }
        )
    return rows


def filter_waterfall_rows(totals: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    safe_rows = totals["safe_master_resolved_rows"]["n_trade_rows"]
    rows: list[dict[str, Any]] = []
    previous_by_order: int | None = None
    price_positive_rows: int | None = None
    for spec in filter_step_specs():
        step = spec["step"]
        n_trade_rows = totals[step]["n_trade_rows"]
        if step == "price > 0":
            price_positive_rows = n_trade_rows
        if step == "price <= 500" and price_positive_rows is not None:
            removed = price_positive_rows - n_trade_rows
        elif previous_by_order is None:
            removed = 0
        else:
            removed = previous_by_order - n_trade_rows
        rows.append(
            {
                "step": step,
                "n_trade_rows": n_trade_rows,
                "n_keys": totals[step]["n_keys"],
                "n_unique_cusip_id": len(totals[step]["cusips"]),
                "n_unique_bond_sym_id": len(totals[step]["symbols"]),
                "share_of_safe_resolved_rows": n_trade_rows / safe_rows if safe_rows else None,
                "rows_removed_from_previous_step": removed,
            }
        )
        previous_by_order = n_trade_rows
    return rows


def variant_rows(totals: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for spec in variant_specs():
        name = spec["variant"]
        rows.append(
            {
                "variant": name,
                "n_trade_rows": totals[name]["n_trade_rows"],
                "n_keys": totals[name]["n_keys"],
                "n_unique_cusip_id": len(totals[name]["cusips"]),
                "n_unique_bond_sym_id": len(totals[name]["symbols"]),
                "n_year_months": len(totals[name]["year_months"]),
                "price_nonpositive": totals[name]["price_nonpositive"],
                "price_gt_200": totals[name]["price_gt_200"],
                "price_gt_500": totals[name]["price_gt_500"],
                "price_gt_1000": totals[name]["price_gt_1000"],
            }
        )
    return rows


def code_distribution_rows(
    totals: dict[tuple[str, str, str], dict[str, int]],
    denominators: dict[str, dict[str, int]],
) -> list[dict[str, Any]]:
    rows = []
    for (universe, variable, value), counts in totals.items():
        total_rows = denominators[universe]["total_trade_rows"]
        total_keys = denominators[universe]["total_keys"]
        rows.append(
            {
                "universe": universe,
                "variable": variable,
                "value": value,
                "n_trade_rows": counts["n_trade_rows"],
                "n_keys": counts["n_keys"],
                "share_trade_rows": (
                    counts["n_trade_rows"] / total_rows if total_rows else None
                ),
                "share_keys": counts["n_keys"] / total_keys if total_keys else None,
            }
        )
    rows.sort(
        key=lambda row: (
            row["universe"],
            row["variable"],
            -int(row["n_trade_rows"]),
            row["value"],
        )
    )
    return rows


def price_outlier_rows(totals: dict[str, dict[str, int]]) -> list[dict[str, Any]]:
    rows = []
    for step, _condition in price_outlier_step_specs():
        rows.append({"filter_step": step, **totals[step]})
    return rows


def coverage_rows(totals: dict[tuple[str, str], dict[str, int]]) -> list[dict[str, Any]]:
    rows = []
    for (universe, year_month), counts in sorted(totals.items()):
        row = {"universe": universe, "year_month": year_month}
        row.update(counts)
        rows.append(row)
    return rows


def conflict_summary_rows(totals: dict[str, dict[str, int]]) -> list[dict[str, Any]]:
    return [
        {
            "conflict_field": field,
            "n_keys": totals[field]["n_keys"],
            "n_trade_rows": totals[field]["n_trade_rows"],
        }
        for field in RETURN_CRITICAL_FIELDS
    ]


def recommendation_text(
    linkage_rows: list[dict[str, Any]],
    variants: list[dict[str, Any]],
    filter_rows: list[dict[str, Any]],
) -> str:
    linkage = {row["step"]: row for row in linkage_rows}
    variant = {row["variant"]: row for row in variants}
    filters = {row["step"]: row for row in filter_rows}
    base = variant["base_corp_nonconvertible_prematurity"]
    non144a = variant["base_plus_non144a"]
    price_200 = variant["base_plus_price_0_200"]
    price_500 = variant["base_plus_price_0_500"]
    corp_rows = filters["resolved sub_prdct_type = CORP"]["n_trade_rows"]
    nonconv_rows = filters["exclude cnvrb_fl = Y"]["n_trade_rows"]

    lines = [
        "Corporate-universe audit recommendation",
        "",
        (
            "Use the conservative approved master-resolution policy only: unique "
            "as-of matches, symbol tie-break matches, and economically identical "
            "duplicates excluding grade/sym_cd."
        ),
        (
            "Recommended first daily price-candidate universe: "
            "`base_corp_nonconvertible_prematurity`."
        ),
        (
            f"That universe has {base['n_trade_rows']:,} trade rows and "
            f"{base['n_unique_cusip_id']:,} unique CUSIPs before any final price "
            "bound, 144A exclusion, or grade restriction."
        ),
        (
            f"Convertible exclusion removes {corp_rows - nonconv_rows:,} CORP trade "
            "rows at this audit stage."
        ),
        (
            f"Excluding 144A would remove {base['n_trade_rows'] - non144a['n_trade_rows']:,} "
            "base-universe trade rows; keep it as an audit flag until the final "
            "universe decision."
        ),
        (
            f"The price >0 and <=200 candidate keeps {price_200['n_trade_rows']:,} "
            f"base-universe rows; the <=500 candidate keeps "
            f"{price_500['n_trade_rows']:,}. Treat these as price-audit bounds, "
            "not approved final filters."
        ),
        (
            f"Deferred master-linkage rows remain outside the first universe: "
            f"{linkage['excluded_no_master_cusip']['n_trade_rows']:,} no-master rows, "
            f"{linkage['excluded_no_asof_match']['n_trade_rows']:,} no-as-of rows, and "
            f"{linkage['excluded_return_critical_master_conflict']['n_trade_rows']:,} "
            "return-critical-conflict rows."
        ),
        (
            "Do not apply arbitrary master tie-breaks, and do not revive optional "
            "Dick-Nielsen filters at this stage."
        ),
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    manifest = args.canonical_manifest or (
        args.cleaned_dir / "_dick_nielsen_cleaning_manifest_canonical.csv"
    )
    if not args.master_parquet.exists():
        raise FileNotFoundError(f"TRACE master file does not exist: {args.master_parquet}")
    approved_checkpoint = (
        args.linkage_resolution_dir / "master_linkage_resolution_approved_checkpoint.md"
    )
    if not approved_checkpoint.exists():
        raise FileNotFoundError(
            "Approved master-linkage checkpoint is required before this audit: "
            f"{approved_checkpoint}"
        )

    period_files = read_manifest(manifest, args.periods)
    for item in period_files:
        if not item.path.exists():
            raise FileNotFoundError(f"Cleaned period file does not exist: {item.path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    configure_duckdb(con, args)
    create_master_tables(con, args.master_parquet)

    linkage_totals: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n_trade_rows": 0, "n_keys": 0, "cusips": set(), "symbols": set()}
    )
    filter_totals: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n_trade_rows": 0, "n_keys": 0, "cusips": set(), "symbols": set()}
    )
    variant_totals: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "n_trade_rows": 0,
            "n_keys": 0,
            "cusips": set(),
            "symbols": set(),
            "year_months": set(),
            "price_nonpositive": 0,
            "price_gt_200": 0,
            "price_gt_500": 0,
            "price_gt_1000": 0,
        }
    )
    code_distribution_totals: dict[tuple[str, str, str], dict[str, int]] = defaultdict(
        lambda: {"n_trade_rows": 0, "n_keys": 0}
    )
    code_distribution_denominators: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total_trade_rows": 0, "total_keys": 0}
    )
    price_outlier_totals: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "n_price_parseable": 0,
            "n_price_nonpositive": 0,
            "n_price_gt_200": 0,
            "n_price_gt_500": 0,
            "n_price_gt_1000": 0,
        }
    )
    monthly_totals: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {
            "n_trade_rows": 0,
            "n_keys": 0,
            "n_unique_cusip_id": 0,
            "n_unique_bond_sym_id": 0,
            "n_trade_dates": 0,
            "n_cusip_months": 0,
        }
    )
    conflict_totals: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n_keys": 0, "n_trade_rows": 0}
    )
    unresolved_samples: list[dict[str, Any]] = []
    remaining_samples = {
        "no_master_cusip": args.sample_size_per_reason,
        "no_asof_match": args.sample_size_per_reason,
        "return_critical_conflict": args.sample_size_per_reason,
    }

    for item in period_files:
        print(f"Auditing corporate-universe filters for {item.period}: {item.path}", flush=True)
        create_period_tables(con, item)
        add_linkage_waterfall(con, linkage_totals)
        add_filter_waterfall(con, filter_totals)
        add_variant_rows(con, variant_totals)
        add_code_distributions(
            con, code_distribution_totals, code_distribution_denominators
        )
        add_price_outlier_steps(con, price_outlier_totals)
        add_monthly_coverage(con, monthly_totals)
        add_conflict_summary(con, conflict_totals)
        unresolved_samples.extend(collect_unresolved_samples(con, remaining_samples))

    linkage_rows = linkage_waterfall_rows(linkage_totals)
    filter_rows = filter_waterfall_rows(filter_totals)
    variants = variant_rows(variant_totals)
    code_rows = code_distribution_rows(
        code_distribution_totals, code_distribution_denominators
    )
    price_rows = price_outlier_rows(price_outlier_totals)
    coverage = coverage_rows(monthly_totals)
    conflicts = conflict_summary_rows(conflict_totals)

    write_dict_report(
        args.output_dir / "corporate_universe_linkage_waterfall.csv",
        linkage_rows,
        [
            "step",
            "n_trade_rows",
            "n_keys",
            "n_unique_cusip_id",
            "share_of_cleaned_trade_rows",
        ],
    )
    write_dict_report(
        args.output_dir / "corporate_universe_filter_waterfall.csv",
        filter_rows,
        FILTER_STEP_COLUMNS,
    )
    write_dict_report(
        args.output_dir / "corporate_universe_variants.csv",
        variants,
        VARIANT_COLUMNS,
    )
    write_dict_report(
        args.output_dir / "corporate_universe_code_distributions.csv",
        code_rows,
        [
            "universe",
            "variable",
            "value",
            "n_trade_rows",
            "n_keys",
            "share_trade_rows",
            "share_keys",
        ],
    )
    write_dict_report(
        args.output_dir / "corporate_universe_price_outliers_by_filter_step.csv",
        price_rows,
        [
            "filter_step",
            "n_price_parseable",
            "n_price_nonpositive",
            "n_price_gt_200",
            "n_price_gt_500",
            "n_price_gt_1000",
        ],
    )
    write_dict_report(
        args.output_dir / "corporate_universe_coverage_by_month.csv",
        coverage,
        [
            "universe",
            "year_month",
            "n_trade_rows",
            "n_keys",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_trade_dates",
            "n_cusip_months",
        ],
    )
    write_dict_report(
        args.output_dir / "corporate_universe_excluded_master_conflict_summary.csv",
        conflicts,
        ["conflict_field", "n_keys", "n_trade_rows"],
    )
    write_dict_report(
        args.output_dir / "corporate_universe_unresolved_samples.csv",
        unresolved_samples,
        UNRESOLVED_SAMPLE_COLUMNS,
    )

    recommendation = recommendation_text(linkage_rows, variants, filter_rows)
    recommendation_path = args.output_dir / "corporate_universe_recommendation.txt"
    recommendation_path.write_text(recommendation, encoding="utf-8")
    print(f"Wrote {recommendation_path}")

    linkage = {row["step"]: row for row in linkage_rows}
    variant = {row["variant"]: row for row in variants}
    filters = {row["step"]: row for row in filter_rows}
    base = variant["base_corp_nonconvertible_prematurity"]
    non144a = variant["base_plus_non144a"]
    price_200 = variant["base_plus_price_0_200"]
    price_500 = variant["base_plus_price_0_500"]
    coverage_base = [
        row for row in coverage if row["universe"] == "base_corp_nonconvertible_prematurity"
    ]
    min_month_rows = min((row["n_trade_rows"] for row in coverage_base), default=0)
    max_month_rows = max((row["n_trade_rows"] for row in coverage_base), default=0)
    min_month_cusips = min((row["n_unique_cusip_id"] for row in coverage_base), default=0)
    max_month_cusips = max((row["n_unique_cusip_id"] for row in coverage_base), default=0)

    print("")
    print("Phase 2 corporate-universe audit summary")
    print(
        "  safe resolved rows and share: "
        f"{linkage['safe_master_resolved_rows']['n_trade_rows']:,} "
        f"({linkage['safe_master_resolved_rows']['share_of_cleaned_trade_rows']:.4%})"
    )
    print(
        "  base universe rows and unique CUSIPs: "
        f"{base['n_trade_rows']:,} rows, {base['n_unique_cusip_id']:,} CUSIPs"
    )
    print(
        "  effect of excluding convertibles: "
        f"{filters['resolved sub_prdct_type = CORP']['n_trade_rows'] - filters['exclude cnvrb_fl = Y']['n_trade_rows']:,} rows"
    )
    print(
        "  effect of excluding 144A from base: "
        f"{base['n_trade_rows'] - non144a['n_trade_rows']:,} rows"
    )
    print(
        "  effect of price bounds from base: "
        f"0<price<=200 keeps {price_200['n_trade_rows']:,}; "
        f"0<price<=500 keeps {price_500['n_trade_rows']:,}"
    )
    print(
        "  monthly coverage range for base: "
        f"{min_month_rows:,}-{max_month_rows:,} rows/month; "
        f"{min_month_cusips:,}-{max_month_cusips:,} CUSIPs/month"
    )
    print(
        "  recommendation for first daily price-candidate universe: "
        "base_corp_nonconvertible_prematurity"
    )
    print(f"  output dir: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
