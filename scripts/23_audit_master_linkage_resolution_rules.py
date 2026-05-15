#!/usr/bin/env python3
"""Audit deterministic TRACE master-linkage resolution rules.

This script is read-only. It works on compressed cleaned trade-date keys
(`cusip_id`, `bond_sym_id`, `trd_exctn_dt`) and audits deterministic master
resolution categories. It does not create a production linked panel, construct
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

RESOLUTION_STEPS = [
    "no_master_cusip",
    "no_asof_match",
    "unique_asof_match",
    "unique_symbol_tiebreak",
    "multi_match_economically_identical_excluding_grade_sym",
    "multi_match_conflict_return_critical",
    "optional_candidate_tiebreak_audit_only",
]

SAFE_RESOLUTION_STEPS = {
    "unique_asof_match",
    "unique_symbol_tiebreak",
    "multi_match_economically_identical_excluding_grade_sym",
}

NO_ASOF_REASONS = [
    "trade_date_before_first_stdt",
    "trade_date_after_last_enddt",
    "trade_date_in_interval_gap",
    "master_interval_dates_missing",
    "other",
]

SAMPLE_COLUMNS = [
    "cusip_id",
    "bond_sym_id",
    "trd_exctn_dt",
    "n_trades",
    "n_asof_matches",
    "conflict_fields",
    "sym_cd",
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


@dataclass(frozen=True)
class PeriodFile:
    period: str
    path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit deterministic TRACE master-linkage resolution rules."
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
        "--linkage-audit-dir",
        type=Path,
        default=Path("data/audit/phase2/master_linkage"),
        help="Existing read-only linkage audit directory, used only for context checks.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/master_linkage_resolution"),
    )
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_master_linkage_resolution_duckdb"),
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


def conflict_field_concat_sql(table_alias: str = "") -> str:
    prefix = f"{table_alias}." if table_alias else ""
    parts = [
        f"CASE WHEN {prefix}conflict_{field} THEN {qstr(field)} ELSE NULL END"
        for field in RETURN_CRITICAL_FIELDS
    ]
    return f"concat_ws(' + ', {', '.join(parts)})"


def conflict_pattern_sql(table_alias: str = "") -> str:
    prefix = f"{table_alias}." if table_alias else ""
    conflict_count = " + ".join(
        [
            f"CASE WHEN {prefix}conflict_{field} THEN 1 ELSE 0 END"
            for field in RETURN_CRITICAL_FIELDS
        ]
    )
    return (
        "CASE "
        f"WHEN ({conflict_count}) = 1 "
        f"THEN {conflict_field_concat_sql(table_alias)} || ' only' "
        f"WHEN ({conflict_count}) = 2 "
        f"THEN {conflict_field_concat_sql(table_alias)} "
        f"WHEN ({conflict_count}) > 2 THEN 'multiple' "
        "ELSE 'none' END"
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
            STDT AS stdt_raw,
            ENDDT AS enddt_raw,
            try_cast(NULLIF(STDT, '') AS DATE) AS stdt,
            try_cast(NULLIF(ENDDT, '') AS DATE) AS enddt,
            (ENDDT IS NULL OR ENDDT = '') AS enddt_is_open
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
            sum(CASE WHEN enddt_raw IS NULL OR enddt_raw = '' THEN 1 ELSE 0 END)::BIGINT
                AS n_blank_enddt_rows,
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
        "unresolved_return_conflict_keys",
        "no_asof_keys",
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
            count(*)::BIGINT AS n_trades
        FROM (
            SELECT
                cusip_id,
                bond_sym_id,
                try_cast(trd_exctn_dt AS DATE) AS trd_exctn_dt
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
            tk.n_trades,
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
        CREATE TEMP TABLE unresolved_return_conflict_keys AS
        SELECT *
        FROM resolved_keys
        WHERE resolution_step = 'multi_match_conflict_return_critical'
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


def collect_resolution_rows(
    con: duckdb.DuckDBPyConnection, totals: dict[str, dict[str, Any]]
) -> None:
    rows = fetch_dicts(
        con,
        """
        SELECT
            resolution_step AS step,
            count(*)::BIGINT AS n_keys,
            sum(n_trades)::BIGINT AS n_trade_rows,
            count(DISTINCT CASE
                WHEN cusip_id IS NOT NULL AND cusip_id <> '' THEN cusip_id
            END)::BIGINT AS n_unique_cusip_id
        FROM resolved_keys
        GROUP BY resolution_step
        """
    )
    for row in rows:
        step = row["step"]
        totals[step]["n_keys"] += int(row["n_keys"] or 0)
        totals[step]["n_trade_rows"] += int(row["n_trade_rows"] or 0)
        cusip_rows = fetch_dicts(
            con,
            f"""
            SELECT DISTINCT cusip_id
            FROM resolved_keys
            WHERE resolution_step = {qstr(step)}
              AND cusip_id IS NOT NULL
              AND cusip_id <> ''
            """,
        )
        totals[step]["cusips"].update(cusip_row["cusip_id"] for cusip_row in cusip_rows)


def period_resolution_row(con: duckdb.DuckDBPyConnection, period: str) -> dict[str, Any]:
    row = fetch_one_dict(
        con,
        f"""
        SELECT
            {qstr(period)} AS period,
            count(*)::BIGINT AS n_keys,
            sum(n_trades)::BIGINT AS n_trade_rows,
            sum(CASE WHEN resolution_step = 'unique_asof_match'
                THEN n_trades ELSE 0 END)::BIGINT AS unique_asof_match_rows,
            sum(CASE WHEN resolution_step = 'unique_symbol_tiebreak'
                THEN n_trades ELSE 0 END)::BIGINT AS unique_symbol_tiebreak_rows,
            sum(CASE
                WHEN resolution_step = 'multi_match_economically_identical_excluding_grade_sym'
                THEN n_trades ELSE 0 END)::BIGINT AS economic_identical_rows,
            sum(CASE WHEN resolution_step = 'multi_match_conflict_return_critical'
                THEN n_trades ELSE 0 END)::BIGINT AS return_critical_conflict_rows,
            sum(CASE WHEN resolution_step = 'no_asof_match'
                THEN n_trades ELSE 0 END)::BIGINT AS no_asof_rows,
            sum(CASE WHEN resolution_step = 'no_master_cusip'
                THEN n_trades ELSE 0 END)::BIGINT AS no_master_rows
        FROM resolved_keys
        """
    )
    unresolved = (
        int(row["return_critical_conflict_rows"] or 0)
        + int(row["no_asof_rows"] or 0)
        + int(row["no_master_rows"] or 0)
    )
    row["unresolved_share"] = unresolved / int(row["n_trade_rows"])
    return row


def update_economic_identity_exact(
    con: duckdb.DuckDBPyConnection, totals: dict[str, int]
) -> None:
    return_conflict_expr = " OR ".join(
        [f"coalesce(conflict_{field}, false)" for field in RETURN_CRITICAL_FIELDS]
    )
    row = fetch_one_dict(
        con,
        f"""
        SELECT
            count(*)::BIGINT AS n_multimatch_keys,
            coalesce(sum(n_trades), 0)::BIGINT AS n_multimatch_trade_rows,
            sum(CASE WHEN NOT ({return_conflict_expr}) THEN 1 ELSE 0 END)::BIGINT
                AS n_keys_identical_all_return_critical_fields_excluding_grade_sym,
            sum(CASE WHEN NOT ({return_conflict_expr}) THEN n_trades ELSE 0 END)::BIGINT
                AS n_trade_rows_identical_all_return_critical_fields_excluding_grade_sym,
            sum(CASE WHEN NOT ({return_conflict_expr})
                      AND conflict_grade
                      AND NOT conflict_sym_cd
                THEN 1 ELSE 0 END)::BIGINT AS n_keys_with_only_grade_conflict,
            sum(CASE WHEN NOT ({return_conflict_expr})
                      AND conflict_grade
                      AND NOT conflict_sym_cd
                THEN n_trades ELSE 0 END)::BIGINT AS n_trade_rows_with_only_grade_conflict,
            sum(CASE WHEN NOT ({return_conflict_expr})
                      AND conflict_sym_cd
                      AND NOT conflict_grade
                THEN 1 ELSE 0 END)::BIGINT AS n_keys_with_only_sym_conflict,
            sum(CASE WHEN NOT ({return_conflict_expr})
                      AND conflict_sym_cd
                      AND NOT conflict_grade
                THEN n_trades ELSE 0 END)::BIGINT AS n_trade_rows_with_only_sym_conflict,
            sum(CASE WHEN ({return_conflict_expr}) THEN 1 ELSE 0 END)::BIGINT
                AS n_keys_with_return_critical_conflict,
            sum(CASE WHEN ({return_conflict_expr}) THEN n_trades ELSE 0 END)::BIGINT
                AS n_trade_rows_with_return_critical_conflict
        FROM multi_flags
        """
    )
    for key, value in row.items():
        totals[key] += int(value or 0)


def update_return_critical_conflict_fields(
    con: duckdb.DuckDBPyConnection, totals: dict[str, dict[str, int]]
) -> None:
    for field in RETURN_CRITICAL_FIELDS:
        row = fetch_one_dict(
            con,
            f"""
            SELECT
                count(*)::BIGINT AS n_keys,
                coalesce(sum(urck.n_trades), 0)::BIGINT AS n_trade_rows
            FROM unresolved_return_conflict_keys urck
            JOIN multi_flags mf
              ON urck.key_id = mf.key_id
            WHERE mf.conflict_{field}
            """,
        )
        totals[field]["n_keys"] += int(row["n_keys"] or 0)
        totals[field]["n_trade_rows"] += int(row["n_trade_rows"] or 0)


def update_conflict_patterns(
    con: duckdb.DuckDBPyConnection, totals: dict[str, dict[str, int]]
) -> None:
    rows = fetch_dicts(
        con,
        f"""
        SELECT
            {conflict_pattern_sql("mf")} AS conflict_pattern,
            count(*)::BIGINT AS n_keys,
            sum(urck.n_trades)::BIGINT AS n_trade_rows
        FROM unresolved_return_conflict_keys urck
        JOIN multi_flags mf
          ON urck.key_id = mf.key_id
        GROUP BY conflict_pattern
        """
    )
    for row in rows:
        pattern = row["conflict_pattern"]
        totals[pattern]["n_keys"] += int(row["n_keys"] or 0)
        totals[pattern]["n_trade_rows"] += int(row["n_trade_rows"] or 0)


def update_no_asof_reasons(
    con: duckdb.DuckDBPyConnection, totals: dict[str, dict[str, Any]]
) -> None:
    rows = fetch_dicts(
        con,
        """
        SELECT
            no_asof_reason,
            count(*)::BIGINT AS n_keys,
            sum(n_trades)::BIGINT AS n_trade_rows
        FROM no_asof_keys
        GROUP BY no_asof_reason
        """,
    )
    for row in rows:
        reason = row["no_asof_reason"]
        totals[reason]["n_keys"] += int(row["n_keys"] or 0)
        totals[reason]["n_trade_rows"] += int(row["n_trade_rows"] or 0)
        cusip_rows = fetch_dicts(
            con,
            f"""
            SELECT DISTINCT cusip_id
            FROM no_asof_keys
            WHERE no_asof_reason = {qstr(reason)}
              AND cusip_id IS NOT NULL
              AND cusip_id <> ''
            """,
        )
        totals[reason]["cusips"].update(row["cusip_id"] for row in cusip_rows)


def candidate_rule_result(con: duckdb.DuckDBPyConnection, rule_name: str) -> dict[str, Any]:
    base = fetch_one_dict(
        con,
        """
        SELECT count(*)::BIGINT AS n_keys, coalesce(sum(n_trades), 0)::BIGINT AS n_trade_rows
        FROM unresolved_return_conflict_keys
        """,
    )
    total_keys = int(base["n_keys"] or 0)
    total_rows = int(base["n_trade_rows"] or 0)

    if total_keys == 0:
        return {
            "rule_name": rule_name,
            "n_keys_resolvable": 0,
            "n_trade_rows_resolvable": 0,
            "n_keys_still_ambiguous": 0,
            "n_trade_rows_still_ambiguous": 0,
        }

    nonblank_score = """
        (CASE WHEN sub_prdct_type IS NOT NULL AND CAST(sub_prdct_type AS VARCHAR) <> '' THEN 1 ELSE 0 END
       + CASE WHEN debt_type_cd IS NOT NULL AND CAST(debt_type_cd AS VARCHAR) <> '' THEN 1 ELSE 0 END
       + CASE WHEN scrty_type_cd IS NOT NULL AND CAST(scrty_type_cd AS VARCHAR) <> '' THEN 1 ELSE 0 END
       + CASE WHEN scrty_sbtp_cd IS NOT NULL AND CAST(scrty_sbtp_cd AS VARCHAR) <> '' THEN 1 ELSE 0 END
       + CASE WHEN cpn_rt IS NOT NULL AND CAST(cpn_rt AS VARCHAR) <> '' THEN 1 ELSE 0 END
       + CASE WHEN cpn_type_cd IS NOT NULL AND CAST(cpn_type_cd AS VARCHAR) <> '' THEN 1 ELSE 0 END
       + CASE WHEN mtrty_dt IS NOT NULL AND CAST(mtrty_dt AS VARCHAR) <> '' THEN 1 ELSE 0 END)
    """
    interval_days = "date_diff('day', stdt, coalesce(enddt, DATE '9999-12-31'))"

    if rule_name == "latest_stdt":
        order_clause = "stdt DESC"
    elif rule_name == "narrowest_interval":
        order_clause = f"{interval_days} ASC"
    elif rule_name == "latest_stdt_then_narrowest_interval":
        order_clause = f"stdt DESC, {interval_days} ASC"
    elif rule_name == "prefer_nonblank_product_coupon_maturity":
        order_clause = f"{nonblank_score} DESC"
    elif rule_name == "exact_bond_sym_id_match_if_not_already_used":
        row = fetch_one_dict(
            con,
            """
            SELECT
                count(*)::BIGINT AS n_keys_resolvable,
                coalesce(sum(n_trades), 0)::BIGINT AS n_trade_rows_resolvable
            FROM unresolved_return_conflict_keys
            WHERE sym_match_count = 1
            """,
        )
        resolvable_keys = int(row["n_keys_resolvable"] or 0)
        resolvable_rows = int(row["n_trade_rows_resolvable"] or 0)
        return {
            "rule_name": rule_name,
            "n_keys_resolvable": resolvable_keys,
            "n_trade_rows_resolvable": resolvable_rows,
            "n_keys_still_ambiguous": total_keys - resolvable_keys,
            "n_trade_rows_still_ambiguous": total_rows - resolvable_rows,
        }
    elif rule_name == "combined_candidate_rule":
        order_clause = (
            "CASE WHEN am.sym_cd = am.bond_sym_id THEN 1 ELSE 0 END DESC, "
            f"stdt DESC, {interval_days} ASC, {nonblank_score} DESC"
        )
    else:
        raise ValueError(f"Unknown candidate rule: {rule_name}")

    row = fetch_one_dict(
        con,
        f"""
        WITH ranked AS (
            SELECT
                am.key_id,
                urck.n_trades,
                rank() OVER (
                    PARTITION BY am.key_id
                    ORDER BY {order_clause}
                ) AS candidate_rank
            FROM asof_matches am
            JOIN unresolved_return_conflict_keys urck
              ON am.key_id = urck.key_id
        ),
        top_counts AS (
            SELECT
                key_id,
                max(n_trades)::BIGINT AS n_trades,
                sum(CASE WHEN candidate_rank = 1 THEN 1 ELSE 0 END)::BIGINT
                    AS n_top_matches
            FROM ranked
            GROUP BY key_id
        )
        SELECT
            count(*)::BIGINT AS n_keys_resolvable,
            coalesce(sum(n_trades), 0)::BIGINT AS n_trade_rows_resolvable
        FROM top_counts
        WHERE n_top_matches = 1
        """,
    )
    resolvable_keys = int(row["n_keys_resolvable"] or 0)
    resolvable_rows = int(row["n_trade_rows_resolvable"] or 0)
    return {
        "rule_name": rule_name,
        "n_keys_resolvable": resolvable_keys,
        "n_trade_rows_resolvable": resolvable_rows,
        "n_keys_still_ambiguous": total_keys - resolvable_keys,
        "n_trade_rows_still_ambiguous": total_rows - resolvable_rows,
    }


def update_candidate_rules(
    con: duckdb.DuckDBPyConnection, totals: dict[str, dict[str, int]]
) -> None:
    for rule_name in [
        "latest_stdt",
        "narrowest_interval",
        "latest_stdt_then_narrowest_interval",
        "prefer_nonblank_product_coupon_maturity",
        "exact_bond_sym_id_match_if_not_already_used",
        "combined_candidate_rule",
    ]:
        row = candidate_rule_result(con, rule_name)
        for column in [
            "n_keys_resolvable",
            "n_trade_rows_resolvable",
            "n_keys_still_ambiguous",
            "n_trade_rows_still_ambiguous",
        ]:
            totals[rule_name][column] += int(row[column] or 0)


def collect_unresolved_sample(
    con: duckdb.DuckDBPyConnection, remaining_keys: int
) -> tuple[list[dict[str, Any]], int]:
    if remaining_keys <= 0:
        return [], 0
    con.execute("DROP TABLE IF EXISTS unresolved_sample_keys")
    con.execute(
        f"""
        CREATE TEMP TABLE unresolved_sample_keys AS
        SELECT key_id
        FROM unresolved_return_conflict_keys
        ORDER BY n_trades DESC, cusip_id, bond_sym_id, trd_exctn_dt
        LIMIT {remaining_keys}
        """
    )
    sampled_keys = int(
        fetch_one_dict(
            con, "SELECT count(*)::BIGINT AS n_keys FROM unresolved_sample_keys"
        )["n_keys"]
        or 0
    )
    rows = fetch_dicts(
        con,
        f"""
        SELECT
            urck.cusip_id,
            urck.bond_sym_id,
            CAST(urck.trd_exctn_dt AS VARCHAR) AS trd_exctn_dt,
            urck.n_trades,
            urck.asof_match_count AS n_asof_matches,
            {conflict_field_concat_sql("mf")} AS conflict_fields,
            am.sym_cd,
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
        FROM unresolved_sample_keys sample
        JOIN unresolved_return_conflict_keys urck
          ON sample.key_id = urck.key_id
        JOIN multi_flags mf
          ON urck.key_id = mf.key_id
        JOIN asof_matches am
          ON urck.key_id = am.key_id
        ORDER BY urck.n_trades DESC, urck.cusip_id, urck.bond_sym_id,
                 urck.trd_exctn_dt, am.stdt, am.enddt, am.sym_cd
        """
    )
    return rows, sampled_keys


def resolution_waterfall_rows(
    totals: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    total_rows = sum(totals[step]["n_trade_rows"] for step in RESOLUTION_STEPS[:-1])
    cumulative_resolved = 0
    rows: list[dict[str, Any]] = []
    for step in RESOLUTION_STEPS:
        n_trade_rows = totals[step]["n_trade_rows"]
        if step in SAFE_RESOLUTION_STEPS:
            cumulative_resolved += n_trade_rows
        rows.append(
            {
                "step": step,
                "n_keys": totals[step]["n_keys"],
                "n_trade_rows": n_trade_rows,
                "n_unique_cusip_id": len(totals[step]["cusips"]),
                "share_of_trade_rows": n_trade_rows / total_rows if total_rows else None,
                "cumulative_resolved_trade_rows": cumulative_resolved,
                "cumulative_unresolved_trade_rows": total_rows - cumulative_resolved,
            }
        )
    return rows


def no_asof_reason_rows(totals: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "no_asof_reason": reason,
            "n_keys": totals[reason]["n_keys"],
            "n_trade_rows": totals[reason]["n_trade_rows"],
            "n_unique_cusip_id": len(totals[reason]["cusips"]),
        }
        for reason in NO_ASOF_REASONS
    ]


def recommendation_text(
    waterfall: list[dict[str, Any]],
    exact: dict[str, int],
    candidate_rows: list[dict[str, Any]],
) -> str:
    wf = {row["step"]: row for row in waterfall}
    safe_rows = (
        wf["unique_asof_match"]["n_trade_rows"]
        + wf["unique_symbol_tiebreak"]["n_trade_rows"]
        + wf["multi_match_economically_identical_excluding_grade_sym"]["n_trade_rows"]
    )
    safe_keys = (
        wf["unique_asof_match"]["n_keys"]
        + wf["unique_symbol_tiebreak"]["n_keys"]
        + wf["multi_match_economically_identical_excluding_grade_sym"]["n_keys"]
    )
    unresolved_rows = wf["multi_match_conflict_return_critical"]["n_trade_rows"]
    unresolved_keys = wf["multi_match_conflict_return_critical"]["n_keys"]
    total_rows = sum(row["n_trade_rows"] for row in waterfall[:-1])
    identity_rows = exact[
        "n_trade_rows_identical_all_return_critical_fields_excluding_grade_sym"
    ]
    identity_keys = exact[
        "n_keys_identical_all_return_critical_fields_excluding_grade_sym"
    ]
    multi_rows = exact["n_multimatch_trade_rows"]
    multi_keys = exact["n_multimatch_keys"]
    combined = next(
        row for row in candidate_rows if row["rule_name"] == "combined_candidate_rule"
    )

    lines = [
        "Master-linkage resolution recommendation",
        "",
        (
            f"Safely resolved without arbitrary tie-breaks: {safe_rows:,} trade rows "
            f"and {safe_keys:,} compressed keys "
            f"({safe_rows / total_rows:.4%} of audited trade rows)."
        ),
        (
            f"Unresolved because of return-critical master conflicts: "
            f"{unresolved_rows:,} trade rows and {unresolved_keys:,} keys."
        ),
        (
            "Ignoring grade and sym_cd is enough for "
            f"{identity_rows:,} of {multi_rows:,} multi-match trade rows "
            f"and {identity_keys:,} of {multi_keys:,} multi-match keys."
        ),
        (
            "Candidate deterministic tie-breaks are audit-only at this stage. "
            f"The combined candidate rule would make {combined['n_trade_rows_resolvable']:,} "
            f"currently conflicted trade rows look uniquely selectable, but this relies on "
            "ordering preferences rather than economic equivalence."
        ),
        (
            "Recommended next step: review the unresolved conflict samples and candidate "
            "tie-break audit before approving any production linkage rule. If approved, "
            "the first production linkage should still write a narrow key-to-master-row "
            "crosswalk with validation reports, not a return panel."
        ),
    ]
    return "\n".join(lines) + "\n"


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

    resolution_totals: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n_keys": 0, "n_trade_rows": 0, "cusips": set()}
    )
    for step in RESOLUTION_STEPS:
        _ = resolution_totals[step]

    period_rows: list[dict[str, Any]] = []
    exact_totals: dict[str, int] = defaultdict(int)
    field_conflict_totals: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n_keys": 0, "n_trade_rows": 0}
    )
    pattern_totals: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n_keys": 0, "n_trade_rows": 0}
    )
    no_asof_totals: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n_keys": 0, "n_trade_rows": 0, "cusips": set()}
    )
    candidate_totals: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "n_keys_resolvable": 0,
            "n_trade_rows_resolvable": 0,
            "n_keys_still_ambiguous": 0,
            "n_trade_rows_still_ambiguous": 0,
        }
    )
    sample_rows: list[dict[str, Any]] = []
    sampled_keys = 0

    for item in period_files:
        print(f"Auditing resolution rules for {item.period}: {item.path}", flush=True)
        create_period_tables(con, item)
        collect_resolution_rows(con, resolution_totals)
        period_rows.append(period_resolution_row(con, item.period))
        update_economic_identity_exact(con, exact_totals)
        update_return_critical_conflict_fields(con, field_conflict_totals)
        update_conflict_patterns(con, pattern_totals)
        update_no_asof_reasons(con, no_asof_totals)
        update_candidate_rules(con, candidate_totals)

        remaining_keys = args.sample_size - sampled_keys
        rows, new_keys = collect_unresolved_sample(con, remaining_keys)
        sample_rows.extend(rows)
        sampled_keys += new_keys

    # The optional candidate step is audit-only. Report the base unresolved
    # conflict population in the waterfall, but do not count it as resolved.
    conflict_base = resolution_totals["multi_match_conflict_return_critical"]
    optional_step = resolution_totals["optional_candidate_tiebreak_audit_only"]
    optional_step["n_keys"] = conflict_base["n_keys"]
    optional_step["n_trade_rows"] = conflict_base["n_trade_rows"]
    optional_step["cusips"] = set(conflict_base["cusips"])

    waterfall = resolution_waterfall_rows(resolution_totals)
    exact_rows = [dict(exact_totals)]
    conflict_field_rows = [
        {
            "conflict_field": field,
            "n_keys": field_conflict_totals[field]["n_keys"],
            "n_trade_rows": field_conflict_totals[field]["n_trade_rows"],
        }
        for field in RETURN_CRITICAL_FIELDS
    ]
    pattern_rows = [
        {
            "conflict_pattern": pattern,
            "n_keys": counts["n_keys"],
            "n_trade_rows": counts["n_trade_rows"],
        }
        for pattern, counts in sorted(
            pattern_totals.items(), key=lambda item: item[1]["n_trade_rows"], reverse=True
        )
        if pattern != "none"
    ]
    no_asof_rows = no_asof_reason_rows(no_asof_totals)
    candidate_rows = [
        {"rule_name": rule_name, **counts}
        for rule_name, counts in candidate_totals.items()
    ]
    candidate_rows.sort(key=lambda row: row["rule_name"])

    write_dict_report(
        args.output_dir / "master_linkage_resolution_waterfall.csv",
        waterfall,
        [
            "step",
            "n_keys",
            "n_trade_rows",
            "n_unique_cusip_id",
            "share_of_trade_rows",
            "cumulative_resolved_trade_rows",
            "cumulative_unresolved_trade_rows",
        ],
    )
    write_dict_report(
        args.output_dir / "master_linkage_resolution_by_period.csv",
        period_rows,
        [
            "period",
            "n_keys",
            "n_trade_rows",
            "unique_asof_match_rows",
            "unique_symbol_tiebreak_rows",
            "economic_identical_rows",
            "return_critical_conflict_rows",
            "no_asof_rows",
            "no_master_rows",
            "unresolved_share",
        ],
    )
    write_dict_report(
        args.output_dir / "master_linkage_economic_identity_exact.csv",
        exact_rows,
        [
            "n_multimatch_keys",
            "n_multimatch_trade_rows",
            "n_keys_identical_all_return_critical_fields_excluding_grade_sym",
            "n_trade_rows_identical_all_return_critical_fields_excluding_grade_sym",
            "n_keys_with_only_grade_conflict",
            "n_trade_rows_with_only_grade_conflict",
            "n_keys_with_only_sym_conflict",
            "n_trade_rows_with_only_sym_conflict",
            "n_keys_with_return_critical_conflict",
            "n_trade_rows_with_return_critical_conflict",
        ],
    )
    write_dict_report(
        args.output_dir / "master_linkage_return_critical_conflict_fields.csv",
        conflict_field_rows,
        ["conflict_field", "n_keys", "n_trade_rows"],
    )
    write_dict_report(
        args.output_dir / "master_linkage_conflict_pattern_summary.csv",
        pattern_rows,
        ["conflict_pattern", "n_keys", "n_trade_rows"],
    )
    write_dict_report(
        args.output_dir / "master_linkage_no_asof_reason_summary.csv",
        no_asof_rows,
        ["no_asof_reason", "n_keys", "n_trade_rows", "n_unique_cusip_id"],
    )
    write_dict_report(
        args.output_dir / "master_linkage_candidate_tiebreak_audit.csv",
        candidate_rows,
        [
            "rule_name",
            "n_keys_resolvable",
            "n_trade_rows_resolvable",
            "n_keys_still_ambiguous",
            "n_trade_rows_still_ambiguous",
        ],
    )
    write_dict_report(
        args.output_dir / "master_linkage_unresolved_sample.csv",
        sample_rows,
        SAMPLE_COLUMNS,
    )

    recommendation = recommendation_text(waterfall, exact_rows[0], candidate_rows)
    recommendation_path = args.output_dir / "master_linkage_resolution_recommendation.txt"
    recommendation_path.write_text(recommendation, encoding="utf-8")
    print(f"Wrote {recommendation_path}")

    wf = {row["step"]: row for row in waterfall}
    print("")
    print("Phase 2 master-linkage resolution-rule audit summary")
    print(
        "  total keys and trade rows audited: "
        f"{wf['no_master_cusip']['n_keys'] + wf['no_asof_match']['n_keys'] + wf['unique_asof_match']['n_keys'] + wf['unique_symbol_tiebreak']['n_keys'] + wf['multi_match_economically_identical_excluding_grade_sym']['n_keys'] + wf['multi_match_conflict_return_critical']['n_keys']:,} keys, "
        f"{sum(row['n_trade_rows'] for row in waterfall[:-1]):,} rows"
    )
    print(
        "  rows resolved by unique as-of match: "
        f"{wf['unique_asof_match']['n_trade_rows']:,}"
    )
    print(
        "  rows resolved by symbol tie-break: "
        f"{wf['unique_symbol_tiebreak']['n_trade_rows']:,}"
    )
    print(
        "  rows resolved by economic identity excluding grade/sym: "
        f"{wf['multi_match_economically_identical_excluding_grade_sym']['n_trade_rows']:,}"
    )
    print(
        "  rows unresolved due to return-critical conflicts: "
        f"{wf['multi_match_conflict_return_critical']['n_trade_rows']:,}"
    )
    print(f"  rows with no as-of match: {wf['no_asof_match']['n_trade_rows']:,}")
    print(f"  rows with no master CUSIP: {wf['no_master_cusip']['n_trade_rows']:,}")
    print(f"  output dir: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
