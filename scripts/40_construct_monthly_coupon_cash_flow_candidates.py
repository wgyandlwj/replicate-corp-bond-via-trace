#!/usr/bin/env python3
"""Construct pilot monthly TRACE coupon cash-flow candidates.

This script adds first-pass coupon cash-flow candidate fields to the validated
price-only return candidate layer. It does not construct total returns, excess
returns, risk-free adjustments, price caps, row filters, or a final endpoint
rule.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


PILOT_MONTHS = ["2002-08", "2007-02", "2009-01", "2013-02", "2020-04"]
RULE_ORDER_SQL = (
    "CASE rule_id "
    "WHEN 'last_w5' THEN 1 "
    "WHEN 'median_w5' THEN 2 "
    "WHEN 'vwap_w5' THEN 3 "
    "WHEN 'median_w10' THEN 4 "
    "ELSE 99 END"
)
FORBIDDEN_COLUMNS = [
    "total_return",
    "excess_return",
    "risk_free_return",
]


@dataclass(frozen=True)
class MonthTarget:
    year: int
    month: int

    @property
    def year_month(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Construct pilot monthly TRACE coupon cash-flow candidates."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("data/derived/monthly_returns/trace/price_return_candidates"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/derived/monthly_returns/trace/coupon_cash_flow_candidates"),
    )
    parser.add_argument(
        "--mapping",
        type=Path,
        default=Path("references/trace_coupon_type_mapping_finra_ca_v5_0.csv"),
    )
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=Path("data/audit/phase2/coupon_cash_flow_candidates"),
    )
    parser.add_argument(
        "--target-month",
        action="append",
        default=None,
        help=(
            "Target current month in YYYY-MM form. May be supplied multiple "
            "times. Defaults to the approved coupon cash-flow pilot months."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_coupon_cash_flow_candidates_duckdb"),
    )
    parser.add_argument("--outlier-sample-size", type=int, default=500)
    return parser.parse_args()


def qstr(value: str | Path) -> str:
    text = str(value)
    return "'" + text.replace("'", "''") + "'"


def parse_target_month(text: str) -> MonthTarget:
    parts = text.split("-")
    if len(parts) != 2:
        raise ValueError(f"Invalid target month {text!r}; expected YYYY-MM")
    year = int(parts[0])
    month = int(parts[1])
    if month < 1 or month > 12:
        raise ValueError(f"Invalid target month {text!r}; month must be 1-12")
    return MonthTarget(year, month)


def target_months(args: argparse.Namespace) -> list[MonthTarget]:
    month_texts = args.target_month or PILOT_MONTHS
    targets = [parse_target_month(text) for text in month_texts]
    deduped = {(target.year, target.month): target for target in targets}
    return [deduped[key] for key in sorted(deduped)]


def input_path(input_root: Path, target: MonthTarget) -> Path:
    return (
        input_root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"trace_monthly_price_return_candidates_{target.year:04d}_{target.month:02d}.parquet"
    )


def output_path(output_root: Path, target: MonthTarget) -> Path:
    return (
        output_root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"trace_monthly_coupon_cash_flow_candidates_{target.year:04d}_{target.month:02d}.parquet"
    )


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
    return value


def write_dict_report(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: csv_value(row.get(column, "")) for column in columns})
    print(f"Wrote {path}")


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


def parquet_source(paths: list[Path]) -> str:
    if not paths:
        raise ValueError("No coupon cash-flow candidate parquet paths supplied")
    return "read_parquet([" + ", ".join(qstr(path) for path in paths) + "])"


def create_mapping_table(con: duckdb.DuckDBPyConnection, mapping_path: Path) -> None:
    con.execute("DROP TABLE IF EXISTS coupon_mapping")
    con.execute(
        f"""
        CREATE TEMP TABLE coupon_mapping AS
        SELECT
            upper(trim(coalesce(cpn_type_cd, ''))) AS cpn_type_cd,
            coupon_type_description,
            broad_coupon_family,
            recommended_cashflow_category,
            first_pass_cashflow_treatment,
            source
        FROM read_csv_auto({qstr(mapping_path)}, all_varchar = true)
        """
    )


def create_coupon_candidates(
    con: duckdb.DuckDBPyConnection,
    target: MonthTarget,
    price_return_path: Path,
) -> dict[str, Any]:
    con.execute("DROP TABLE IF EXISTS input_returns")
    con.execute("DROP TABLE IF EXISTS coupon_candidates")
    con.execute(
        f"""
        CREATE TEMP TABLE input_returns AS
        SELECT *
        FROM read_parquet({qstr(price_return_path)})
        WHERE year_month = {qstr(target.year_month)}
        """
    )
    con.execute(
        """
        CREATE TEMP TABLE coupon_candidates AS
        WITH base AS (
            SELECT
                *,
                try_cast(nullif(trim(begin_cpn_rt), '') AS DOUBLE)
                    AS begin_cpn_rt_num,
                try_cast(nullif(trim(end_cpn_rt), '') AS DOUBLE)
                    AS end_cpn_rt_num,
                upper(trim(coalesce(begin_cpn_type_cd, ''))) AS begin_cpn_type_norm,
                upper(trim(coalesce(end_cpn_type_cd, ''))) AS end_cpn_type_norm
            FROM input_returns
        ),
        mapped AS (
            SELECT
                b.*,
                bm.coupon_type_description AS begin_coupon_type_description,
                em.coupon_type_description AS end_coupon_type_description,
                bm.recommended_cashflow_category AS begin_recommended_category,
                em.recommended_cashflow_category AS end_recommended_category,
                bm.first_pass_cashflow_treatment AS begin_first_pass_treatment,
                em.first_pass_cashflow_treatment AS end_first_pass_treatment,
                bm.cpn_type_cd IS NOT NULL AS begin_coupon_type_mapped,
                em.cpn_type_cd IS NOT NULL AS end_coupon_type_mapped
            FROM base b
            LEFT JOIN coupon_mapping bm
              ON bm.cpn_type_cd = b.begin_cpn_type_norm
            LEFT JOIN coupon_mapping em
              ON em.cpn_type_cd = b.end_cpn_type_norm
        ),
        flags AS (
            SELECT
                *,
                begin_cpn_type_norm IS NOT DISTINCT FROM end_cpn_type_norm
                    AS coupon_type_stable_flag,
                (
                    begin_cpn_rt_num IS NOT NULL
                    AND end_cpn_rt_num IS NOT NULL
                    AND abs(begin_cpn_rt_num - end_cpn_rt_num) <= 1e-10
                ) AS coupon_rate_stable_flag,
                (
                    begin_cpn_rt_num IS NOT NULL
                    AND end_cpn_rt_num IS NOT NULL
                    AND begin_cpn_rt_num >= 0
                    AND end_cpn_rt_num >= 0
                    AND begin_cpn_rt_num <= 20
                    AND end_cpn_rt_num <= 20
                ) AS coupon_rate_reasonable_flag,
                (
                    begin_cpn_rt_num < 0
                    OR end_cpn_rt_num < 0
                    OR begin_cpn_rt_num > 20
                    OR end_cpn_rt_num > 20
                ) AS suspicious_coupon_rate_flag,
                (
                    begin_cpn_type_norm <> ''
                    AND end_cpn_type_norm <> ''
                    AND begin_coupon_type_mapped
                    AND end_coupon_type_mapped
                    AND begin_cpn_type_norm IS DISTINCT FROM end_cpn_type_norm
                ) AS changed_coupon_type_flag,
                (
                    begin_cpn_rt_num IS NOT NULL
                    AND end_cpn_rt_num IS NOT NULL
                    AND abs(begin_cpn_rt_num - end_cpn_rt_num) > 1e-10
                ) AS changed_coupon_rate_flag,
                (
                    begin_cpn_type_norm = ''
                    OR end_cpn_type_norm = ''
                    OR NOT begin_coupon_type_mapped
                    OR NOT end_coupon_type_mapped
                    OR (
                        begin_cpn_type_norm <> 'FXZC'
                        AND (
                            begin_cpn_rt_num IS NULL
                            OR end_cpn_rt_num IS NULL
                        )
                    )
                    OR NOT coalesce(pair_return_ready_flag, false)
                ) AS missing_or_unknown_coupon_type_flag,
                (
                    begin_cpn_type_norm = 'FXZC'
                    AND end_cpn_type_norm = 'FXZC'
                    AND (
                        coalesce(abs(begin_cpn_rt_num), 0) > 1e-10
                        OR coalesce(abs(end_cpn_rt_num), 0) > 1e-10
                    )
                ) AS zero_coupon_nonzero_rate_flag,
                (
                    coalesce(either_endpoint_price_flagged_lt_1, false)
                    OR coalesce(either_endpoint_price_flagged_lt_10, false)
                    OR coalesce(either_endpoint_price_flagged_gt_200, false)
                    OR coalesce(either_endpoint_price_flagged_gt_500, false)
                    OR coalesce(either_endpoint_price_flagged_gt_1000, false)
                ) AS endpoint_price_flagged
            FROM mapped
        ),
        categorized AS (
            SELECT
                *,
                CASE
                    WHEN begin_cpn_type_norm = 'FXZC'
                     AND end_cpn_type_norm = 'FXZC'
                        THEN 'stable_fxzc_zero_coupon'
                    WHEN suspicious_coupon_rate_flag
                        THEN 'suspicious_coupon_rate'
                    WHEN changed_coupon_type_flag
                        THEN 'changed_coupon_type'
                    WHEN missing_or_unknown_coupon_type_flag
                        THEN 'missing_or_unknown_coupon_type'
                    WHEN changed_coupon_rate_flag
                        THEN 'changed_coupon_rate'
                    WHEN begin_cpn_type_norm = 'FXPV'
                     AND end_cpn_type_norm = 'FXPV'
                     AND coupon_rate_stable_flag
                     AND coupon_rate_reasonable_flag
                        THEN 'stable_fxpv_plain_fixed'
                    WHEN begin_recommended_category = 'fixed_special_defer'
                     AND end_recommended_category = 'fixed_special_defer'
                        THEN 'fixed_special_defer'
                    WHEN begin_recommended_category = 'floating_or_variable_defer'
                     AND end_recommended_category = 'floating_or_variable_defer'
                        THEN 'floating_or_variable_defer'
                    WHEN begin_recommended_category = 'strip_or_other_defer'
                     AND end_recommended_category = 'strip_or_other_defer'
                        THEN 'strip_or_other_defer'
                    ELSE 'other_defer'
                END AS coupon_feasibility_category
            FROM flags
        )
        SELECT
            *,
            CASE
                WHEN coupon_feasibility_category = 'stable_fxpv_plain_fixed'
                    THEN begin_cpn_rt_num / 12.0
                WHEN coupon_feasibility_category = 'stable_fxzc_zero_coupon'
                    THEN 0.0
                ELSE NULL
            END AS coupon_cash_flow_candidate,
            coupon_feasibility_category IN (
                'stable_fxpv_plain_fixed',
                'stable_fxzc_zero_coupon'
            ) AS coupon_cash_flow_available_flag,
            CASE
                WHEN coupon_feasibility_category = 'stable_fxpv_plain_fixed'
                    THEN 'monthly_accrual_cpn_rt_over_12'
                WHEN coupon_feasibility_category = 'stable_fxzc_zero_coupon'
                    THEN 'zero_coupon_zero_cashflow'
                ELSE 'deferred_no_cashflow'
            END AS coupon_cash_flow_method,
            CASE
                WHEN coupon_feasibility_category = 'stable_fxpv_plain_fixed'
                    THEN begin_cpn_rt_num
                WHEN coupon_feasibility_category = 'stable_fxzc_zero_coupon'
                    THEN coalesce(begin_cpn_rt_num, end_cpn_rt_num)
                ELSE NULL
            END AS coupon_rate_used,
            coupon_feasibility_category IN (
                'stable_fxpv_plain_fixed',
                'stable_fxzc_zero_coupon'
            ) AS coupon_cash_flow_approximation_flag,
            coupon_feasibility_category NOT IN (
                'stable_fxpv_plain_fixed',
                'stable_fxzc_zero_coupon'
            ) AS coupon_cash_flow_deferred_flag,
            CASE
                WHEN coupon_feasibility_category IN (
                    'stable_fxpv_plain_fixed',
                    'stable_fxzc_zero_coupon'
                ) THEN ''
                ELSE coupon_feasibility_category
            END AS coupon_cash_flow_deferred_reason
        FROM categorized
        """
    )
    return fetch_one_dict(
        con,
        "SELECT count(*)::BIGINT AS input_price_return_rows FROM input_returns",
    )


def output_columns(con: duckdb.DuckDBPyConnection, table: str = "coupon_candidates") -> list[str]:
    return [row[1] for row in con.execute(f"PRAGMA table_info({table})").fetchall()]


def validate_month(
    con: duckdb.DuckDBPyConnection,
    target: MonthTarget,
    input_rows: int,
    out_path: Path,
) -> dict[str, Any]:
    columns = output_columns(con)
    validation = fetch_one_dict(
        con,
        f"""
        WITH duplicate_keys AS (
            SELECT cusip_id, bond_sym_id, year_month, rule_id
            FROM coupon_candidates
            GROUP BY cusip_id, bond_sym_id, year_month, rule_id
            HAVING count(*) > 1
        ),
        price_changes AS (
            SELECT
                c.cusip_id,
                c.bond_sym_id,
                c.year_month,
                c.rule_id
            FROM coupon_candidates c
            JOIN input_returns i
              ON i.cusip_id = c.cusip_id
             AND i.bond_sym_id = c.bond_sym_id
             AND i.year_month = c.year_month
             AND i.rule_id = c.rule_id
            WHERE c.price_return IS DISTINCT FROM i.price_return
        )
        SELECT
            {qstr(target.year_month)} AS year_month,
            {qstr(str(out_path))} AS output_path,
            {input_rows}::BIGINT AS input_price_return_rows,
            count(*)::BIGINT AS output_coupon_cash_flow_rows,
            {input_rows}::BIGINT = count(*)::BIGINT AS row_count_match,
            (SELECT count(*)::BIGINT FROM duplicate_keys) AS duplicate_keys,
            (SELECT count(*)::BIGINT FROM price_changes)
                AS price_return_changed_count
        FROM coupon_candidates
        """
    )
    validation["accidental_total_return_column_present"] = "total_return" in columns
    validation["accidental_excess_return_column_present"] = "excess_return" in columns
    validation["accidental_risk_free_return_column_present"] = "risk_free_return" in columns

    problems = {
        "row_count_match": not bool(validation["row_count_match"]),
        "duplicate_keys": to_int(validation["duplicate_keys"]) > 0,
        "price_return_changed_count": to_int(validation["price_return_changed_count"]) > 0,
        "total_return_present": validation["accidental_total_return_column_present"],
        "excess_return_present": validation["accidental_excess_return_column_present"],
        "risk_free_return_present": validation["accidental_risk_free_return_column_present"],
    }
    if any(problems.values()):
        raise ValueError(
            f"Coupon cash-flow candidate validation failed for {target.year_month}: {problems}"
        )
    return validation


def write_month_output(con: duckdb.DuckDBPyConnection, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"""
        COPY (
            SELECT *
            FROM coupon_candidates
            ORDER BY year_month, {RULE_ORDER_SQL}, cusip_id, bond_sym_id
        )
        TO {qstr(out_path)}
        (FORMAT PARQUET)
        """
    )


def create_all_coupon_candidates(con: duckdb.DuckDBPyConnection, paths: list[Path]) -> None:
    con.execute("DROP TABLE IF EXISTS all_coupon_candidates")
    con.execute(
        f"""
        CREATE TEMP TABLE all_coupon_candidates AS
        SELECT *
        FROM {parquet_source(paths)}
        """
    )


def summary_rows(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            year_month,
            rule_id,
            count(*)::BIGINT AS n_rows,
            sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_pair_return_ready_rows,
            sum(CASE WHEN coalesce(coupon_cash_flow_available_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_coupon_cash_flow_available,
            sum(CASE WHEN coalesce(coupon_cash_flow_deferred_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_coupon_cash_flow_deferred,
            sum(CASE WHEN coupon_feasibility_category = 'stable_fxpv_plain_fixed'
                THEN 1 ELSE 0 END)::BIGINT AS n_stable_fxpv_plain_fixed,
            sum(CASE WHEN coupon_feasibility_category = 'stable_fxzc_zero_coupon'
                THEN 1 ELSE 0 END)::BIGINT AS n_stable_fxzc_zero_coupon,
            sum(CASE WHEN coupon_feasibility_category = 'fixed_special_defer'
                THEN 1 ELSE 0 END)::BIGINT AS n_fixed_special_defer,
            sum(CASE WHEN coupon_feasibility_category = 'floating_or_variable_defer'
                THEN 1 ELSE 0 END)::BIGINT AS n_floating_or_variable_defer,
            sum(CASE WHEN coupon_feasibility_category = 'strip_or_other_defer'
                THEN 1 ELSE 0 END)::BIGINT AS n_strip_or_other_defer,
            sum(CASE WHEN coupon_feasibility_category = 'missing_or_unknown_coupon_type'
                THEN 1 ELSE 0 END)::BIGINT AS n_missing_or_unknown_coupon_type,
            sum(CASE WHEN coupon_feasibility_category = 'changed_coupon_type'
                THEN 1 ELSE 0 END)::BIGINT AS n_changed_coupon_type,
            sum(CASE WHEN coupon_feasibility_category = 'changed_coupon_rate'
                THEN 1 ELSE 0 END)::BIGINT AS n_changed_coupon_rate,
            sum(CASE WHEN coupon_feasibility_category = 'suspicious_coupon_rate'
                THEN 1 ELSE 0 END)::BIGINT AS n_suspicious_coupon_rate,
            sum(CASE WHEN coalesce(zero_coupon_nonzero_rate_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_zero_coupon_nonzero_rate_flag
        FROM all_coupon_candidates
        GROUP BY year_month, rule_id
        ORDER BY year_month, {RULE_ORDER_SQL}
        """
    )


def distribution_rows(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            year_month,
            rule_id,
            count(coupon_cash_flow_candidate)::BIGINT AS n,
            min(coupon_cash_flow_candidate) AS min,
            quantile_cont(coupon_cash_flow_candidate, 0.01) AS p01,
            quantile_cont(coupon_cash_flow_candidate, 0.05) AS p05,
            quantile_cont(coupon_cash_flow_candidate, 0.50) AS median,
            quantile_cont(coupon_cash_flow_candidate, 0.95) AS p95,
            quantile_cont(coupon_cash_flow_candidate, 0.99) AS p99,
            max(coupon_cash_flow_candidate) AS max
        FROM all_coupon_candidates
        WHERE coupon_cash_flow_candidate IS NOT NULL
        GROUP BY year_month, rule_id
        ORDER BY year_month, {RULE_ORDER_SQL}
        """
    )


def deferred_reason_rows(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            year_month,
            rule_id,
            coupon_cash_flow_deferred_reason,
            count(*)::BIGINT AS n_rows
        FROM all_coupon_candidates
        WHERE coalesce(coupon_cash_flow_deferred_flag, false)
        GROUP BY year_month, rule_id, coupon_cash_flow_deferred_reason
        ORDER BY year_month, {RULE_ORDER_SQL}, n_rows DESC, coupon_cash_flow_deferred_reason
        """
    )


def extreme_interaction_rows(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            year_month,
            rule_id,
            coupon_feasibility_category,
            count(*)::BIGINT AS n_rows,
            sum(CASE WHEN abs(price_return) > 0.50
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_price_return_gt_50pct,
            sum(CASE WHEN abs(price_return) > 1.00
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_price_return_gt_100pct,
            sum(CASE WHEN endpoint_price_flagged
                THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged,
            sum(CASE WHEN coalesce(normal_10_200_abs_return_gt_50pct, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_normal_10_200_abs_price_return_gt_50pct
        FROM all_coupon_candidates
        GROUP BY year_month, rule_id, coupon_feasibility_category
        ORDER BY year_month, {RULE_ORDER_SQL}, coupon_feasibility_category
        """
    )


def outlier_sample_rows(
    con: duckdb.DuckDBPyConnection, sample_size: int
) -> list[dict[str, Any]]:
    if sample_size <= 0:
        return []
    return fetch_dicts(
        con,
        f"""
        WITH candidates AS (
            SELECT
                *,
                (
                    CASE WHEN coupon_feasibility_category = 'suspicious_coupon_rate'
                        THEN 'suspicious_coupon_rate;' ELSE '' END
                    || CASE WHEN coalesce(zero_coupon_nonzero_rate_flag, false)
                        THEN 'zero_coupon_nonzero_rate;' ELSE '' END
                    || CASE WHEN coupon_feasibility_category = 'changed_coupon_type'
                        THEN 'changed_coupon_type;' ELSE '' END
                    || CASE WHEN coupon_feasibility_category = 'changed_coupon_rate'
                        THEN 'changed_coupon_rate;' ELSE '' END
                    || CASE WHEN coupon_feasibility_category = 'missing_or_unknown_coupon_type'
                        THEN 'missing_or_unknown_coupon_type;' ELSE '' END
                    || CASE WHEN coupon_cash_flow_candidate > 1.5
                        THEN 'high_coupon_cash_flow_candidate;' ELSE '' END
                ) AS sample_reason
            FROM all_coupon_candidates
        )
        SELECT
            sample_reason,
            cusip_id,
            bond_sym_id,
            year_month,
            rule_id,
            begin_cpn_rt,
            end_cpn_rt,
            begin_cpn_type_cd,
            end_cpn_type_cd,
            coupon_feasibility_category,
            coupon_cash_flow_candidate,
            price_return,
            pair_return_ready_flag
        FROM candidates
        WHERE sample_reason <> ''
        ORDER BY year_month, {RULE_ORDER_SQL}, sample_reason, cusip_id, bond_sym_id
        LIMIT {sample_size}
        """
    )


def validation_rows_from_outputs(
    con: duckdb.DuckDBPyConnection,
    input_counts: dict[str, int],
) -> list[dict[str, Any]]:
    columns = output_columns(con, "all_coupon_candidates")
    return_rows = fetch_dicts(
        con,
        """
        WITH duplicate_keys AS (
            SELECT year_month, cusip_id, bond_sym_id, rule_id
            FROM all_coupon_candidates
            GROUP BY year_month, cusip_id, bond_sym_id, rule_id
            HAVING count(*) > 1
        ),
        duplicate_counts AS (
            SELECT year_month, count(*)::BIGINT AS duplicate_keys
            FROM duplicate_keys
            GROUP BY year_month
        )
        SELECT
            c.year_month,
            count(*)::BIGINT AS output_coupon_cash_flow_rows,
            coalesce(max(d.duplicate_keys), 0)::BIGINT AS duplicate_keys,
            0::BIGINT AS price_return_changed_count
        FROM all_coupon_candidates c
        LEFT JOIN duplicate_counts d
          ON d.year_month = c.year_month
        GROUP BY c.year_month
        ORDER BY c.year_month
        """
    )
    rows: list[dict[str, Any]] = []
    for row in return_rows:
        year_month = row["year_month"]
        input_rows = input_counts.get(year_month, 0)
        new_row = dict(row)
        new_row["input_price_return_rows"] = input_rows
        new_row["row_count_match"] = input_rows == to_int(row["output_coupon_cash_flow_rows"])
        new_row["accidental_total_return_column_present"] = "total_return" in columns
        new_row["accidental_excess_return_column_present"] = "excess_return" in columns
        new_row["accidental_risk_free_return_column_present"] = "risk_free_return" in columns
        rows.append(new_row)
    return rows


def print_summary(
    summary: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    output_paths: list[Path],
) -> None:
    print("")
    print("Monthly coupon cash-flow candidate pilot")
    print("  rows by month and rule:")
    for row in summary:
        print(
            "    "
            f"{row['year_month']} / {row['rule_id']}: "
            f"{to_int(row['n_rows']):,} rows, "
            f"available={to_int(row['n_coupon_cash_flow_available']):,}, "
            f"deferred={to_int(row['n_coupon_cash_flow_deferred']):,}, "
            f"FXPV={to_int(row['n_stable_fxpv_plain_fixed']):,}, "
            f"FXZC={to_int(row['n_stable_fxzc_zero_coupon']):,}"
        )
    print("  validation:")
    for row in validation:
        print(
            "    "
            f"{row['year_month']}: "
            f"input={to_int(row['input_price_return_rows']):,}, "
            f"output={to_int(row['output_coupon_cash_flow_rows']):,}, "
            f"row match={row['row_count_match']}, "
            f"duplicates={to_int(row['duplicate_keys'])}, "
            f"price_return_changed={to_int(row['price_return_changed_count'])}"
        )
    print("  output paths:")
    for path in output_paths:
        print(f"    {path}")


def main() -> int:
    args = parse_args()
    if not args.mapping.exists():
        raise FileNotFoundError(f"Coupon mapping file not found: {args.mapping}")
    targets = target_months(args)
    con = duckdb.connect()
    configure_duckdb(con, args)
    create_mapping_table(con, args.mapping)

    output_paths: list[Path] = []
    input_counts: dict[str, int] = {}
    for target in targets:
        in_path = input_path(args.input_root, target)
        if not in_path.exists():
            raise FileNotFoundError(f"Price-return candidate file missing: {in_path}")
        out_path = output_path(args.output_root, target)
        if out_path.exists() and not args.overwrite:
            print(f"Skipping existing output without --overwrite: {out_path}")
            output_paths.append(out_path)
            input_counts[target.year_month] = to_int(
                fetch_one_dict(
                    con,
                    f"""
                    SELECT count(*)::BIGINT AS input_price_return_rows
                    FROM read_parquet({qstr(in_path)})
                    WHERE year_month = {qstr(target.year_month)}
                    """,
                )["input_price_return_rows"]
            )
            continue

        input_count_row = create_coupon_candidates(con, target, in_path)
        input_rows = to_int(input_count_row["input_price_return_rows"])
        validation = validate_month(con, target, input_rows, out_path)
        write_month_output(con, out_path)
        input_counts[target.year_month] = input_rows
        output_paths.append(out_path)
        print(
            f"Wrote {out_path} "
            f"({to_int(validation['output_coupon_cash_flow_rows']):,} rows)"
        )

    missing_outputs = [path for path in output_paths if not path.exists()]
    if missing_outputs:
        raise FileNotFoundError(
            "Coupon cash-flow candidate output missing after construction: "
            + ", ".join(str(path) for path in missing_outputs)
        )

    create_all_coupon_candidates(con, output_paths)
    summary = summary_rows(con)
    distribution = distribution_rows(con)
    deferred_reasons = deferred_reason_rows(con)
    extreme_interaction = extreme_interaction_rows(con)
    outliers = outlier_sample_rows(con, args.outlier_sample_size)
    validation = validation_rows_from_outputs(con, input_counts)

    args.audit_dir.mkdir(parents=True, exist_ok=True)
    write_dict_report(
        args.audit_dir / "coupon_cash_flow_candidate_summary.csv",
        summary,
        [
            "year_month",
            "rule_id",
            "n_rows",
            "n_pair_return_ready_rows",
            "n_coupon_cash_flow_available",
            "n_coupon_cash_flow_deferred",
            "n_stable_fxpv_plain_fixed",
            "n_stable_fxzc_zero_coupon",
            "n_fixed_special_defer",
            "n_floating_or_variable_defer",
            "n_strip_or_other_defer",
            "n_missing_or_unknown_coupon_type",
            "n_changed_coupon_type",
            "n_changed_coupon_rate",
            "n_suspicious_coupon_rate",
            "n_zero_coupon_nonzero_rate_flag",
        ],
    )
    write_dict_report(
        args.audit_dir / "coupon_cash_flow_distribution.csv",
        distribution,
        [
            "year_month",
            "rule_id",
            "n",
            "min",
            "p01",
            "p05",
            "median",
            "p95",
            "p99",
            "max",
        ],
    )
    write_dict_report(
        args.audit_dir / "coupon_cash_flow_deferred_reason_summary.csv",
        deferred_reasons,
        [
            "year_month",
            "rule_id",
            "coupon_cash_flow_deferred_reason",
            "n_rows",
        ],
    )
    write_dict_report(
        args.audit_dir / "coupon_cash_flow_extreme_price_return_interaction.csv",
        extreme_interaction,
        [
            "year_month",
            "rule_id",
            "coupon_feasibility_category",
            "n_rows",
            "n_abs_price_return_gt_50pct",
            "n_abs_price_return_gt_100pct",
            "n_endpoint_price_flagged",
            "n_normal_10_200_abs_price_return_gt_50pct",
        ],
    )
    write_dict_report(
        args.audit_dir / "coupon_cash_flow_outlier_sample.csv",
        outliers,
        [
            "sample_reason",
            "cusip_id",
            "bond_sym_id",
            "year_month",
            "rule_id",
            "begin_cpn_rt",
            "end_cpn_rt",
            "begin_cpn_type_cd",
            "end_cpn_type_cd",
            "coupon_feasibility_category",
            "coupon_cash_flow_candidate",
            "price_return",
            "pair_return_ready_flag",
        ],
    )
    write_dict_report(
        args.audit_dir / "coupon_cash_flow_validation.csv",
        validation,
        [
            "year_month",
            "input_price_return_rows",
            "output_coupon_cash_flow_rows",
            "row_count_match",
            "duplicate_keys",
            "price_return_changed_count",
            "accidental_total_return_column_present",
            "accidental_excess_return_column_present",
            "accidental_risk_free_return_column_present",
        ],
    )

    problems: list[str] = []
    for row in validation:
        if not row["row_count_match"]:
            problems.append(f"{row['year_month']}: row count mismatch")
        if to_int(row["duplicate_keys"]):
            problems.append(f"{row['year_month']}: duplicate keys")
        if to_int(row["price_return_changed_count"]):
            problems.append(f"{row['year_month']}: price_return changed")
        if (
            row["accidental_total_return_column_present"]
            or row["accidental_excess_return_column_present"]
            or row["accidental_risk_free_return_column_present"]
        ):
            problems.append(f"{row['year_month']}: forbidden return column present")
    if problems:
        raise ValueError(
            "Coupon cash-flow candidate pilot validation failed: " + "; ".join(problems)
        )

    print_summary(summary, validation, output_paths)
    print(f"  audit folder: {args.audit_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
