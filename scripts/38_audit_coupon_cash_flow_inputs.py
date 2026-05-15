#!/usr/bin/env python3
"""Audit coupon inputs before constructing coupon-adjusted returns.

This script is read-only with respect to price-return candidate parquet files.
It does not construct coupon cash flows, total returns, excess returns,
risk-free adjustments, price caps, row filters, 144A exclusions, grade filters,
or a final canonical endpoint rule.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import duckdb


RULE_ORDER_SQL = (
    "CASE rule_id "
    "WHEN 'last_w5' THEN 1 "
    "WHEN 'median_w5' THEN 2 "
    "WHEN 'vwap_w5' THEN 3 "
    "WHEN 'median_w10' THEN 4 "
    "ELSE 99 END"
)
PREFERRED_BASELINE_RULE = "median_w5"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit TRACE coupon fields before coupon cash-flow construction."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/price_return_candidates/"
            "_monthly_price_return_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/coupon_cash_flow_inputs"),
    )
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_coupon_input_audit_duckdb"),
    )
    parser.add_argument("--sample-size", type=int, default=500)
    return parser.parse_args()


def qstr(value: str | Path) -> str:
    text = str(value)
    return "'" + text.replace("'", "''") + "'"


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


def write_text_report(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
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


def read_manifest_paths(path: Path) -> list[Path]:
    paths: list[Path] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            output_path = str(row.get("output_path", "")).strip()
            status = str(row.get("status", "")).strip()
            if output_path and status != "failed":
                paths.append(Path(output_path))
    if not paths:
        raise ValueError(f"No readable price-return paths found in {path}")
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Price-return candidate files missing: "
            + ", ".join(str(path) for path in missing[:10])
        )
    return paths


def parquet_source(paths: list[Path]) -> str:
    return "read_parquet([" + ", ".join(qstr(path) for path in paths) + "])"


def create_coupon_audit_table(con: duckdb.DuckDBPyConnection, paths: list[Path]) -> None:
    con.execute("DROP TABLE IF EXISTS coupon_audit")
    con.execute(
        f"""
        CREATE TEMP TABLE coupon_audit AS
        WITH base AS (
            SELECT
                *,
                try_cast(nullif(trim(begin_cpn_rt), '') AS DOUBLE)
                    AS begin_cpn_rt_num,
                try_cast(nullif(trim(end_cpn_rt), '') AS DOUBLE)
                    AS end_cpn_rt_num,
                upper(trim(coalesce(begin_cpn_type_cd, ''))) AS begin_cpn_type_norm,
                upper(trim(coalesce(end_cpn_type_cd, ''))) AS end_cpn_type_norm
            FROM {parquet_source(paths)}
        ),
        flags AS (
            SELECT
                *,
                coalesce(pair_return_ready_flag, false)
                    AND coalesce(begin_valid_coupon_rate, false)
                    AND coalesce(end_valid_coupon_rate, false)
                    AND coalesce(begin_valid_coupon_type, false)
                    AND coalesce(end_valid_coupon_type, false)
                    AND coalesce(coupon_fields_stable_flag, false)
                    AND begin_cpn_type_norm = end_cpn_type_norm
                    AS stable_coupon_inputs_flag,
                (
                    begin_cpn_rt_num IS NOT NULL
                    AND end_cpn_rt_num IS NOT NULL
                    AND begin_cpn_rt_num = 0
                    AND end_cpn_rt_num = 0
                )
                OR begin_cpn_type_norm LIKE 'ZR%'
                OR begin_cpn_type_norm LIKE '%ZC%'
                    AS zero_coupon_code_or_rate_flag,
                begin_cpn_type_norm LIKE 'FR%'
                OR begin_cpn_type_norm LIKE 'VR%'
                OR begin_cpn_type_norm LIKE '%FLT%'
                OR begin_cpn_type_norm LIKE '%FLOAT%'
                OR begin_cpn_type_norm LIKE '%VAR%'
                    AS floating_variable_code_flag,
                begin_cpn_type_norm LIKE 'FX%' AS fixed_code_flag
            FROM base
        )
        SELECT
            *,
            (
                stable_coupon_inputs_flag
                AND fixed_code_flag
                AND NOT zero_coupon_code_or_rate_flag
                AND begin_cpn_rt_num > 0
                AND end_cpn_rt_num > 0
            ) AS fixed_coupon_candidate_flag,
            (
                stable_coupon_inputs_flag
                AND zero_coupon_code_or_rate_flag
            ) AS zero_coupon_candidate_flag,
            (
                stable_coupon_inputs_flag
                AND floating_variable_code_flag
            ) AS floating_or_variable_coupon_candidate_flag,
            NOT (
                (
                    stable_coupon_inputs_flag
                    AND fixed_code_flag
                    AND NOT zero_coupon_code_or_rate_flag
                    AND begin_cpn_rt_num > 0
                    AND end_cpn_rt_num > 0
                )
                OR (
                    stable_coupon_inputs_flag
                    AND zero_coupon_code_or_rate_flag
                )
                OR (
                    stable_coupon_inputs_flag
                    AND floating_variable_code_flag
                )
            ) AS unknown_or_ambiguous_coupon_candidate_flag,
            CASE
                WHEN (
                    stable_coupon_inputs_flag
                    AND fixed_code_flag
                    AND NOT zero_coupon_code_or_rate_flag
                    AND begin_cpn_rt_num > 0
                    AND end_cpn_rt_num > 0
                ) THEN 'fixed_coupon_candidate'
                WHEN (
                    stable_coupon_inputs_flag
                    AND zero_coupon_code_or_rate_flag
                ) THEN 'zero_coupon_candidate'
                WHEN (
                    stable_coupon_inputs_flag
                    AND floating_variable_code_flag
                ) THEN 'floating_or_variable_coupon_candidate'
                ELSE 'unknown_or_ambiguous_coupon_candidate'
            END AS coupon_feasibility_group,
            (
                coalesce(either_endpoint_price_flagged_lt_1, false)
                OR coalesce(either_endpoint_price_flagged_lt_10, false)
                OR coalesce(either_endpoint_price_flagged_gt_200, false)
                OR coalesce(either_endpoint_price_flagged_gt_500, false)
                OR coalesce(either_endpoint_price_flagged_gt_1000, false)
            ) AS endpoint_price_flagged
        FROM flags
        """
    )


def summary_by_rule(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            rule_id,
            count(*)::BIGINT AS n_rows,
            sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_pair_return_ready_rows,
            sum(CASE WHEN coalesce(begin_valid_coupon_rate, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_valid_coupon_rate_begin,
            sum(CASE WHEN coalesce(end_valid_coupon_rate, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_valid_coupon_rate_end,
            sum(CASE WHEN coalesce(begin_valid_coupon_type, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_valid_coupon_type_begin,
            sum(CASE WHEN coalesce(end_valid_coupon_type, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_valid_coupon_type_end,
            sum(CASE WHEN coalesce(coupon_fields_stable_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_coupon_fields_stable,
            sum(CASE WHEN NOT coalesce(coupon_fields_stable_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_coupon_fields_changed,
            sum(CASE WHEN coalesce(maturity_stable_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_maturity_stable,
            sum(CASE WHEN NOT coalesce(maturity_stable_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_maturity_changed,
            sum(CASE WHEN begin_cpn_rt IS NULL OR trim(begin_cpn_rt) = ''
                THEN 1 ELSE 0 END)::BIGINT AS n_begin_cpn_rt_missing,
            sum(CASE WHEN end_cpn_rt IS NULL OR trim(end_cpn_rt) = ''
                THEN 1 ELSE 0 END)::BIGINT AS n_end_cpn_rt_missing,
            sum(CASE WHEN begin_cpn_type_cd IS NULL OR trim(begin_cpn_type_cd) = ''
                THEN 1 ELSE 0 END)::BIGINT AS n_begin_cpn_type_missing,
            sum(CASE WHEN end_cpn_type_cd IS NULL OR trim(end_cpn_type_cd) = ''
                THEN 1 ELSE 0 END)::BIGINT AS n_end_cpn_type_missing
        FROM coupon_audit
        GROUP BY rule_id
        ORDER BY {RULE_ORDER_SQL}
        """
    )


def coupon_type_distribution(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for side, column in [
        ("begin", "begin_cpn_type_norm"),
        ("end", "end_cpn_type_norm"),
    ]:
        rows.extend(
            fetch_dicts(
                con,
                f"""
                SELECT
                    rule_id,
                    {qstr(side)} AS distribution_type,
                    {column} AS cpn_type_cd,
                    NULL AS begin_cpn_type_cd,
                    NULL AS end_cpn_type_cd,
                    count(*)::BIGINT AS n_rows,
                    count(*)::DOUBLE
                        / nullif(sum(count(*)) OVER (PARTITION BY rule_id), 0)
                        AS share
                FROM coupon_audit
                GROUP BY rule_id, {column}
                ORDER BY {RULE_ORDER_SQL}, n_rows DESC, cpn_type_cd
                """
            )
        )
    rows.extend(
        fetch_dicts(
            con,
            f"""
            SELECT
                rule_id,
                'transition' AS distribution_type,
                NULL AS cpn_type_cd,
                begin_cpn_type_norm AS begin_cpn_type_cd,
                end_cpn_type_norm AS end_cpn_type_cd,
                count(*)::BIGINT AS n_rows,
                count(*)::DOUBLE
                    / nullif(sum(count(*)) OVER (PARTITION BY rule_id), 0)
                    AS share
            FROM coupon_audit
            GROUP BY rule_id, begin_cpn_type_norm, end_cpn_type_norm
            ORDER BY {RULE_ORDER_SQL}, n_rows DESC, begin_cpn_type_cd, end_cpn_type_cd
            """
        )
    )
    return rows


def coupon_rate_distribution(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for side, column in [("begin", "begin_cpn_rt_num"), ("end", "end_cpn_rt_num")]:
        rows.extend(
            fetch_dicts(
                con,
                f"""
                SELECT
                    rule_id,
                    {qstr(side)} AS endpoint_side,
                    count({column})::BIGINT AS n_parseable_cpn_rt,
                    min({column}) AS min,
                    quantile_cont({column}, 0.01) AS p01,
                    quantile_cont({column}, 0.05) AS p05,
                    quantile_cont({column}, 0.50) AS median,
                    quantile_cont({column}, 0.95) AS p95,
                    quantile_cont({column}, 0.99) AS p99,
                    max({column}) AS max,
                    sum(CASE WHEN {column} < 0
                        THEN 1 ELSE 0 END)::BIGINT AS n_cpn_rt_lt_0,
                    sum(CASE WHEN {column} = 0
                        THEN 1 ELSE 0 END)::BIGINT AS n_cpn_rt_eq_0,
                    sum(CASE WHEN {column} > 20
                        THEN 1 ELSE 0 END)::BIGINT AS n_cpn_rt_gt_20,
                    sum(CASE WHEN {column} > 50
                        THEN 1 ELSE 0 END)::BIGINT AS n_cpn_rt_gt_50,
                    sum(CASE WHEN {column} > 100
                        THEN 1 ELSE 0 END)::BIGINT AS n_cpn_rt_gt_100
                FROM coupon_audit
                GROUP BY rule_id
                ORDER BY {RULE_ORDER_SQL}
                """
            )
        )
    return rows


def coupon_rate_change_audit(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        WITH changes AS (
            SELECT
                *,
                abs(begin_cpn_rt_num - end_cpn_rt_num) AS abs_coupon_rate_change
            FROM coupon_audit
        )
        SELECT
            rule_id,
            count(*)::BIGINT AS n_rows,
            sum(CASE
                WHEN begin_cpn_rt_num IS DISTINCT FROM end_cpn_rt_num
                THEN 1 ELSE 0 END)::BIGINT AS n_coupon_rate_changed,
            sum(CASE
                WHEN begin_cpn_type_norm IS DISTINCT FROM end_cpn_type_norm
                THEN 1 ELSE 0 END)::BIGINT AS n_coupon_type_changed,
            sum(CASE
                WHEN begin_cpn_rt_num IS DISTINCT FROM end_cpn_rt_num
                  OR begin_cpn_type_norm IS DISTINCT FROM end_cpn_type_norm
                THEN 1 ELSE 0 END)::BIGINT AS n_coupon_rate_or_type_changed,
            max(abs_coupon_rate_change) AS max_abs_coupon_rate_change,
            quantile_cont(abs_coupon_rate_change, 0.95) AS p95_abs_coupon_rate_change,
            quantile_cont(abs_coupon_rate_change, 0.99) AS p99_abs_coupon_rate_change
        FROM changes
        GROUP BY rule_id
        ORDER BY {RULE_ORDER_SQL}
        """
    )


def coupon_feasibility_variants(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    variants = [
        ("pair_return_ready", "coalesce(pair_return_ready_flag, false)"),
        ("fixed_coupon_candidate", "coalesce(fixed_coupon_candidate_flag, false)"),
        ("zero_coupon_candidate", "coalesce(zero_coupon_candidate_flag, false)"),
        (
            "floating_or_variable_coupon_candidate",
            "coalesce(floating_or_variable_coupon_candidate_flag, false)",
        ),
        (
            "unknown_or_ambiguous_coupon_candidate",
            "coalesce(unknown_or_ambiguous_coupon_candidate_flag, false)",
        ),
    ]
    rows: list[dict[str, Any]] = []
    for definition, predicate in variants:
        rows.extend(
            fetch_dicts(
                con,
                f"""
                SELECT
                    rule_id,
                    {qstr(definition)} AS feasibility_definition,
                    count(*) FILTER (WHERE {predicate})::BIGINT AS n_rows,
                    count(DISTINCT cusip_id) FILTER (WHERE {predicate})::BIGINT
                        AS n_unique_cusip_id,
                    count(DISTINCT bond_sym_id) FILTER (WHERE {predicate})::BIGINT
                        AS n_unique_bond_sym_id,
                    count(DISTINCT year_month) FILTER (WHERE {predicate})::BIGINT
                        AS n_year_months,
                    count(*) FILTER (WHERE {predicate})::DOUBLE / nullif(count(*), 0)
                        AS share_of_price_return_rows
                FROM coupon_audit
                GROUP BY rule_id
                ORDER BY {RULE_ORDER_SQL}
                """
            )
        )
    return sorted(
        rows,
        key=lambda row: (
            row["rule_id"],
            [variant[0] for variant in variants].index(row["feasibility_definition"]),
        ),
    )


def coupon_candidate_by_year(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            substring(year_month, 1, 4) AS year,
            rule_id,
            count(*)::BIGINT AS n_rows,
            sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_pair_return_ready_rows,
            sum(CASE WHEN coalesce(fixed_coupon_candidate_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_fixed_coupon_candidate,
            sum(CASE WHEN coalesce(zero_coupon_candidate_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_zero_coupon_candidate,
            sum(CASE WHEN coalesce(floating_or_variable_coupon_candidate_flag, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_floating_or_variable_coupon_candidate,
            sum(CASE WHEN coalesce(unknown_or_ambiguous_coupon_candidate_flag, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_unknown_or_ambiguous_coupon_candidate
        FROM coupon_audit
        GROUP BY 1, rule_id
        ORDER BY 1, {RULE_ORDER_SQL}
        """
    )


def coupon_extreme_return_interaction(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            rule_id,
            coupon_feasibility_group,
            count(*)::BIGINT AS n_rows,
            sum(CASE WHEN abs(price_return) > 0.50
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_50pct,
            sum(CASE WHEN abs(price_return) > 1.00
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_100pct,
            sum(CASE WHEN coalesce(normal_10_200_abs_return_gt_50pct, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_normal_10_200_abs_return_gt_50pct,
            sum(CASE WHEN coalesce(endpoint_price_flagged, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged
        FROM coupon_audit
        GROUP BY rule_id, coupon_feasibility_group
        ORDER BY {RULE_ORDER_SQL}, coupon_feasibility_group
        """
    )


def coupon_input_outlier_sample(
    con: duckdb.DuckDBPyConnection, sample_size: int
) -> list[dict[str, Any]]:
    if sample_size <= 0:
        return []
    return fetch_dicts(
        con,
        f"""
        WITH suspicious AS (
            SELECT
                *,
                (
                    CASE WHEN begin_cpn_rt IS NULL OR trim(begin_cpn_rt) = ''
                        THEN 'missing_begin_rate;' ELSE '' END
                    || CASE WHEN end_cpn_rt IS NULL OR trim(end_cpn_rt) = ''
                        THEN 'missing_end_rate;' ELSE '' END
                    || CASE WHEN begin_cpn_type_cd IS NULL OR trim(begin_cpn_type_cd) = ''
                        THEN 'missing_begin_type;' ELSE '' END
                    || CASE WHEN end_cpn_type_cd IS NULL OR trim(end_cpn_type_cd) = ''
                        THEN 'missing_end_type;' ELSE '' END
                    || CASE WHEN begin_cpn_rt_num < 0 OR end_cpn_rt_num < 0
                        THEN 'negative_rate;' ELSE '' END
                    || CASE WHEN begin_cpn_rt_num > 20 OR end_cpn_rt_num > 20
                        THEN 'rate_gt_20;' ELSE '' END
                    || CASE WHEN begin_cpn_rt_num > 50 OR end_cpn_rt_num > 50
                        THEN 'rate_gt_50;' ELSE '' END
                    || CASE
                        WHEN begin_cpn_rt_num IS DISTINCT FROM end_cpn_rt_num
                        THEN 'rate_changed;' ELSE '' END
                    || CASE
                        WHEN begin_cpn_type_norm IS DISTINCT FROM end_cpn_type_norm
                        THEN 'type_changed;' ELSE '' END
                ) AS suspicious_reason
            FROM coupon_audit
        )
        SELECT
            suspicious_reason,
            cusip_id,
            bond_sym_id,
            year_month,
            rule_id,
            begin_cpn_rt,
            end_cpn_rt,
            begin_cpn_type_cd,
            end_cpn_type_cd,
            begin_mtrty_dt,
            end_mtrty_dt,
            price_return,
            pair_return_ready_flag,
            price_valid_positive_pair_flag,
            price_valid_1_200_pair_flag,
            price_valid_1_500_pair_flag,
            price_valid_10_200_pair_flag,
            price_valid_10_500_pair_flag,
            either_endpoint_price_flagged_lt_1,
            either_endpoint_price_flagged_lt_10,
            either_endpoint_price_flagged_gt_200,
            either_endpoint_price_flagged_gt_500,
            either_endpoint_price_flagged_gt_1000
        FROM suspicious
        WHERE suspicious_reason <> ''
        ORDER BY year_month, {RULE_ORDER_SQL}, suspicious_reason, cusip_id, bond_sym_id
        LIMIT {sample_size}
        """
    )


def top_coupon_types(con: duckdb.DuckDBPyConnection, rule_id: str) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            begin_cpn_type_norm AS cpn_type_cd,
            count(*)::BIGINT AS n_rows
        FROM coupon_audit
        WHERE rule_id = {qstr(rule_id)}
        GROUP BY begin_cpn_type_norm
        ORDER BY n_rows DESC, cpn_type_cd
        LIMIT 10
        """
    )


def make_recommendation(
    summary: list[dict[str, Any]],
    feasibility: list[dict[str, Any]],
    top_types: list[dict[str, Any]],
) -> str:
    baseline_summary = next(
        row for row in summary if row["rule_id"] == PREFERRED_BASELINE_RULE
    )
    baseline_feasibility = [
        row for row in feasibility if row["rule_id"] == PREFERRED_BASELINE_RULE
    ]
    feas_text = "\n".join(
        "  - "
        f"{row['feasibility_definition']}: {to_int(row['n_rows']):,} rows "
        f"({float(row['share_of_price_return_rows'] or 0):.4%})"
        for row in baseline_feasibility
    )
    type_text = ", ".join(
        f"{row['cpn_type_cd'] or '<blank>'}: {to_int(row['n_rows']):,}"
        for row in top_types
    )
    return f"""Coupon Cash-Flow Input Audit Recommendation

Scope:
- This is a read-only audit. No coupon cash flows, total returns, or excess
  returns were constructed.
- All four endpoint rules were audited. The preferred baseline rule is
  `{PREFERRED_BASELINE_RULE}`.

Baseline `{PREFERRED_BASELINE_RULE}` summary:
- rows: {to_int(baseline_summary['n_rows']):,}
- pair-return-ready rows: {to_int(baseline_summary['n_pair_return_ready_rows']):,}
- stable coupon fields: {to_int(baseline_summary['n_coupon_fields_stable']):,}
- changed coupon fields: {to_int(baseline_summary['n_coupon_fields_changed']):,}
- stable maturity fields: {to_int(baseline_summary['n_maturity_stable']):,}
- changed maturity fields: {to_int(baseline_summary['n_maturity_changed']):,}
- top begin coupon-type codes: {type_text}

Audit-only coupon feasibility groups for `{PREFERRED_BASELINE_RULE}`:
{feas_text}

Important mapping caveat:
- The coupon-type code meanings have not yet been confirmed against official
  TRACE/WRDS documentation in this stage.
- The fixed/zero/floating groups in this audit use transparent, audit-only
  code-prefix/rate heuristics. They should not be treated as approved
  production mappings until the code labels are confirmed.

First coupon-cash-flow approximation:
- For confirmed fixed-coupon candidates with stable coupon type and stable
  coupon rate, monthly accrual `coupon_cash_flow = coupon_rate / 12` is feasible
  as a first approximation if prices are interpreted per 100 par value and
  coupon rates are in percentage points.
- For zero-coupon candidates, the first approximation should set coupon cash
  flow to zero, while carrying a zero-coupon flag.
- Floating, variable, missing, changing, or ambiguous coupon rows should be
  carried with flags and either deferred or handled with a separate documented
  approximation. They should not be silently assigned a fixed coupon accrual.
- When coupon rate/type are stable, begin and end coupon fields should agree;
  either value is equivalent. If fields change, the row should carry change
  flags and the cash-flow rule should be deferred until a policy is approved.
- Coupon cash flow should initially be generated only for pair-return-ready
  rows and should carry flags for coupon type, coupon-rate validity, coupon
  stability, maturity stability, 144A, grade, endpoint price flags, and
  price-return extreme flags.

Why this remains approximate:
- The proposed monthly accrual does not observe exact coupon payment dates,
  accrued interest conventions, ex-coupon behavior, floating reset rates, or
  vendor analytics. It is a transparent TRACE/master-based approximation rather
  than a vendor total-return replication.
"""


def print_summary(
    summary: list[dict[str, Any]], feasibility: list[dict[str, Any]], output_dir: Path
) -> None:
    print("")
    print("Coupon cash-flow input audit")
    for row in summary:
        print(
            "  "
            f"{row['rule_id']}: rows={to_int(row['n_rows']):,}, "
            f"pair-ready={to_int(row['n_pair_return_ready_rows']):,}, "
            f"stable coupon={to_int(row['n_coupon_fields_stable']):,}, "
            f"changed coupon={to_int(row['n_coupon_fields_changed']):,}"
        )
    print(f"  baseline rule: {PREFERRED_BASELINE_RULE}")
    for row in feasibility:
        if row["rule_id"] == PREFERRED_BASELINE_RULE:
            print(
                "    "
                f"{row['feasibility_definition']}: {to_int(row['n_rows']):,} "
                f"({float(row['share_of_price_return_rows'] or 0):.2%})"
            )
    print(f"  output folder: {output_dir}")


def main() -> int:
    args = parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(f"Price-return manifest not found: {args.manifest}")

    paths = read_manifest_paths(args.manifest)
    con = duckdb.connect()
    configure_duckdb(con, args)
    create_coupon_audit_table(con, paths)

    summary = summary_by_rule(con)
    type_distribution = coupon_type_distribution(con)
    rate_distribution = coupon_rate_distribution(con)
    rate_change = coupon_rate_change_audit(con)
    feasibility = coupon_feasibility_variants(con)
    by_year = coupon_candidate_by_year(con)
    extreme_interaction = coupon_extreme_return_interaction(con)
    sample = coupon_input_outlier_sample(con, args.sample_size)
    top_types = top_coupon_types(con, PREFERRED_BASELINE_RULE)
    recommendation = make_recommendation(summary, feasibility, top_types)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_dict_report(
        args.output_dir / "coupon_input_summary_by_rule.csv",
        summary,
        [
            "rule_id",
            "n_rows",
            "n_pair_return_ready_rows",
            "n_valid_coupon_rate_begin",
            "n_valid_coupon_rate_end",
            "n_valid_coupon_type_begin",
            "n_valid_coupon_type_end",
            "n_coupon_fields_stable",
            "n_coupon_fields_changed",
            "n_maturity_stable",
            "n_maturity_changed",
            "n_begin_cpn_rt_missing",
            "n_end_cpn_rt_missing",
            "n_begin_cpn_type_missing",
            "n_end_cpn_type_missing",
        ],
    )
    write_dict_report(
        args.output_dir / "coupon_type_distribution.csv",
        type_distribution,
        [
            "rule_id",
            "distribution_type",
            "cpn_type_cd",
            "begin_cpn_type_cd",
            "end_cpn_type_cd",
            "n_rows",
            "share",
        ],
    )
    write_dict_report(
        args.output_dir / "coupon_rate_distribution.csv",
        rate_distribution,
        [
            "rule_id",
            "endpoint_side",
            "n_parseable_cpn_rt",
            "min",
            "p01",
            "p05",
            "median",
            "p95",
            "p99",
            "max",
            "n_cpn_rt_lt_0",
            "n_cpn_rt_eq_0",
            "n_cpn_rt_gt_20",
            "n_cpn_rt_gt_50",
            "n_cpn_rt_gt_100",
        ],
    )
    write_dict_report(
        args.output_dir / "coupon_rate_change_audit.csv",
        rate_change,
        [
            "rule_id",
            "n_rows",
            "n_coupon_rate_changed",
            "n_coupon_type_changed",
            "n_coupon_rate_or_type_changed",
            "max_abs_coupon_rate_change",
            "p95_abs_coupon_rate_change",
            "p99_abs_coupon_rate_change",
        ],
    )
    write_dict_report(
        args.output_dir / "coupon_feasibility_variants.csv",
        feasibility,
        [
            "rule_id",
            "feasibility_definition",
            "n_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_year_months",
            "share_of_price_return_rows",
        ],
    )
    write_dict_report(
        args.output_dir / "coupon_candidate_by_year.csv",
        by_year,
        [
            "year",
            "rule_id",
            "n_rows",
            "n_pair_return_ready_rows",
            "n_fixed_coupon_candidate",
            "n_zero_coupon_candidate",
            "n_floating_or_variable_coupon_candidate",
            "n_unknown_or_ambiguous_coupon_candidate",
        ],
    )
    write_dict_report(
        args.output_dir / "coupon_extreme_return_interaction.csv",
        extreme_interaction,
        [
            "rule_id",
            "coupon_feasibility_group",
            "n_rows",
            "n_abs_return_gt_50pct",
            "n_abs_return_gt_100pct",
            "n_normal_10_200_abs_return_gt_50pct",
            "n_endpoint_price_flagged",
        ],
    )
    write_dict_report(
        args.output_dir / "coupon_input_outlier_sample.csv",
        sample,
        [
            "suspicious_reason",
            "cusip_id",
            "bond_sym_id",
            "year_month",
            "rule_id",
            "begin_cpn_rt",
            "end_cpn_rt",
            "begin_cpn_type_cd",
            "end_cpn_type_cd",
            "begin_mtrty_dt",
            "end_mtrty_dt",
            "price_return",
            "pair_return_ready_flag",
            "price_valid_positive_pair_flag",
            "price_valid_1_200_pair_flag",
            "price_valid_1_500_pair_flag",
            "price_valid_10_200_pair_flag",
            "price_valid_10_500_pair_flag",
            "either_endpoint_price_flagged_lt_1",
            "either_endpoint_price_flagged_lt_10",
            "either_endpoint_price_flagged_gt_200",
            "either_endpoint_price_flagged_gt_500",
            "either_endpoint_price_flagged_gt_1000",
        ],
    )
    write_text_report(
        args.output_dir / "coupon_cash_flow_design_recommendation.txt",
        recommendation,
    )
    print_summary(summary, feasibility, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
