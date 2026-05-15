#!/usr/bin/env python3
"""Audit coupon cash-flow feasibility using confirmed FINRA coupon mappings.

This script is read-only with respect to price-return candidate parquet files.
It does not construct coupon cash flows, total returns, excess returns,
risk-free adjustments, price caps, row filters, or a final endpoint rule.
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
BASELINE_RULE = "median_w5"
CONFIRMED_CATEGORIES = [
    "plain_fixed_coupon_stable",
    "zero_coupon_stable",
    "fixed_special_defer",
    "floating_or_variable_defer",
    "strip_or_other_defer",
    "missing_or_unknown_coupon_type",
    "changed_coupon_type",
    "changed_coupon_rate",
    "suspicious_coupon_rate",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit coupon cash-flow feasibility using confirmed coupon mappings."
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
        "--mapping",
        type=Path,
        default=Path("references/trace_coupon_type_mapping_finra_ca_v5_0.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/coupon_cash_flow_feasibility_confirmed"),
    )
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_coupon_feasibility_confirmed_duckdb"),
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
    rows: list[Path] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            status = str(row.get("status", "")).strip()
            output_path = str(row.get("output_path", "")).strip()
            if output_path and status != "failed":
                rows.append(Path(output_path))
    if not rows:
        raise ValueError(f"No price-return candidate paths found in {path}")
    missing = [path for path in rows if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing price-return candidate files: "
            + ", ".join(str(path) for path in missing[:10])
        )
    return rows


def parquet_source(paths: list[Path]) -> str:
    return "read_parquet([" + ", ".join(qstr(path) for path in paths) + "])"


def create_feasibility_table(
    con: duckdb.DuckDBPyConnection,
    parquet_paths: list[Path],
    mapping_path: Path,
) -> None:
    con.execute("DROP TABLE IF EXISTS coupon_mapping")
    con.execute("DROP TABLE IF EXISTS coupon_feasibility")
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
    con.execute(
        f"""
        CREATE TEMP TABLE coupon_feasibility AS
        WITH base AS (
            SELECT
                *,
                try_cast(nullif(trim(begin_cpn_rt), '') AS DOUBLE)
                    AS begin_cpn_rt_num,
                try_cast(nullif(trim(end_cpn_rt), '') AS DOUBLE)
                    AS end_cpn_rt_num,
                upper(trim(coalesce(begin_cpn_type_cd, ''))) AS begin_cpn_type_norm,
                upper(trim(coalesce(end_cpn_type_cd, ''))) AS end_cpn_type_norm
            FROM {parquet_source(parquet_paths)}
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
                    AND begin_cpn_rt_num IS DISTINCT FROM end_cpn_rt_num
                ) AS changed_coupon_rate_flag,
                (
                    begin_cpn_type_norm = ''
                    OR end_cpn_type_norm = ''
                    OR NOT begin_coupon_type_mapped
                    OR NOT end_coupon_type_mapped
                    OR begin_cpn_rt_num IS NULL
                    OR end_cpn_rt_num IS NULL
                    OR NOT coalesce(pair_return_ready_flag, false)
                ) AS missing_or_unknown_coupon_type_flag,
                (
                    coalesce(either_endpoint_price_flagged_lt_1, false)
                    OR coalesce(either_endpoint_price_flagged_lt_10, false)
                    OR coalesce(either_endpoint_price_flagged_gt_200, false)
                    OR coalesce(either_endpoint_price_flagged_gt_500, false)
                    OR coalesce(either_endpoint_price_flagged_gt_1000, false)
                ) AS endpoint_price_flagged
            FROM mapped
        )
        SELECT
            *,
            CASE
                WHEN coalesce(suspicious_coupon_rate_flag, false)
                    THEN 'suspicious_coupon_rate'
                WHEN coalesce(changed_coupon_type_flag, false)
                    THEN 'changed_coupon_type'
                WHEN coalesce(missing_or_unknown_coupon_type_flag, false)
                    THEN 'missing_or_unknown_coupon_type'
                WHEN coalesce(changed_coupon_rate_flag, false)
                    THEN 'changed_coupon_rate'
                WHEN begin_recommended_category = 'plain_fixed_coupon'
                 AND end_recommended_category = 'plain_fixed_coupon'
                    THEN 'plain_fixed_coupon_stable'
                WHEN begin_recommended_category = 'zero_coupon'
                 AND end_recommended_category = 'zero_coupon'
                    THEN 'zero_coupon_stable'
                WHEN begin_recommended_category = 'fixed_special_defer'
                 AND end_recommended_category = 'fixed_special_defer'
                    THEN 'fixed_special_defer'
                WHEN begin_recommended_category = 'floating_or_variable_defer'
                 AND end_recommended_category = 'floating_or_variable_defer'
                    THEN 'floating_or_variable_defer'
                WHEN begin_recommended_category = 'strip_or_other_defer'
                 AND end_recommended_category = 'strip_or_other_defer'
                    THEN 'strip_or_other_defer'
                ELSE 'missing_or_unknown_coupon_type'
            END AS confirmed_coupon_feasibility_category
        FROM flags
        """
    )


def category_count_expr(category: str) -> str:
    return (
        "sum(CASE WHEN confirmed_coupon_feasibility_category = "
        f"{qstr(category)} THEN 1 ELSE 0 END)::BIGINT"
    )


def by_rule(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            rule_id,
            count(*)::BIGINT AS n_rows,
            sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_pair_return_ready_rows,
            {category_count_expr('plain_fixed_coupon_stable')}
                AS n_plain_fixed_coupon_stable,
            {category_count_expr('zero_coupon_stable')}
                AS n_zero_coupon_stable,
            {category_count_expr('fixed_special_defer')}
                AS n_fixed_special_defer,
            {category_count_expr('floating_or_variable_defer')}
                AS n_floating_or_variable_defer,
            {category_count_expr('strip_or_other_defer')}
                AS n_strip_or_other_defer,
            {category_count_expr('missing_or_unknown_coupon_type')}
                AS n_missing_or_unknown_coupon_type,
            {category_count_expr('changed_coupon_type')}
                AS n_changed_coupon_type,
            {category_count_expr('changed_coupon_rate')}
                AS n_changed_coupon_rate,
            {category_count_expr('suspicious_coupon_rate')}
                AS n_suspicious_coupon_rate
        FROM coupon_feasibility
        GROUP BY rule_id
        ORDER BY {RULE_ORDER_SQL}
        """
    )


def by_year(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            substring(year_month, 1, 4) AS year,
            rule_id,
            count(*)::BIGINT AS n_rows,
            sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_pair_return_ready_rows,
            {category_count_expr('plain_fixed_coupon_stable')}
                AS n_plain_fixed_coupon_stable,
            {category_count_expr('zero_coupon_stable')}
                AS n_zero_coupon_stable,
            {category_count_expr('fixed_special_defer')}
                AS n_fixed_special_defer,
            {category_count_expr('floating_or_variable_defer')}
                AS n_floating_or_variable_defer,
            {category_count_expr('strip_or_other_defer')}
                AS n_strip_or_other_defer,
            {category_count_expr('missing_or_unknown_coupon_type')}
                AS n_missing_or_unknown_coupon_type,
            {category_count_expr('changed_coupon_type')}
                AS n_changed_coupon_type,
            {category_count_expr('changed_coupon_rate')}
                AS n_changed_coupon_rate,
            {category_count_expr('suspicious_coupon_rate')}
                AS n_suspicious_coupon_rate
        FROM coupon_feasibility
        GROUP BY 1, rule_id
        ORDER BY 1, {RULE_ORDER_SQL}
        """
    )


def baseline_summary(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        WITH stats AS (
            SELECT
                rule_id,
                count(*)::BIGINT AS total_rows,
                sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS pair_return_ready_rows,
                {category_count_expr('plain_fixed_coupon_stable')}
                    AS plain_fixed_coupon_stable_rows,
                {category_count_expr('zero_coupon_stable')}
                    AS zero_coupon_stable_rows,
                {category_count_expr('fixed_special_defer')}
                    AS fixed_special_defer_rows,
                {category_count_expr('floating_or_variable_defer')}
                    AS floating_or_variable_defer_rows,
                {category_count_expr('strip_or_other_defer')}
                    AS strip_or_other_defer_rows,
                {category_count_expr('missing_or_unknown_coupon_type')}
                    AS missing_or_unknown_coupon_type_rows,
                {category_count_expr('changed_coupon_type')}
                    AS changed_coupon_type_rows,
                {category_count_expr('changed_coupon_rate')}
                    AS changed_coupon_rate_rows,
                {category_count_expr('suspicious_coupon_rate')}
                    AS suspicious_coupon_rate_rows
            FROM coupon_feasibility
            WHERE rule_id = {qstr(BASELINE_RULE)}
            GROUP BY rule_id
        )
        SELECT
            *,
            (
                plain_fixed_coupon_stable_rows
                + zero_coupon_stable_rows
            )::BIGINT AS first_pass_coupon_cashflow_feasible_rows,
            (
                fixed_special_defer_rows
                + floating_or_variable_defer_rows
                + strip_or_other_defer_rows
                + missing_or_unknown_coupon_type_rows
                + changed_coupon_type_rows
                + changed_coupon_rate_rows
                + suspicious_coupon_rate_rows
            )::BIGINT AS deferred_rows_total,
            (
                plain_fixed_coupon_stable_rows
                + zero_coupon_stable_rows
            )::DOUBLE / nullif(total_rows, 0)
                AS share_feasible_for_first_pass_coupon_cash_flow
        FROM stats
        """
    )


def rate_distribution_by_category(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            rule_id,
            confirmed_coupon_feasibility_category AS confirmed_category,
            count(*)::BIGINT AS n,
            min(begin_cpn_rt_num) AS min,
            quantile_cont(begin_cpn_rt_num, 0.01) AS p01,
            quantile_cont(begin_cpn_rt_num, 0.05) AS p05,
            quantile_cont(begin_cpn_rt_num, 0.50) AS median,
            quantile_cont(begin_cpn_rt_num, 0.95) AS p95,
            quantile_cont(begin_cpn_rt_num, 0.99) AS p99,
            max(begin_cpn_rt_num) AS max,
            sum(CASE
                WHEN begin_cpn_rt_num < 0 OR end_cpn_rt_num < 0
                THEN 1 ELSE 0 END)::BIGINT AS n_cpn_rt_lt_0,
            sum(CASE
                WHEN begin_cpn_rt_num = 0 OR end_cpn_rt_num = 0
                THEN 1 ELSE 0 END)::BIGINT AS n_cpn_rt_eq_0,
            sum(CASE
                WHEN begin_cpn_rt_num > 20 OR end_cpn_rt_num > 20
                THEN 1 ELSE 0 END)::BIGINT AS n_cpn_rt_gt_20,
            sum(CASE
                WHEN begin_cpn_rt_num > 50 OR end_cpn_rt_num > 50
                THEN 1 ELSE 0 END)::BIGINT AS n_cpn_rt_gt_50
        FROM coupon_feasibility
        GROUP BY rule_id, confirmed_coupon_feasibility_category
        ORDER BY {RULE_ORDER_SQL}, confirmed_category
        """
    )


def extreme_interaction(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            rule_id,
            confirmed_coupon_feasibility_category AS confirmed_category,
            count(*)::BIGINT AS n_rows,
            sum(CASE WHEN abs(price_return) > 0.50
                THEN 1 ELSE 0 END)::BIGINT
                AS n_abs_price_return_gt_50pct,
            sum(CASE WHEN abs(price_return) > 1.00
                THEN 1 ELSE 0 END)::BIGINT
                AS n_abs_price_return_gt_100pct,
            sum(CASE WHEN coalesce(normal_10_200_abs_return_gt_50pct, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_normal_10_200_abs_price_return_gt_50pct,
            sum(CASE WHEN coalesce(endpoint_price_flagged, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged
        FROM coupon_feasibility
        GROUP BY rule_id, confirmed_coupon_feasibility_category
        ORDER BY {RULE_ORDER_SQL}, confirmed_category
        """
    )


def outlier_sample(con: duckdb.DuckDBPyConnection, sample_size: int) -> list[dict[str, Any]]:
    if sample_size <= 0:
        return []
    return fetch_dicts(
        con,
        f"""
        WITH candidates AS (
            SELECT
                *,
                (
                    CASE WHEN suspicious_coupon_rate_flag
                        THEN 'suspicious_coupon_rate;' ELSE '' END
                    || CASE WHEN changed_coupon_type_flag
                        THEN 'changed_coupon_type;' ELSE '' END
                    || CASE WHEN changed_coupon_rate_flag
                        THEN 'changed_coupon_rate;' ELSE '' END
                    || CASE
                        WHEN begin_cpn_type_norm = '' OR end_cpn_type_norm = ''
                        THEN 'missing_coupon_type;' ELSE '' END
                    || CASE
                        WHEN confirmed_coupon_feasibility_category IN (
                            'fixed_special_defer',
                            'floating_or_variable_defer',
                            'strip_or_other_defer',
                            'missing_or_unknown_coupon_type'
                        )
                        THEN 'deferred_coupon_category;' ELSE '' END
                ) AS sample_reason
            FROM coupon_feasibility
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
            confirmed_coupon_feasibility_category AS confirmed_category,
            price_return,
            pair_return_ready_flag
        FROM candidates
        WHERE sample_reason <> ''
        ORDER BY year_month, {RULE_ORDER_SQL}, sample_reason, cusip_id, bond_sym_id
        LIMIT {sample_size}
        """
    )


def recommendation_text(baseline: dict[str, Any]) -> str:
    feasible = to_int(baseline["first_pass_coupon_cashflow_feasible_rows"])
    total = to_int(baseline["total_rows"])
    share = float(baseline["share_feasible_for_first_pass_coupon_cash_flow"] or 0)
    return f"""Coupon Cash-Flow Feasibility Recommendation

This audit used the confirmed FINRA TRACE Corporate and Agency Debt API/File
Download specification v5.0, Appendix 2 coupon-type mapping.

No coupon cash flows, total returns, or excess returns were constructed.

Baseline rule: {BASELINE_RULE}
- total rows: {total:,}
- pair-return-ready rows: {to_int(baseline['pair_return_ready_rows']):,}
- stable FXPV plain fixed rows: {to_int(baseline['plain_fixed_coupon_stable_rows']):,}
- stable FXZC zero-coupon rows: {to_int(baseline['zero_coupon_stable_rows']):,}
- first-pass coupon-cash-flow feasible rows: {feasible:,} ({share:.4%})
- deferred rows total: {to_int(baseline['deferred_rows_total']):,}

Conservative recommendation:
- We are ready to design a pilot coupon_cash_flow candidate script, but only as
  a separate pilot layer and only after preserving all diagnostic flags.
- For stable FXPV rows, pilot `coupon_cash_flow = cpn_rt / 12`.
- For stable FXZC rows, pilot `coupon_cash_flow = 0`.
- Defer or flag all other coupon types, including special fixed, floating,
  variable, range, strip, contingent, to-be-priced, other, blank, unknown,
  changed coupon fields, and suspicious coupon-rate rows.
- Do not construct total_return yet. Coupon_cash_flow candidates should be
  validated separately before total-return candidate construction.

Important approximation caveat:
- Coupon payment frequency and exact payment dates are not available in the
  currently carried TRACE master fields. Monthly accrual is therefore an
  approximation, not vendor-accurate coupon timing.
"""


def print_summary(by_rule_rows: list[dict[str, Any]], baseline_rows: list[dict[str, Any]], out_dir: Path) -> None:
    baseline = baseline_rows[0]
    print("")
    print("Confirmed coupon cash-flow feasibility audit")
    for row in by_rule_rows:
        print(
            "  "
            f"{row['rule_id']}: rows={to_int(row['n_rows']):,}, "
            f"FXPV stable={to_int(row['n_plain_fixed_coupon_stable']):,}, "
            f"FXZC stable={to_int(row['n_zero_coupon_stable']):,}, "
            f"defer/other={to_int(row['n_fixed_special_defer']) + to_int(row['n_floating_or_variable_defer']) + to_int(row['n_strip_or_other_defer']) + to_int(row['n_missing_or_unknown_coupon_type']) + to_int(row['n_changed_coupon_type']) + to_int(row['n_changed_coupon_rate']) + to_int(row['n_suspicious_coupon_rate']):,}"
        )
    print(
        "  baseline first-pass feasible: "
        f"{to_int(baseline['first_pass_coupon_cashflow_feasible_rows']):,} "
        f"({float(baseline['share_feasible_for_first_pass_coupon_cash_flow'] or 0):.2%})"
    )
    print(f"  output folder: {out_dir}")


def main() -> int:
    args = parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(f"Price-return manifest not found: {args.manifest}")
    if not args.mapping.exists():
        raise FileNotFoundError(f"Coupon mapping file not found: {args.mapping}")

    parquet_paths = read_manifest_paths(args.manifest)
    con = duckdb.connect()
    configure_duckdb(con, args)
    create_feasibility_table(con, parquet_paths, args.mapping)

    by_rule_rows = by_rule(con)
    by_year_rows = by_year(con)
    baseline_rows = baseline_summary(con)
    rate_rows = rate_distribution_by_category(con)
    extreme_rows = extreme_interaction(con)
    sample_rows = outlier_sample(con, args.sample_size)
    recommendation = recommendation_text(baseline_rows[0])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    common_count_columns = [
        "n_rows",
        "n_pair_return_ready_rows",
        "n_plain_fixed_coupon_stable",
        "n_zero_coupon_stable",
        "n_fixed_special_defer",
        "n_floating_or_variable_defer",
        "n_strip_or_other_defer",
        "n_missing_or_unknown_coupon_type",
        "n_changed_coupon_type",
        "n_changed_coupon_rate",
        "n_suspicious_coupon_rate",
    ]
    write_dict_report(
        args.output_dir / "coupon_feasibility_confirmed_by_rule.csv",
        by_rule_rows,
        ["rule_id", *common_count_columns],
    )
    write_dict_report(
        args.output_dir / "coupon_feasibility_confirmed_by_year.csv",
        by_year_rows,
        ["year", "rule_id", *common_count_columns],
    )
    write_dict_report(
        args.output_dir / "coupon_feasibility_confirmed_baseline_median_w5.csv",
        baseline_rows,
        [
            "rule_id",
            "total_rows",
            "pair_return_ready_rows",
            "plain_fixed_coupon_stable_rows",
            "zero_coupon_stable_rows",
            "first_pass_coupon_cashflow_feasible_rows",
            "fixed_special_defer_rows",
            "floating_or_variable_defer_rows",
            "strip_or_other_defer_rows",
            "missing_or_unknown_coupon_type_rows",
            "changed_coupon_type_rows",
            "changed_coupon_rate_rows",
            "suspicious_coupon_rate_rows",
            "deferred_rows_total",
            "share_feasible_for_first_pass_coupon_cash_flow",
        ],
    )
    write_dict_report(
        args.output_dir / "coupon_rate_distribution_by_confirmed_category.csv",
        rate_rows,
        [
            "rule_id",
            "confirmed_category",
            "n",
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
        ],
    )
    write_dict_report(
        args.output_dir / "coupon_feasibility_extreme_return_interaction.csv",
        extreme_rows,
        [
            "rule_id",
            "confirmed_category",
            "n_rows",
            "n_abs_price_return_gt_50pct",
            "n_abs_price_return_gt_100pct",
            "n_normal_10_200_abs_price_return_gt_50pct",
            "n_endpoint_price_flagged",
        ],
    )
    write_dict_report(
        args.output_dir / "coupon_feasibility_outlier_sample.csv",
        sample_rows,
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
            "confirmed_category",
            "price_return",
            "pair_return_ready_flag",
        ],
    )
    write_text_report(
        args.output_dir / "coupon_cash_flow_feasibility_recommendation.txt",
        recommendation,
    )
    print_summary(by_rule_rows, baseline_rows, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
