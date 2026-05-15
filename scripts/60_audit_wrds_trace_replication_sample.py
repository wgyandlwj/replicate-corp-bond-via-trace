#!/usr/bin/env python3
"""Audit TRACE replication sample counts against paper anchors.

This is a read-only sample reconciliation audit. It does not write a final
return panel, drop rows in production, cap or winsorize returns, apply 144A or
grade filters as final choices, construct scaled returns, or modify candidate
files.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import duckdb


PAPER_ROWS = 144_933
PAPER_BONDS = 4_380
POLICY_VARIANTS = [
    "baseline_median_w5_10_200",
    "baseline_median_w5_10_200_non_extreme",
    "robustness_vwap_w5_10_200",
    "comparison_last_w5_10_200",
    "coverage_median_w10_10_200",
]
RETURN_SUMMARY_POLICIES = [
    "baseline_median_w5_10_200",
    "baseline_median_w5_10_200_non_extreme",
    "baseline_median_w5_1_200",
    "robustness_vwap_w5_10_200",
    "comparison_last_w5_10_200",
    "coverage_median_w10_10_200",
]
POLICY_ORDER = {policy: index for index, policy in enumerate(RETURN_SUMMARY_POLICIES)}
SAMPLE_PERIODS = [
    ("full_period", "2002-08", "2020-09"),
    ("paper_target_period", "2003-08", "2020-09"),
]
RETURN_DISTRIBUTION_FIELDS = [
    "total_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
    "rf1m_monthly_return_duration",
    "matched_treasury_monthly_return",
    "remaining_maturity_years",
]
PRICE_VALIDITY_COLUMNS = [
    "price_valid_positive_pair_flag",
    "price_valid_1_200_pair_flag",
    "price_valid_1_500_pair_flag",
    "price_valid_10_200_pair_flag",
    "price_valid_10_500_pair_flag",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit TRACE sample reconciliation against WRDS/paper anchors."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/excess_return_candidates/"
            "_excess_return_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/wrds_trace_replication_sample_audit"),
    )
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_wrds_trace_sample_audit_duckdb"),
    )
    parser.add_argument("--outlier-sample-size", type=int, default=1000)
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


def read_manifest(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def configure_duckdb(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    args.duckdb_temp_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET memory_limit = {qstr(args.duckdb_memory_limit)}")
    con.execute(f"SET temp_directory = {qstr(args.duckdb_temp_dir)}")
    con.execute("SET preserve_insertion_order = false")


def write_query_report(con: duckdb.DuckDBPyConnection, path: Path, sql: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({sql}) TO {qstr(path)} (HEADER, DELIMITER ',')")
    print(f"Wrote {path}")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"Wrote {path}")


def fetch_dicts(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, Any]]:
    result = con.execute(sql)
    columns = [item[0] for item in result.description]
    return [dict(zip(columns, row)) for row in result.fetchall()]


def fetch_one(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    rows = fetch_dicts(con, sql)
    if len(rows) != 1:
        raise ValueError(f"Expected one row, got {len(rows)} rows for query:\n{sql}")
    return rows[0]


def policy_order_sql(column: str = "policy_variant") -> str:
    return (
        "CASE "
        + " ".join(
            f"WHEN {column} = {qstr(policy)} THEN {index}"
            for policy, index in POLICY_ORDER.items()
        )
        + " ELSE 999 END"
    )


def bool_sql(column: str) -> str:
    return f"COALESCE({column}, false)"


def manifest_paths(manifest_rows: list[dict[str, Any]]) -> list[str]:
    paths = [str(Path(row["output_path"])) for row in manifest_rows if row.get("output_path")]
    if not paths:
        raise ValueError("No output_path entries found in manifest")
    missing = [path for path in paths if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(f"Missing candidate files, first missing: {missing[0]}")
    return sorted(paths)


def create_base_views(con: duckdb.DuckDBPyConnection, paths: list[str]) -> None:
    path_list = "[" + ",".join(qstr(path) for path in paths) + "]"
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW raw_returns AS
        SELECT
            *,
            CAST(SUBSTR(year_month, 1, 4) AS INTEGER) AS sample_year
        FROM read_parquet({path_list})
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW enriched_returns AS
        SELECT
            *,
            CASE
                WHEN begin_grade = 'I' AND end_grade = 'I' THEN 'investment_grade_like'
                WHEN begin_grade = 'H' AND end_grade = 'H' THEN 'high_yield_like'
                ELSE 'unknown_or_mixed_grade'
            END AS grade_category,
            begin_grade = 'I' AND end_grade = 'I' AS investment_grade_like_flag,
            begin_grade = 'H' AND end_grade = 'H' AS high_yield_like_flag,
            NOT (
                (begin_grade = 'I' AND end_grade = 'I')
                OR (begin_grade = 'H' AND end_grade = 'H')
            ) AS unknown_grade_flag,
            (
                (begin_grade = 'I' AND end_grade = 'I')
                OR (begin_grade = 'H' AND end_grade = 'H')
            ) AS known_grade_flag,
            CASE
                WHEN upper(coalesce(begin_ind_144a, '')) = 'Y'
                     OR upper(coalesce(end_ind_144a, '')) = 'Y'
                    THEN '144A_Y'
                WHEN upper(coalesce(begin_ind_144a, '')) = 'N'
                     AND upper(coalesce(end_ind_144a, '')) = 'N'
                    THEN 'non_144A'
                ELSE 'unknown_or_mixed_144A'
            END AS ind_144a_category,
            (
                upper(coalesce(begin_ind_144a, '')) = 'Y'
                OR upper(coalesce(end_ind_144a, '')) = 'Y'
            ) AS any_144a_y_flag,
            (
                nullif(trim(coalesce(cast(begin_cpn_rt AS varchar), '')), '') IS NOT NULL
                AND nullif(trim(coalesce(cast(end_cpn_rt AS varchar), '')), '') IS NOT NULL
                AND nullif(trim(coalesce(begin_cpn_type_cd, '')), '') IS NOT NULL
                AND nullif(trim(coalesce(end_cpn_type_cd, '')), '') IS NOT NULL
            ) AS coupon_fields_present_flag,
            (
                {maturity_flag}
                AND {rf_flag}
                AND {treasury_flag}
            ) AS rf_treasury_maturity_present_flag
        FROM raw_returns
        """.format(
            maturity_flag=bool_sql("maturity_join_available_flag"),
            rf_flag=bool_sql("rf1m_available_flag"),
            treasury_flag=bool_sql("treasury_return_available_flag"),
        )
    )


def sample_period_union_sql(source_view: str = "enriched_returns") -> str:
    return "\nUNION ALL\n".join(
        f"""
        SELECT
            {qstr(period_name)} AS sample_period,
            *
        FROM {source_view}
        WHERE year_month BETWEEN {qstr(start)} AND {qstr(end)}
        """
        for period_name, start, end in SAMPLE_PERIODS
    )


def create_sample_variant_view(con: duckdb.DuckDBPyConnection) -> None:
    variant_specs = [
        (
            "baseline_available",
            "baseline_median_w5_10_200",
            "policy_variant = 'baseline_median_w5_10_200'",
            None,
        ),
        (
            "baseline_non_extreme_total_return",
            "baseline_median_w5_10_200_non_extreme",
            "policy_variant = 'baseline_median_w5_10_200_non_extreme'",
            None,
        ),
        (
            "baseline_excess_non_extreme_simple_rf1m",
            "baseline_median_w5_10_200",
            "policy_variant = 'baseline_median_w5_10_200' AND ABS(simple_rf1m_excess_return_candidate) <= 0.5",
            None,
        ),
        (
            "baseline_excess_non_extreme_treasury_matched",
            "baseline_median_w5_10_200",
            "policy_variant = 'baseline_median_w5_10_200' AND ABS(treasury_tenor_matched_excess_return_candidate) <= 0.5",
            None,
        ),
        (
            "baseline_no_144a",
            "baseline_median_w5_10_200",
            "policy_variant = 'baseline_median_w5_10_200' AND NOT any_144a_y_flag",
            None,
        ),
        (
            "baseline_investment_grade_like",
            "baseline_median_w5_10_200",
            "policy_variant = 'baseline_median_w5_10_200' AND investment_grade_like_flag",
            None,
        ),
        (
            "baseline_high_yield_like",
            "baseline_median_w5_10_200",
            "policy_variant = 'baseline_median_w5_10_200' AND high_yield_like_flag",
            None,
        ),
        (
            "baseline_known_grade",
            "baseline_median_w5_10_200",
            "policy_variant = 'baseline_median_w5_10_200' AND known_grade_flag",
            None,
        ),
        (
            "baseline_known_coupon_grade_maturity",
            "baseline_median_w5_10_200",
            """
            policy_variant = 'baseline_median_w5_10_200'
            AND known_grade_flag
            AND coupon_fields_present_flag
            AND rf_treasury_maturity_present_flag
            """,
            None,
        ),
        (
            "baseline_target_reconciliation_candidate",
            "baseline_median_w5_10_200",
            """
            policy_variant = 'baseline_median_w5_10_200'
            AND rf_treasury_maturity_present_flag
            AND known_grade_flag
            AND ABS(total_return_candidate) <= 0.5
            AND ABS(simple_rf1m_excess_return_candidate) <= 0.5
            AND ABS(treasury_tenor_matched_excess_return_candidate) <= 0.5
            """,
            "paper_target_period",
        ),
    ]
    unions: list[str] = []
    for sample_variant, output_policy, condition, sample_period_only in variant_specs:
        period_filter = (
            f"AND sample_period = {qstr(sample_period_only)}"
            if sample_period_only
            else ""
        )
        unions.append(
            f"""
            SELECT
                sample_period,
                {qstr(output_policy)} AS policy_variant,
                {qstr(sample_variant)} AS sample_variant,
                *
            FROM sample_returns
            WHERE {condition}
            {period_filter}
            """
        )
    con.execute(f"CREATE OR REPLACE TEMP VIEW sample_variants AS {' UNION ALL '.join(unions)}")


def common_count_select() -> str:
    return f"""
        COUNT(*) AS n_rows,
        COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
        COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id,
        COUNT(DISTINCT year_month) AS n_year_months,
        COUNT(DISTINCT cusip_id || '|' || year_month) AS n_unique_cusip_months,
        SUM(CASE WHEN {bool_sql('total_return_extreme_flag')} THEN 1 ELSE 0 END) AS n_total_return_extreme,
        SUM(CASE WHEN {bool_sql('simple_rf1m_excess_return_extreme_flag')} THEN 1 ELSE 0 END) AS n_simple_rf1m_excess_extreme,
        SUM(CASE WHEN {bool_sql('treasury_tenor_matched_excess_return_extreme_flag')} THEN 1 ELSE 0 END) AS n_treasury_matched_excess_extreme,
        SUM(CASE WHEN any_144a_y_flag THEN 1 ELSE 0 END) AS n_144a_y,
        SUM(CASE WHEN known_grade_flag THEN 1 ELSE 0 END) AS n_known_grade,
        SUM(CASE WHEN investment_grade_like_flag THEN 1 ELSE 0 END) AS n_investment_grade_like,
        SUM(CASE WHEN high_yield_like_flag THEN 1 ELSE 0 END) AS n_high_yield_like,
        SUM(CASE WHEN unknown_grade_flag THEN 1 ELSE 0 END) AS n_unknown_grade,
        SUM(CASE WHEN matched_treasury_tenor = '30Y' THEN 1 ELSE 0 END) AS n_30y_tenor,
        SUM(CASE WHEN {bool_sql('"2009_01_30y_treasury_warning_flag"')} THEN 1 ELSE 0 END) AS n_2009_01_30y_warning_tenor
    """


def distribution_query_for_fields(
    fields: list[str], source_view: str, where_clause: str, order_sql: str
) -> str:
    selects = []
    for field in fields:
        selects.append(
            f"""
            SELECT
                {qstr(field)} AS variable,
                COUNT({field}) AS n,
                MIN({field}) AS min,
                quantile_cont({field}, 0.01) AS p01,
                quantile_cont({field}, 0.05) AS p05,
                median({field}) AS median,
                AVG({field}) AS mean,
                quantile_cont({field}, 0.95) AS p95,
                quantile_cont({field}, 0.99) AS p99,
                MAX({field}) AS max,
                STDDEV_SAMP({field}) AS std
            FROM {source_view}
            WHERE {where_clause}
            """
        )
    return f"SELECT * FROM ({' UNION ALL '.join(selects)}) ORDER BY {order_sql}"


def write_reports(con: duckdb.DuckDBPyConnection, output_dir: Path, outlier_sample_size: int) -> None:
    con.execute(f"CREATE OR REPLACE TEMP VIEW sample_returns AS {sample_period_union_sql()}")
    create_sample_variant_view(con)

    write_query_report(
        con,
        output_dir / "sample_variant_counts.csv",
        f"""
        SELECT
            sample_period,
            policy_variant,
            sample_variant,
            {common_count_select()},
            COUNT(*) - {PAPER_ROWS} AS difference_vs_paper_144933_rows,
            COUNT(*) * 1.0 / {PAPER_ROWS} AS ratio_vs_paper_144933_rows,
            COUNT(DISTINCT cusip_id) - {PAPER_BONDS} AS difference_vs_paper_4380_bonds
        FROM sample_variants
        GROUP BY sample_period, policy_variant, sample_variant
        ORDER BY sample_period, policy_variant, sample_variant
        """,
    )

    write_query_report(
        con,
        output_dir / "sample_variant_by_year.csv",
        f"""
        SELECT
            sample_year AS year,
            sample_period,
            policy_variant,
            sample_variant,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
            COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id,
            SUM(CASE WHEN {bool_sql('total_return_extreme_flag')} THEN 1 ELSE 0 END) AS n_extreme_total_return,
            SUM(CASE WHEN {bool_sql('simple_rf1m_excess_return_extreme_flag')} THEN 1 ELSE 0 END) AS n_extreme_simple_rf1m,
            SUM(CASE WHEN {bool_sql('treasury_tenor_matched_excess_return_extreme_flag')} THEN 1 ELSE 0 END) AS n_extreme_treasury_matched,
            median(total_return_candidate) AS median_total_return,
            median(simple_rf1m_excess_return_candidate) AS median_simple_rf1m_excess_return,
            median(treasury_tenor_matched_excess_return_candidate) AS median_treasury_matched_excess_return,
            AVG(total_return_candidate) AS mean_total_return,
            AVG(simple_rf1m_excess_return_candidate) AS mean_simple_rf1m_excess_return,
            AVG(treasury_tenor_matched_excess_return_candidate) AS mean_treasury_matched_excess_return
        FROM sample_variants
        GROUP BY sample_year, sample_period, policy_variant, sample_variant
        ORDER BY sample_year, sample_period, policy_variant, sample_variant
        """,
    )

    write_query_report(
        con,
        output_dir / "baseline_policy_distribution.csv",
        distribution_query_for_fields(
            RETURN_DISTRIBUTION_FIELDS,
            "enriched_returns",
            "policy_variant = 'baseline_median_w5_10_200' AND year_month BETWEEN '2003-08' AND '2020-09'",
            "variable",
        ),
    )

    write_query_report(
        con,
        output_dir / "grade_144a_tenor_breakdown.csv",
        f"""
        SELECT
            grade_category,
            ind_144a_category AS "144A_category",
            matched_treasury_tenor AS treasury_tenor,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
            median(total_return_candidate) AS median_total_return,
            median(simple_rf1m_excess_return_candidate) AS median_simple_rf1m_excess_return,
            median(treasury_tenor_matched_excess_return_candidate) AS median_treasury_matched_excess_return,
            SUM(CASE WHEN {bool_sql('total_return_extreme_flag')} THEN 1 ELSE 0 END) AS n_extreme_total_return,
            SUM(CASE WHEN {bool_sql('simple_rf1m_excess_return_extreme_flag')} THEN 1 ELSE 0 END) AS n_extreme_simple_rf1m,
            SUM(CASE WHEN {bool_sql('treasury_tenor_matched_excess_return_extreme_flag')} THEN 1 ELSE 0 END) AS n_extreme_treasury_matched
        FROM enriched_returns
        WHERE policy_variant = 'baseline_median_w5_10_200'
          AND year_month BETWEEN '2003-08' AND '2020-09'
        GROUP BY grade_category, ind_144a_category, matched_treasury_tenor
        ORDER BY grade_category, ind_144a_category, matched_treasury_tenor
        """,
    )

    write_query_report(
        con,
        output_dir / "paper_anchor_comparison.csv",
        f"""
        SELECT
            sample_period,
            policy_variant,
            sample_variant,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
            COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id,
            {PAPER_ROWS} AS paper_rows,
            {PAPER_BONDS} AS paper_unique_bonds,
            COUNT(*) - {PAPER_ROWS} AS row_difference,
            COUNT(DISTINCT cusip_id) - {PAPER_BONDS} AS bond_difference,
            'Likely remaining filters include characteristic availability, firm linkage, duration/spread/OAS proxies, factor-characteristic requirements, and vendor differences.' AS notes
        FROM sample_variants
        GROUP BY sample_period, policy_variant, sample_variant
        ORDER BY sample_period, policy_variant, sample_variant
        """,
    )

    write_query_report(
        con,
        output_dir / "return_summary_table_candidate.csv",
        f"""
        SELECT
            policy_variant,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
            AVG(total_return_candidate) AS mean_total_return,
            STDDEV_SAMP(total_return_candidate) AS std_total_return,
            AVG(rf1m_monthly_return_duration) AS mean_rf1m_return,
            STDDEV_SAMP(rf1m_monthly_return_duration) AS std_rf1m_return,
            AVG(simple_rf1m_excess_return_candidate) AS mean_simple_rf1m_excess_return,
            STDDEV_SAMP(simple_rf1m_excess_return_candidate) AS std_simple_rf1m_excess_return,
            AVG(matched_treasury_monthly_return) AS mean_matched_treasury_return,
            STDDEV_SAMP(matched_treasury_monthly_return) AS std_matched_treasury_return,
            AVG(treasury_tenor_matched_excess_return_candidate) AS mean_treasury_matched_excess_return,
            STDDEV_SAMP(treasury_tenor_matched_excess_return_candidate) AS std_treasury_matched_excess_return,
            quantile_cont(total_return_candidate, 0.05) AS p05_total_return,
            median(total_return_candidate) AS p50_total_return,
            quantile_cont(total_return_candidate, 0.95) AS p95_total_return,
            quantile_cont(simple_rf1m_excess_return_candidate, 0.05) AS p05_simple_rf1m_excess_return,
            median(simple_rf1m_excess_return_candidate) AS p50_simple_rf1m_excess_return,
            quantile_cont(simple_rf1m_excess_return_candidate, 0.95) AS p95_simple_rf1m_excess_return,
            quantile_cont(treasury_tenor_matched_excess_return_candidate, 0.05) AS p05_treasury_matched_excess_return,
            median(treasury_tenor_matched_excess_return_candidate) AS p50_treasury_matched_excess_return,
            quantile_cont(treasury_tenor_matched_excess_return_candidate, 0.95) AS p95_treasury_matched_excess_return
        FROM enriched_returns
        WHERE year_month BETWEEN '2003-08' AND '2020-09'
          AND policy_variant IN ({",".join(qstr(policy) for policy in RETURN_SUMMARY_POLICIES)})
        GROUP BY policy_variant
        ORDER BY {policy_order_sql()}
        """,
    )

    write_query_report(
        con,
        output_dir / "sample_reconciliation_outlier_sample.csv",
        f"""
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            total_return_candidate,
            simple_rf1m_excess_return_candidate,
            treasury_tenor_matched_excess_return_candidate,
            rf1m_monthly_return_duration,
            matched_treasury_tenor,
            matched_treasury_monthly_return,
            remaining_maturity_years,
            begin_grade,
            end_grade,
            begin_ind_144a,
            end_ind_144a,
            begin_cpn_type_cd,
            end_cpn_type_cd,
            total_return_extreme_flag,
            simple_rf1m_excess_return_extreme_flag,
            treasury_tenor_matched_excess_return_extreme_flag
        FROM enriched_returns
        WHERE policy_variant = 'baseline_median_w5_10_200'
          AND year_month BETWEEN '2003-08' AND '2020-09'
          AND (
            {bool_sql('total_return_extreme_flag')}
            OR {bool_sql('simple_rf1m_excess_return_extreme_flag')}
            OR {bool_sql('treasury_tenor_matched_excess_return_extreme_flag')}
            OR unknown_grade_flag
            OR any_144a_y_flag
            OR matched_treasury_tenor = '30Y'
            OR {bool_sql('"2009_01_30y_treasury_warning_flag"')}
          )
        ORDER BY
            {bool_sql('"2009_01_30y_treasury_warning_flag"')} DESC,
            GREATEST(
                ABS(COALESCE(total_return_candidate, 0)),
                ABS(COALESCE(simple_rf1m_excess_return_candidate, 0)),
                ABS(COALESCE(treasury_tenor_matched_excess_return_candidate, 0))
            ) DESC,
            year_month
        LIMIT {int(outlier_sample_size)}
        """,
    )


def write_design_memo(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    baseline = fetch_one(
        con,
        """
        SELECT
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
            COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id,
            AVG(simple_rf1m_excess_return_candidate) AS mean_simple_rf1m_excess_return,
            AVG(treasury_tenor_matched_excess_return_candidate) AS mean_treasury_matched_excess_return,
            median(simple_rf1m_excess_return_candidate) AS median_simple_rf1m_excess_return,
            median(treasury_tenor_matched_excess_return_candidate) AS median_treasury_matched_excess_return
        FROM enriched_returns
        WHERE policy_variant = 'baseline_median_w5_10_200'
          AND year_month BETWEEN '2003-08' AND '2020-09'
        """,
    )
    reconciliation = fetch_one(
        con,
        """
        SELECT
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
            COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id
        FROM sample_variants
        WHERE sample_period = 'paper_target_period'
          AND sample_variant = 'baseline_target_reconciliation_candidate'
        """,
    )
    text = f"""# WRDS TRACE Replication Sample Design Memo

Validated candidate layers now exist for total returns and excess returns across
six policy variants from 2002-08 through 2020-09. This audit is read-only and
does not create a final panel.

Paper anchor:
- target period: 2003-08 through 2020-09
- rows: {PAPER_ROWS:,}
- unique bonds: {PAPER_BONDS:,}

Target-period baseline candidate:
- rows: {to_int(baseline['n_rows']):,}
- unique CUSIPs: {to_int(baseline['n_unique_cusip_id']):,}
- unique symbols: {to_int(baseline['n_unique_bond_sym_id']):,}
- median simple RF1M excess return: {baseline['median_simple_rf1m_excess_return']}
- median Treasury-matched excess return: {baseline['median_treasury_matched_excess_return']}

Target reconciliation candidate:
- rows: {to_int(reconciliation['n_rows']):,}
- unique CUSIPs: {to_int(reconciliation['n_unique_cusip_id']):,}
- unique symbols: {to_int(reconciliation['n_unique_bond_sym_id']):,}

Baseline policy:
The baseline should remain `median_w5 + 10-200 + available` for now. It is the
most stable central candidate and keeps all diagnostics needed for later
filters.

Excess-return candidate:
Both simple RF1M and Treasury tenor-matched excess returns should be carried
forward as candidates. The Treasury-matched version is closer to a duration
hedge proxy, while the simple RF1M version is easier to audit and interpret.

Why counts remain larger than the paper anchor:
- no firm linkage filter has been applied
- no CRSP/Compustat characteristic screens have been applied
- rating/grade treatment is still diagnostic, not final
- duration, spread, OAS, and DtS proxies have not been converted into final screens
- factor-characteristic availability requirements are not yet applied
- vendor and construction differences remain possible

Recommended next coding step:
Perform another read-only audit for firm linkage and characteristic availability
inputs before constructing any final single-policy panel or scaled returns.
"""
    write_text(output_dir / "wrds_trace_replication_sample_design_memo.md", text)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = read_manifest(args.manifest)
    paths = manifest_paths(manifest_rows)
    con = duckdb.connect()
    configure_duckdb(con, args)
    create_base_views(con, paths)
    con.execute(f"CREATE OR REPLACE TEMP VIEW sample_returns AS {sample_period_union_sql()}")
    create_sample_variant_view(con)
    write_reports(con, args.output_dir, args.outlier_sample_size)
    write_design_memo(con, args.output_dir)

    baseline = fetch_one(
        con,
        """
        SELECT
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
            COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id,
            median(simple_rf1m_excess_return_candidate) AS median_simple_rf1m_excess_return,
            AVG(simple_rf1m_excess_return_candidate) AS mean_simple_rf1m_excess_return,
            median(treasury_tenor_matched_excess_return_candidate) AS median_treasury_matched_excess_return,
            AVG(treasury_tenor_matched_excess_return_candidate) AS mean_treasury_matched_excess_return
        FROM enriched_returns
        WHERE policy_variant = 'baseline_median_w5_10_200'
          AND year_month BETWEEN '2003-08' AND '2020-09'
        """,
    )
    non_extreme = fetch_one(
        con,
        """
        SELECT
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
            COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id
        FROM enriched_returns
        WHERE policy_variant = 'baseline_median_w5_10_200_non_extreme'
          AND year_month BETWEEN '2003-08' AND '2020-09'
        """,
    )
    reconciliation = fetch_one(
        con,
        """
        SELECT
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_id) AS n_unique_cusip_id
        FROM sample_variants
        WHERE sample_period = 'paper_target_period'
          AND sample_variant = 'baseline_target_reconciliation_candidate'
        """,
    )

    print("\nWRDS TRACE replication sample audit complete.")
    print(
        "Target baseline rows/CUSIPs/symbols: "
        f"{to_int(baseline['n_rows']):,} / "
        f"{to_int(baseline['n_unique_cusip_id']):,} / "
        f"{to_int(baseline['n_unique_bond_sym_id']):,}"
    )
    print(
        "Target non-extreme total-return rows/CUSIPs/symbols: "
        f"{to_int(non_extreme['n_rows']):,} / "
        f"{to_int(non_extreme['n_unique_cusip_id']):,} / "
        f"{to_int(non_extreme['n_unique_bond_sym_id']):,}"
    )
    print(
        "Baseline simple RF1M excess median/mean: "
        f"{baseline['median_simple_rf1m_excess_return']} / "
        f"{baseline['mean_simple_rf1m_excess_return']}"
    )
    print(
        "Baseline Treasury-matched excess median/mean: "
        f"{baseline['median_treasury_matched_excess_return']} / "
        f"{baseline['mean_treasury_matched_excess_return']}"
    )
    print(
        "Paper anchor comparison, reconciliation candidate rows/CUSIPs: "
        f"{to_int(reconciliation['n_rows']):,} / "
        f"{to_int(reconciliation['n_unique_cusip_id']):,}; "
        f"paper anchor {PAPER_ROWS:,} / {PAPER_BONDS:,}"
    )
    print(
        "Recommendation: audit firm linkage and characteristic availability inputs before "
        "any final panel or scaled-return construction."
    )
    print(f"Output folder: {args.output_dir}")


if __name__ == "__main__":
    main()
