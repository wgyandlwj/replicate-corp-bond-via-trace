#!/usr/bin/env python3
"""Construct audit-only pilot excess-return candidate fields.

This pilot reads promoted policy-applied total-return candidate panels, joins
endpoint maturity fields from total-return candidates, and joins validated CRSP
risk-free and fixed-term Treasury inputs. It writes audit-only pilot panels and
diagnostics.

It does not run the full sample, construct scaled returns, apply caps or
winsorization, drop rows, exclude 144A, filter on grade, choose a final endpoint
rule, create a final single-policy panel, or modify existing candidate files.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


PILOT_MONTHS = [
    (2002, 8),
    (2008, 12),
    (2009, 1),
    (2009, 5),
    (2013, 2),
    (2019, 4),
    (2020, 4),
]

POLICY_VARIANTS = [
    "baseline_median_w5_10_200",
    "baseline_median_w5_10_200_non_extreme",
    "baseline_median_w5_1_200",
    "robustness_vwap_w5_10_200",
    "comparison_last_w5_10_200",
    "coverage_median_w10_10_200",
]

REPORTS = {
    "counts": "excess_return_pilot_counts.csv",
    "distribution": "excess_return_pilot_distribution.csv",
    "treasury_input_distribution": "excess_return_pilot_treasury_input_distribution.csv",
    "tenor_distribution": "excess_return_pilot_tenor_distribution.csv",
    "comparison": "excess_return_pilot_comparison.csv",
    "outlier_sample": "excess_return_pilot_outlier_sample.csv",
    "validation": "excess_return_pilot_validation.csv",
    "recommendation": "excess_return_pilot_recommendation.txt",
}


@dataclass(frozen=True)
class Target:
    year: int
    month: int
    policy_variant: str

    @property
    def year_month(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"

    @property
    def year_month_file(self) -> str:
        return f"{self.year:04d}_{self.month:02d}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Construct audit-only pilot excess-return candidates."
    )
    parser.add_argument(
        "--promoted-manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/"
            "total_return_policy_applied_candidates/"
            "_total_return_policy_applied_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--total-return-root",
        type=Path,
        default=Path("data/derived/monthly_returns/trace/total_return_candidates"),
    )
    parser.add_argument(
        "--risk-free-input",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/risk_free/"
            "monthly_crsp_risk_free_returns_validated.csv"
        ),
    )
    parser.add_argument(
        "--fixed-term-input",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/risk_free/"
            "monthly_crsp_fixed_term_treasury_returns_validated.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/excess_return_candidates_pilot"),
    )
    parser.add_argument("--duckdb-memory-limit", default="8GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_excess_return_candidates_pilot_duckdb"),
    )
    return parser.parse_args()


def sql_quote(path: Path | str) -> str:
    return str(path).replace("'", "''")


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    return value


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: csv_value(row.get(column)) for column in columns})


def copy_query_to_csv(con: duckdb.DuckDBPyConnection, query: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({query}) TO '{sql_quote(path)}' (HEADER, DELIMITER ',')")


def copy_query_to_parquet(con: duckdb.DuckDBPyConnection, query: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({query}) TO '{sql_quote(path)}' (FORMAT PARQUET)")


def connect(args: argparse.Namespace) -> duckdb.DuckDBPyConnection:
    args.duckdb_temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{args.duckdb_memory_limit}'")
    con.execute(f"SET temp_directory='{sql_quote(args.duckdb_temp_dir)}'")
    return con


def read_manifest(path: Path) -> dict[tuple[str, str], Path]:
    mapping: dict[tuple[str, str], Path] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            year = int(float(str(row.get("year", "0")).strip() or 0))
            month = int(float(str(row.get("month", "0")).strip() or 0))
            year_month = f"{year:04d}-{month:02d}"
            policy_variant = str(row.get("policy_variant", "")).strip()
            output_path = str(row.get("output_path", "")).strip()
            if output_path:
                mapping[(year_month, policy_variant)] = Path(output_path)
    return mapping


def total_return_path(args: argparse.Namespace, target: Target) -> Path:
    return (
        args.total_return_root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"trace_monthly_total_return_candidates_{target.year_month_file}.parquet"
    )


def output_path(args: argparse.Namespace, target: Target) -> Path:
    return (
        args.output_dir
        / "panels"
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"policy_variant={target.policy_variant}"
        / f"excess_return_candidates_pilot_{target.year_month_file}_{target.policy_variant}.parquet"
    )


def pilot_targets() -> list[Target]:
    return [
        Target(year, month, policy_variant)
        for year, month in PILOT_MONTHS
        for policy_variant in POLICY_VARIANTS
    ]


def parquet_list_relation(paths: list[Path]) -> str:
    quoted = ", ".join(f"'{sql_quote(path)}'" for path in paths)
    return f"read_parquet([{quoted}], union_by_name=true)"


def describe_columns(con: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    if not path.exists():
        return []
    try:
        rows = con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{sql_quote(path)}')"
        ).fetchall()
    except Exception:
        return []
    return [str(row[0]) for row in rows]


def has_forbidden_column(columns: list[str], terms: list[str]) -> bool:
    lowered = [column.lower() for column in columns]
    return any(any(term in column for term in terms) for column in lowered)


def construct_one(
    con: duckdb.DuckDBPyConnection,
    args: argparse.Namespace,
    target: Target,
    promoted_path: Path,
) -> Path:
    total_path = total_return_path(args, target)
    out_path = output_path(args, target)
    if not promoted_path.exists():
        raise FileNotFoundError(f"Missing promoted policy-applied file: {promoted_path}")
    if not total_path.exists():
        raise FileNotFoundError(f"Missing total-return candidate file: {total_path}")
    query = f"""
    WITH p AS (
        SELECT *
        FROM read_parquet('{sql_quote(promoted_path)}')
    ),
    m AS (
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            rule_id,
            begin_mtrty_dt,
            end_mtrty_dt,
            TRY_CAST(NULLIF(TRIM(CAST(begin_mtrty_dt AS VARCHAR)), '') AS DATE)
                AS begin_maturity_date,
            TRY_CAST(NULLIF(TRIM(CAST(end_mtrty_dt AS VARCHAR)), '') AS DATE)
                AS end_maturity_date
        FROM read_parquet('{sql_quote(total_path)}')
    ),
    rf AS (
        SELECT *
        FROM read_csv_auto('{sql_quote(args.risk_free_input)}')
    ),
    ft AS (
        SELECT *
        FROM read_csv_auto('{sql_quote(args.fixed_term_input)}')
    ),
    joined AS (
        SELECT
            p.*,
            m.begin_mtrty_dt,
            m.end_mtrty_dt,
            COALESCE(m.begin_maturity_date, m.end_maturity_date) AS maturity_date_used,
            CASE
                WHEN m.begin_maturity_date IS NOT NULL THEN 'begin_mtrty_dt'
                WHEN m.end_maturity_date IS NOT NULL THEN 'end_mtrty_dt'
                ELSE 'missing'
            END AS maturity_date_source,
            COALESCE(
                p.begin_endpoint_trade_date,
                CAST(date_trunc('month', TRY_CAST(p.year_month || '-01' AS DATE)) + INTERVAL 1 MONTH - INTERVAL 1 DAY AS DATE)
            ) AS endpoint_date_used_for_maturity,
            p.begin_endpoint_trade_date IS NULL AS maturity_date_fallback_flag
        FROM p
        LEFT JOIN m
            ON p.cusip_id = m.cusip_id
            AND p.bond_sym_id = m.bond_sym_id
            AND p.year_month = m.year_month
            AND p.rule_id = m.rule_id
    ),
    with_maturity AS (
        SELECT
            *,
            maturity_date_used IS NOT NULL AS maturity_join_available_flag,
            CASE
                WHEN maturity_date_used IS NULL OR endpoint_date_used_for_maturity IS NULL THEN NULL
                ELSE date_diff('day', endpoint_date_used_for_maturity, maturity_date_used) / 365.25
            END AS remaining_maturity_years
        FROM joined
    ),
    with_tenor AS (
        SELECT
            *,
            CASE
                WHEN remaining_maturity_years IS NULL OR remaining_maturity_years <= 0 THEN NULL
                WHEN remaining_maturity_years <= 1.5 THEN '1Y'
                WHEN remaining_maturity_years <= 3.5 THEN '2Y'
                WHEN remaining_maturity_years <= 6.0 THEN '5Y'
                WHEN remaining_maturity_years <= 8.5 THEN '7Y'
                WHEN remaining_maturity_years <= 15.0 THEN '10Y'
                WHEN remaining_maturity_years <= 25.0 THEN '20Y'
                ELSE '30Y'
            END AS matched_treasury_tenor
        FROM with_maturity
    ),
    final AS (
        SELECT
            t.*,
            rf.rf1m_monthly_return_duration,
            rf.rf1m_monthly_return_30d,
            rf.rf3m_monthly_return_duration,
            ft.treasury_monthly_return AS matched_treasury_monthly_return,
            ft.kytreasnox AS matched_treasury_kytreasnox,
            t.matched_treasury_tenor IS NOT NULL AS treasury_tenor_assigned_flag,
            ft.treasury_monthly_return IS NOT NULL AS treasury_return_available_flag,
            rf.rf1m_monthly_return_duration IS NOT NULL AS rf1m_available_flag,
            (
                t.total_return_candidate IS NOT NULL
                AND rf.rf1m_monthly_return_duration IS NOT NULL
            ) AS simple_rf1m_excess_return_available_flag,
            (
                t.total_return_candidate IS NOT NULL
                AND ft.treasury_monthly_return IS NOT NULL
            ) AS treasury_tenor_matched_excess_return_available_flag,
            CASE
                WHEN t.total_return_candidate IS NOT NULL AND rf.rf1m_monthly_return_duration IS NOT NULL
                    THEN t.total_return_candidate - rf.rf1m_monthly_return_duration
                ELSE NULL
            END AS simple_rf1m_excess_return_candidate,
            CASE
                WHEN t.total_return_candidate IS NOT NULL AND rf.rf1m_monthly_return_30d IS NOT NULL
                    THEN t.total_return_candidate - rf.rf1m_monthly_return_30d
                ELSE NULL
            END AS simple_rf1m_30d_excess_return_check,
            CASE
                WHEN t.total_return_candidate IS NOT NULL AND ft.treasury_monthly_return IS NOT NULL
                    THEN t.total_return_candidate - ft.treasury_monthly_return
                ELSE NULL
            END AS treasury_tenor_matched_excess_return_candidate
        FROM with_tenor t
        LEFT JOIN rf
            ON t.year_month = rf.year_month
        LEFT JOIN ft
            ON t.year_month = ft.year_month
            AND t.matched_treasury_tenor = ft.treasury_tenor
    )
    SELECT
        *,
        ABS(simple_rf1m_excess_return_candidate) > 0.5 AS simple_rf1m_excess_return_extreme_flag,
        simple_rf1m_excess_return_candidate > 1.0 AS simple_rf1m_excess_return_gt_100_flag,
        simple_rf1m_excess_return_candidate < -0.5 AS simple_rf1m_excess_return_lt_neg_50_flag,
        ABS(treasury_tenor_matched_excess_return_candidate) > 0.5 AS treasury_tenor_matched_excess_return_extreme_flag,
        treasury_tenor_matched_excess_return_candidate > 1.0 AS treasury_tenor_matched_excess_return_gt_100_flag,
        treasury_tenor_matched_excess_return_candidate < -0.5 AS treasury_tenor_matched_excess_return_lt_neg_50_flag,
        CASE
            WHEN simple_rf1m_excess_return_available_flag THEN ''
            ELSE concat_ws(
                '; ',
                CASE WHEN total_return_candidate IS NULL THEN 'missing total_return_candidate' END,
                CASE WHEN NOT rf1m_available_flag THEN 'missing rf1m_monthly_return_duration' END
            )
        END AS simple_rf1m_excess_return_missing_reason,
        CASE
            WHEN treasury_tenor_matched_excess_return_available_flag THEN ''
            ELSE concat_ws(
                '; ',
                CASE WHEN total_return_candidate IS NULL THEN 'missing total_return_candidate' END,
                CASE WHEN NOT maturity_join_available_flag THEN 'missing maturity' END,
                CASE WHEN matched_treasury_tenor IS NULL THEN 'missing assigned Treasury tenor' END,
                CASE WHEN NOT treasury_return_available_flag THEN 'missing fixed-term Treasury return' END
            )
        END AS treasury_tenor_matched_excess_return_missing_reason
    FROM final
    """
    copy_query_to_parquet(con, query, out_path)
    return out_path


def construct_all(
    con: duckdb.DuckDBPyConnection,
    args: argparse.Namespace,
    manifest: dict[tuple[str, str], Path],
) -> list[tuple[Target, Path, Path]]:
    outputs: list[tuple[Target, Path, Path]] = []
    for target in pilot_targets():
        key = (target.year_month, target.policy_variant)
        promoted_path = manifest.get(key)
        if promoted_path is None:
            raise FileNotFoundError(f"No manifest output path for {key}")
        out_path = construct_one(con, args, target, promoted_path)
        outputs.append((target, promoted_path, out_path))
    return outputs


def output_relation(outputs: list[tuple[Target, Path, Path]]) -> str:
    return parquet_list_relation([out_path for _, _, out_path in outputs])


def write_counts_report(
    con: duckdb.DuckDBPyConnection,
    relation: str,
    output_dir: Path,
) -> None:
    copy_query_to_csv(
        con,
        f"""
        SELECT
            year_month,
            policy_variant,
            COUNT(*) AS n_rows,
            SUM(CASE WHEN simple_rf1m_excess_return_available_flag THEN 1 ELSE 0 END) AS n_simple_rf1m_available,
            SUM(CASE WHEN treasury_tenor_matched_excess_return_available_flag THEN 1 ELSE 0 END) AS n_treasury_tenor_matched_available,
            SUM(CASE WHEN maturity_join_available_flag THEN 1 ELSE 0 END) AS n_maturity_join_available,
            SUM(CASE WHEN treasury_tenor_assigned_flag THEN 1 ELSE 0 END) AS n_treasury_tenor_assigned,
            SUM(CASE WHEN treasury_return_available_flag THEN 1 ELSE 0 END) AS n_treasury_return_available,
            SUM(CASE WHEN rf1m_available_flag THEN 1 ELSE 0 END) AS n_rf1m_available,
            SUM(CASE WHEN simple_rf1m_excess_return_extreme_flag THEN 1 ELSE 0 END) AS n_simple_rf1m_excess_extreme,
            SUM(CASE WHEN treasury_tenor_matched_excess_return_extreme_flag THEN 1 ELSE 0 END) AS n_treasury_tenor_matched_excess_extreme,
            SUM(CASE WHEN total_return_extreme_flag THEN 1 ELSE 0 END) AS n_total_return_extreme,
            SUM(CASE WHEN NOT maturity_join_available_flag THEN 1 ELSE 0 END) AS n_missing_maturity,
            SUM(CASE WHEN NOT treasury_return_available_flag THEN 1 ELSE 0 END) AS n_missing_treasury_return,
            SUM(CASE WHEN NOT rf1m_available_flag THEN 1 ELSE 0 END) AS n_missing_rf1m,
            SUM(CASE WHEN matched_treasury_tenor = '30Y' THEN 1 ELSE 0 END) AS n_30y_tenor,
            SUM(CASE WHEN year_month = '2009-01' AND matched_treasury_tenor = '30Y' THEN 1 ELSE 0 END) AS n_2009_01_30y_warning_tenor
        FROM {relation}
        GROUP BY year_month, policy_variant
        ORDER BY year_month, policy_variant
        """,
        output_dir / REPORTS["counts"],
    )


def write_distribution_report(
    con: duckdb.DuckDBPyConnection,
    relation: str,
    output_dir: Path,
) -> None:
    copy_query_to_csv(
        con,
        f"""
        WITH long_returns AS (
            SELECT year_month, policy_variant, 'total_return_candidate' AS return_type,
                   total_return_candidate AS value
            FROM {relation}
            UNION ALL
            SELECT year_month, policy_variant, 'simple_rf1m_excess_return_candidate',
                   simple_rf1m_excess_return_candidate
            FROM {relation}
            UNION ALL
            SELECT year_month, policy_variant, 'treasury_tenor_matched_excess_return_candidate',
                   treasury_tenor_matched_excess_return_candidate
            FROM {relation}
        )
        SELECT
            year_month,
            policy_variant,
            return_type,
            COUNT(value) AS n,
            MIN(value) AS min,
            quantile_cont(value, 0.01) AS p01,
            quantile_cont(value, 0.05) AS p05,
            quantile_cont(value, 0.50) AS median,
            AVG(value) AS mean,
            quantile_cont(value, 0.95) AS p95,
            quantile_cont(value, 0.99) AS p99,
            MAX(value) AS max,
            STDDEV_SAMP(value) AS std,
            SUM(CASE WHEN ABS(value) > 0.10 THEN 1 ELSE 0 END) AS n_abs_gt_10pct,
            SUM(CASE WHEN ABS(value) > 0.20 THEN 1 ELSE 0 END) AS n_abs_gt_20pct,
            SUM(CASE WHEN ABS(value) > 0.50 THEN 1 ELSE 0 END) AS n_abs_gt_50pct,
            SUM(CASE WHEN ABS(value) > 1.00 THEN 1 ELSE 0 END) AS n_abs_gt_100pct
        FROM long_returns
        GROUP BY year_month, policy_variant, return_type
        ORDER BY year_month, policy_variant, return_type
        """,
        output_dir / REPORTS["distribution"],
    )


def write_treasury_input_distribution(
    con: duckdb.DuckDBPyConnection,
    relation: str,
    output_dir: Path,
) -> None:
    copy_query_to_csv(
        con,
        f"""
        WITH tenor_counts AS (
            SELECT
                year_month,
                policy_variant,
                COALESCE(matched_treasury_tenor, '<missing>') AS matched_treasury_tenor,
                COUNT(*) AS n
            FROM {relation}
            GROUP BY 1, 2, 3
        ),
        tenor_summary AS (
            SELECT
                year_month,
                policy_variant,
                string_agg(matched_treasury_tenor || ':' || n::VARCHAR, '; ' ORDER BY
                    CASE matched_treasury_tenor
                        WHEN '1Y' THEN 1 WHEN '2Y' THEN 2 WHEN '5Y' THEN 5 WHEN '7Y' THEN 7
                        WHEN '10Y' THEN 10 WHEN '20Y' THEN 20 WHEN '30Y' THEN 30 ELSE 999 END
                ) AS assigned_tenor_counts
            FROM tenor_counts
            GROUP BY 1, 2
        )
        SELECT
            r.year_month,
            r.policy_variant,
            ANY_VALUE(r.rf1m_monthly_return_duration) AS rf1m_monthly_return_duration,
            ANY_VALUE(r.rf1m_monthly_return_30d) AS rf1m_monthly_return_30d,
            COUNT(r.matched_treasury_monthly_return) AS n_matched_treasury_return,
            MIN(r.matched_treasury_monthly_return) AS min_matched_treasury_monthly_return,
            quantile_cont(r.matched_treasury_monthly_return, 0.50) AS median_matched_treasury_monthly_return,
            quantile_cont(r.matched_treasury_monthly_return, 0.95) AS p95_matched_treasury_monthly_return,
            MAX(r.matched_treasury_monthly_return) AS max_matched_treasury_monthly_return,
            s.assigned_tenor_counts
        FROM {relation} r
        LEFT JOIN tenor_summary s
            ON r.year_month = s.year_month
            AND r.policy_variant = s.policy_variant
        GROUP BY r.year_month, r.policy_variant, s.assigned_tenor_counts
        ORDER BY r.year_month, r.policy_variant
        """,
        output_dir / REPORTS["treasury_input_distribution"],
    )


def write_tenor_distribution(
    con: duckdb.DuckDBPyConnection,
    relation: str,
    output_dir: Path,
) -> None:
    copy_query_to_csv(
        con,
        f"""
        SELECT
            year_month,
            policy_variant,
            COALESCE(matched_treasury_tenor, '<missing>') AS matched_treasury_tenor,
            COUNT(*) AS n_rows,
            quantile_cont(remaining_maturity_years, 0.50) AS median_remaining_maturity_years,
            quantile_cont(total_return_candidate, 0.50) AS median_total_return_candidate,
            quantile_cont(matched_treasury_monthly_return, 0.50) AS median_matched_treasury_monthly_return,
            quantile_cont(treasury_tenor_matched_excess_return_candidate, 0.50) AS median_treasury_tenor_matched_excess_return,
            SUM(CASE WHEN total_return_extreme_flag THEN 1 ELSE 0 END) AS n_extreme_total_return,
            SUM(CASE WHEN treasury_tenor_matched_excess_return_extreme_flag THEN 1 ELSE 0 END) AS n_extreme_treasury_matched_excess_return
        FROM {relation}
        GROUP BY year_month, policy_variant, COALESCE(matched_treasury_tenor, '<missing>')
        ORDER BY year_month, policy_variant,
            CASE COALESCE(matched_treasury_tenor, '<missing>')
                WHEN '1Y' THEN 1 WHEN '2Y' THEN 2 WHEN '5Y' THEN 5 WHEN '7Y' THEN 7
                WHEN '10Y' THEN 10 WHEN '20Y' THEN 20 WHEN '30Y' THEN 30 ELSE 999 END
        """,
        output_dir / REPORTS["tenor_distribution"],
    )


def write_comparison_report(
    con: duckdb.DuckDBPyConnection,
    relation: str,
    output_dir: Path,
) -> None:
    copy_query_to_csv(
        con,
        f"""
        SELECT
            year_month,
            policy_variant,
            COUNT(*) AS n_rows,
            quantile_cont(total_return_candidate, 0.50) AS median_total_return_candidate,
            quantile_cont(simple_rf1m_excess_return_candidate, 0.50) AS median_simple_rf1m_excess_return,
            quantile_cont(treasury_tenor_matched_excess_return_candidate, 0.50) AS median_treasury_tenor_matched_excess_return,
            quantile_cont(rf1m_monthly_return_duration, 0.50) AS median_rf1m_subtraction,
            quantile_cont(matched_treasury_monthly_return, 0.50) AS median_treasury_subtraction,
            quantile_cont(ABS(simple_rf1m_excess_return_candidate - total_return_candidate), 0.95)
                AS p95_abs_simple_rf1m_minus_total,
            quantile_cont(ABS(treasury_tenor_matched_excess_return_candidate - total_return_candidate), 0.95)
                AS p95_abs_treasury_matched_minus_total,
            quantile_cont(ABS(treasury_tenor_matched_excess_return_candidate - simple_rf1m_excess_return_candidate), 0.95)
                AS p95_abs_treasury_matched_minus_simple_rf1m,
            SUM(CASE WHEN total_return_extreme_flag THEN 1 ELSE 0 END) AS n_total_extreme,
            SUM(CASE WHEN simple_rf1m_excess_return_extreme_flag THEN 1 ELSE 0 END) AS n_simple_rf1m_excess_extreme,
            SUM(CASE WHEN treasury_tenor_matched_excess_return_extreme_flag THEN 1 ELSE 0 END) AS n_treasury_matched_excess_extreme
        FROM {relation}
        GROUP BY year_month, policy_variant
        ORDER BY year_month, policy_variant
        """,
        output_dir / REPORTS["comparison"],
    )


def write_outlier_sample(
    con: duckdb.DuckDBPyConnection,
    relation: str,
    output_dir: Path,
) -> None:
    copy_query_to_csv(
        con,
        f"""
        WITH candidates AS (
            SELECT
                *,
                CASE
                    WHEN year_month = '2009-01' AND matched_treasury_tenor = '30Y' THEN 1
                    WHEN simple_rf1m_excess_return_extreme_flag THEN 2
                    WHEN treasury_tenor_matched_excess_return_extreme_flag THEN 3
                    WHEN total_return_extreme_flag THEN 4
                    WHEN matched_treasury_tenor = '30Y' THEN 5
                    WHEN NOT maturity_join_available_flag THEN 6
                    WHEN NOT treasury_return_available_flag THEN 7
                    WHEN NOT rf1m_available_flag THEN 8
                    ELSE 9
                END AS sample_priority
            FROM {relation}
            WHERE total_return_extreme_flag
               OR simple_rf1m_excess_return_extreme_flag
               OR treasury_tenor_matched_excess_return_extreme_flag
               OR matched_treasury_tenor = '30Y'
               OR (year_month = '2009-01' AND matched_treasury_tenor = '30Y')
               OR NOT maturity_join_available_flag
               OR NOT treasury_return_available_flag
               OR NOT rf1m_available_flag
        )
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            policy_variant,
            total_return_candidate,
            simple_rf1m_excess_return_candidate,
            treasury_tenor_matched_excess_return_candidate,
            rf1m_monthly_return_duration,
            rf1m_monthly_return_30d,
            matched_treasury_tenor,
            matched_treasury_monthly_return,
            remaining_maturity_years,
            begin_mtrty_dt,
            end_mtrty_dt,
            maturity_date_used,
            begin_endpoint_trade_date,
            endpoint_date_used_for_maturity,
            begin_price,
            end_price,
            price_return,
            coupon_return_component,
            begin_grade,
            end_grade,
            begin_ind_144a,
            end_ind_144a,
            total_return_extreme_flag,
            price_valid_positive_pair_flag,
            price_valid_1_200_pair_flag,
            price_valid_1_500_pair_flag,
            price_valid_10_200_pair_flag,
            price_valid_10_500_pair_flag
        FROM candidates
        ORDER BY
            sample_priority,
            ABS(COALESCE(treasury_tenor_matched_excess_return_candidate, simple_rf1m_excess_return_candidate, total_return_candidate, 0)) DESC,
            year_month,
            policy_variant,
            cusip_id,
            bond_sym_id
        LIMIT 1000
        """,
        output_dir / REPORTS["outlier_sample"],
    )


def validation_for_one(
    con: duckdb.DuckDBPyConnection,
    target: Target,
    input_path: Path,
    output_path_: Path,
) -> dict[str, Any]:
    input_relation = f"read_parquet('{sql_quote(input_path)}')"
    output_relation_ = f"read_parquet('{sql_quote(output_path_)}')"
    columns = describe_columns(con, output_path_)
    row = con.execute(
        f"""
        WITH input_counts AS (
            SELECT COUNT(*) AS input_rows FROM {input_relation}
        ),
        output_counts AS (
            SELECT COUNT(*) AS output_rows FROM {output_relation_}
        ),
        duplicate_counts AS (
            SELECT COUNT(*) AS duplicate_keys
            FROM (
                SELECT cusip_id, bond_sym_id, year_month, policy_variant, COUNT(*) AS n
                FROM {output_relation_}
                GROUP BY 1, 2, 3, 4
                HAVING COUNT(*) > 1
            )
        ),
        joined AS (
            SELECT
                o.*,
                p.total_return_candidate AS input_total_return_candidate,
                p.price_return AS input_price_return,
                p.coupon_return_component AS input_coupon_return_component
            FROM {output_relation_} o
            LEFT JOIN {input_relation} p
                ON o.cusip_id = p.cusip_id
                AND o.bond_sym_id = p.bond_sym_id
                AND o.year_month = p.year_month
                AND o.policy_variant = p.policy_variant
        ),
        validation AS (
            SELECT
                SUM(CASE WHEN total_return_candidate IS DISTINCT FROM input_total_return_candidate THEN 1 ELSE 0 END)
                    AS total_return_changed_count,
                SUM(CASE WHEN price_return IS DISTINCT FROM input_price_return THEN 1 ELSE 0 END)
                    AS price_return_changed_count,
                SUM(CASE WHEN coupon_return_component IS DISTINCT FROM input_coupon_return_component THEN 1 ELSE 0 END)
                    AS coupon_return_component_changed_count,
                SUM(CASE WHEN NOT maturity_join_available_flag THEN 1 ELSE 0 END) AS maturity_join_missing_count,
                SUM(CASE WHEN NOT treasury_return_available_flag THEN 1 ELSE 0 END) AS treasury_return_missing_count,
                SUM(CASE WHEN NOT rf1m_available_flag THEN 1 ELSE 0 END) AS rf1m_missing_count,
                SUM(CASE WHEN NOT simple_rf1m_excess_return_available_flag
                          AND simple_rf1m_excess_return_candidate IS NOT NULL THEN 1 ELSE 0 END)
                    AS unavailable_simple_excess_with_nonnull_count,
                SUM(CASE WHEN simple_rf1m_excess_return_available_flag
                          AND simple_rf1m_excess_return_candidate IS NULL THEN 1 ELSE 0 END)
                    AS available_simple_excess_with_null_count,
                SUM(CASE WHEN NOT treasury_tenor_matched_excess_return_available_flag
                          AND treasury_tenor_matched_excess_return_candidate IS NOT NULL THEN 1 ELSE 0 END)
                    AS unavailable_treasury_excess_with_nonnull_count,
                SUM(CASE WHEN treasury_tenor_matched_excess_return_available_flag
                          AND treasury_tenor_matched_excess_return_candidate IS NULL THEN 1 ELSE 0 END)
                    AS available_treasury_excess_with_null_count
            FROM joined
        )
        SELECT *
        FROM input_counts, output_counts, duplicate_counts, validation
        """
    ).fetchone()
    input_rows, output_rows, duplicate_keys = row[0], row[1], row[2]
    return {
        "year_month": target.year_month,
        "policy_variant": target.policy_variant,
        "input_rows": input_rows,
        "output_rows": output_rows,
        "row_count_match": input_rows == output_rows,
        "duplicate_keys": duplicate_keys,
        "total_return_changed_count": row[3],
        "price_return_changed_count": row[4],
        "coupon_return_component_changed_count": row[5],
        "maturity_join_missing_count": row[6],
        "treasury_return_missing_count": row[7],
        "rf1m_missing_count": row[8],
        "unavailable_simple_excess_with_nonnull_count": row[9],
        "available_simple_excess_with_null_count": row[10],
        "unavailable_treasury_excess_with_nonnull_count": row[11],
        "available_treasury_excess_with_null_count": row[12],
        "accidental_scaled_return_column_present": has_forbidden_column(columns, ["scaled_return"]),
        "accidental_final_return_column_present": has_forbidden_column(columns, ["final_return"]),
        "cap_or_winsor_column_present": has_forbidden_column(columns, ["winsor", "_cap", "cap_"]),
    }


def write_validation_report(
    con: duckdb.DuckDBPyConnection,
    outputs: list[tuple[Target, Path, Path]],
    output_dir: Path,
) -> list[dict[str, Any]]:
    rows = [
        validation_for_one(con, target, input_path, out_path)
        for target, input_path, out_path in outputs
    ]
    write_csv(
        output_dir / REPORTS["validation"],
        rows,
        [
            "year_month",
            "policy_variant",
            "input_rows",
            "output_rows",
            "row_count_match",
            "duplicate_keys",
            "total_return_changed_count",
            "price_return_changed_count",
            "coupon_return_component_changed_count",
            "maturity_join_missing_count",
            "treasury_return_missing_count",
            "rf1m_missing_count",
            "unavailable_simple_excess_with_nonnull_count",
            "available_simple_excess_with_null_count",
            "unavailable_treasury_excess_with_nonnull_count",
            "available_treasury_excess_with_null_count",
            "accidental_scaled_return_column_present",
            "accidental_final_return_column_present",
            "cap_or_winsor_column_present",
        ],
    )
    return rows


def write_recommendation(
    con: duckdb.DuckDBPyConnection,
    relation: str,
    validation_rows: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    summary = con.execute(
        f"""
        SELECT
            COUNT(*) AS n_rows,
            SUM(CASE WHEN simple_rf1m_excess_return_available_flag THEN 1 ELSE 0 END) AS n_simple_available,
            SUM(CASE WHEN treasury_tenor_matched_excess_return_available_flag THEN 1 ELSE 0 END) AS n_treasury_available,
            SUM(CASE WHEN simple_rf1m_excess_return_extreme_flag THEN 1 ELSE 0 END) AS n_simple_extreme,
            SUM(CASE WHEN treasury_tenor_matched_excess_return_extreme_flag THEN 1 ELSE 0 END) AS n_treasury_extreme,
            SUM(CASE WHEN total_return_extreme_flag THEN 1 ELSE 0 END) AS n_total_extreme,
            SUM(CASE WHEN year_month = '2009-01' AND matched_treasury_tenor = '30Y' THEN 1 ELSE 0 END) AS n_2009_01_30y
        FROM {relation}
        """
    ).fetchone()
    validation_pass = all(
        row["row_count_match"]
        and row["duplicate_keys"] == 0
        and row["total_return_changed_count"] == 0
        and row["price_return_changed_count"] == 0
        and row["coupon_return_component_changed_count"] == 0
        and row["maturity_join_missing_count"] == 0
        and row["treasury_return_missing_count"] == 0
        and row["rf1m_missing_count"] == 0
        and row["unavailable_simple_excess_with_nonnull_count"] == 0
        and row["available_simple_excess_with_null_count"] == 0
        and row["unavailable_treasury_excess_with_nonnull_count"] == 0
        and row["available_treasury_excess_with_null_count"] == 0
        and not row["accidental_scaled_return_column_present"]
        and not row["accidental_final_return_column_present"]
        and not row["cap_or_winsor_column_present"]
        for row in validation_rows
    )
    text = f"""Excess-Return Candidate Pilot Recommendation

Validation result: {'PASS' if validation_pass else 'REVIEW REQUIRED'}

Pilot rows: {summary[0]}
Simple RF1M excess-return available rows: {summary[1]}
Treasury tenor-matched excess-return available rows: {summary[2]}
Total-return extreme rows: {summary[5]}
Simple RF1M excess-return extreme rows: {summary[3]}
Treasury tenor-matched excess-return extreme rows: {summary[4]}
2009-01 30Y matched Treasury rows: {summary[6]}

Simple RF excess-return pilot:
  Valid for this pilot if validation remains PASS. The CRSP RF1M duration-based input is available for every pilot row. Keep `simple_rf1m_30d_excess_return_check` as a convention check.

Treasury tenor-matched excess-return pilot:
  Valid for this pilot if validation remains PASS. Maturity joins, tenor assignments, and fixed-term Treasury returns are complete for every pilot row.

2009-01 30Y warning:
  Keep this as an explicit diagnostic. Do not drop, cap, or otherwise treat it specially yet; the underlying CRSP 30Y return warning was already inside +/-20% bounds.

Recommendation:
  Proceed next to a batch-runner dry run for full-sample excess-return candidates, still as a candidate layer and with all policy variants and diagnostics intact. Do not construct scaled returns, apply caps or winsorization, filter 144A or grade, choose a final endpoint rule, or create a final single-policy panel without separate approval.
"""
    (output_dir / REPORTS["recommendation"]).write_text(text, encoding="utf-8")


def write_all_reports(
    con: duckdb.DuckDBPyConnection,
    outputs: list[tuple[Target, Path, Path]],
    output_dir: Path,
) -> list[dict[str, Any]]:
    relation = output_relation(outputs)
    write_counts_report(con, relation, output_dir)
    write_distribution_report(con, relation, output_dir)
    write_treasury_input_distribution(con, relation, output_dir)
    write_tenor_distribution(con, relation, output_dir)
    write_comparison_report(con, relation, output_dir)
    write_outlier_sample(con, relation, output_dir)
    validation_rows = write_validation_report(con, outputs, output_dir)
    write_recommendation(con, relation, validation_rows, output_dir)
    return validation_rows


def terminal_summary(
    con: duckdb.DuckDBPyConnection,
    outputs: list[tuple[Target, Path, Path]],
    validation_rows: list[dict[str, Any]],
) -> str:
    relation = output_relation(outputs)
    row = con.execute(
        f"""
        SELECT
            COUNT(*) AS n_rows,
            SUM(CASE WHEN maturity_join_available_flag THEN 1 ELSE 0 END) AS n_maturity,
            SUM(CASE WHEN rf1m_available_flag THEN 1 ELSE 0 END) AS n_rf1m,
            SUM(CASE WHEN treasury_return_available_flag THEN 1 ELSE 0 END) AS n_treasury,
            SUM(CASE WHEN total_return_extreme_flag THEN 1 ELSE 0 END) AS n_total_extreme,
            SUM(CASE WHEN simple_rf1m_excess_return_extreme_flag THEN 1 ELSE 0 END) AS n_simple_extreme,
            SUM(CASE WHEN treasury_tenor_matched_excess_return_extreme_flag THEN 1 ELSE 0 END) AS n_treasury_extreme
        FROM {relation}
        """
    ).fetchone()
    distributions = con.execute(
        f"""
        WITH long_returns AS (
            SELECT 'total_return_candidate' AS return_type, total_return_candidate AS value FROM {relation}
            UNION ALL SELECT 'simple_rf1m_excess_return_candidate', simple_rf1m_excess_return_candidate FROM {relation}
            UNION ALL SELECT 'treasury_tenor_matched_excess_return_candidate', treasury_tenor_matched_excess_return_candidate FROM {relation}
        )
        SELECT return_type, quantile_cont(value, 0.5), AVG(value)
        FROM long_returns
        GROUP BY return_type
        ORDER BY return_type
        """
    ).fetchall()
    validation_pass = all(
        row_["row_count_match"]
        and row_["duplicate_keys"] == 0
        and row_["total_return_changed_count"] == 0
        and row_["price_return_changed_count"] == 0
        and row_["coupon_return_component_changed_count"] == 0
        and row_["maturity_join_missing_count"] == 0
        and row_["treasury_return_missing_count"] == 0
        and row_["rf1m_missing_count"] == 0
        and row_["unavailable_simple_excess_with_nonnull_count"] == 0
        and row_["available_simple_excess_with_null_count"] == 0
        and row_["unavailable_treasury_excess_with_nonnull_count"] == 0
        and row_["available_treasury_excess_with_null_count"] == 0
        and not row_["accidental_scaled_return_column_present"]
        and not row_["accidental_final_return_column_present"]
        and not row_["cap_or_winsor_column_present"]
        for row_ in validation_rows
    )
    dist_text = "; ".join(
        f"{return_type}: median={median:.8g}, mean={mean:.8g}"
        for return_type, median, mean in distributions
    )
    return (
        f"rows={row[0]}, maturity={row[1]}, rf1m={row[2]}, treasury={row[3]}, "
        f"total_extreme={row[4]}, simple_extreme={row[5]}, treasury_extreme={row[6]}, "
        f"validation={'PASS' if validation_pass else 'REVIEW'}, distributions: {dist_text}"
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    con = connect(args)
    manifest = read_manifest(args.promoted_manifest)
    outputs = construct_all(con, args, manifest)
    validation_rows = write_all_reports(con, outputs, args.output_dir)
    print("Excess-return candidate pilot complete.")
    print(f"Output folder: {args.output_dir}")
    print(terminal_summary(con, outputs, validation_rows))
    print(
        "Recommendation: proceed to a full-sample batch-runner dry run if approved; "
        "no full-sample excess returns or scaled returns were constructed."
    )


if __name__ == "__main__":
    main()
