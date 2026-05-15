#!/usr/bin/env python3
"""Construct monthly excess-return candidate fields.

This script constructs production-style candidate excess-return fields for one
month and one or all policy variants. It reads promoted policy-applied
total-return candidates, joins maturity fields from the monthly total-return
candidate file, and joins validated CRSP risk-free and fixed-term Treasury
inputs.

It does not construct scaled returns, apply caps or winsorization, drop rows,
exclude 144A, filter on grade, choose a final endpoint rule, create a final
single-policy panel, or modify existing total-return/policy-applied files.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


POLICY_VARIANTS = [
    "baseline_median_w5_10_200",
    "baseline_median_w5_10_200_non_extreme",
    "baseline_median_w5_1_200",
    "robustness_vwap_w5_10_200",
    "comparison_last_w5_10_200",
    "coverage_median_w10_10_200",
]

STAT_COLUMNS = [
    "n_rows",
    "n_simple_rf1m_available",
    "n_treasury_tenor_matched_available",
    "n_maturity_join_available",
    "n_treasury_tenor_assigned",
    "n_treasury_return_available",
    "n_rf1m_available",
    "n_simple_rf1m_excess_extreme",
    "n_treasury_tenor_matched_excess_extreme",
    "n_total_return_extreme",
    "n_missing_maturity",
    "n_missing_treasury_return",
    "n_missing_rf1m",
    "n_30y_tenor",
    "n_2009_01_30y_warning_tenor",
    "duplicate_keys",
    "total_return_changed_count",
    "price_return_changed_count",
    "coupon_return_component_changed_count",
    "accidental_scaled_return_column_present",
    "accidental_final_return_column_present",
    "cap_or_winsor_column_present",
]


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
        description="Construct monthly excess-return candidate fields."
    )
    parser.add_argument("--year", type=int)
    parser.add_argument("--month", type=int)
    parser.add_argument("--target-year", type=int)
    parser.add_argument("--target-month", type=int)
    parser.add_argument("--policy-variant", choices=POLICY_VARIANTS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--promoted-root",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/"
            "total_return_policy_applied_candidates"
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
        "--output-root",
        type=Path,
        default=Path("data/derived/monthly_returns/trace/excess_return_candidates"),
    )
    parser.add_argument("--duckdb-memory-limit", default="8GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_excess_return_candidates_duckdb"),
    )
    return parser.parse_args()


def validate_month(year: int, month: int) -> None:
    if month < 1 or month > 12:
        raise ValueError(f"Invalid month {year}-{month:02d}")


def selected_month(args: argparse.Namespace) -> tuple[int, int]:
    target_used = args.target_year is not None or args.target_month is not None
    year_month_used = args.year is not None or args.month is not None
    if target_used and year_month_used:
        raise ValueError("Use either --target-year/--target-month or --year/--month, not both")
    if target_used:
        if args.target_year is None or args.target_month is None:
            raise ValueError("--target-year and --target-month must be supplied together")
        validate_month(args.target_year, args.target_month)
        return args.target_year, args.target_month
    if args.year is None or args.month is None:
        raise ValueError("Supply --year/--month or --target-year/--target-month")
    validate_month(args.year, args.month)
    return args.year, args.month


def selected_targets(args: argparse.Namespace) -> list[Target]:
    year, month = selected_month(args)
    policies = [args.policy_variant] if args.policy_variant else POLICY_VARIANTS
    return [Target(year, month, policy) for policy in policies]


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


def connect(
    memory_limit: str = "8GB",
    temp_dir: Path = Path("/tmp/trace_phase2_excess_return_candidates_duckdb"),
) -> duckdb.DuckDBPyConnection:
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET temp_directory='{sql_quote(temp_dir)}'")
    return con


def promoted_input_path(root: Path, target: Target) -> Path:
    return (
        root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"policy_variant={target.policy_variant}"
        / (
            f"trace_total_return_policy_applied_candidates_"
            f"{target.year_month_file}_{target.policy_variant}.parquet"
        )
    )


def total_return_input_path(root: Path, target: Target) -> Path:
    return (
        root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"trace_monthly_total_return_candidates_{target.year_month_file}.parquet"
    )


def output_path(root: Path, target: Target) -> Path:
    return (
        root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"policy_variant={target.policy_variant}"
        / f"trace_excess_return_candidates_{target.year_month_file}_{target.policy_variant}.parquet"
    )


def describe_columns(con: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    if not path.exists():
        return []
    rows = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{sql_quote(path)}')"
    ).fetchall()
    return [str(row[0]) for row in rows]


def has_forbidden_column(columns: list[str], terms: list[str]) -> bool:
    lowered = [column.lower() for column in columns]
    return any(any(term in column for term in terms) for column in lowered)


def construct_query(
    promoted_path: Path,
    total_return_path: Path,
    risk_free_input: Path,
    fixed_term_input: Path,
) -> str:
    return f"""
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
        FROM read_parquet('{sql_quote(total_return_path)}')
    ),
    rf AS (
        SELECT *
        FROM read_csv_auto('{sql_quote(risk_free_input)}')
    ),
    ft AS (
        SELECT *
        FROM read_csv_auto('{sql_quote(fixed_term_input)}')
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
        year_month = '2009-01' AND matched_treasury_tenor = '30Y'
            AS "2009_01_30y_treasury_warning_flag",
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


def write_output(
    con: duckdb.DuckDBPyConnection,
    query: str,
    output: Path,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({query}) TO '{sql_quote(output)}' (FORMAT PARQUET)")


def collect_stats(
    con: duckdb.DuckDBPyConnection,
    target: Target,
    input_path: Path,
    output: Path,
) -> dict[str, Any]:
    input_relation = f"read_parquet('{sql_quote(input_path)}')"
    output_relation = f"read_parquet('{sql_quote(output)}')"
    row = con.execute(
        f"""
        WITH stats AS (
            SELECT
                COUNT(*) AS n_rows,
                SUM(CASE WHEN simple_rf1m_excess_return_available_flag THEN 1 ELSE 0 END)
                    AS n_simple_rf1m_available,
                SUM(CASE WHEN treasury_tenor_matched_excess_return_available_flag THEN 1 ELSE 0 END)
                    AS n_treasury_tenor_matched_available,
                SUM(CASE WHEN maturity_join_available_flag THEN 1 ELSE 0 END)
                    AS n_maturity_join_available,
                SUM(CASE WHEN treasury_tenor_assigned_flag THEN 1 ELSE 0 END)
                    AS n_treasury_tenor_assigned,
                SUM(CASE WHEN treasury_return_available_flag THEN 1 ELSE 0 END)
                    AS n_treasury_return_available,
                SUM(CASE WHEN rf1m_available_flag THEN 1 ELSE 0 END)
                    AS n_rf1m_available,
                SUM(CASE WHEN simple_rf1m_excess_return_extreme_flag THEN 1 ELSE 0 END)
                    AS n_simple_rf1m_excess_extreme,
                SUM(CASE WHEN treasury_tenor_matched_excess_return_extreme_flag THEN 1 ELSE 0 END)
                    AS n_treasury_tenor_matched_excess_extreme,
                SUM(CASE WHEN total_return_extreme_flag THEN 1 ELSE 0 END)
                    AS n_total_return_extreme,
                SUM(CASE WHEN NOT maturity_join_available_flag THEN 1 ELSE 0 END)
                    AS n_missing_maturity,
                SUM(CASE WHEN NOT treasury_return_available_flag THEN 1 ELSE 0 END)
                    AS n_missing_treasury_return,
                SUM(CASE WHEN NOT rf1m_available_flag THEN 1 ELSE 0 END)
                    AS n_missing_rf1m,
                SUM(CASE WHEN matched_treasury_tenor = '30Y' THEN 1 ELSE 0 END)
                    AS n_30y_tenor,
                SUM(CASE WHEN "2009_01_30y_treasury_warning_flag" THEN 1 ELSE 0 END)
                    AS n_2009_01_30y_warning_tenor
            FROM {output_relation}
        ),
        duplicate_counts AS (
            SELECT COUNT(*) AS duplicate_keys
            FROM (
                SELECT cusip_id, bond_sym_id, year_month, policy_variant, COUNT(*) AS n
                FROM {output_relation}
                GROUP BY 1, 2, 3, 4
                HAVING COUNT(*) > 1
            )
        ),
        joined AS (
            SELECT
                o.total_return_candidate,
                o.price_return,
                o.coupon_return_component,
                p.total_return_candidate AS input_total_return_candidate,
                p.price_return AS input_price_return,
                p.coupon_return_component AS input_coupon_return_component
            FROM {output_relation} o
            LEFT JOIN {input_relation} p
                ON o.cusip_id = p.cusip_id
                AND o.bond_sym_id = p.bond_sym_id
                AND o.year_month = p.year_month
                AND o.policy_variant = p.policy_variant
        ),
        change_counts AS (
            SELECT
                SUM(CASE WHEN total_return_candidate IS DISTINCT FROM input_total_return_candidate THEN 1 ELSE 0 END)
                    AS total_return_changed_count,
                SUM(CASE WHEN price_return IS DISTINCT FROM input_price_return THEN 1 ELSE 0 END)
                    AS price_return_changed_count,
                SUM(CASE WHEN coupon_return_component IS DISTINCT FROM input_coupon_return_component THEN 1 ELSE 0 END)
                    AS coupon_return_component_changed_count
            FROM joined
        )
        SELECT *
        FROM stats, duplicate_counts, change_counts
        """
    ).fetchone()
    columns = describe_columns(con, output)
    values = dict(zip(STAT_COLUMNS[:19], row[:19]))
    values.update(
        {
            "accidental_scaled_return_column_present": has_forbidden_column(
                columns, ["scaled_return"]
            ),
            "accidental_final_return_column_present": has_forbidden_column(
                columns, ["final_return"]
            ),
            "cap_or_winsor_column_present": has_forbidden_column(
                columns, ["winsor", "_cap", "cap_"]
            ),
        }
    )
    values.update(
        {
            "year": target.year,
            "month": f"{target.month:02d}",
            "policy_variant": target.policy_variant,
            "output_path": str(output),
        }
    )
    return values


def construct_target(
    con: duckdb.DuckDBPyConnection,
    target: Target,
    promoted_root: Path,
    total_return_root: Path,
    risk_free_input: Path,
    fixed_term_input: Path,
    output_root: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    input_path = promoted_input_path(promoted_root, target)
    total_path = total_return_input_path(total_return_root, target)
    out_path = output_path(output_root, target)
    if not input_path.exists():
        raise FileNotFoundError(f"Missing promoted input: {input_path}")
    if not total_path.exists():
        raise FileNotFoundError(f"Missing total-return input: {total_path}")
    if not risk_free_input.exists():
        raise FileNotFoundError(f"Missing risk-free input: {risk_free_input}")
    if not fixed_term_input.exists():
        raise FileNotFoundError(f"Missing fixed-term Treasury input: {fixed_term_input}")
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {out_path}")
    query = construct_query(input_path, total_path, risk_free_input, fixed_term_input)
    write_output(con, query, out_path)
    return collect_stats(con, target, input_path, out_path)


def main() -> None:
    args = parse_args()
    con = connect(args.duckdb_memory_limit, args.duckdb_temp_dir)
    targets = selected_targets(args)
    rows: list[dict[str, Any]] = []
    for target in targets:
        rows.append(
            construct_target(
                con,
                target,
                args.promoted_root,
                args.total_return_root,
                args.risk_free_input,
                args.fixed_term_input,
                args.output_root,
                overwrite=args.overwrite,
            )
        )
    print("Constructed monthly excess-return candidate outputs.")
    for row in rows:
        print(
            f"{row['year']}-{row['month']} {row['policy_variant']}: "
            f"rows={row['n_rows']} simple_available={row['n_simple_rf1m_available']} "
            f"treasury_available={row['n_treasury_tenor_matched_available']} "
            f"output={row['output_path']}"
        )


if __name__ == "__main__":
    main()
