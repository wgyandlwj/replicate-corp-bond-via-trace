#!/usr/bin/env python3
"""Audit application of candidate TRACE total-return policies.

This script applies candidate policy definitions for audit only. It does not
write a final analysis-ready panel, construct excess returns, subtract
risk-free rates, cap or winsorize returns, drop source rows, exclude 144A, or
filter on grade.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


EXPECTED_START_YEAR = 2002
EXPECTED_START_MONTH = 8
EXPECTED_END_YEAR = 2020
EXPECTED_END_MONTH = 9
EXPECTED_MONTHS = 218
SAMPLE_PERIODS = [
    ("full_available", "2002-08", "2020-09"),
    ("target_2003_08_to_2020_09", "2003-08", "2020-09"),
]
POLICIES = [
    (
        "baseline_median_w5_10_200",
        """
        rule_id = 'median_w5'
        AND coalesce(total_return_available_flag, false)
        AND coalesce(price_valid_10_200_pair_flag, false)
        """,
    ),
    (
        "baseline_median_w5_10_200_non_extreme",
        """
        rule_id = 'median_w5'
        AND coalesce(total_return_available_flag, false)
        AND coalesce(price_valid_10_200_pair_flag, false)
        AND abs(total_return_candidate) <= 0.5
        """,
    ),
    (
        "baseline_median_w5_1_200",
        """
        rule_id = 'median_w5'
        AND coalesce(total_return_available_flag, false)
        AND coalesce(price_valid_1_200_pair_flag, false)
        """,
    ),
    (
        "robustness_vwap_w5_10_200",
        """
        rule_id = 'vwap_w5'
        AND coalesce(total_return_available_flag, false)
        AND coalesce(price_valid_10_200_pair_flag, false)
        """,
    ),
    (
        "comparison_last_w5_10_200",
        """
        rule_id = 'last_w5'
        AND coalesce(total_return_available_flag, false)
        AND coalesce(price_valid_10_200_pair_flag, false)
        """,
    ),
    (
        "coverage_median_w10_10_200",
        """
        rule_id = 'median_w10'
        AND coalesce(total_return_available_flag, false)
        AND coalesce(price_valid_10_200_pair_flag, false)
        """,
    ),
]
POLICY_ORDER = {name: index for index, (name, _) in enumerate(POLICIES)}


@dataclass(frozen=True)
class MonthTarget:
    year: int
    month: int

    @property
    def year_month(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit application of candidate TRACE total-return policies."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/total_return_candidates/"
            "_monthly_total_return_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/total_return_policy_application_pilot"),
    )
    parser.add_argument("--start-year", type=int, default=EXPECTED_START_YEAR)
    parser.add_argument("--start-month", type=int, default=EXPECTED_START_MONTH)
    parser.add_argument("--end-year", type=int, default=EXPECTED_END_YEAR)
    parser.add_argument("--end-month", type=int, default=EXPECTED_END_MONTH)
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_total_return_policy_application_duckdb"),
    )
    parser.add_argument("--outlier-sample-size", type=int, default=1000)
    return parser.parse_args()


def qstr(value: str | Path) -> str:
    text = str(value)
    return "'" + text.replace("'", "''") + "'"


def validate_month(year: int, month: int) -> None:
    if month < 1 or month > 12:
        raise ValueError(f"Invalid month {year}-{month:02d}")


def month_index(year: int, month: int) -> int:
    validate_month(year, month)
    return year * 12 + month


def next_month(target: MonthTarget) -> MonthTarget:
    if target.month == 12:
        return MonthTarget(target.year + 1, 1)
    return MonthTarget(target.year, target.month + 1)


def target_months(args: argparse.Namespace) -> list[MonthTarget]:
    start = MonthTarget(args.start_year, args.start_month)
    end = MonthTarget(args.end_year, args.end_month)
    if month_index(start.year, start.month) > month_index(end.year, end.month):
        raise ValueError("Start month must be before or equal to end month")
    months: list[MonthTarget] = []
    current = start
    while month_index(current.year, current.month) <= month_index(end.year, end.month):
        months.append(current)
        current = next_month(current)
    return months


def default_total_return_path(manifest_path: Path, target: MonthTarget) -> Path:
    root = manifest_path.parent
    return (
        root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"trace_monthly_total_return_candidates_{target.year:04d}_{target.month:02d}.parquet"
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


def parquet_source(paths: list[Path]) -> str:
    if not paths:
        raise ValueError("No total-return candidate parquet paths supplied")
    return "read_parquet([" + ", ".join(qstr(path) for path in paths) + "])"


def read_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            year = to_int(raw.get("year"))
            month = to_int(raw.get("month"))
            validate_month(year, month)
            row = dict(raw)
            row["year"] = year
            row["month"] = month
            row["year_month"] = f"{year:04d}-{month:02d}"
            rows.append(row)
    return rows


def manifest_lookup(rows: list[dict[str, Any]]) -> dict[tuple[int, int], dict[str, Any]]:
    return {(row["year"], row["month"]): row for row in rows}


def check_file_readable(path: Path) -> bool:
    if not path.exists():
        return False
    con = duckdb.connect()
    try:
        con.execute(f"SELECT count(*) FROM read_parquet({qstr(path)})").fetchone()
    except Exception:  # noqa: BLE001 - caller records unreadable file.
        return False
    finally:
        con.close()
    return True


def create_all_returns(con: duckdb.DuckDBPyConnection, paths: list[Path]) -> None:
    con.execute("DROP TABLE IF EXISTS all_returns")
    con.execute(
        f"""
        CREATE TEMP TABLE all_returns AS
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            rule_id,
            begin_price,
            end_price,
            price_return,
            coupon_cash_flow_candidate,
            coupon_return_component,
            total_return_candidate,
            total_return_available_flag,
            total_return_extreme_flag,
            price_transition_category,
            coupon_feasibility_category,
            price_valid_positive_pair_flag,
            price_valid_1_200_pair_flag,
            price_valid_1_500_pair_flag,
            price_valid_10_200_pair_flag,
            price_valid_10_500_pair_flag,
            begin_endpoint_price_lt_1,
            begin_endpoint_price_lt_10,
            begin_endpoint_price_gt_200,
            begin_endpoint_price_gt_500,
            begin_endpoint_price_gt_1000,
            end_endpoint_price_lt_1,
            end_endpoint_price_lt_10,
            end_endpoint_price_gt_200,
            end_endpoint_price_gt_500,
            end_endpoint_price_gt_1000,
            either_endpoint_price_flagged_lt_1,
            either_endpoint_price_flagged_lt_10,
            either_endpoint_price_flagged_gt_200,
            either_endpoint_price_flagged_gt_500,
            either_endpoint_price_flagged_gt_1000,
            begin_cpn_type_cd,
            end_cpn_type_cd,
            begin_grade,
            end_grade,
            begin_ind_144a,
            end_ind_144a,
            (
                coalesce(either_endpoint_price_flagged_lt_1, false)
                OR coalesce(either_endpoint_price_flagged_lt_10, false)
                OR coalesce(either_endpoint_price_flagged_gt_200, false)
                OR coalesce(either_endpoint_price_flagged_gt_500, false)
                OR coalesce(either_endpoint_price_flagged_gt_1000, false)
            ) AS endpoint_price_flagged,
            (
                coalesce(total_return_extreme_flag, false)
                AND NOT coalesce(price_return_extreme_flag, false)
            ) AS total_extreme_but_price_not_extreme,
            (
                coalesce(price_return_extreme_flag, false)
                AND NOT coalesce(total_return_extreme_flag, false)
            ) AS price_extreme_but_total_not_extreme,
            upper(trim(coalesce(end_grade, ''))) AS end_grade_norm,
            upper(trim(coalesce(begin_ind_144a, ''))) AS begin_144a_norm,
            upper(trim(coalesce(end_ind_144a, ''))) AS end_144a_norm
        FROM {parquet_source(paths)}
        WHERE rule_id IN ('median_w5', 'vwap_w5', 'last_w5', 'median_w10')
        """
    )


def period_filter(start: str, end: str) -> str:
    return f"year_month BETWEEN {qstr(start)} AND {qstr(end)}"


def create_policy_rows(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("DROP TABLE IF EXISTS policy_rows")
    selects: list[str] = []
    for sample_period, start, end in SAMPLE_PERIODS:
        for policy_variant, predicate in POLICIES:
            selects.append(
                f"""
                SELECT
                    {qstr(sample_period)} AS sample_period,
                    {qstr(policy_variant)} AS policy_variant,
                    *
                FROM all_returns
                WHERE {period_filter(start, end)}
                  AND ({predicate})
                """
            )
    con.execute(
        "CREATE TEMP TABLE policy_rows AS\n" + "\nUNION ALL\n".join(selects)
    )


def sort_policy_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda row: (
            row["sample_period"],
            POLICY_ORDER[row["policy_variant"]],
        ),
    )


def policy_counts(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return sort_policy_rows(
        fetch_dicts(
            con,
            """
            SELECT
                sample_period,
                policy_variant,
                count(*)::BIGINT AS n_rows,
                count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
                count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
                count(DISTINCT year_month)::BIGINT AS n_year_months,
                sum(CASE WHEN coalesce(total_return_extreme_flag, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_extreme_total_returns,
                sum(CASE WHEN coalesce(either_endpoint_price_flagged_lt_10, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged_lt10,
                sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_200, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged_gt200,
                sum(CASE
                    WHEN begin_144a_norm = 'Y' OR end_144a_norm = 'Y'
                    THEN 1 ELSE 0 END)::BIGINT AS n_144a_y,
                sum(CASE WHEN end_grade_norm = 'I'
                    THEN 1 ELSE 0 END)::BIGINT AS n_investment_grade_like,
                sum(CASE WHEN end_grade_norm = 'H'
                    THEN 1 ELSE 0 END)::BIGINT AS n_high_yield_like,
                sum(CASE
                    WHEN end_grade_norm NOT IN ('I', 'H')
                    THEN 1 ELSE 0 END)::BIGINT AS n_unknown_grade
            FROM policy_rows
            GROUP BY sample_period, policy_variant
            """
        )
    )


def policy_distribution(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return sort_policy_rows(
        fetch_dicts(
            con,
            """
            SELECT
                sample_period,
                policy_variant,
                count(total_return_candidate)::BIGINT AS n,
                min(total_return_candidate) AS min,
                quantile_cont(total_return_candidate, 0.01) AS p01,
                quantile_cont(total_return_candidate, 0.05) AS p05,
                quantile_cont(total_return_candidate, 0.50) AS median,
                avg(total_return_candidate) AS mean,
                quantile_cont(total_return_candidate, 0.95) AS p95,
                quantile_cont(total_return_candidate, 0.99) AS p99,
                max(total_return_candidate) AS max,
                stddev_samp(total_return_candidate) AS std,
                sum(CASE WHEN abs(total_return_candidate) > 0.10
                    THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_10pct,
                sum(CASE WHEN abs(total_return_candidate) > 0.20
                    THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_20pct,
                sum(CASE WHEN abs(total_return_candidate) > 0.50
                    THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_50pct,
                sum(CASE WHEN abs(total_return_candidate) > 1.00
                    THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_100pct
            FROM policy_rows
            GROUP BY sample_period, policy_variant
            """
        )
    )


def policy_by_year(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    rows = fetch_dicts(
        con,
        """
        SELECT
            substring(year_month, 1, 4) AS year,
            sample_period,
            policy_variant,
            count(*)::BIGINT AS n_rows,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            quantile_cont(total_return_candidate, 0.50) AS median_total_return,
            avg(total_return_candidate) AS mean_total_return,
            quantile_cont(total_return_candidate, 0.01) AS p01,
            quantile_cont(total_return_candidate, 0.99) AS p99,
            sum(CASE WHEN coalesce(total_return_extreme_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_extreme_total_returns
        FROM policy_rows
        GROUP BY 1, sample_period, policy_variant
        """
    )
    return sorted(
        rows,
        key=lambda row: (
            row["year"],
            row["sample_period"],
            POLICY_ORDER[row["policy_variant"]],
        ),
    )


def outlier_sample(con: duckdb.DuckDBPyConnection, sample_size: int) -> list[dict[str, Any]]:
    if sample_size <= 0:
        return []
    return fetch_dicts(
        con,
        f"""
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            total_return_candidate,
            price_return,
            coupon_cash_flow_candidate,
            coupon_return_component,
            begin_price,
            end_price,
            begin_cpn_type_cd,
            end_cpn_type_cd,
            begin_grade,
            end_grade,
            begin_ind_144a,
            end_ind_144a,
            price_transition_category,
            coupon_feasibility_category,
            price_valid_positive_pair_flag,
            price_valid_1_200_pair_flag,
            price_valid_1_500_pair_flag,
            price_valid_10_200_pair_flag,
            price_valid_10_500_pair_flag,
            begin_endpoint_price_lt_1,
            begin_endpoint_price_lt_10,
            begin_endpoint_price_gt_200,
            begin_endpoint_price_gt_500,
            begin_endpoint_price_gt_1000,
            end_endpoint_price_lt_1,
            end_endpoint_price_lt_10,
            end_endpoint_price_gt_200,
            end_endpoint_price_gt_500,
            end_endpoint_price_gt_1000,
            either_endpoint_price_flagged_lt_1,
            either_endpoint_price_flagged_lt_10,
            either_endpoint_price_flagged_gt_200,
            either_endpoint_price_flagged_gt_500,
            either_endpoint_price_flagged_gt_1000
        FROM all_returns
        WHERE rule_id = 'median_w5'
          AND year_month BETWEEN '2002-08' AND '2020-09'
          AND coalesce(total_return_available_flag, false)
          AND coalesce(price_valid_10_200_pair_flag, false)
          AND (
                abs(total_return_candidate) > 0.5
             OR abs(total_return_candidate) > 1.0
             OR coalesce(endpoint_price_flagged, false)
             OR begin_144a_norm = 'Y'
             OR end_144a_norm = 'Y'
             OR coupon_feasibility_category NOT IN (
                    'stable_fxpv_plain_fixed',
                    'stable_fxzc_zero_coupon'
                )
          )
        ORDER BY
            abs(total_return_candidate) DESC NULLS LAST,
            endpoint_price_flagged DESC,
            year_month
        LIMIT {sample_size}
        """
    )


def row_lookup(
    rows: list[dict[str, Any]], sample_period: str, policy_variant: str
) -> dict[str, Any]:
    for row in rows:
        if row["sample_period"] == sample_period and row["policy_variant"] == policy_variant:
            return row
    return {}


def recommendation_text(
    counts: list[dict[str, Any]], distribution: list[dict[str, Any]]
) -> str:
    target_baseline = row_lookup(
        counts, "target_2003_08_to_2020_09", "baseline_median_w5_10_200"
    )
    target_non_extreme = row_lookup(
        counts,
        "target_2003_08_to_2020_09",
        "baseline_median_w5_10_200_non_extreme",
    )
    dist_baseline = row_lookup(
        distribution, "target_2003_08_to_2020_09", "baseline_median_w5_10_200"
    )
    lines = [
        "Total-return policy application pilot recommendation",
        "",
        "Recommended next step:",
        (
            "  A. Create a pilot analysis-ready total-return panel under audit "
            "only, not a final panel. The pilot should be explicitly labeled as "
            "candidate/policy-applied and should retain all diagnostic fields."
        ),
        "",
        "Conservative baseline candidate:",
        (
            "  median_w5 + total_return_available + price_valid_10_200_pair_flag "
            f"({target_baseline.get('n_rows', 0):,} target-period rows)."
        ),
        "",
        "Extreme returns:",
        (
            "  Keep extreme returns flagged, not silently dropped. Use the explicit "
            "non-extreme variant only as a sensitivity; it has "
            f"{target_non_extreme.get('n_rows', 0):,} target-period rows."
        ),
        "",
        "Robustness variants:",
        "  vwap_w5_10_200, last_w5_10_200, and median_w10_10_200.",
        "",
        "144A and grade:",
        (
            "  Do not apply 144A or grade filters yet unless separately approved. "
            "They remain audit dimensions for later sample design."
        ),
        "",
        "Excess returns:",
        (
            "  No excess returns yet. Risk-free/Treasury inputs and excess-return "
            "definitions should be designed in the next read-only stage."
        ),
        "",
        "Target-period baseline distribution:",
        (
            f"  n={dist_baseline.get('n', 0):,}, "
            f"median={dist_baseline.get('median', '')}, "
            f"mean={dist_baseline.get('mean', '')}, "
            f"p01={dist_baseline.get('p01', '')}, "
            f"p99={dist_baseline.get('p99', '')}."
        ),
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(f"Total-return manifest not found: {args.manifest}")

    months = target_months(args)
    if len(months) != EXPECTED_MONTHS:
        raise ValueError(
            f"Expected {EXPECTED_MONTHS} months, got {len(months)} requested months"
        )
    manifest_rows = read_manifest(args.manifest)
    manifest_by_month = manifest_lookup(manifest_rows)

    total_return_paths: list[Path] = []
    unreadable: list[str] = []
    for target in months:
        row = manifest_by_month.get((target.year, target.month))
        path = (
            Path(row["output_path"])
            if row and row.get("output_path")
            else default_total_return_path(args.manifest, target)
        )
        if check_file_readable(path):
            total_return_paths.append(path)
        else:
            unreadable.append(target.year_month)
    if unreadable:
        raise ValueError("Unreadable total-return files: " + ", ".join(unreadable))

    con = duckdb.connect()
    configure_duckdb(con, args)
    print("Loading total-return candidate fields...")
    create_all_returns(con, total_return_paths)
    print("Applying policy definitions in a temporary audit table...")
    create_policy_rows(con)
    print("Computing policy reports...")
    counts = policy_counts(con)
    distribution = policy_distribution(con)
    by_year = policy_by_year(con)
    sample = outlier_sample(con, args.outlier_sample_size)
    recommendation = recommendation_text(counts, distribution)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_dict_report(
        args.output_dir / "policy_application_counts.csv",
        counts,
        [
            "sample_period",
            "policy_variant",
            "n_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_year_months",
            "n_extreme_total_returns",
            "n_endpoint_price_flagged_lt10",
            "n_endpoint_price_flagged_gt200",
            "n_144a_y",
            "n_investment_grade_like",
            "n_high_yield_like",
            "n_unknown_grade",
        ],
    )
    write_dict_report(
        args.output_dir / "policy_application_distribution.csv",
        distribution,
        [
            "sample_period",
            "policy_variant",
            "n",
            "min",
            "p01",
            "p05",
            "median",
            "mean",
            "p95",
            "p99",
            "max",
            "std",
            "n_abs_gt_10pct",
            "n_abs_gt_20pct",
            "n_abs_gt_50pct",
            "n_abs_gt_100pct",
        ],
    )
    write_dict_report(
        args.output_dir / "policy_application_by_year.csv",
        by_year,
        [
            "year",
            "sample_period",
            "policy_variant",
            "n_rows",
            "n_unique_cusip_id",
            "median_total_return",
            "mean_total_return",
            "p01",
            "p99",
            "n_extreme_total_returns",
        ],
    )
    write_dict_report(
        args.output_dir / "policy_application_outlier_sample.csv",
        sample,
        [
            "cusip_id",
            "bond_sym_id",
            "year_month",
            "total_return_candidate",
            "price_return",
            "coupon_cash_flow_candidate",
            "coupon_return_component",
            "begin_price",
            "end_price",
            "begin_cpn_type_cd",
            "end_cpn_type_cd",
            "begin_grade",
            "end_grade",
            "begin_ind_144a",
            "end_ind_144a",
            "price_transition_category",
            "coupon_feasibility_category",
            "price_valid_positive_pair_flag",
            "price_valid_1_200_pair_flag",
            "price_valid_1_500_pair_flag",
            "price_valid_10_200_pair_flag",
            "price_valid_10_500_pair_flag",
            "begin_endpoint_price_lt_1",
            "begin_endpoint_price_lt_10",
            "begin_endpoint_price_gt_200",
            "begin_endpoint_price_gt_500",
            "begin_endpoint_price_gt_1000",
            "end_endpoint_price_lt_1",
            "end_endpoint_price_lt_10",
            "end_endpoint_price_gt_200",
            "end_endpoint_price_gt_500",
            "end_endpoint_price_gt_1000",
            "either_endpoint_price_flagged_lt_1",
            "either_endpoint_price_flagged_lt_10",
            "either_endpoint_price_flagged_gt_200",
            "either_endpoint_price_flagged_gt_500",
            "either_endpoint_price_flagged_gt_1000",
        ],
    )
    write_text_report(
        args.output_dir / "policy_application_recommendation.txt",
        recommendation,
    )

    target_rows = [
        row
        for row in counts
        if row["sample_period"] == "target_2003_08_to_2020_09"
    ]
    target_dist = {
        row["policy_variant"]: row
        for row in distribution
        if row["sample_period"] == "target_2003_08_to_2020_09"
    }
    print("")
    print("Total-return policy application pilot audit")
    print("  target-period policy rows:")
    for row in target_rows:
        dist = target_dist.get(row["policy_variant"], {})
        print(
            "    "
            f"{row['policy_variant']}: rows={row['n_rows']:,}, "
            f"extreme={row['n_extreme_total_returns']:,}, "
            f"median={dist.get('median', '')}, "
            f"mean={dist.get('mean', '')}"
        )
    print(
        "  recommendation: pilot policy-applied panel under audit only; "
        "baseline median_w5 + available + 10_200, no excess returns yet."
    )
    print(f"  output folder: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
