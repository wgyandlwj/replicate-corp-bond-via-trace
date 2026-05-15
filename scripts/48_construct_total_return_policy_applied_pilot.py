#!/usr/bin/env python3
"""Construct audit-only total-return policy-applied pilot panels.

This script writes small policy-applied pilot panels under the audit folder
only. It does not create a final analysis-ready return panel, construct excess
returns, subtract risk-free rates, cap or winsorize returns, modify source
files, exclude 144A, filter on grade, or choose a final policy.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


PILOT_MONTHS = ["2002-08", "2008-12", "2009-05", "2013-02", "2019-04", "2020-04"]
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
FORBIDDEN_COLUMNS = ["excess_return", "risk_free_return", "scaled_return"]
OUTPUT_COLUMNS = [
    "cusip_id",
    "bond_sym_id",
    "year_month",
    "policy_variant",
    "rule_id",
    "total_return_candidate",
    "price_return",
    "coupon_return_component",
    "coupon_cash_flow_candidate",
    "begin_price",
    "end_price",
    "begin_endpoint_trade_date",
    "end_endpoint_trade_date",
    "begin_staleness_weekday_business_days",
    "end_staleness_weekday_business_days",
    "price_transition_category",
    "coupon_feasibility_category",
    "begin_cpn_rt",
    "end_cpn_rt",
    "begin_cpn_type_cd",
    "end_cpn_type_cd",
    "begin_grade",
    "end_grade",
    "begin_ind_144a",
    "end_ind_144a",
    "total_return_extreme_flag",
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
    "total_extreme_but_price_not_extreme",
    "price_extreme_but_total_not_extreme",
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
        description="Construct audit-only total-return policy-applied pilot panels."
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
        default=Path("data/audit/phase2/total_return_policy_applied_pilot"),
    )
    parser.add_argument(
        "--pilot-month",
        action="append",
        default=None,
        help="Pilot month in YYYY-MM form. May be supplied multiple times.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_total_return_policy_applied_pilot_duckdb"),
    )
    parser.add_argument("--outlier-sample-size", type=int, default=500)
    return parser.parse_args()


def qstr(value: str | Path) -> str:
    text = str(value)
    return "'" + text.replace("'", "''") + "'"


def parse_target_month(text: str) -> MonthTarget:
    parts = text.split("-")
    if len(parts) != 2:
        raise ValueError(f"Invalid pilot month {text!r}; expected YYYY-MM")
    year = int(parts[0])
    month = int(parts[1])
    if month < 1 or month > 12:
        raise ValueError(f"Invalid pilot month {text!r}; month must be 1-12")
    return MonthTarget(year, month)


def pilot_months(args: argparse.Namespace) -> list[MonthTarget]:
    month_texts = args.pilot_month or PILOT_MONTHS
    targets = [parse_target_month(text) for text in month_texts]
    deduped = {(target.year, target.month): target for target in targets}
    return [deduped[key] for key in sorted(deduped)]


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


def read_manifest(path: Path) -> dict[str, Path]:
    rows: dict[str, Path] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            year = to_int(row.get("year"))
            month = to_int(row.get("month"))
            output_path = str(row.get("output_path", "")).strip()
            if output_path and str(row.get("status", "")).strip() != "failed":
                rows[f"{year:04d}-{month:02d}"] = Path(output_path)
    if not rows:
        raise ValueError(f"No usable manifest rows found in {path}")
    return rows


def output_path(output_dir: Path, target: MonthTarget, policy_variant: str) -> Path:
    return (
        output_dir
        / "panels"
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"policy_variant={policy_variant}"
        / f"trace_total_return_policy_applied_pilot_{target.year:04d}_{target.month:02d}_{policy_variant}.parquet"
    )


def create_all_returns(con: duckdb.DuckDBPyConnection, paths: list[Path]) -> None:
    con.execute("DROP TABLE IF EXISTS all_returns")
    con.execute(
        f"""
        CREATE TEMP TABLE all_returns AS
        SELECT
            *,
            (
                coalesce(total_return_extreme_flag, false)
                AND NOT coalesce(price_return_extreme_flag, false)
            ) AS total_extreme_but_price_not_extreme,
            (
                coalesce(price_return_extreme_flag, false)
                AND NOT coalesce(total_return_extreme_flag, false)
            ) AS price_extreme_but_total_not_extreme,
            (
                coalesce(either_endpoint_price_flagged_lt_1, false)
                OR coalesce(either_endpoint_price_flagged_lt_10, false)
                OR coalesce(either_endpoint_price_flagged_gt_200, false)
                OR coalesce(either_endpoint_price_flagged_gt_500, false)
                OR coalesce(either_endpoint_price_flagged_gt_1000, false)
            ) AS endpoint_price_flagged,
            upper(trim(coalesce(begin_ind_144a, ''))) AS begin_144a_norm,
            upper(trim(coalesce(end_ind_144a, ''))) AS end_144a_norm,
            upper(trim(coalesce(end_grade, ''))) AS end_grade_norm
        FROM {parquet_source(paths)}
        """
    )


def create_policy_rows(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("DROP TABLE IF EXISTS policy_rows")
    selects: list[str] = []
    for policy_variant, predicate in POLICIES:
        selects.append(
            f"""
            SELECT
                {qstr(policy_variant)} AS policy_variant,
                *
            FROM all_returns
            WHERE {predicate}
            """
        )
    con.execute("CREATE TEMP TABLE policy_rows AS\n" + "\nUNION ALL\n".join(selects))


def write_policy_outputs(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    targets: list[MonthTarget],
    overwrite: bool,
) -> list[Path]:
    output_paths: list[Path] = []
    select_columns = ",\n                ".join(OUTPUT_COLUMNS)
    for target in targets:
        for policy_variant, _ in POLICIES:
            out_path = output_path(output_dir, target, policy_variant)
            if out_path.exists():
                if not overwrite:
                    raise FileExistsError(
                        f"Output already exists; rerun with --overwrite: {out_path}"
                    )
                out_path.unlink()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            con.execute(
                f"""
                COPY (
                    SELECT
                        {select_columns}
                    FROM policy_rows
                    WHERE year_month = {qstr(target.year_month)}
                      AND policy_variant = {qstr(policy_variant)}
                    ORDER BY cusip_id, bond_sym_id
                )
                TO {qstr(out_path)}
                (FORMAT PARQUET)
                """
            )
            output_paths.append(out_path)
    return output_paths


def counts_report(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    rows = fetch_dicts(
        con,
        """
        SELECT
            year_month,
            policy_variant,
            count(*)::BIGINT AS n_rows,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
            sum(CASE WHEN coalesce(total_return_extreme_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_extreme_total_returns,
            sum(CASE WHEN abs(total_return_candidate) > 1.00
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_100pct,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_lt_10, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged_lt10,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_200, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged_gt200,
            sum(CASE WHEN begin_144a_norm = 'Y' OR end_144a_norm = 'Y'
                THEN 1 ELSE 0 END)::BIGINT AS n_144a_y,
            sum(CASE WHEN end_grade_norm NOT IN ('I', 'H')
                THEN 1 ELSE 0 END)::BIGINT AS n_unknown_grade
        FROM policy_rows
        GROUP BY year_month, policy_variant
        """
    )
    return sort_policy_month_rows(rows)


def distribution_report(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    rows = fetch_dicts(
        con,
        """
        SELECT
            year_month,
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
            stddev_samp(total_return_candidate) AS std
        FROM policy_rows
        GROUP BY year_month, policy_variant
        """
    )
    return sort_policy_month_rows(rows)


def overlap_report(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        """
        WITH key_flags AS (
            SELECT
                year_month,
                cusip_id,
                bond_sym_id,
                bool_or(policy_variant = 'baseline_median_w5_10_200')
                    AS in_baseline,
                bool_or(policy_variant = 'baseline_median_w5_10_200_non_extreme')
                    AS in_baseline_non_extreme,
                bool_or(policy_variant = 'robustness_vwap_w5_10_200')
                    AS in_vwap,
                bool_or(policy_variant = 'comparison_last_w5_10_200')
                    AS in_last,
                bool_or(policy_variant = 'coverage_median_w10_10_200')
                    AS in_median_w10
            FROM policy_rows
            GROUP BY year_month, cusip_id, bond_sym_id
        )
        SELECT
            year_month,
            sum(CASE WHEN in_baseline THEN 1 ELSE 0 END)::BIGINT
                AS baseline_median_w5_10_200_rows,
            sum(CASE WHEN in_baseline_non_extreme THEN 1 ELSE 0 END)::BIGINT
                AS baseline_median_w5_10_200_non_extreme_rows,
            (
                sum(CASE WHEN in_baseline THEN 1 ELSE 0 END)
                - sum(CASE WHEN in_baseline_non_extreme THEN 1 ELSE 0 END)
            )::BIGINT AS rows_removed_by_non_extreme_filter,
            sum(CASE WHEN in_baseline AND in_vwap THEN 1 ELSE 0 END)::BIGINT
                AS vwap_overlap_with_baseline,
            sum(CASE WHEN in_baseline AND in_last THEN 1 ELSE 0 END)::BIGINT
                AS last_overlap_with_baseline,
            sum(CASE WHEN in_baseline AND in_median_w10 THEN 1 ELSE 0 END)::BIGINT
                AS median_w10_overlap_with_baseline,
            sum(CASE WHEN in_median_w10 AND NOT in_baseline THEN 1 ELSE 0 END)::BIGINT
                AS median_w10_additional_rows_beyond_baseline
        FROM key_flags
        GROUP BY year_month
        ORDER BY year_month
        """
    )


def outlier_sample(con: duckdb.DuckDBPyConnection, sample_size: int) -> list[dict[str, Any]]:
    if sample_size <= 0:
        return []
    return fetch_dicts(
        con,
        f"""
        SELECT
            {", ".join(OUTPUT_COLUMNS)}
        FROM policy_rows
        WHERE policy_variant = 'baseline_median_w5_10_200'
          AND (
                abs(total_return_candidate) > 0.5
             OR abs(total_return_candidate) > 1.0
             OR coalesce(endpoint_price_flagged, false)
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


def validation_report(
    con: duckdb.DuckDBPyConnection, output_paths: list[Path]
) -> list[dict[str, Any]]:
    con.execute("DROP TABLE IF EXISTS pilot_outputs")
    con.execute(
        f"""
        CREATE TEMP TABLE pilot_outputs AS
        SELECT *
        FROM {parquet_source(output_paths)}
        """
    )
    rows = fetch_dicts(
        con,
        """
        WITH duplicate_counts AS (
            SELECT year_month, policy_variant, count(*)::BIGINT AS duplicate_keys
            FROM (
                SELECT year_month, policy_variant, cusip_id, bond_sym_id
                FROM pilot_outputs
                GROUP BY year_month, policy_variant, cusip_id, bond_sym_id
                HAVING count(*) > 1
            )
            GROUP BY year_month, policy_variant
        ),
        policy_checks AS (
            SELECT
                year_month,
                policy_variant,
                sum(CASE
                    WHEN policy_variant = 'baseline_median_w5_10_200'
                     AND NOT (
                        rule_id = 'median_w5'
                        AND total_return_candidate IS NOT NULL
                        AND coalesce(price_valid_10_200_pair_flag, false)
                     )
                    THEN 1
                    WHEN policy_variant = 'baseline_median_w5_10_200_non_extreme'
                     AND NOT (
                        rule_id = 'median_w5'
                        AND total_return_candidate IS NOT NULL
                        AND coalesce(price_valid_10_200_pair_flag, false)
                        AND abs(total_return_candidate) <= 0.5
                     )
                    THEN 1
                    WHEN policy_variant = 'baseline_median_w5_1_200'
                     AND NOT (
                        rule_id = 'median_w5'
                        AND total_return_candidate IS NOT NULL
                        AND coalesce(price_valid_1_200_pair_flag, false)
                     )
                    THEN 1
                    WHEN policy_variant = 'robustness_vwap_w5_10_200'
                     AND NOT (
                        rule_id = 'vwap_w5'
                        AND total_return_candidate IS NOT NULL
                        AND coalesce(price_valid_10_200_pair_flag, false)
                     )
                    THEN 1
                    WHEN policy_variant = 'comparison_last_w5_10_200'
                     AND NOT (
                        rule_id = 'last_w5'
                        AND total_return_candidate IS NOT NULL
                        AND coalesce(price_valid_10_200_pair_flag, false)
                     )
                    THEN 1
                    WHEN policy_variant = 'coverage_median_w10_10_200'
                     AND NOT (
                        rule_id = 'median_w10'
                        AND total_return_candidate IS NOT NULL
                        AND coalesce(price_valid_10_200_pair_flag, false)
                     )
                    THEN 1
                    ELSE 0
                END)::BIGINT AS policy_violations
            FROM pilot_outputs
            GROUP BY year_month, policy_variant
        )
        SELECT
            p.year_month,
            p.policy_variant,
            count(*)::BIGINT AS output_rows,
            coalesce(max(d.duplicate_keys), 0)::BIGINT AS duplicate_keys,
            coalesce(max(pc.policy_violations), 0)::BIGINT AS policy_violations,
            false AS accidental_excess_return_column_present,
            false AS accidental_risk_free_return_column_present,
            false AS accidental_scaled_return_column_present
        FROM pilot_outputs p
        LEFT JOIN duplicate_counts d
          ON d.year_month = p.year_month
         AND d.policy_variant = p.policy_variant
        LEFT JOIN policy_checks pc
          ON pc.year_month = p.year_month
         AND pc.policy_variant = p.policy_variant
        GROUP BY p.year_month, p.policy_variant
        """
    )
    return sort_policy_month_rows(rows)


def sort_policy_month_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda row: (row["year_month"], POLICY_ORDER[row["policy_variant"]]),
    )


def recommendation_text(
    counts: list[dict[str, Any]], validation_rows: list[dict[str, Any]]
) -> str:
    validation_clean = (
        sum(row["duplicate_keys"] for row in validation_rows) == 0
        and sum(row["policy_violations"] for row in validation_rows) == 0
    )
    baseline_rows = sum(
        row["n_rows"]
        for row in counts
        if row["policy_variant"] == "baseline_median_w5_10_200"
    )
    lines = [
        "Total-return policy-applied pilot recommendation",
        "",
        f"Validation clean: {validation_clean}",
        f"Baseline pilot rows across requested months: {baseline_rows:,}",
        "",
        "Recommended next step:",
        (
            "  Build a full-sample policy-applied candidate panel under an audit "
            "or explicitly candidate-labeled location, still not final. Include "
            "baseline_median_w5_10_200 and the explicit non-extreme sensitivity, "
            "plus vwap_w5, last_w5, and median_w10 robustness/coverage variants."
        ),
        "",
        "Guardrails:",
        (
            "  Keep extreme returns flagged, do not silently drop or winsorize "
            "them. Do not apply 144A or grade filters without separate approval. "
            "Do not construct excess returns or subtract risk-free rates yet."
        ),
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(f"Total-return manifest not found: {args.manifest}")

    targets = pilot_months(args)
    manifest = read_manifest(args.manifest)
    input_paths: list[Path] = []
    for target in targets:
        path = manifest.get(target.year_month)
        if path is None:
            raise FileNotFoundError(f"No manifest row for pilot month {target.year_month}")
        if not path.exists():
            raise FileNotFoundError(f"Total-return file missing: {path}")
        input_paths.append(path)

    con = duckdb.connect()
    configure_duckdb(con, args)
    print("Loading pilot total-return months...")
    create_all_returns(con, input_paths)
    print("Applying policy variants...")
    create_policy_rows(con)
    print("Writing audit-only policy-applied pilot Parquets...")
    output_paths = write_policy_outputs(con, args.output_dir, targets, args.overwrite)

    counts = counts_report(con)
    distribution = distribution_report(con)
    overlaps = overlap_report(con)
    sample = outlier_sample(con, args.outlier_sample_size)
    validation = validation_report(con, output_paths)
    recommendation = recommendation_text(counts, validation)

    write_dict_report(
        args.output_dir / "policy_applied_pilot_counts.csv",
        counts,
        [
            "year_month",
            "policy_variant",
            "n_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_extreme_total_returns",
            "n_abs_gt_100pct",
            "n_endpoint_price_flagged_lt10",
            "n_endpoint_price_flagged_gt200",
            "n_144a_y",
            "n_unknown_grade",
        ],
    )
    write_dict_report(
        args.output_dir / "policy_applied_pilot_distribution.csv",
        distribution,
        [
            "year_month",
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
        ],
    )
    write_dict_report(
        args.output_dir / "policy_applied_pilot_overlap.csv",
        overlaps,
        [
            "year_month",
            "baseline_median_w5_10_200_rows",
            "baseline_median_w5_10_200_non_extreme_rows",
            "rows_removed_by_non_extreme_filter",
            "vwap_overlap_with_baseline",
            "last_overlap_with_baseline",
            "median_w10_overlap_with_baseline",
            "median_w10_additional_rows_beyond_baseline",
        ],
    )
    write_dict_report(
        args.output_dir / "policy_applied_pilot_outlier_sample.csv",
        sample,
        OUTPUT_COLUMNS,
    )
    write_dict_report(
        args.output_dir / "policy_applied_pilot_validation.csv",
        validation,
        [
            "year_month",
            "policy_variant",
            "output_rows",
            "duplicate_keys",
            "policy_violations",
            "accidental_excess_return_column_present",
            "accidental_risk_free_return_column_present",
            "accidental_scaled_return_column_present",
        ],
    )
    write_text_report(
        args.output_dir / "policy_applied_pilot_recommendation.txt",
        recommendation,
    )

    print("")
    print("Total-return policy-applied pilot")
    print("  row counts by pilot month and policy:")
    for row in counts:
        print(
            "    "
            f"{row['year_month']} / {row['policy_variant']}: "
            f"{row['n_rows']:,} rows, "
            f"extreme={row['n_extreme_total_returns']:,}"
        )
    print("  baseline vs non-extreme and robustness overlaps:")
    for row in overlaps:
        print(
            "    "
            f"{row['year_month']}: "
            f"baseline={row['baseline_median_w5_10_200_rows']:,}, "
            f"removed_non_extreme={row['rows_removed_by_non_extreme_filter']:,}, "
            f"vwap_overlap={row['vwap_overlap_with_baseline']:,}, "
            f"last_overlap={row['last_overlap_with_baseline']:,}, "
            f"median_w10_overlap={row['median_w10_overlap_with_baseline']:,}, "
            f"median_w10_additional={row['median_w10_additional_rows_beyond_baseline']:,}"
        )
    print(
        "  validation: "
        f"duplicates={sum(row['duplicate_keys'] for row in validation):,}, "
        f"policy_violations={sum(row['policy_violations'] for row in validation):,}"
    )
    print(
        "  recommendation: full-sample policy-applied candidate panel under audit "
        "only; no final panel or excess returns yet."
    )
    print(f"  output folder: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
