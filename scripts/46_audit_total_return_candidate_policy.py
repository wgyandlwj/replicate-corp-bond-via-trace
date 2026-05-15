#!/usr/bin/env python3
"""Audit candidate policies for future TRACE total-return panels.

This script is read-only with respect to total-return candidate parquet files.
It does not write a final panel, drop rows, cap or winsorize returns, construct
excess returns, subtract risk-free rates, or choose a final endpoint rule.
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
RULES = ["median_w5", "vwap_w5", "last_w5", "median_w10"]
RULE_ORDER_SQL = (
    "CASE rule_id "
    "WHEN 'median_w5' THEN 1 "
    "WHEN 'vwap_w5' THEN 2 "
    "WHEN 'last_w5' THEN 3 "
    "WHEN 'median_w10' THEN 4 "
    "ELSE 99 END"
)
TOTAL_RULE_ORDER_SQL = (
    "CASE t.rule_id "
    "WHEN 'median_w5' THEN 1 "
    "WHEN 'vwap_w5' THEN 2 "
    "WHEN 'last_w5' THEN 3 "
    "WHEN 'median_w10' THEN 4 "
    "ELSE 99 END"
)
SAMPLE_PERIODS = [
    ("full_available", "2002-08", "2020-09"),
    ("target_2003_08_to_2020_09", "2003-08", "2020-09"),
]
POLICY_VARIANTS = [
    ("available_only", "coalesce(total_return_available_flag, false)"),
    (
        "available_and_positive_price",
        """
        coalesce(total_return_available_flag, false)
        AND coalesce(price_valid_positive_pair_flag, false)
        """,
    ),
    (
        "available_and_1_200",
        """
        coalesce(total_return_available_flag, false)
        AND coalesce(price_valid_1_200_pair_flag, false)
        """,
    ),
    (
        "available_and_1_500",
        """
        coalesce(total_return_available_flag, false)
        AND coalesce(price_valid_1_500_pair_flag, false)
        """,
    ),
    (
        "available_and_10_200",
        """
        coalesce(total_return_available_flag, false)
        AND coalesce(price_valid_10_200_pair_flag, false)
        """,
    ),
    (
        "available_and_10_500",
        """
        coalesce(total_return_available_flag, false)
        AND coalesce(price_valid_10_500_pair_flag, false)
        """,
    ),
    (
        "available_no_endpoint_flags_lt10_gt200",
        """
        coalesce(total_return_available_flag, false)
        AND NOT coalesce(either_endpoint_price_flagged_lt_10, false)
        AND NOT coalesce(either_endpoint_price_flagged_gt_200, false)
        """,
    ),
    (
        "available_non_extreme_total_return",
        """
        coalesce(total_return_available_flag, false)
        AND abs(total_return_candidate) <= 0.5
        """,
    ),
    (
        "available_10_200_and_non_extreme",
        """
        coalesce(total_return_available_flag, false)
        AND coalesce(price_valid_10_200_pair_flag, false)
        AND abs(total_return_candidate) <= 0.5
        """,
    ),
]
POLICY_ORDER = {name: index for index, (name, _) in enumerate(POLICY_VARIANTS)}
RULE_MANIFEST_COLUMNS = {
    "last_w5": "n_last_w5_rows",
    "median_w5": "n_median_w5_rows",
    "vwap_w5": "n_vwap_w5_rows",
    "median_w10": "n_median_w10_rows",
}


@dataclass(frozen=True)
class MonthTarget:
    year: int
    month: int

    @property
    def year_month(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit candidate policies for monthly TRACE total returns."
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
        default=Path("data/audit/phase2/total_return_policy_audit"),
    )
    parser.add_argument("--start-year", type=int, default=EXPECTED_START_YEAR)
    parser.add_argument("--start-month", type=int, default=EXPECTED_START_MONTH)
    parser.add_argument("--end-year", type=int, default=EXPECTED_END_YEAR)
    parser.add_argument("--end-month", type=int, default=EXPECTED_END_MONTH)
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_total_return_policy_audit_duckdb"),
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


def fetch_one_dict(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    rows = fetch_dicts(con, sql)
    if len(rows) != 1:
        raise ValueError(f"Expected one row, got {len(rows)} rows for query:\n{sql}")
    return rows[0]


def parquet_source(paths: list[Path]) -> str:
    if not paths:
        raise ValueError("No total-return parquet paths supplied")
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
            row["n_rows_total"] = to_int(raw.get("n_rows_total"))
            for column in RULE_MANIFEST_COLUMNS.values():
                row[column] = to_int(raw.get(column))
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
            total_return_deferred_flag,
            total_return_deferred_reason,
            total_return_extreme_flag,
            price_return_extreme_flag,
            price_transition_category,
            coupon_feasibility_category,
            pair_return_ready_flag,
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
            begin_cpn_rt,
            end_cpn_rt,
            begin_cpn_type_cd,
            end_cpn_type_cd,
            begin_grade,
            end_grade,
            begin_ind_144a,
            end_ind_144a,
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
            ) AS endpoint_price_flagged
        FROM {parquet_source(paths)}
        WHERE rule_id IN ('median_w5', 'vwap_w5', 'last_w5', 'median_w10')
        """
    )


def period_filter(start: str, end: str) -> str:
    return f"year_month BETWEEN {qstr(start)} AND {qstr(end)}"


def policy_counts(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    selects: list[str] = []
    for sample_period, start, end in SAMPLE_PERIODS:
        for variant, predicate in POLICY_VARIANTS:
            selects.append(
                f"""
                SELECT
                    {qstr(sample_period)} AS sample_period,
                    rule_id,
                    {qstr(variant)} AS policy_variant,
                    count(*)::BIGINT AS n_rows,
                    count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
                    count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
                    count(DISTINCT year_month)::BIGINT AS n_year_months,
                    count(*)::BIGINT AS n_bond_months,
                    sum(CASE WHEN coalesce(total_return_available_flag, false)
                        THEN 1 ELSE 0 END)::BIGINT AS n_total_return_available,
                    sum(CASE WHEN coalesce(total_return_extreme_flag, false)
                        THEN 1 ELSE 0 END)::BIGINT AS n_total_return_extreme,
                    sum(CASE WHEN coalesce(price_return_extreme_flag, false)
                        THEN 1 ELSE 0 END)::BIGINT AS n_price_return_extreme,
                    sum(CASE WHEN coalesce(either_endpoint_price_flagged_lt_1, false)
                        THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged_lt_1,
                    sum(CASE WHEN coalesce(either_endpoint_price_flagged_lt_10, false)
                        THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged_lt_10,
                    sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_200, false)
                        THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged_gt_200,
                    sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_500, false)
                        THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged_gt_500,
                    sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_1000, false)
                        THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged_gt_1000
                    ,
                    sum(CASE WHEN coalesce(endpoint_price_flagged, false)
                        THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_flagged
                FROM all_returns
                WHERE {period_filter(start, end)}
                  AND ({predicate})
                GROUP BY rule_id
                """
            )
    rows = fetch_dicts(con, "\nUNION ALL\n".join(selects))
    return sort_policy_rows(rows)


def policy_distribution(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    selects: list[str] = []
    for sample_period, start, end in SAMPLE_PERIODS:
        for variant, predicate in POLICY_VARIANTS:
            selects.append(
                f"""
                SELECT
                    {qstr(sample_period)} AS sample_period,
                    rule_id,
                    {qstr(variant)} AS policy_variant,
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
                FROM all_returns
                WHERE {period_filter(start, end)}
                  AND ({predicate})
                GROUP BY rule_id
                """
            )
    rows = fetch_dicts(con, "\nUNION ALL\n".join(selects))
    return sort_policy_rows(rows)


def policy_by_year(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    selects: list[str] = []
    for sample_period, start, end in SAMPLE_PERIODS:
        for variant, predicate in POLICY_VARIANTS:
            selects.append(
                f"""
                SELECT
                    substring(year_month, 1, 4) AS year,
                    {qstr(sample_period)} AS sample_period,
                    rule_id,
                    {qstr(variant)} AS policy_variant,
                    count(*)::BIGINT AS n_rows,
                    count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
                    quantile_cont(total_return_candidate, 0.50)
                        AS median_total_return,
                    avg(total_return_candidate) AS mean_total_return,
                    quantile_cont(total_return_candidate, 0.01) AS p01,
                    quantile_cont(total_return_candidate, 0.99) AS p99,
                    sum(CASE WHEN coalesce(total_return_extreme_flag, false)
                        THEN 1 ELSE 0 END)::BIGINT AS n_total_return_extreme
                FROM all_returns
                WHERE {period_filter(start, end)}
                  AND ({predicate})
                GROUP BY 1, rule_id
                """
            )
    rows = fetch_dicts(con, "\nUNION ALL\n".join(selects))
    return sorted(
        rows,
        key=lambda row: (
            row["year"],
            row["sample_period"],
            RULES.index(row["rule_id"]),
            POLICY_ORDER[row["policy_variant"]],
        ),
    )


def baseline_median_w5_detail_from_reports(
    counts: list[dict[str, Any]], distribution: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    dist_by_key = {
        (row["sample_period"], row["rule_id"], row["policy_variant"]): row
        for row in distribution
    }
    rows: list[dict[str, Any]] = []
    for row in counts:
        if row["rule_id"] != "median_w5":
            continue
        dist = dist_by_key.get(
            (row["sample_period"], row["rule_id"], row["policy_variant"]), {}
        )
        rows.append(
            {
                "sample_period": row["sample_period"],
                "policy_variant": row["policy_variant"],
                "n_rows": row["n_rows"],
                "n_unique_cusip_id": row["n_unique_cusip_id"],
                "n_unique_bond_sym_id": row["n_unique_bond_sym_id"],
                "n_year_months": row["n_year_months"],
                "n_total_return_extreme": row["n_total_return_extreme"],
                "n_abs_gt_100pct": dist.get("n_abs_gt_100pct", ""),
                "n_endpoint_flagged": row.get("n_endpoint_flagged", ""),
                "median_total_return": dist.get("median", ""),
                "mean_total_return": dist.get("mean", ""),
                "p01": dist.get("p01", ""),
                "p99": dist.get("p99", ""),
                "max": dist.get("max", ""),
            }
        )
    return sorted(
        rows,
        key=lambda item: (
            item["sample_period"],
            POLICY_ORDER[item["policy_variant"]],
        ),
    )


def rule_comparison(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    con.execute("DROP TABLE IF EXISTS available_rule_wide")
    con.execute(
        """
        CREATE TEMP TABLE available_rule_wide AS
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            max(CASE WHEN rule_id = 'median_w5'
                THEN total_return_candidate ELSE NULL END) AS median_w5_return,
            max(CASE WHEN rule_id = 'vwap_w5'
                THEN total_return_candidate ELSE NULL END) AS vwap_w5_return,
            max(CASE WHEN rule_id = 'last_w5'
                THEN total_return_candidate ELSE NULL END) AS last_w5_return,
            max(CASE WHEN rule_id = 'median_w10'
                THEN total_return_candidate ELSE NULL END) AS median_w10_return,
            bool_or(CASE WHEN rule_id = 'median_w5'
                THEN coalesce(total_return_extreme_flag, false)
                ELSE false END) AS median_w5_extreme,
            bool_or(CASE WHEN rule_id = 'vwap_w5'
                THEN coalesce(total_return_extreme_flag, false)
                ELSE false END) AS vwap_w5_extreme,
            bool_or(CASE WHEN rule_id = 'last_w5'
                THEN coalesce(total_return_extreme_flag, false)
                ELSE false END) AS last_w5_extreme,
            bool_or(CASE WHEN rule_id = 'median_w10'
                THEN coalesce(total_return_extreme_flag, false)
                ELSE false END) AS median_w10_extreme
        FROM all_returns
        WHERE coalesce(total_return_available_flag, false)
        GROUP BY cusip_id, bond_sym_id, year_month
        """
    )
    comparisons = [
        ("median_w5_vs_vwap_w5", "vwap_w5_return", "vwap_w5_extreme"),
        ("median_w5_vs_last_w5", "last_w5_return", "last_w5_extreme"),
        (
            "median_w5_vs_median_w10",
            "median_w10_return",
            "median_w10_extreme",
        ),
    ]
    selects: list[str] = []
    for sample_period, start, end in SAMPLE_PERIODS:
        for comparison_name, other_return, other_extreme in comparisons:
            selects.append(
                f"""
                SELECT
                    {qstr(sample_period)} AS sample_period,
                    {qstr(comparison_name)} AS comparison,
                    count(*)::BIGINT AS n_common_rows,
                    quantile_cont(abs_total_return_diff, 0.50)
                        AS p50_abs_total_return_diff,
                    quantile_cont(abs_total_return_diff, 0.95)
                        AS p95_abs_total_return_diff,
                    quantile_cont(abs_total_return_diff, 0.99)
                        AS p99_abs_total_return_diff,
                    max(abs_total_return_diff) AS max_abs_total_return_diff,
                    sum(CASE WHEN median_extreme AND NOT other_extreme
                        THEN 1 ELSE 0 END)::BIGINT
                        AS n_median_w5_extreme_other_not,
                    sum(CASE WHEN other_extreme AND NOT median_extreme
                        THEN 1 ELSE 0 END)::BIGINT
                        AS n_other_extreme_median_w5_not
                FROM (
                    SELECT
                        abs(median_w5_return - {other_return})
                            AS abs_total_return_diff,
                        coalesce(median_w5_extreme, false) AS median_extreme,
                        coalesce({other_extreme}, false) AS other_extreme
                    FROM available_rule_wide
                    WHERE {period_filter(start, end)}
                      AND median_w5_return IS NOT NULL
                      AND {other_return} IS NOT NULL
                ) joined
                """
            )
    rows = fetch_dicts(con, "\nUNION ALL\n".join(selects))
    return rows


def extreme_attribution(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    selects: list[str] = []
    for sample_period, start, end in SAMPLE_PERIODS:
        selects.append(
            f"""
            SELECT
                {qstr(sample_period)} AS sample_period,
                rule_id,
                coalesce(nullif(price_transition_category, ''), '<blank>')
                    AS price_transition_category,
                coalesce(nullif(coupon_feasibility_category, ''), '<blank>')
                    AS coupon_feasibility_category,
                coalesce(nullif(total_return_deferred_reason, ''), '<blank>')
                    AS total_return_deferred_reason,
                coalesce(either_endpoint_price_flagged_lt_1, false)
                    AS either_endpoint_price_flagged_lt_1,
                coalesce(either_endpoint_price_flagged_lt_10, false)
                    AS either_endpoint_price_flagged_lt_10,
                coalesce(either_endpoint_price_flagged_gt_200, false)
                    AS either_endpoint_price_flagged_gt_200,
                coalesce(either_endpoint_price_flagged_gt_500, false)
                    AS either_endpoint_price_flagged_gt_500,
                coalesce(either_endpoint_price_flagged_gt_1000, false)
                    AS either_endpoint_price_flagged_gt_1000,
                coalesce(nullif(begin_grade, ''), '<blank>') AS begin_grade,
                coalesce(nullif(end_grade, ''), '<blank>') AS end_grade,
                coalesce(nullif(begin_cpn_type_cd, ''), '<blank>')
                    AS begin_cpn_type_cd,
                coalesce(nullif(end_cpn_type_cd, ''), '<blank>')
                    AS end_cpn_type_cd,
                coalesce(nullif(begin_ind_144a, ''), '<blank>')
                    AS begin_ind_144a,
                coalesce(nullif(end_ind_144a, ''), '<blank>')
                    AS end_ind_144a,
                count(*)::BIGINT AS n_rows,
                count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
                count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
                min(total_return_candidate) AS min_total_return,
                max(total_return_candidate) AS max_total_return
            FROM all_returns
            WHERE {period_filter(start, end)}
              AND coalesce(total_return_available_flag, false)
              AND abs(total_return_candidate) > 0.5
            GROUP BY
                rule_id,
                price_transition_category,
                coupon_feasibility_category,
                total_return_deferred_reason,
                either_endpoint_price_flagged_lt_1,
                either_endpoint_price_flagged_lt_10,
                either_endpoint_price_flagged_gt_200,
                either_endpoint_price_flagged_gt_500,
                either_endpoint_price_flagged_gt_1000,
                begin_grade,
                end_grade,
                begin_cpn_type_cd,
                end_cpn_type_cd,
                begin_ind_144a,
                end_ind_144a
            """
        )
    rows = fetch_dicts(con, "\nUNION ALL\n".join(selects))
    return sorted(
        rows,
        key=lambda row: (
            row["sample_period"],
            RULES.index(row["rule_id"]),
            -row["n_rows"],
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
            rule_id,
            begin_price,
            end_price,
            price_return,
            coupon_cash_flow_candidate,
            coupon_return_component,
            total_return_candidate,
            price_transition_category,
            coupon_feasibility_category,
            begin_cpn_type_cd,
            end_cpn_type_cd,
            begin_grade,
            end_grade,
            begin_ind_144a,
            end_ind_144a,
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
            total_extreme_but_price_not_extreme,
            price_extreme_but_total_not_extreme
        FROM all_returns
        WHERE rule_id = 'median_w5'
          AND coalesce(total_return_available_flag, false)
          AND (
                abs(total_return_candidate) > 0.5
             OR abs(total_return_candidate) > 1.0
             OR coalesce(endpoint_price_flagged, false)
             OR coalesce(total_extreme_but_price_not_extreme, false)
             OR coalesce(price_extreme_but_total_not_extreme, false)
          )
        ORDER BY
            abs(total_return_candidate) DESC NULLS LAST,
            coalesce(endpoint_price_flagged, false) DESC,
            year_month
        LIMIT {sample_size}
        """
    )


def sort_policy_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda row: (
            row["sample_period"],
            RULES.index(row["rule_id"]),
            POLICY_ORDER[row["policy_variant"]],
        ),
    )


def get_policy_row(
    rows: list[dict[str, Any]],
    sample_period: str,
    rule_id: str,
    policy_variant: str,
) -> dict[str, Any]:
    for row in rows:
        if (
            row["sample_period"] == sample_period
            and row["rule_id"] == rule_id
            and row["policy_variant"] == policy_variant
        ):
            return row
    return {}


def recommendation_text(
    counts: list[dict[str, Any]],
    distribution: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
) -> str:
    baseline_full = get_policy_row(
        counts, "full_available", "median_w5", "available_and_10_200"
    )
    baseline_target = get_policy_row(
        counts,
        "target_2003_08_to_2020_09",
        "median_w5",
        "available_and_10_200",
    )
    non_extreme_target = get_policy_row(
        counts,
        "target_2003_08_to_2020_09",
        "median_w5",
        "available_10_200_and_non_extreme",
    )
    one_200_target = get_policy_row(
        counts,
        "target_2003_08_to_2020_09",
        "median_w5",
        "available_and_1_200",
    )
    comparison_lines = []
    for row in comparisons:
        if row["sample_period"] == "target_2003_08_to_2020_09":
            comparison_lines.append(
                "  "
                + f"{row['comparison']}: common={row['n_common_rows']:,}, "
                + f"p95_abs_diff={row['p95_abs_total_return_diff']}, "
                + f"p99_abs_diff={row['p99_abs_total_return_diff']}"
            )
    dist_target = get_policy_row(
        distribution,
        "target_2003_08_to_2020_09",
        "median_w5",
        "available_and_10_200",
    )
    lines = [
        "Total-return candidate policy audit recommendation",
        "",
        "Recommended next coding step:",
        (
            "  Implement a read-only pilot policy application script that writes "
            "candidate policy panels for comparison, not a final analysis-ready "
            "return panel. The pilot should preserve all diagnostics and avoid "
            "excess-return construction or risk-free subtraction."
        ),
        "",
        "Baseline candidate policy to test next:",
        "  median_w5 + total_return_available_flag + price_valid_10_200_pair_flag",
        (
            "  Full-period rows under this candidate: "
            f"{baseline_full.get('n_rows', 0):,}"
        ),
        (
            "  Target-period rows under this candidate: "
            f"{baseline_target.get('n_rows', 0):,}"
        ),
        "",
        "Robustness variants to carry:",
        (
            "  median_w5 + 1_200: "
            f"{one_200_target.get('n_rows', 0):,} target-period rows"
        ),
        "  vwap_w5 + 10_200",
        "  last_w5 + 10_200",
        "  median_w10 + 10_200 as coverage sensitivity",
        "",
        "Extreme returns:",
        (
            "  Keep extreme returns flagged for now rather than excluding or "
            "winsorizing them in this audit stage. For the target-period median_w5 "
            "+ 10_200 candidate, the non-extreme subset has "
            f"{non_extreme_target.get('n_rows', 0):,} rows."
        ),
        "",
        "Distribution note:",
        (
            "  Target-period median_w5 + 10_200 distribution: "
            f"n={dist_target.get('n', 0):,}, "
            f"median={dist_target.get('median', '')}, "
            f"p01={dist_target.get('p01', '')}, "
            f"p99={dist_target.get('p99', '')}."
        ),
        "",
        "Rule comparison highlights:",
        *comparison_lines,
        "",
        "144A and grade:",
        (
            "  Delay 144A and grade filtering until later. They should remain "
            "carried fields and audit dimensions until excess-return inputs, "
            "characteristics, and sample restrictions are designed together."
        ),
        "",
        "Literature benchmark:",
        (
            "  These candidate counts are intentionally larger than the final "
            "paper sample should be. Later excess-return requirements, risk-free "
            "or Treasury inputs, characteristics, and final sample restrictions "
            "will reduce coverage; this audit should not force a match yet."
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
    print("Loading total-return candidate fields into DuckDB...")
    create_all_returns(con, total_return_paths)

    print("Computing policy variant counts...")
    counts = policy_counts(con)
    print("Computing policy return distributions...")
    distribution = policy_distribution(con)
    print("Computing policy by-year summaries...")
    by_year = policy_by_year(con)
    print("Building baseline median_w5 detail from counts/distributions...")
    baseline_detail = baseline_median_w5_detail_from_reports(counts, distribution)
    print("Computing rule comparisons...")
    comparisons = rule_comparison(con)
    print("Computing extreme-return attribution...")
    attribution = extreme_attribution(con)
    print("Sampling median_w5 outliers...")
    sample = outlier_sample(con, args.outlier_sample_size)
    recommendation = recommendation_text(counts, distribution, comparisons)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_dict_report(
        args.output_dir / "total_return_policy_variant_counts.csv",
        counts,
        [
            "sample_period",
            "rule_id",
            "policy_variant",
            "n_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_year_months",
            "n_bond_months",
            "n_total_return_available",
            "n_total_return_extreme",
            "n_price_return_extreme",
            "n_endpoint_price_flagged_lt_1",
            "n_endpoint_price_flagged_lt_10",
            "n_endpoint_price_flagged_gt_200",
            "n_endpoint_price_flagged_gt_500",
            "n_endpoint_price_flagged_gt_1000",
        ],
    )
    write_dict_report(
        args.output_dir / "total_return_policy_distribution.csv",
        distribution,
        [
            "sample_period",
            "rule_id",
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
        args.output_dir / "total_return_policy_by_year.csv",
        by_year,
        [
            "year",
            "sample_period",
            "rule_id",
            "policy_variant",
            "n_rows",
            "n_unique_cusip_id",
            "median_total_return",
            "mean_total_return",
            "p01",
            "p99",
            "n_total_return_extreme",
        ],
    )
    write_dict_report(
        args.output_dir / "total_return_baseline_median_w5_detail.csv",
        baseline_detail,
        [
            "sample_period",
            "policy_variant",
            "n_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_year_months",
            "n_total_return_extreme",
            "n_abs_gt_100pct",
            "n_endpoint_flagged",
            "median_total_return",
            "mean_total_return",
            "p01",
            "p99",
            "max",
        ],
    )
    write_dict_report(
        args.output_dir / "total_return_rule_comparison.csv",
        comparisons,
        [
            "sample_period",
            "comparison",
            "n_common_rows",
            "p50_abs_total_return_diff",
            "p95_abs_total_return_diff",
            "p99_abs_total_return_diff",
            "max_abs_total_return_diff",
            "n_median_w5_extreme_other_not",
            "n_other_extreme_median_w5_not",
        ],
    )
    write_dict_report(
        args.output_dir / "total_return_extreme_return_attribution.csv",
        attribution,
        [
            "sample_period",
            "rule_id",
            "price_transition_category",
            "coupon_feasibility_category",
            "total_return_deferred_reason",
            "either_endpoint_price_flagged_lt_1",
            "either_endpoint_price_flagged_lt_10",
            "either_endpoint_price_flagged_gt_200",
            "either_endpoint_price_flagged_gt_500",
            "either_endpoint_price_flagged_gt_1000",
            "begin_grade",
            "end_grade",
            "begin_cpn_type_cd",
            "end_cpn_type_cd",
            "begin_ind_144a",
            "end_ind_144a",
            "n_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "min_total_return",
            "max_total_return",
        ],
    )
    write_dict_report(
        args.output_dir / "total_return_outlier_policy_sample.csv",
        sample,
        [
            "cusip_id",
            "bond_sym_id",
            "year_month",
            "rule_id",
            "begin_price",
            "end_price",
            "price_return",
            "coupon_cash_flow_candidate",
            "coupon_return_component",
            "total_return_candidate",
            "price_transition_category",
            "coupon_feasibility_category",
            "begin_cpn_type_cd",
            "end_cpn_type_cd",
            "begin_grade",
            "end_grade",
            "begin_ind_144a",
            "end_ind_144a",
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
        ],
    )
    write_text_report(
        args.output_dir / "total_return_policy_recommendation.txt",
        recommendation,
    )

    full_available = get_policy_row(
        counts, "full_available", "median_w5", "available_only"
    )
    target_available = get_policy_row(
        counts, "target_2003_08_to_2020_09", "median_w5", "available_only"
    )
    target_1_200 = get_policy_row(
        counts, "target_2003_08_to_2020_09", "median_w5", "available_and_1_200"
    )
    target_10_200 = get_policy_row(
        counts, "target_2003_08_to_2020_09", "median_w5", "available_and_10_200"
    )
    target_10_200_nonextreme = get_policy_row(
        counts,
        "target_2003_08_to_2020_09",
        "median_w5",
        "available_10_200_and_non_extreme",
    )
    print("")
    print("Total-return candidate policy audit")
    print(f"  median_w5 available rows, full: {full_available.get('n_rows', 0):,}")
    print(
        "  median_w5 available rows, target: "
        f"{target_available.get('n_rows', 0):,}"
    )
    print(
        "  target median_w5 rows: "
        f"1_200={target_1_200.get('n_rows', 0):,}, "
        f"10_200={target_10_200.get('n_rows', 0):,}, "
        f"10_200_non_extreme={target_10_200_nonextreme.get('n_rows', 0):,}"
    )
    print(
        "  target median_w5 extreme counts: "
        f"available={target_available.get('n_total_return_extreme', 0):,}, "
        f"1_200={target_1_200.get('n_total_return_extreme', 0):,}, "
        f"10_200={target_10_200.get('n_total_return_extreme', 0):,}, "
        f"10_200_non_extreme={target_10_200_nonextreme.get('n_total_return_extreme', 0):,}"
    )
    print("  rule comparison highlights:")
    for row in comparisons:
        if row["sample_period"] == "target_2003_08_to_2020_09":
            print(
                "    "
                f"{row['comparison']}: common={row['n_common_rows']:,}, "
                f"p95={row['p95_abs_total_return_diff']}, "
                f"p99={row['p99_abs_total_return_diff']}"
            )
    print(
        "  recommended next step: pilot policy application, not final panel; "
        "baseline median_w5 + available + 10_200, with robustness variants."
    )
    print(f"  output folder: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
