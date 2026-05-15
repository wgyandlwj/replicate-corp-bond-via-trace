#!/usr/bin/env python3
"""Validate monthly excess-return candidate files.

This read-only validator checks the production-style excess-return candidate
layer before any scaling, caps, filters, endpoint-rule choice, or final panel
construction. It compares each excess-return file to the promoted
policy-applied total-return source file, validates excess-return formulas, and
writes audit reports only.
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
POLICY_VARIANTS = [
    "baseline_median_w5_10_200",
    "baseline_median_w5_10_200_non_extreme",
    "baseline_median_w5_1_200",
    "robustness_vwap_w5_10_200",
    "comparison_last_w5_10_200",
    "coverage_median_w10_10_200",
]
POLICY_ORDER = {policy: index for index, policy in enumerate(POLICY_VARIANTS)}
EXPECTED_MONTH_POLICY_OUTPUTS = EXPECTED_MONTHS * len(POLICY_VARIANTS)
EXPECTED_TOTAL_ROWS = 9_443_220
EXPECTED_ROWS_BY_POLICY = {
    "baseline_median_w5_10_200": 1_517_914,
    "baseline_median_w5_10_200_non_extreme": 1_515_523,
    "baseline_median_w5_1_200": 1_520_948,
    "robustness_vwap_w5_10_200": 1_517_891,
    "comparison_last_w5_10_200": 1_517_903,
    "coverage_median_w10_10_200": 1_853_041,
}
SAMPLE_PERIODS = [
    ("full_period", "2002-08", "2020-09"),
    ("target_2003_08_to_2020_09", "2003-08", "2020-09"),
]
RETURN_TYPES = [
    ("total_return_candidate", "total_return_candidate"),
    ("simple_rf1m_excess_return_candidate", "simple_rf1m_excess_return_candidate"),
    (
        "treasury_tenor_matched_excess_return_candidate",
        "treasury_tenor_matched_excess_return_candidate",
    ),
]
TREASURY_TENORS = ["1Y", "2Y", "5Y", "7Y", "10Y", "20Y", "30Y"]
KEY_COLUMNS = ["cusip_id", "bond_sym_id", "year_month", "policy_variant"]
PRICE_VALIDITY_COLUMNS = [
    "price_valid_positive_pair_flag",
    "price_valid_1_200_pair_flag",
    "price_valid_1_500_pair_flag",
    "price_valid_10_200_pair_flag",
    "price_valid_10_500_pair_flag",
]
REQUIRED_OUTPUT_COLUMNS = {
    "cusip_id",
    "bond_sym_id",
    "year_month",
    "policy_variant",
    "rule_id",
    "total_return_candidate",
    "price_return",
    "coupon_return_component",
    "simple_rf1m_excess_return_candidate",
    "simple_rf1m_30d_excess_return_check",
    "treasury_tenor_matched_excess_return_candidate",
    "rf1m_monthly_return_duration",
    "rf1m_monthly_return_30d",
    "rf3m_monthly_return_duration",
    "matched_treasury_tenor",
    "matched_treasury_monthly_return",
    "matched_treasury_kytreasnox",
    "remaining_maturity_years",
    "maturity_join_available_flag",
    "treasury_tenor_assigned_flag",
    "treasury_return_available_flag",
    "rf1m_available_flag",
    "simple_rf1m_excess_return_available_flag",
    "treasury_tenor_matched_excess_return_available_flag",
    "simple_rf1m_excess_return_extreme_flag",
    "treasury_tenor_matched_excess_return_extreme_flag",
    "2009_01_30y_treasury_warning_flag",
    "total_return_extreme_flag",
    "begin_mtrty_dt",
    "end_mtrty_dt",
    "begin_endpoint_trade_date",
    "begin_price",
    "end_price",
    "begin_grade",
    "end_grade",
    "begin_ind_144a",
    "end_ind_144a",
    *PRICE_VALIDITY_COLUMNS,
}
REQUIRED_SOURCE_COLUMNS = {
    "cusip_id",
    "bond_sym_id",
    "year_month",
    "policy_variant",
    "total_return_candidate",
    "price_return",
    "coupon_return_component",
    "total_return_extreme_flag",
}


@dataclass(frozen=True)
class MonthTarget:
    year: int
    month: int

    @property
    def year_month(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"

    @property
    def year_month_file(self) -> str:
        return f"{self.year:04d}_{self.month:02d}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate monthly excess-return candidate layer."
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
        "--promoted-policy-manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/"
            "total_return_policy_applied_candidates/"
            "_total_return_policy_applied_candidates_manifest.csv"
        ),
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
        default=Path("data/audit/phase2/excess_return_candidates_full_validation"),
    )
    parser.add_argument("--start-year", type=int, default=EXPECTED_START_YEAR)
    parser.add_argument("--start-month", type=int, default=EXPECTED_START_MONTH)
    parser.add_argument("--end-year", type=int, default=EXPECTED_END_YEAR)
    parser.add_argument("--end-month", type=int, default=EXPECTED_END_MONTH)
    parser.add_argument("--outlier-sample-size", type=int, default=1000)
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_excess_return_validation_duckdb"),
    )
    return parser.parse_args()


def qstr(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    return value


def to_int(value: Any) -> int:
    if value is None:
        return 0
    text = str(value).strip()
    if not text:
        return 0
    return int(float(text))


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


def write_query_report(con: duckdb.DuckDBPyConnection, path: Path, sql: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({sql}) TO {qstr(path)} (HEADER, DELIMITER ',')")
    print(f"Wrote {path}")


def default_excess_path(target: MonthTarget, policy_variant: str) -> Path:
    return (
        Path("data/derived/monthly_returns/trace/excess_return_candidates")
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"policy_variant={policy_variant}"
        / (
            f"trace_excess_return_candidates_"
            f"{target.year_month_file}_{policy_variant}.parquet"
        )
    )


def default_source_path(target: MonthTarget, policy_variant: str) -> Path:
    return (
        Path("data/derived/monthly_returns/trace/total_return_policy_applied_candidates")
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"policy_variant={policy_variant}"
        / (
            f"trace_total_return_policy_applied_candidates_"
            f"{target.year_month_file}_{policy_variant}.parquet"
        )
    )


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
            row["policy_variant"] = str(raw.get("policy_variant", "")).strip()
            row["status"] = str(raw.get("status", "")).strip()
            row["n_rows"] = to_int(raw.get("n_rows"))
            rows.append(row)
    return rows


def manifest_key(row: dict[str, Any]) -> tuple[int, int, str]:
    return int(row["year"]), int(row["month"]), str(row["policy_variant"])


def expected_keys(months: list[MonthTarget]) -> set[tuple[int, int, str]]:
    return {
        (target.year, target.month, policy_variant)
        for target in months
        for policy_variant in POLICY_VARIANTS
    }


def duplicate_manifest_keys(rows: list[dict[str, Any]]) -> int:
    keys = [manifest_key(row) for row in rows]
    return len(keys) - len(set(keys))


def describe_columns(con: duckdb.DuckDBPyConnection, path: Path) -> set[str]:
    if not path.exists():
        return set()
    result = con.execute(f"DESCRIBE SELECT * FROM read_parquet({qstr(path)})")
    return {str(row[0]) for row in result.fetchall()}


def readable_parquet(con: duckdb.DuckDBPyConnection, path: Path) -> bool:
    if not path.exists():
        return False
    try:
        con.execute(f"SELECT COUNT(*) FROM read_parquet({qstr(path)})").fetchone()
        return True
    except Exception:
        return False


def has_forbidden_column(columns: set[str], terms: list[str]) -> bool:
    lowered = [column.lower() for column in columns]
    return any(any(term in column for term in terms) for column in lowered)


def bool_sql(column: str) -> str:
    return f"COALESCE({column}, false)"


def robust_mismatch_sql(actual: str, expected: str) -> str:
    diff = f"ABS(({actual}) - ({expected}))"
    scale = (
        f"GREATEST(ABS({expected}), ABS({actual}), 1.0)"
    )
    return f"{diff} > GREATEST(1e-10, 1e-12 * {scale})"


def optional_schema_difference(output_columns: set[str], source_columns: set[str]) -> str:
    output_only = sorted(output_columns - source_columns)
    source_only = sorted(source_columns - output_columns)
    pieces: list[str] = []
    if output_only:
        pieces.append("output_only=" + "|".join(output_only))
    if source_only:
        pieces.append("source_only=" + "|".join(source_only))
    return "; ".join(pieces)


def collect_period_validation(
    con: duckdb.DuckDBPyConnection,
    target: MonthTarget,
    policy_variant: str,
    manifest_row: dict[str, Any] | None,
    source_row: dict[str, Any] | None,
) -> dict[str, Any]:
    output_path = Path(manifest_row["output_path"]) if manifest_row and manifest_row.get("output_path") else default_excess_path(target, policy_variant)
    source_path = Path(source_row["output_path"]) if source_row and source_row.get("output_path") else default_source_path(target, policy_variant)
    output_exists = output_path.exists()
    source_exists = source_path.exists()
    output_file_readable = readable_parquet(con, output_path)
    source_file_readable = readable_parquet(con, source_path)
    output_columns = describe_columns(con, output_path) if output_file_readable else set()
    source_columns = describe_columns(con, source_path) if source_file_readable else set()
    required_columns_present = REQUIRED_OUTPUT_COLUMNS.issubset(output_columns)
    source_extreme_flag_present = "total_return_extreme_flag" in source_columns

    base_row: dict[str, Any] = {
        "year_month": target.year_month,
        "policy_variant": policy_variant,
        "manifest_status": manifest_row.get("status", "") if manifest_row else "missing_manifest_row",
        "output_file_path": str(output_path),
        "source_policy_file_path": str(source_path),
        "output_file_exists": output_exists,
        "output_file_readable": output_file_readable,
        "source_file_exists": source_exists,
        "source_file_readable": source_file_readable,
        "output_rows": 0,
        "source_policy_rows": 0,
        "row_count_match": False,
        "duplicate_keys": 0,
        "n_simple_rf1m_available": 0,
        "n_treasury_tenor_matched_available": 0,
        "n_maturity_join_available": 0,
        "n_treasury_tenor_assigned": 0,
        "n_treasury_return_available": 0,
        "n_rf1m_available": 0,
        "n_missing_maturity": 0,
        "n_missing_treasury_return": 0,
        "n_missing_rf1m": 0,
        "n_total_return_extreme_source_flag": 0,
        "n_total_return_extreme_recomputed": 0,
        "n_total_return_extreme_flag_mismatches": 0,
        "n_simple_rf1m_excess_extreme": 0,
        "n_treasury_tenor_matched_excess_extreme": 0,
        "n_simple_rf1m_formula_mismatches": 0,
        "n_simple_rf1m_30d_formula_mismatches": 0,
        "n_treasury_matched_formula_mismatches": 0,
        "max_simple_rf1m_formula_abs_diff": 0.0,
        "max_treasury_matched_formula_abs_diff": 0.0,
        "total_return_changed_count": 0,
        "price_return_changed_count": 0,
        "coupon_return_component_changed_count": 0,
        "accidental_scaled_return_column_present": has_forbidden_column(output_columns, ["scaled_return"]),
        "accidental_final_return_column_present": has_forbidden_column(output_columns, ["final_return"]),
        "cap_or_winsor_column_present": has_forbidden_column(output_columns, ["winsor", "_cap", "cap_"]),
        "required_columns_present": required_columns_present,
        "optional_schema_differences": optional_schema_difference(output_columns, source_columns),
        "source_total_return_extreme_count": 0,
        "output_total_return_extreme_count": 0,
        "total_return_extreme_mismatch_count": 0,
    }

    if not (output_file_readable and source_file_readable and required_columns_present):
        return base_row
    if not REQUIRED_SOURCE_COLUMNS.issubset(source_columns):
        return base_row

    row = fetch_one_dict(
        con,
        f"""
        WITH o AS (
            SELECT *
            FROM read_parquet({qstr(output_path)})
        ),
        s AS (
            SELECT *
            FROM read_parquet({qstr(source_path)})
        ),
        duplicate_counts AS (
            SELECT COALESCE(SUM(n - 1), 0)::BIGINT AS duplicate_keys
            FROM (
                SELECT cusip_id, bond_sym_id, year_month, policy_variant, COUNT(*) AS n
                FROM o
                GROUP BY 1, 2, 3, 4
                HAVING COUNT(*) > 1
            )
        ),
        joined AS (
            SELECT
                o.*,
                s.total_return_candidate AS source_total_return_candidate,
                s.price_return AS source_price_return,
                s.coupon_return_component AS source_coupon_return_component,
                s.total_return_extreme_flag AS source_total_return_extreme_flag
            FROM o
            LEFT JOIN s
                ON o.cusip_id = s.cusip_id
                AND o.bond_sym_id = s.bond_sym_id
                AND o.year_month = s.year_month
                AND o.policy_variant = s.policy_variant
        ),
        stats AS (
            SELECT
                COUNT(*) AS output_rows,
                SUM(CASE WHEN {bool_sql('simple_rf1m_excess_return_available_flag')} THEN 1 ELSE 0 END)
                    AS n_simple_rf1m_available,
                SUM(CASE WHEN {bool_sql('treasury_tenor_matched_excess_return_available_flag')} THEN 1 ELSE 0 END)
                    AS n_treasury_tenor_matched_available,
                SUM(CASE WHEN {bool_sql('maturity_join_available_flag')} THEN 1 ELSE 0 END)
                    AS n_maturity_join_available,
                SUM(CASE WHEN {bool_sql('treasury_tenor_assigned_flag')} THEN 1 ELSE 0 END)
                    AS n_treasury_tenor_assigned,
                SUM(CASE WHEN {bool_sql('treasury_return_available_flag')} THEN 1 ELSE 0 END)
                    AS n_treasury_return_available,
                SUM(CASE WHEN {bool_sql('rf1m_available_flag')} THEN 1 ELSE 0 END)
                    AS n_rf1m_available,
                SUM(CASE WHEN NOT {bool_sql('maturity_join_available_flag')} THEN 1 ELSE 0 END)
                    AS n_missing_maturity,
                SUM(CASE WHEN NOT {bool_sql('treasury_return_available_flag')} THEN 1 ELSE 0 END)
                    AS n_missing_treasury_return,
                SUM(CASE WHEN NOT {bool_sql('rf1m_available_flag')} THEN 1 ELSE 0 END)
                    AS n_missing_rf1m,
                SUM(CASE WHEN {bool_sql('source_total_return_extreme_flag')} THEN 1 ELSE 0 END)
                    AS n_total_return_extreme_source_flag,
                SUM(CASE WHEN ABS(total_return_candidate) > 0.5 THEN 1 ELSE 0 END)
                    AS n_total_return_extreme_recomputed,
                SUM(
                    CASE
                        WHEN {bool_sql('source_total_return_extreme_flag')}
                             IS DISTINCT FROM (ABS(total_return_candidate) > 0.5)
                        THEN 1 ELSE 0
                    END
                ) AS n_total_return_extreme_flag_mismatches,
                SUM(CASE WHEN {bool_sql('simple_rf1m_excess_return_extreme_flag')} THEN 1 ELSE 0 END)
                    AS n_simple_rf1m_excess_extreme,
                SUM(CASE WHEN {bool_sql('treasury_tenor_matched_excess_return_extreme_flag')} THEN 1 ELSE 0 END)
                    AS n_treasury_tenor_matched_excess_extreme,
                SUM(
                    CASE
                        WHEN {bool_sql('simple_rf1m_excess_return_available_flag')}
                             AND {robust_mismatch_sql('simple_rf1m_excess_return_candidate', 'total_return_candidate - rf1m_monthly_return_duration')}
                        THEN 1 ELSE 0
                    END
                ) AS n_simple_rf1m_formula_mismatches,
                SUM(
                    CASE
                        WHEN {bool_sql('simple_rf1m_excess_return_available_flag')}
                             AND rf1m_monthly_return_30d IS NOT NULL
                             AND {robust_mismatch_sql('simple_rf1m_30d_excess_return_check', 'total_return_candidate - rf1m_monthly_return_30d')}
                        THEN 1 ELSE 0
                    END
                ) AS n_simple_rf1m_30d_formula_mismatches,
                SUM(
                    CASE
                        WHEN {bool_sql('treasury_tenor_matched_excess_return_available_flag')}
                             AND {robust_mismatch_sql('treasury_tenor_matched_excess_return_candidate', 'total_return_candidate - matched_treasury_monthly_return')}
                        THEN 1 ELSE 0
                    END
                ) AS n_treasury_matched_formula_mismatches,
                COALESCE(
                    MAX(
                        CASE
                            WHEN {bool_sql('simple_rf1m_excess_return_available_flag')}
                            THEN ABS(simple_rf1m_excess_return_candidate - (total_return_candidate - rf1m_monthly_return_duration))
                        END
                    ),
                    0.0
                ) AS max_simple_rf1m_formula_abs_diff,
                COALESCE(
                    MAX(
                        CASE
                            WHEN {bool_sql('treasury_tenor_matched_excess_return_available_flag')}
                            THEN ABS(treasury_tenor_matched_excess_return_candidate - (total_return_candidate - matched_treasury_monthly_return))
                        END
                    ),
                    0.0
                ) AS max_treasury_matched_formula_abs_diff,
                SUM(CASE WHEN total_return_candidate IS DISTINCT FROM source_total_return_candidate THEN 1 ELSE 0 END)
                    AS total_return_changed_count,
                SUM(CASE WHEN price_return IS DISTINCT FROM source_price_return THEN 1 ELSE 0 END)
                    AS price_return_changed_count,
                SUM(CASE WHEN coupon_return_component IS DISTINCT FROM source_coupon_return_component THEN 1 ELSE 0 END)
                    AS coupon_return_component_changed_count,
                SUM(CASE WHEN {bool_sql('total_return_extreme_flag')} THEN 1 ELSE 0 END)
                    AS output_total_return_extreme_count,
                SUM(
                    CASE
                        WHEN {bool_sql('total_return_extreme_flag')}
                             IS DISTINCT FROM {bool_sql('source_total_return_extreme_flag')}
                        THEN 1 ELSE 0
                    END
                ) AS total_return_extreme_mismatch_count
            FROM joined
        ),
        source_stats AS (
            SELECT
                COUNT(*) AS source_policy_rows,
                SUM(CASE WHEN {bool_sql('total_return_extreme_flag')} THEN 1 ELSE 0 END)
                    AS source_total_return_extreme_count
            FROM s
        )
        SELECT
            stats.*,
            source_stats.source_policy_rows,
            source_stats.source_total_return_extreme_count,
            duplicate_counts.duplicate_keys
        FROM stats, source_stats, duplicate_counts
        """,
    )
    base_row.update(row)
    base_row["output_rows"] = to_int(base_row["output_rows"])
    base_row["source_policy_rows"] = to_int(base_row["source_policy_rows"])
    base_row["row_count_match"] = base_row["output_rows"] == base_row["source_policy_rows"]
    base_row["source_total_return_extreme_count"] = to_int(
        base_row["source_total_return_extreme_count"]
    )
    base_row["output_total_return_extreme_count"] = to_int(
        base_row["output_total_return_extreme_count"]
    )
    base_row["source_flag_missing"] = not source_extreme_flag_present
    return base_row


def period_validation_columns() -> list[str]:
    return [
        "year_month",
        "policy_variant",
        "manifest_status",
        "output_file_path",
        "source_policy_file_path",
        "output_file_exists",
        "output_file_readable",
        "source_file_exists",
        "source_file_readable",
        "output_rows",
        "source_policy_rows",
        "row_count_match",
        "duplicate_keys",
        "n_simple_rf1m_available",
        "n_treasury_tenor_matched_available",
        "n_maturity_join_available",
        "n_treasury_tenor_assigned",
        "n_treasury_return_available",
        "n_rf1m_available",
        "n_missing_maturity",
        "n_missing_treasury_return",
        "n_missing_rf1m",
        "n_total_return_extreme_source_flag",
        "n_total_return_extreme_recomputed",
        "n_total_return_extreme_flag_mismatches",
        "n_simple_rf1m_excess_extreme",
        "n_treasury_tenor_matched_excess_extreme",
        "n_simple_rf1m_formula_mismatches",
        "n_simple_rf1m_30d_formula_mismatches",
        "n_treasury_matched_formula_mismatches",
        "max_simple_rf1m_formula_abs_diff",
        "max_treasury_matched_formula_abs_diff",
        "total_return_changed_count",
        "price_return_changed_count",
        "coupon_return_component_changed_count",
        "accidental_scaled_return_column_present",
        "accidental_final_return_column_present",
        "cap_or_winsor_column_present",
    ]


def source_match_columns() -> list[str]:
    return [
        "year_month",
        "policy_variant",
        "source_rows",
        "excess_rows",
        "row_count_match",
        "total_return_changed_count",
        "price_return_changed_count",
        "coupon_return_component_changed_count",
        "source_total_return_extreme_count",
        "output_total_return_extreme_count",
        "total_return_extreme_mismatch_count",
        "required_columns_present",
        "optional_schema_differences",
    ]


def sum_column(rows: list[dict[str, Any]], column: str) -> int:
    return sum(to_int(row.get(column)) for row in rows)


def all_true(rows: list[dict[str, Any]], column: str) -> bool:
    return all(str(row.get(column, "")).lower() == "true" or row.get(column) is True for row in rows)


def create_excess_view(con: duckdb.DuckDBPyConnection, manifest_rows: list[dict[str, Any]]) -> None:
    paths = sorted(
        str(Path(row["output_file_path"]))
        for row in manifest_rows
        if row.get("output_file_readable")
    )
    if not paths:
        raise ValueError("No readable excess-return output files to aggregate")
    path_list = "[" + ",".join(qstr(path) for path in paths) + "]"
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW excess AS
        SELECT
            *,
            CAST(SUBSTR(year_month, 1, 4) AS INTEGER) AS sample_year
        FROM read_parquet({path_list})
        """
    )


def sample_period_select_sql() -> str:
    pieces = [
        f"""
        SELECT
            {qstr(name)} AS sample_period,
            *
        FROM excess
        WHERE year_month BETWEEN {qstr(start)} AND {qstr(end)}
        """
        for name, start, end in SAMPLE_PERIODS
    ]
    return "\nUNION ALL\n".join(pieces)


def distribution_select(return_expression: str, alias: str, group_cols: str) -> str:
    return f"""
    SELECT
        {group_cols},
        {qstr(alias)} AS return_type,
        COUNT({return_expression}) AS n,
        MIN({return_expression}) AS min,
        quantile_cont({return_expression}, 0.01) AS p01,
        quantile_cont({return_expression}, 0.05) AS p05,
        median({return_expression}) AS median,
        AVG({return_expression}) AS mean,
        quantile_cont({return_expression}, 0.95) AS p95,
        quantile_cont({return_expression}, 0.99) AS p99,
        MAX({return_expression}) AS max,
        STDDEV_SAMP({return_expression}) AS std,
        SUM(CASE WHEN ABS({return_expression}) > 0.10 THEN 1 ELSE 0 END) AS n_abs_gt_10pct,
        SUM(CASE WHEN ABS({return_expression}) > 0.20 THEN 1 ELSE 0 END) AS n_abs_gt_20pct,
        SUM(CASE WHEN ABS({return_expression}) > 0.50 THEN 1 ELSE 0 END) AS n_abs_gt_50pct,
        SUM(CASE WHEN ABS({return_expression}) > 1.00 THEN 1 ELSE 0 END) AS n_abs_gt_100pct
    FROM sample_excess
    WHERE {return_expression} IS NOT NULL
    GROUP BY {group_cols}
    """


def write_aggregate_reports(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    outlier_sample_size: int,
) -> None:
    con.execute(f"CREATE OR REPLACE TEMP VIEW sample_excess AS {sample_period_select_sql()}")

    write_query_report(
        con,
        output_dir / "excess_return_totals_by_policy.csv",
        f"""
        SELECT
            policy_variant,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
            COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id,
            COUNT(DISTINCT year_month) AS n_year_months,
            SUM(CASE WHEN {bool_sql('simple_rf1m_excess_return_available_flag')} THEN 1 ELSE 0 END)
                AS n_simple_rf1m_available,
            SUM(CASE WHEN {bool_sql('treasury_tenor_matched_excess_return_available_flag')} THEN 1 ELSE 0 END)
                AS n_treasury_tenor_matched_available,
            SUM(CASE WHEN NOT {bool_sql('maturity_join_available_flag')} THEN 1 ELSE 0 END)
                AS n_missing_maturity,
            SUM(CASE WHEN NOT {bool_sql('treasury_return_available_flag')} THEN 1 ELSE 0 END)
                AS n_missing_treasury_return,
            SUM(CASE WHEN NOT {bool_sql('rf1m_available_flag')} THEN 1 ELSE 0 END)
                AS n_missing_rf1m,
            SUM(CASE WHEN {bool_sql('total_return_extreme_flag')} THEN 1 ELSE 0 END)
                AS n_total_return_extreme_source_flag,
            SUM(CASE WHEN ABS(total_return_candidate) > 0.5 THEN 1 ELSE 0 END)
                AS n_total_return_extreme_recomputed,
            SUM(CASE WHEN {bool_sql('simple_rf1m_excess_return_extreme_flag')} THEN 1 ELSE 0 END)
                AS n_simple_rf1m_excess_extreme,
            SUM(CASE WHEN {bool_sql('treasury_tenor_matched_excess_return_extreme_flag')} THEN 1 ELSE 0 END)
                AS n_treasury_tenor_matched_excess_extreme,
            SUM(CASE WHEN matched_treasury_tenor = '30Y' THEN 1 ELSE 0 END)
                AS n_30y_tenor,
            SUM(CASE WHEN {bool_sql('"2009_01_30y_treasury_warning_flag"')} THEN 1 ELSE 0 END)
                AS n_2009_01_30y_warning_tenor
        FROM excess
        GROUP BY policy_variant
        ORDER BY CASE policy_variant
            {" ".join(f"WHEN {qstr(policy)} THEN {index}" for policy, index in POLICY_ORDER.items())}
            ELSE 999
        END
        """,
    )

    write_query_report(
        con,
        output_dir / "excess_return_totals_by_sample_period.csv",
        f"""
        SELECT
            sample_period,
            policy_variant,
            COUNT(*) AS n_rows,
            SUM(CASE WHEN {bool_sql('simple_rf1m_excess_return_available_flag')} THEN 1 ELSE 0 END)
                AS n_simple_rf1m_available,
            SUM(CASE WHEN {bool_sql('treasury_tenor_matched_excess_return_available_flag')} THEN 1 ELSE 0 END)
                AS n_treasury_tenor_matched_available,
            SUM(CASE WHEN {bool_sql('total_return_extreme_flag')} THEN 1 ELSE 0 END)
                AS n_total_return_extreme_source_flag,
            SUM(CASE WHEN {bool_sql('simple_rf1m_excess_return_extreme_flag')} THEN 1 ELSE 0 END)
                AS n_simple_rf1m_excess_extreme,
            SUM(CASE WHEN {bool_sql('treasury_tenor_matched_excess_return_extreme_flag')} THEN 1 ELSE 0 END)
                AS n_treasury_tenor_matched_excess_extreme,
            median(total_return_candidate) AS median_total_return_candidate,
            median(simple_rf1m_excess_return_candidate) AS median_simple_rf1m_excess_return,
            median(treasury_tenor_matched_excess_return_candidate) AS median_treasury_tenor_matched_excess_return,
            AVG(total_return_candidate) AS mean_total_return_candidate,
            AVG(simple_rf1m_excess_return_candidate) AS mean_simple_rf1m_excess_return,
            AVG(treasury_tenor_matched_excess_return_candidate) AS mean_treasury_tenor_matched_excess_return
        FROM sample_excess
        GROUP BY sample_period, policy_variant
        ORDER BY sample_period, CASE policy_variant
            {" ".join(f"WHEN {qstr(policy)} THEN {index}" for policy, index in POLICY_ORDER.items())}
            ELSE 999
        END
        """,
    )

    distribution_sql = "\nUNION ALL\n".join(
        distribution_select(return_expression, alias, "sample_period, policy_variant")
        for alias, return_expression in RETURN_TYPES
    )
    write_query_report(
        con,
        output_dir / "excess_return_distribution_full.csv",
        f"""
        SELECT *
        FROM ({distribution_sql})
        ORDER BY sample_period, policy_variant, return_type
        """,
    )

    input_distribution_sql = "\nUNION ALL\n".join(
        [
            """
            SELECT
                sample_period,
                policy_variant,
                'rf1m_monthly_return_duration' AS input_type,
                COUNT(rf1m_monthly_return_duration) AS n,
                MIN(rf1m_monthly_return_duration) AS min,
                quantile_cont(rf1m_monthly_return_duration, 0.01) AS p01,
                quantile_cont(rf1m_monthly_return_duration, 0.05) AS p05,
                median(rf1m_monthly_return_duration) AS median,
                AVG(rf1m_monthly_return_duration) AS mean,
                quantile_cont(rf1m_monthly_return_duration, 0.95) AS p95,
                quantile_cont(rf1m_monthly_return_duration, 0.99) AS p99,
                MAX(rf1m_monthly_return_duration) AS max,
                STDDEV_SAMP(rf1m_monthly_return_duration) AS std,
                SUM(CASE WHEN rf1m_monthly_return_duration < 0 THEN 1 ELSE 0 END) AS n_negative,
                SUM(CASE WHEN rf1m_monthly_return_duration IS NULL THEN 1 ELSE 0 END) AS n_missing,
                SUM(CASE WHEN matched_treasury_tenor = '1Y' THEN 1 ELSE 0 END) AS n_1y,
                SUM(CASE WHEN matched_treasury_tenor = '2Y' THEN 1 ELSE 0 END) AS n_2y,
                SUM(CASE WHEN matched_treasury_tenor = '5Y' THEN 1 ELSE 0 END) AS n_5y,
                SUM(CASE WHEN matched_treasury_tenor = '7Y' THEN 1 ELSE 0 END) AS n_7y,
                SUM(CASE WHEN matched_treasury_tenor = '10Y' THEN 1 ELSE 0 END) AS n_10y,
                SUM(CASE WHEN matched_treasury_tenor = '20Y' THEN 1 ELSE 0 END) AS n_20y,
                SUM(CASE WHEN matched_treasury_tenor = '30Y' THEN 1 ELSE 0 END) AS n_30y
            FROM sample_excess
            GROUP BY sample_period, policy_variant
            """,
            """
            SELECT
                sample_period,
                policy_variant,
                'rf1m_monthly_return_30d' AS input_type,
                COUNT(rf1m_monthly_return_30d) AS n,
                MIN(rf1m_monthly_return_30d) AS min,
                quantile_cont(rf1m_monthly_return_30d, 0.01) AS p01,
                quantile_cont(rf1m_monthly_return_30d, 0.05) AS p05,
                median(rf1m_monthly_return_30d) AS median,
                AVG(rf1m_monthly_return_30d) AS mean,
                quantile_cont(rf1m_monthly_return_30d, 0.95) AS p95,
                quantile_cont(rf1m_monthly_return_30d, 0.99) AS p99,
                MAX(rf1m_monthly_return_30d) AS max,
                STDDEV_SAMP(rf1m_monthly_return_30d) AS std,
                SUM(CASE WHEN rf1m_monthly_return_30d < 0 THEN 1 ELSE 0 END) AS n_negative,
                SUM(CASE WHEN rf1m_monthly_return_30d IS NULL THEN 1 ELSE 0 END) AS n_missing,
                SUM(CASE WHEN matched_treasury_tenor = '1Y' THEN 1 ELSE 0 END) AS n_1y,
                SUM(CASE WHEN matched_treasury_tenor = '2Y' THEN 1 ELSE 0 END) AS n_2y,
                SUM(CASE WHEN matched_treasury_tenor = '5Y' THEN 1 ELSE 0 END) AS n_5y,
                SUM(CASE WHEN matched_treasury_tenor = '7Y' THEN 1 ELSE 0 END) AS n_7y,
                SUM(CASE WHEN matched_treasury_tenor = '10Y' THEN 1 ELSE 0 END) AS n_10y,
                SUM(CASE WHEN matched_treasury_tenor = '20Y' THEN 1 ELSE 0 END) AS n_20y,
                SUM(CASE WHEN matched_treasury_tenor = '30Y' THEN 1 ELSE 0 END) AS n_30y
            FROM sample_excess
            GROUP BY sample_period, policy_variant
            """,
            """
            SELECT
                sample_period,
                policy_variant,
                'matched_treasury_monthly_return' AS input_type,
                COUNT(matched_treasury_monthly_return) AS n,
                MIN(matched_treasury_monthly_return) AS min,
                quantile_cont(matched_treasury_monthly_return, 0.01) AS p01,
                quantile_cont(matched_treasury_monthly_return, 0.05) AS p05,
                median(matched_treasury_monthly_return) AS median,
                AVG(matched_treasury_monthly_return) AS mean,
                quantile_cont(matched_treasury_monthly_return, 0.95) AS p95,
                quantile_cont(matched_treasury_monthly_return, 0.99) AS p99,
                MAX(matched_treasury_monthly_return) AS max,
                STDDEV_SAMP(matched_treasury_monthly_return) AS std,
                SUM(CASE WHEN matched_treasury_monthly_return < 0 THEN 1 ELSE 0 END) AS n_negative,
                SUM(CASE WHEN matched_treasury_monthly_return IS NULL THEN 1 ELSE 0 END) AS n_missing,
                SUM(CASE WHEN matched_treasury_tenor = '1Y' THEN 1 ELSE 0 END) AS n_1y,
                SUM(CASE WHEN matched_treasury_tenor = '2Y' THEN 1 ELSE 0 END) AS n_2y,
                SUM(CASE WHEN matched_treasury_tenor = '5Y' THEN 1 ELSE 0 END) AS n_5y,
                SUM(CASE WHEN matched_treasury_tenor = '7Y' THEN 1 ELSE 0 END) AS n_7y,
                SUM(CASE WHEN matched_treasury_tenor = '10Y' THEN 1 ELSE 0 END) AS n_10y,
                SUM(CASE WHEN matched_treasury_tenor = '20Y' THEN 1 ELSE 0 END) AS n_20y,
                SUM(CASE WHEN matched_treasury_tenor = '30Y' THEN 1 ELSE 0 END) AS n_30y
            FROM sample_excess
            GROUP BY sample_period, policy_variant
            """,
        ]
    )
    write_query_report(
        con,
        output_dir / "excess_return_treasury_input_distribution.csv",
        f"""
        SELECT *
        FROM ({input_distribution_sql})
        ORDER BY sample_period, policy_variant, input_type
        """,
    )

    write_query_report(
        con,
        output_dir / "excess_return_tenor_distribution.csv",
        f"""
        SELECT
            sample_period,
            policy_variant,
            matched_treasury_tenor,
            COUNT(*) AS n_rows,
            COUNT(*) * 1.0 / SUM(COUNT(*)) OVER (PARTITION BY sample_period, policy_variant)
                AS share,
            median(remaining_maturity_years) AS median_remaining_maturity_years,
            quantile_cont(remaining_maturity_years, 0.05) AS p05_remaining_maturity_years,
            quantile_cont(remaining_maturity_years, 0.95) AS p95_remaining_maturity_years,
            median(total_return_candidate) AS median_total_return_candidate,
            median(matched_treasury_monthly_return) AS median_matched_treasury_monthly_return,
            median(treasury_tenor_matched_excess_return_candidate)
                AS median_treasury_tenor_matched_excess_return,
            SUM(CASE WHEN {bool_sql('total_return_extreme_flag')} THEN 1 ELSE 0 END)
                AS n_total_return_extreme,
            SUM(CASE WHEN {bool_sql('simple_rf1m_excess_return_extreme_flag')} THEN 1 ELSE 0 END)
                AS n_simple_rf1m_excess_extreme,
            SUM(CASE WHEN {bool_sql('treasury_tenor_matched_excess_return_extreme_flag')} THEN 1 ELSE 0 END)
                AS n_treasury_matched_excess_extreme
        FROM sample_excess
        GROUP BY sample_period, policy_variant, matched_treasury_tenor
        ORDER BY sample_period, policy_variant, matched_treasury_tenor
        """,
    )

    write_query_report(
        con,
        output_dir / "excess_return_by_year.csv",
        f"""
        SELECT
            sample_year AS year,
            policy_variant,
            COUNT(*) AS n_rows,
            SUM(CASE WHEN {bool_sql('simple_rf1m_excess_return_extreme_flag')} THEN 1 ELSE 0 END)
                AS n_simple_rf1m_excess_extreme,
            SUM(CASE WHEN {bool_sql('treasury_tenor_matched_excess_return_extreme_flag')} THEN 1 ELSE 0 END)
                AS n_treasury_matched_excess_extreme,
            SUM(CASE WHEN {bool_sql('total_return_extreme_flag')} THEN 1 ELSE 0 END)
                AS n_total_return_extreme_source_flag,
            median(total_return_candidate) AS median_total_return_candidate,
            median(simple_rf1m_excess_return_candidate) AS median_simple_rf1m_excess_return,
            median(treasury_tenor_matched_excess_return_candidate) AS median_treasury_tenor_matched_excess_return,
            AVG(total_return_candidate) AS mean_total_return_candidate,
            AVG(simple_rf1m_excess_return_candidate) AS mean_simple_rf1m_excess_return,
            AVG(treasury_tenor_matched_excess_return_candidate) AS mean_treasury_tenor_matched_excess_return
        FROM excess
        GROUP BY sample_year, policy_variant
        ORDER BY sample_year, policy_variant
        """,
    )

    write_query_report(
        con,
        output_dir / "excess_return_extreme_by_month.csv",
        f"""
        SELECT
            year_month,
            policy_variant,
            COUNT(*) AS n_rows,
            SUM(CASE WHEN {bool_sql('total_return_extreme_flag')} THEN 1 ELSE 0 END)
                AS n_total_return_extreme_source_flag,
            SUM(CASE WHEN {bool_sql('simple_rf1m_excess_return_extreme_flag')} THEN 1 ELSE 0 END)
                AS n_simple_rf1m_excess_extreme,
            SUM(CASE WHEN {bool_sql('treasury_tenor_matched_excess_return_extreme_flag')} THEN 1 ELSE 0 END)
                AS n_treasury_matched_excess_extreme,
            SUM(CASE WHEN {bool_sql('simple_rf1m_excess_return_extreme_flag')} THEN 1 ELSE 0 END) * 1.0 / COUNT(*)
                AS share_simple_rf1m_excess_extreme,
            SUM(CASE WHEN {bool_sql('treasury_tenor_matched_excess_return_extreme_flag')} THEN 1 ELSE 0 END) * 1.0 / COUNT(*)
                AS share_treasury_matched_excess_extreme,
            SUM(CASE WHEN matched_treasury_tenor = '30Y' THEN 1 ELSE 0 END)
                AS n_30y_tenor,
            SUM(CASE WHEN {bool_sql('"2009_01_30y_treasury_warning_flag"')} THEN 1 ELSE 0 END)
                AS n_2009_01_30y_warning_tenor
        FROM excess
        GROUP BY year_month, policy_variant
        ORDER BY year_month, policy_variant
        """,
    )

    write_query_report(
        con,
        output_dir / "excess_return_outlier_sample.csv",
        f"""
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
            begin_endpoint_trade_date,
            begin_price,
            end_price,
            price_return,
            coupon_return_component,
            begin_grade,
            end_grade,
            begin_ind_144a,
            end_ind_144a,
            total_return_extreme_flag,
            simple_rf1m_excess_return_extreme_flag,
            treasury_tenor_matched_excess_return_extreme_flag,
            {", ".join(PRICE_VALIDITY_COLUMNS)}
        FROM excess
        WHERE
            {bool_sql('total_return_extreme_flag')}
            OR {bool_sql('simple_rf1m_excess_return_extreme_flag')}
            OR {bool_sql('treasury_tenor_matched_excess_return_extreme_flag')}
            OR matched_treasury_tenor = '30Y'
            OR {bool_sql('"2009_01_30y_treasury_warning_flag"')}
        ORDER BY
            {bool_sql('"2009_01_30y_treasury_warning_flag"')} DESC,
            GREATEST(
                ABS(COALESCE(total_return_candidate, 0)),
                ABS(COALESCE(simple_rf1m_excess_return_candidate, 0)),
                ABS(COALESCE(treasury_tenor_matched_excess_return_candidate, 0))
            ) DESC,
            year_month,
            policy_variant
        LIMIT {int(outlier_sample_size)}
        """,
    )


def build_manifest_validation_row(
    manifest_rows: list[dict[str, Any]],
    source_rows: list[dict[str, Any]],
    period_rows: list[dict[str, Any]],
    months: list[MonthTarget],
    risk_free_input: Path,
    fixed_term_input: Path,
) -> dict[str, Any]:
    manifest_keys = [manifest_key(row) for row in manifest_rows]
    manifest_key_set = set(manifest_keys)
    expected_key_set = expected_keys(months)
    source_total_rows = sum(to_int(row.get("n_rows")) for row in source_rows)
    total_output_rows = sum_column(period_rows, "output_rows")
    n_output_files_readable = sum(1 for row in period_rows if row.get("output_file_readable"))
    validation_failures = [
        len(manifest_rows) < EXPECTED_MONTH_POLICY_OUTPUTS,
        len(manifest_key_set) < EXPECTED_MONTH_POLICY_OUTPUTS,
        duplicate_manifest_keys(manifest_rows) != 0,
        bool(expected_key_set - manifest_key_set),
        sum(1 for row in manifest_rows if row.get("status") == "failed") != 0,
        n_output_files_readable != EXPECTED_MONTH_POLICY_OUTPUTS,
        total_output_rows != source_total_rows,
        total_output_rows != EXPECTED_TOTAL_ROWS,
        not all(row.get("row_count_match") for row in period_rows),
        sum_column(period_rows, "duplicate_keys") != 0,
        sum_column(period_rows, "total_return_changed_count") != 0,
        sum_column(period_rows, "price_return_changed_count") != 0,
        sum_column(period_rows, "coupon_return_component_changed_count") != 0,
        sum_column(period_rows, "n_simple_rf1m_formula_mismatches") != 0,
        sum_column(period_rows, "n_simple_rf1m_30d_formula_mismatches") != 0,
        sum_column(period_rows, "n_treasury_matched_formula_mismatches") != 0,
        sum_column(period_rows, "n_missing_maturity") != 0,
        sum_column(period_rows, "n_missing_treasury_return") != 0,
        sum_column(period_rows, "n_missing_rf1m") != 0,
        any(row.get("accidental_scaled_return_column_present") for row in period_rows),
        any(row.get("accidental_final_return_column_present") for row in period_rows),
        any(row.get("cap_or_winsor_column_present") for row in period_rows),
        sum_column(period_rows, "n_total_return_extreme_flag_mismatches") != 0,
        not risk_free_input.exists(),
        not fixed_term_input.exists(),
    ]
    return {
        "n_manifest_rows": len(manifest_rows),
        "n_unique_year_month_policy_variant_keys": len(manifest_key_set),
        "n_duplicate_manifest_keys": duplicate_manifest_keys(manifest_rows),
        "n_expected_months": EXPECTED_MONTHS,
        "n_expected_policy_variants": len(POLICY_VARIANTS),
        "n_expected_month_policy_outputs": EXPECTED_MONTH_POLICY_OUTPUTS,
        "n_missing_month_policy_outputs": len(expected_key_set - manifest_key_set),
        "n_unexpected_month_policy_outputs": len(manifest_key_set - expected_key_set),
        "n_success": sum(1 for row in manifest_rows if row.get("status") == "success"),
        "n_skipped_exists": sum(
            1
            for row in manifest_rows
            if row.get("status") in {"skipped_exists", "skipped_existing"}
        ),
        "n_failed": sum(1 for row in manifest_rows if row.get("status") == "failed"),
        "n_output_files_readable": n_output_files_readable,
        "total_output_rows": total_output_rows,
        "promoted_policy_total_rows": source_total_rows,
        "rows_match_promoted_policy_flag": total_output_rows == source_total_rows,
        "validation_pass": not any(validation_failures),
    }


def summary_text(
    validation_row: dict[str, Any],
    totals_by_policy: list[dict[str, Any]],
    period_rows: list[dict[str, Any]],
) -> str:
    rows_by_policy = {
        row["policy_variant"]: to_int(row["n_rows"]) for row in totals_by_policy
    }
    simple_extremes = {
        row["policy_variant"]: to_int(row["n_simple_rf1m_excess_extreme"])
        for row in totals_by_policy
    }
    treasury_extremes = {
        row["policy_variant"]: to_int(row["n_treasury_tenor_matched_excess_extreme"])
        for row in totals_by_policy
    }
    warning_count = sum(to_int(row.get("n_2009_01_30y_warning_tenor")) for row in totals_by_policy)
    row_lines = "\n".join(
        f"- {policy}: {rows_by_policy.get(policy, 0):,}"
        for policy in POLICY_VARIANTS
    )
    simple_lines = "\n".join(
        f"- {policy}: {simple_extremes.get(policy, 0):,}"
        for policy in POLICY_VARIANTS
    )
    treasury_lines = "\n".join(
        f"- {policy}: {treasury_extremes.get(policy, 0):,}"
        for policy in POLICY_VARIANTS
    )
    formula_total = (
        sum_column(period_rows, "n_simple_rf1m_formula_mismatches")
        + sum_column(period_rows, "n_simple_rf1m_30d_formula_mismatches")
        + sum_column(period_rows, "n_treasury_matched_formula_mismatches")
    )
    source_changed = (
        sum_column(period_rows, "total_return_changed_count")
        + sum_column(period_rows, "price_return_changed_count")
        + sum_column(period_rows, "coupon_return_component_changed_count")
    )
    return f"""# Excess Return Candidate Validation Summary

Validation status: {'PASS' if validation_row['validation_pass'] else 'FAIL'}

Manifest rows: {validation_row['n_manifest_rows']:,}
Unique year/month/policy_variant keys: {validation_row['n_unique_year_month_policy_variant_keys']:,}
Total output rows: {validation_row['total_output_rows']:,}
Rows match promoted policy-applied source: {validation_row['rows_match_promoted_policy_flag']}

Rows by policy variant:
{row_lines}

Coverage:
- Simple RF1M missing rows: {sum_column(period_rows, 'n_missing_rf1m'):,}
- Treasury return missing rows: {sum_column(period_rows, 'n_missing_treasury_return'):,}
- Maturity missing rows: {sum_column(period_rows, 'n_missing_maturity'):,}

Validation checks:
- Duplicate output keys: {sum_column(period_rows, 'duplicate_keys'):,}
- Formula mismatches under approved tolerance: {formula_total:,}
- Changed source fields: {source_changed:,}
- Accidental scaled_return column present: {any(row.get('accidental_scaled_return_column_present') for row in period_rows)}
- Accidental final_return column present: {any(row.get('accidental_final_return_column_present') for row in period_rows)}
- Cap/winsor columns present: {any(row.get('cap_or_winsor_column_present') for row in period_rows)}

Simple RF1M excess-return extreme counts:
{simple_lines}

Treasury-matched excess-return extreme counts:
{treasury_lines}

2009-01 30Y warning tenor count: {warning_count:,}

Total-return extreme flag reconciliation:
- Source/recomputed mismatches: {sum_column(period_rows, 'n_total_return_extreme_flag_mismatches'):,}
- Output/source flag mismatches: {sum_column(period_rows, 'total_return_extreme_mismatch_count'):,}

Recommendation:
The excess-return candidate layer is ready for a dedicated review of simple RF
versus Treasury tenor-matched excess-return behavior before any scaling, caps,
filters, endpoint-rule choice, or final single-policy panel construction.
"""


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    months = target_months(args)
    con = duckdb.connect()
    configure_duckdb(con, args)

    manifest_rows = read_manifest(args.manifest)
    source_manifest_rows = read_manifest(args.promoted_policy_manifest)
    manifest_by_key = {manifest_key(row): row for row in manifest_rows}
    source_by_key = {manifest_key(row): row for row in source_manifest_rows}

    period_rows: list[dict[str, Any]] = []
    for target in months:
        for policy_variant in POLICY_VARIANTS:
            key = (target.year, target.month, policy_variant)
            period_rows.append(
                collect_period_validation(
                    con,
                    target,
                    policy_variant,
                    manifest_by_key.get(key),
                    source_by_key.get(key),
                )
            )

    write_dict_report(
        args.output_dir / "excess_return_period_validation.csv",
        period_rows,
        period_validation_columns(),
    )

    source_match_rows = [
        {
            "year_month": row["year_month"],
            "policy_variant": row["policy_variant"],
            "source_rows": row["source_policy_rows"],
            "excess_rows": row["output_rows"],
            "row_count_match": row["row_count_match"],
            "total_return_changed_count": row["total_return_changed_count"],
            "price_return_changed_count": row["price_return_changed_count"],
            "coupon_return_component_changed_count": row[
                "coupon_return_component_changed_count"
            ],
            "source_total_return_extreme_count": row[
                "source_total_return_extreme_count"
            ],
            "output_total_return_extreme_count": row[
                "output_total_return_extreme_count"
            ],
            "total_return_extreme_mismatch_count": row[
                "total_return_extreme_mismatch_count"
            ],
            "required_columns_present": row["required_columns_present"],
            "optional_schema_differences": row["optional_schema_differences"],
        }
        for row in period_rows
    ]
    write_dict_report(
        args.output_dir / "excess_return_source_match_validation.csv",
        source_match_rows,
        source_match_columns(),
    )

    validation_row = build_manifest_validation_row(
        manifest_rows,
        source_manifest_rows,
        period_rows,
        months,
        args.risk_free_input,
        args.fixed_term_input,
    )
    write_dict_report(
        args.output_dir / "excess_return_manifest_validation.csv",
        [validation_row],
        [
            "n_manifest_rows",
            "n_unique_year_month_policy_variant_keys",
            "n_duplicate_manifest_keys",
            "n_expected_months",
            "n_expected_policy_variants",
            "n_expected_month_policy_outputs",
            "n_missing_month_policy_outputs",
            "n_unexpected_month_policy_outputs",
            "n_success",
            "n_skipped_exists",
            "n_failed",
            "n_output_files_readable",
            "total_output_rows",
            "promoted_policy_total_rows",
            "rows_match_promoted_policy_flag",
            "validation_pass",
        ],
    )

    create_excess_view(con, period_rows)
    write_aggregate_reports(con, args.output_dir, args.outlier_sample_size)

    totals_by_policy = fetch_dicts(
        con,
        f"""
        SELECT
            policy_variant,
            COUNT(*) AS n_rows,
            SUM(CASE WHEN {bool_sql('simple_rf1m_excess_return_extreme_flag')} THEN 1 ELSE 0 END)
                AS n_simple_rf1m_excess_extreme,
            SUM(CASE WHEN {bool_sql('treasury_tenor_matched_excess_return_extreme_flag')} THEN 1 ELSE 0 END)
                AS n_treasury_tenor_matched_excess_extreme,
            SUM(CASE WHEN {bool_sql('"2009_01_30y_treasury_warning_flag"')} THEN 1 ELSE 0 END)
                AS n_2009_01_30y_warning_tenor
        FROM excess
        GROUP BY policy_variant
        ORDER BY CASE policy_variant
            {" ".join(f"WHEN {qstr(policy)} THEN {index}" for policy, index in POLICY_ORDER.items())}
            ELSE 999
        END
        """,
    )

    write_text_report(
        args.output_dir / "excess_return_validation_summary.txt",
        summary_text(validation_row, totals_by_policy, period_rows),
    )

    print("\nExcess-return candidate validation complete.")
    print(f"Validation status: {'PASS' if validation_row['validation_pass'] else 'FAIL'}")
    print(f"Manifest rows: {validation_row['n_manifest_rows']:,}")
    print(
        "Unique year/month/policy_variant keys: "
        f"{validation_row['n_unique_year_month_policy_variant_keys']:,}"
    )
    print(f"Total output rows: {validation_row['total_output_rows']:,}")
    print(f"Duplicate output keys: {sum_column(period_rows, 'duplicate_keys'):,}")
    print(
        "Formula mismatches: "
        f"{sum_column(period_rows, 'n_simple_rf1m_formula_mismatches') + sum_column(period_rows, 'n_simple_rf1m_30d_formula_mismatches') + sum_column(period_rows, 'n_treasury_matched_formula_mismatches'):,}"
    )
    print(f"Missing maturity: {sum_column(period_rows, 'n_missing_maturity'):,}")
    print(f"Missing RF1M: {sum_column(period_rows, 'n_missing_rf1m'):,}")
    print(
        f"Missing Treasury return: {sum_column(period_rows, 'n_missing_treasury_return'):,}"
    )
    print(
        "2009-01 30Y warning tenor count: "
        f"{sum(to_int(row.get('n_2009_01_30y_warning_tenor')) for row in totals_by_policy):,}"
    )
    print(f"Output folder: {args.output_dir}")


if __name__ == "__main__":
    main()
