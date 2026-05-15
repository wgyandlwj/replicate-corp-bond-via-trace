#!/usr/bin/env python3
"""Validate the full monthly TRACE price-only return candidate layer.

This script is read-only with respect to price-return candidate parquet files.
It does not construct coupon cash flows, total returns, excess returns,
risk-free adjustments, duration/spread/DtS scaling, price caps, row filters,
144A exclusions, grade filters, or a final canonical endpoint rule.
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
EXPECTED_RULES = ["last_w5", "median_w5", "vwap_w5", "median_w10"]
EXPECTED_TOTAL_ROWS = 7_374_898
EXPECTED_RULE_ROWS = {
    "last_w5": 1_738_185,
    "median_w5": 1_738_185,
    "vwap_w5": 1_738_185,
    "median_w10": 2_160_343,
}
EXPECTED_RULE_READY_ROWS = {
    "last_w5": 1_675_419,
    "median_w5": 1_675_419,
    "vwap_w5": 1_675_419,
    "median_w10": 2_071_239,
}
EXPECTED_TOTAL_READY_ROWS = 7_097_496
EXPECTED_PRICE_VALIDITY_TOTALS = {
    "positive": 7_374_898,
    "valid_1_200": 7_368_455,
    "valid_1_500": 7_368_771,
    "valid_10_200": 7_352_722,
    "valid_10_500": 7_353_038,
}
EXPECTED_ENDPOINT_FLAG_TOTALS = {
    "either_endpoint_lt_1": 5_977,
    "either_endpoint_lt_10": 21_710,
    "either_endpoint_gt_200": 467,
    "either_endpoint_gt_500": 151,
    "either_endpoint_gt_1000": 94,
}
EXPECTED_EXTREME_TOTALS = {
    "abs_gt_10pct": 241_105,
    "abs_gt_20pct": 87_423,
    "abs_gt_50pct": 21_090,
    "abs_gt_100pct": 5_165,
    "price_return_gt_500pct": 1_374,
    "price_return_lt_neg_50pct": 8_488,
    "normal_10_200_abs_gt_50pct": 11_779,
    "normal_10_200_abs_gt_100pct": 2_302,
}
RULE_ORDER_SQL = (
    "CASE rule_id "
    "WHEN 'last_w5' THEN 1 "
    "WHEN 'median_w5' THEN 2 "
    "WHEN 'vwap_w5' THEN 3 "
    "WHEN 'median_w10' THEN 4 "
    "ELSE 99 END"
)
RULE_RETURN_MANIFEST_COLUMNS = {
    "last_w5": "n_last_w5_rows",
    "median_w5": "n_median_w5_rows",
    "vwap_w5": "n_vwap_w5_rows",
    "median_w10": "n_median_w10_rows",
}
RULE_PAIR_MANIFEST_COLUMNS = {
    "last_w5": "n_last_w5_pairs",
    "median_w5": "n_median_w5_pairs",
    "vwap_w5": "n_vwap_w5_pairs",
    "median_w10": "n_median_w10_pairs",
}
FORBIDDEN_OUTPUT_COLUMNS = [
    "coupon_cash_flow",
    "total_return",
    "excess_return",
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
        description="Validate full monthly TRACE price-only return candidates."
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
        "--endpoint-pair-manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_prices/trace/endpoint_pairs/"
            "_monthly_endpoint_pairs_manifest.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/monthly_price_return_candidates_full_validation"),
    )
    parser.add_argument("--start-year", type=int, default=EXPECTED_START_YEAR)
    parser.add_argument("--start-month", type=int, default=EXPECTED_START_MONTH)
    parser.add_argument("--end-year", type=int, default=EXPECTED_END_YEAR)
    parser.add_argument("--end-month", type=int, default=EXPECTED_END_MONTH)
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_monthly_price_return_validation_duckdb"),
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


def default_return_path(manifest_path: Path, target: MonthTarget) -> Path:
    root = manifest_path.parent
    return (
        root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"trace_monthly_price_return_candidates_{target.year:04d}_{target.month:02d}.parquet"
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
        raise ValueError("No price-return parquet paths supplied")
    return "read_parquet([" + ", ".join(qstr(path) for path in paths) + "])"


def read_manifest(path: Path, numeric_columns: list[str]) -> list[dict[str, Any]]:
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
            for column in numeric_columns:
                row[column] = to_int(raw.get(column))
            rows.append(row)
    return rows


def read_return_manifest(path: Path) -> list[dict[str, Any]]:
    return read_manifest(
        path,
        [
            "n_price_return_rows_total",
            "n_pair_return_ready_rows_total",
            "n_rules",
            "n_last_w5_rows",
            "n_median_w5_rows",
            "n_vwap_w5_rows",
            "n_median_w10_rows",
            "n_price_valid_positive_pairs",
            "n_price_valid_1_200_pairs",
            "n_price_valid_1_500_pairs",
            "n_price_valid_10_200_pairs",
            "n_price_valid_10_500_pairs",
            "n_abs_return_gt_10pct",
            "n_abs_return_gt_20pct",
            "n_abs_return_gt_50pct",
            "n_abs_return_gt_100pct",
            "n_price_return_gt_500pct",
            "n_normal_10_200_abs_return_gt_50pct",
            "n_either_endpoint_lt_1",
            "n_either_endpoint_lt_10",
            "n_either_endpoint_gt_200",
            "n_either_endpoint_gt_500",
            "n_either_endpoint_gt_1000",
        ],
    )


def read_endpoint_pair_manifest(path: Path) -> list[dict[str, Any]]:
    return read_manifest(
        path,
        [
            "n_pair_rows_total",
            "n_pair_return_ready_rows_total",
            "n_rules",
            "n_last_w5_pairs",
            "n_median_w5_pairs",
            "n_vwap_w5_pairs",
            "n_median_w10_pairs",
        ],
    )


def manifest_lookup(rows: list[dict[str, Any]]) -> dict[tuple[int, int], dict[str, Any]]:
    return {(row["year"], row["month"]): row for row in rows}


def duplicate_month_count(rows: list[dict[str, Any]]) -> int:
    counts: dict[tuple[int, int], int] = {}
    for row in rows:
        key = row["year"], row["month"]
        counts[key] = counts.get(key, 0) + 1
    return sum(1 for count in counts.values() if count > 1)


def missing_months(
    expected_keys: set[tuple[int, int]], manifest_rows: list[dict[str, Any]]
) -> list[str]:
    seen = {(row["year"], row["month"]) for row in manifest_rows}
    return [f"{year:04d}-{month:02d}" for year, month in sorted(expected_keys - seen)]


def unexpected_months(
    manifest_rows: list[dict[str, Any]], expected_keys: set[tuple[int, int]]
) -> list[str]:
    labels: list[str] = []
    for row in manifest_rows:
        key = row["year"], row["month"]
        if key not in expected_keys:
            labels.append(row["year_month"])
    return sorted(set(labels))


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
        SELECT *
        FROM {parquet_source(paths)}
        """
    )


def all_return_columns(con: duckdb.DuckDBPyConnection) -> list[str]:
    return [row[1] for row in con.execute("PRAGMA table_info(all_returns)").fetchall()]


def rule_manifest_count(
    manifest_row: dict[str, Any] | None, rule_id: str, mapping: dict[str, str]
) -> Any:
    if manifest_row is None:
        return ""
    return manifest_row.get(mapping[rule_id], "")


def period_stats(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        WITH duplicate_counts AS (
            SELECT year_month, rule_id, count(*)::BIGINT AS n_duplicate_return_keys
            FROM (
                SELECT year_month, rule_id, cusip_id, bond_sym_id
                FROM all_returns
                GROUP BY year_month, rule_id, cusip_id, bond_sym_id
                HAVING count(*) > 1
            )
            GROUP BY year_month, rule_id
        )
        SELECT
            r.year_month,
            r.rule_id,
            count(*)::BIGINT AS parquet_return_rows,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
            sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_pair_return_ready_rows,
            coalesce(max(d.n_duplicate_return_keys), 0)::BIGINT
                AS n_duplicate_return_keys,
            sum(CASE
                WHEN abs(price_return - ((end_price / begin_price) - 1)) > 1e-12
                  OR price_return IS NULL
                THEN 1 ELSE 0 END)::BIGINT AS n_formula_mismatches,
            sum(CASE WHEN coalesce(price_valid_positive_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_positive_pairs,
            sum(CASE WHEN coalesce(price_valid_1_200_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_1_200_pairs,
            sum(CASE WHEN coalesce(price_valid_1_500_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_1_500_pairs,
            sum(CASE WHEN coalesce(price_valid_10_200_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_10_200_pairs,
            sum(CASE WHEN coalesce(price_valid_10_500_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_10_500_pairs,
            sum(CASE WHEN abs(price_return) > 0.10
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_10pct,
            sum(CASE WHEN abs(price_return) > 0.20
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_20pct,
            sum(CASE WHEN abs(price_return) > 0.50
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_50pct,
            sum(CASE WHEN abs(price_return) > 1.00
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_100pct,
            sum(CASE WHEN price_return > 5.00
                THEN 1 ELSE 0 END)::BIGINT AS n_price_return_gt_500pct,
            sum(CASE WHEN price_return < -0.50
                THEN 1 ELSE 0 END)::BIGINT AS n_price_return_lt_neg_50pct,
            sum(CASE WHEN coalesce(normal_10_200_abs_return_gt_50pct, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_normal_10_200_abs_return_gt_50pct,
            sum(CASE WHEN coalesce(normal_10_200_abs_return_gt_100pct, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_normal_10_200_abs_return_gt_100pct,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_lt_1, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_lt_1,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_lt_10, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_lt_10,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_200, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_gt_200,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_500, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_gt_500,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_1000, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_gt_1000
        FROM all_returns r
        LEFT JOIN duplicate_counts d
          ON d.year_month = r.year_month
         AND d.rule_id = r.rule_id
        GROUP BY r.year_month, r.rule_id
        ORDER BY r.year_month,
            CASE r.rule_id
                WHEN 'last_w5' THEN 1
                WHEN 'median_w5' THEN 2
                WHEN 'vwap_w5' THEN 3
                WHEN 'median_w10' THEN 4
                ELSE 99
            END
        """
    )


def totals_by_year(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            substring(year_month, 1, 4) AS year,
            rule_id,
            count(*)::BIGINT AS n_return_rows,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
            sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_pair_return_ready_rows,
            sum(CASE WHEN coalesce(price_valid_positive_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_positive_pairs,
            sum(CASE WHEN coalesce(price_valid_1_200_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_1_200_pairs,
            sum(CASE WHEN coalesce(price_valid_1_500_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_1_500_pairs,
            sum(CASE WHEN coalesce(price_valid_10_200_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_10_200_pairs,
            sum(CASE WHEN coalesce(price_valid_10_500_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_10_500_pairs,
            sum(CASE WHEN abs(price_return) > 0.10
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_10pct,
            sum(CASE WHEN abs(price_return) > 0.20
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_20pct,
            sum(CASE WHEN abs(price_return) > 0.50
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_50pct,
            sum(CASE WHEN abs(price_return) > 1.00
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_100pct,
            sum(CASE WHEN price_return > 5.00
                THEN 1 ELSE 0 END)::BIGINT AS n_price_return_gt_500pct,
            sum(CASE WHEN price_return < -0.50
                THEN 1 ELSE 0 END)::BIGINT AS n_price_return_lt_neg_50pct,
            sum(CASE WHEN coalesce(normal_10_200_abs_return_gt_50pct, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_normal_10_200_abs_return_gt_50pct,
            sum(CASE WHEN coalesce(normal_10_200_abs_return_gt_100pct, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_normal_10_200_abs_return_gt_100pct,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_lt_1, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_lt_1,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_lt_10, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_lt_10,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_200, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_gt_200,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_500, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_gt_500,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_1000, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_gt_1000
        FROM all_returns
        GROUP BY 1, rule_id
        ORDER BY 1, {RULE_ORDER_SQL}
        """
    )


def rule_totals(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            rule_id,
            count(*)::BIGINT AS n_return_rows,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
            sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_pair_return_ready_rows,
            sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::DOUBLE / nullif(count(*), 0)
                AS return_ready_share,
            sum(CASE WHEN coalesce(price_valid_positive_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_positive_pairs,
            sum(CASE WHEN coalesce(price_valid_1_200_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_1_200_pairs,
            sum(CASE WHEN coalesce(price_valid_1_500_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_1_500_pairs,
            sum(CASE WHEN coalesce(price_valid_10_200_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_10_200_pairs,
            sum(CASE WHEN coalesce(price_valid_10_500_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_10_500_pairs,
            sum(CASE WHEN abs(price_return) > 0.10
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_10pct,
            sum(CASE WHEN abs(price_return) > 0.20
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_20pct,
            sum(CASE WHEN abs(price_return) > 0.50
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_50pct,
            sum(CASE WHEN abs(price_return) > 1.00
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_100pct,
            sum(CASE WHEN price_return > 5.00
                THEN 1 ELSE 0 END)::BIGINT AS n_price_return_gt_500pct,
            sum(CASE WHEN price_return < -0.50
                THEN 1 ELSE 0 END)::BIGINT AS n_price_return_lt_neg_50pct,
            sum(CASE WHEN coalesce(normal_10_200_abs_return_gt_50pct, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_normal_10_200_abs_return_gt_50pct,
            sum(CASE WHEN coalesce(normal_10_200_abs_return_gt_100pct, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_normal_10_200_abs_return_gt_100pct
        FROM all_returns
        GROUP BY rule_id
        ORDER BY {RULE_ORDER_SQL}
        """
    )


def distribution_full(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    subsets = [
        ("all_positive", "price_valid_positive_pair_flag"),
        ("valid_1_200", "price_valid_1_200_pair_flag"),
        ("valid_1_500", "price_valid_1_500_pair_flag"),
        ("valid_10_200", "price_valid_10_200_pair_flag"),
        ("valid_10_500", "price_valid_10_500_pair_flag"),
    ]
    rows: list[dict[str, Any]] = []
    for subset_name, predicate in subsets:
        rows.extend(
            fetch_dicts(
                con,
                f"""
                SELECT
                    substring(year_month, 1, 4) AS year,
                    rule_id,
                    {qstr(subset_name)} AS validity_subset,
                    count(price_return)::BIGINT AS n,
                    min(price_return) AS min,
                    quantile_cont(price_return, 0.01) AS p01,
                    quantile_cont(price_return, 0.05) AS p05,
                    quantile_cont(price_return, 0.50) AS median,
                    quantile_cont(price_return, 0.95) AS p95,
                    quantile_cont(price_return, 0.99) AS p99,
                    max(price_return) AS max,
                    sum(CASE WHEN abs(price_return) > 0.10
                        THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_10pct,
                    sum(CASE WHEN abs(price_return) > 0.20
                        THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_20pct,
                    sum(CASE WHEN abs(price_return) > 0.50
                        THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_50pct,
                    sum(CASE WHEN abs(price_return) > 1.00
                        THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_100pct
                FROM all_returns
                WHERE coalesce({predicate}, false)
                GROUP BY 1, rule_id
                ORDER BY 1, {RULE_ORDER_SQL}
                """
            )
        )
    subset_order = {name: index for index, (name, _) in enumerate(subsets)}
    return sorted(
        rows,
        key=lambda row: (
            row["year"],
            EXPECTED_RULES.index(row["rule_id"]),
            subset_order[row["validity_subset"]],
        ),
    )


def extreme_by_month(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        WITH stats AS (
            SELECT
                year_month,
                rule_id,
                count(*)::BIGINT AS n_return_rows,
                sum(CASE WHEN abs(price_return) > 0.10
                    THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_10pct,
                sum(CASE WHEN abs(price_return) > 0.20
                    THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_20pct,
                sum(CASE WHEN abs(price_return) > 0.50
                    THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_50pct,
                sum(CASE WHEN abs(price_return) > 1.00
                    THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_100pct,
                sum(CASE WHEN price_return > 5.00
                    THEN 1 ELSE 0 END)::BIGINT AS n_price_return_gt_500pct,
                sum(CASE WHEN price_return < -0.50
                    THEN 1 ELSE 0 END)::BIGINT AS n_price_return_lt_neg_50pct,
                sum(CASE WHEN coalesce(normal_10_200_abs_return_gt_50pct, false)
                    THEN 1 ELSE 0 END)::BIGINT
                    AS n_normal_10_200_abs_return_gt_50pct,
                sum(CASE WHEN coalesce(normal_10_200_abs_return_gt_100pct, false)
                    THEN 1 ELSE 0 END)::BIGINT
                    AS n_normal_10_200_abs_return_gt_100pct
            FROM all_returns
            GROUP BY year_month, rule_id
        )
        SELECT
            *,
            n_abs_return_gt_50pct::DOUBLE / nullif(n_return_rows, 0)
                AS share_abs_return_gt_50pct,
            n_normal_10_200_abs_return_gt_50pct::DOUBLE / nullif(n_return_rows, 0)
                AS share_normal_10_200_abs_return_gt_50pct
        FROM stats
        ORDER BY year_month, {RULE_ORDER_SQL}
        """
    )


def transition_summary(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            rule_id,
            price_transition_category,
            count(*)::BIGINT AS n_rows,
            sum(CASE WHEN abs(price_return) > 0.10
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_10pct,
            sum(CASE WHEN abs(price_return) > 0.20
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_20pct,
            sum(CASE WHEN abs(price_return) > 0.50
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_50pct,
            sum(CASE WHEN abs(price_return) > 1.00
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_100pct,
            min(price_return) AS min_return,
            max(price_return) AS max_return,
            max(abs_price_return) AS max_abs_return
        FROM all_returns
        GROUP BY rule_id, price_transition_category
        ORDER BY {RULE_ORDER_SQL}, price_transition_category
        """
    )


def staleness_extreme_summary(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            rule_id,
            sum(CASE WHEN abs(price_return) > 0.50
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_50pct,
            sum(CASE
                WHEN abs(price_return) > 0.50
                 AND coalesce(either_endpoint_stale_gt_5bd, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_abs_gt_50pct_with_either_endpoint_stale_gt_5bd,
            sum(CASE
                WHEN abs(price_return) > 0.50
                 AND coalesce(either_endpoint_stale_gt_10cal, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_abs_gt_50pct_with_either_endpoint_stale_gt_10cal,
            sum(CASE
                WHEN abs(price_return) > 0.50
                 AND NOT coalesce(either_endpoint_stale_gt_5bd, false)
                 AND NOT coalesce(either_endpoint_stale_gt_10cal, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_50pct_not_stale
        FROM all_returns
        GROUP BY rule_id
        ORDER BY {RULE_ORDER_SQL}
        """
    )


def rule_comparison_full(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    comparisons = [
        ("median_w5_vs_vwap_w5", "median_w5", "vwap_w5"),
        ("median_w5_vs_last_w5", "median_w5", "last_w5"),
        ("median_w5_vs_median_w10", "median_w5", "median_w10"),
    ]
    rows: list[dict[str, Any]] = []
    for comparison, left_rule, right_rule in comparisons:
        rows.extend(
            fetch_dicts(
                con,
                f"""
                WITH left_returns AS (
                    SELECT
                        cusip_id,
                        bond_sym_id,
                        year_month,
                        price_return,
                        abs(price_return) > 0.50 AS left_extreme
                    FROM all_returns
                    WHERE rule_id = {qstr(left_rule)}
                ),
                right_returns AS (
                    SELECT
                        cusip_id,
                        bond_sym_id,
                        year_month,
                        price_return,
                        abs(price_return) > 0.50 AS right_extreme
                    FROM all_returns
                    WHERE rule_id = {qstr(right_rule)}
                ),
                diffs AS (
                    SELECT
                        abs(l.price_return - r.price_return) AS abs_return_diff,
                        l.left_extreme,
                        r.right_extreme
                    FROM left_returns l
                    JOIN right_returns r
                      ON r.cusip_id = l.cusip_id
                     AND r.bond_sym_id = l.bond_sym_id
                     AND r.year_month = l.year_month
                )
                SELECT
                    {qstr(comparison)} AS comparison,
                    count(*)::BIGINT AS n_common_pairs,
                    quantile_cont(abs_return_diff, 0.50) AS p50_abs_return_diff,
                    quantile_cont(abs_return_diff, 0.95) AS p95_abs_return_diff,
                    quantile_cont(abs_return_diff, 0.99) AS p99_abs_return_diff,
                    max(abs_return_diff) AS max_abs_return_diff,
                    sum(CASE WHEN left_extreme AND NOT right_extreme
                        THEN 1 ELSE 0 END)::BIGINT
                        AS n_median_w5_extreme_other_not,
                    sum(CASE WHEN right_extreme AND NOT left_extreme
                        THEN 1 ELSE 0 END)::BIGINT
                        AS n_other_extreme_median_w5_not
                FROM diffs
                """
            )
        )
    return rows


def outlier_sample(con: duckdb.DuckDBPyConnection, sample_size: int) -> list[dict[str, Any]]:
    if sample_size <= 0:
        return []
    per_bucket = max(1, sample_size // 5)
    return fetch_dicts(
        con,
        f"""
        WITH source AS (
            SELECT
                *,
                CASE
                    WHEN price_return > 5 THEN 'return_gt_500pct'
                    WHEN price_return > 1 THEN 'return_gt_100pct'
                    WHEN price_return < -0.5 THEN 'return_lt_neg_50pct'
                    WHEN abs(price_return) > 0.5 THEN 'abs_return_gt_50pct'
                    WHEN either_endpoint_price_flagged_lt_1
                      OR either_endpoint_price_flagged_lt_10
                      OR either_endpoint_price_flagged_gt_200
                      OR either_endpoint_price_flagged_gt_500
                      OR either_endpoint_price_flagged_gt_1000
                    THEN 'endpoint_price_flag'
                    ELSE 'other'
                END AS sample_bucket
            FROM all_returns
            WHERE abs(price_return) > 0.5
               OR price_return > 1
               OR price_return > 5
               OR price_return < -0.5
               OR either_endpoint_price_flagged_lt_1
               OR either_endpoint_price_flagged_lt_10
               OR either_endpoint_price_flagged_gt_200
               OR either_endpoint_price_flagged_gt_500
               OR either_endpoint_price_flagged_gt_1000
        ),
        ranked AS (
            SELECT
                *,
                row_number() OVER (
                    PARTITION BY sample_bucket
                    ORDER BY abs_price_return DESC, year_month, {RULE_ORDER_SQL},
                             cusip_id, bond_sym_id
                ) AS sample_rank
            FROM source
        )
        SELECT
            sample_bucket,
            cusip_id,
            bond_sym_id,
            year_month,
            rule_id,
            begin_price,
            end_price,
            price_return,
            price_transition_category,
            begin_endpoint_trade_date,
            end_endpoint_trade_date,
            begin_staleness_weekday_business_days,
            end_staleness_weekday_business_days,
            begin_cpn_type_cd,
            end_cpn_type_cd,
            begin_grade,
            end_grade,
            begin_ind_144a,
            end_ind_144a,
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
            either_endpoint_price_flagged_gt_1000
        FROM ranked
        WHERE sample_rank <= {per_bucket}
        ORDER BY sample_bucket, abs(price_return) DESC, year_month,
                 {RULE_ORDER_SQL}, cusip_id, bond_sym_id
        LIMIT {sample_size}
        """
    )


def summarize_totals(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    return fetch_one_dict(
        con,
        """
        SELECT
            count(*)::BIGINT AS n_return_rows,
            sum(CASE WHEN coalesce(pair_return_ready_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_pair_return_ready_rows,
            sum(CASE WHEN coalesce(price_valid_positive_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_positive_pairs,
            sum(CASE WHEN coalesce(price_valid_1_200_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_1_200_pairs,
            sum(CASE WHEN coalesce(price_valid_1_500_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_1_500_pairs,
            sum(CASE WHEN coalesce(price_valid_10_200_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_10_200_pairs,
            sum(CASE WHEN coalesce(price_valid_10_500_pair_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_price_valid_10_500_pairs,
            sum(CASE WHEN abs(price_return) > 0.10
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_10pct,
            sum(CASE WHEN abs(price_return) > 0.20
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_20pct,
            sum(CASE WHEN abs(price_return) > 0.50
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_50pct,
            sum(CASE WHEN abs(price_return) > 1.00
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_100pct,
            sum(CASE WHEN price_return > 5.00
                THEN 1 ELSE 0 END)::BIGINT AS n_price_return_gt_500pct,
            sum(CASE WHEN price_return < -0.50
                THEN 1 ELSE 0 END)::BIGINT AS n_price_return_lt_neg_50pct,
            sum(CASE WHEN coalesce(normal_10_200_abs_return_gt_50pct, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_normal_10_200_abs_return_gt_50pct,
            sum(CASE WHEN coalesce(normal_10_200_abs_return_gt_100pct, false)
                THEN 1 ELSE 0 END)::BIGINT
                AS n_normal_10_200_abs_return_gt_100pct,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_lt_1, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_lt_1,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_lt_10, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_lt_10,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_200, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_gt_200,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_500, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_gt_500,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_1000, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_gt_1000
        FROM all_returns
        """
    )


def top_months_extreme(con: duckdb.DuckDBPyConnection, limit: int = 10) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        SELECT
            year_month,
            count(*)::BIGINT AS n_return_rows,
            sum(CASE WHEN abs(price_return) > 0.50
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_50pct,
            sum(CASE WHEN abs(price_return) > 1.00
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_return_gt_100pct,
            sum(CASE WHEN price_return > 5.00
                THEN 1 ELSE 0 END)::BIGINT AS n_price_return_gt_500pct
        FROM all_returns
        GROUP BY year_month
        ORDER BY n_abs_return_gt_50pct DESC,
                 n_abs_return_gt_100pct DESC,
                 n_price_return_gt_500pct DESC
        LIMIT {limit}
        """
    )


def top_months_endpoint_flags(
    con: duckdb.DuckDBPyConnection, limit: int = 10
) -> list[dict[str, Any]]:
    return fetch_dicts(
        con,
        f"""
        WITH stats AS (
            SELECT
                year_month,
                sum(CASE WHEN coalesce(either_endpoint_price_flagged_lt_1, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_lt_1,
                sum(CASE WHEN coalesce(either_endpoint_price_flagged_lt_10, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_lt_10,
                sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_200, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_gt_200,
                sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_500, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_gt_500,
                sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_1000, false)
                    THEN 1 ELSE 0 END)::BIGINT AS n_either_endpoint_gt_1000
            FROM all_returns
            GROUP BY year_month
        )
        SELECT
            *,
            (
                n_either_endpoint_lt_1
                + n_either_endpoint_lt_10
                + n_either_endpoint_gt_200
                + n_either_endpoint_gt_500
                + n_either_endpoint_gt_1000
            )::BIGINT AS total_endpoint_flag_events
        FROM stats
        ORDER BY total_endpoint_flag_events DESC, n_either_endpoint_lt_10 DESC
        LIMIT {limit}
        """
    )


def make_period_validation(
    targets: list[MonthTarget],
    return_lookup: dict[tuple[int, int], dict[str, Any]],
    pair_lookup: dict[tuple[int, int], dict[str, Any]],
    readable_by_month: dict[tuple[int, int], bool],
    stats: list[dict[str, Any]],
    forbidden_present: dict[str, bool],
    manifest_path: Path,
) -> list[dict[str, Any]]:
    stats_by_key = {
        (row["year_month"], row["rule_id"]): row
        for row in stats
    }
    rows: list[dict[str, Any]] = []
    for target in targets:
        key = target.year, target.month
        return_row = return_lookup.get(key)
        pair_row = pair_lookup.get(key)
        file_path = (
            Path(str(return_row.get("output_path", "")))
            if return_row and str(return_row.get("output_path", "")).strip()
            else default_return_path(manifest_path, target)
        )
        for rule_id in EXPECTED_RULES:
            stat = stats_by_key.get((target.year_month, rule_id), {})
            manifest_return_rows = rule_manifest_count(
                return_row, rule_id, RULE_RETURN_MANIFEST_COLUMNS
            )
            endpoint_pair_rows = rule_manifest_count(
                pair_row, rule_id, RULE_PAIR_MANIFEST_COLUMNS
            )
            parquet_return_rows = to_int(stat.get("parquet_return_rows"))
            row: dict[str, Any] = {
                "year_month": target.year_month,
                "rule_id": rule_id,
                "manifest_status": return_row.get("status", "") if return_row else "",
                "file_path": str(file_path),
                "file_exists": file_path.exists(),
                "file_readable": readable_by_month.get(key, False),
                "manifest_return_rows": manifest_return_rows,
                "parquet_return_rows": parquet_return_rows,
                "endpoint_pair_rows": endpoint_pair_rows,
                "rows_match_manifest": (
                    "" if manifest_return_rows == "" else parquet_return_rows == manifest_return_rows
                ),
                "rows_match_endpoint_pairs": (
                    "" if endpoint_pair_rows == "" else parquet_return_rows == endpoint_pair_rows
                ),
                "accidental_coupon_cash_flow_column_present": forbidden_present[
                    "coupon_cash_flow"
                ],
                "accidental_total_return_column_present": forbidden_present[
                    "total_return"
                ],
                "accidental_excess_return_column_present": forbidden_present[
                    "excess_return"
                ],
            }
            for column in [
                "n_unique_cusip_id",
                "n_unique_bond_sym_id",
                "n_pair_return_ready_rows",
                "n_duplicate_return_keys",
                "n_formula_mismatches",
                "n_price_valid_positive_pairs",
                "n_price_valid_1_200_pairs",
                "n_price_valid_1_500_pairs",
                "n_price_valid_10_200_pairs",
                "n_price_valid_10_500_pairs",
                "n_abs_return_gt_10pct",
                "n_abs_return_gt_20pct",
                "n_abs_return_gt_50pct",
                "n_abs_return_gt_100pct",
                "n_price_return_gt_500pct",
                "n_price_return_lt_neg_50pct",
                "n_normal_10_200_abs_return_gt_50pct",
                "n_normal_10_200_abs_return_gt_100pct",
                "n_either_endpoint_lt_1",
                "n_either_endpoint_lt_10",
                "n_either_endpoint_gt_200",
                "n_either_endpoint_gt_500",
                "n_either_endpoint_gt_1000",
            ]:
                row[column] = stat.get(column, 0)
            rows.append(row)
    return rows


def manifest_validation_row(
    return_manifest_rows: list[dict[str, Any]],
    pair_manifest_rows: list[dict[str, Any]],
    targets: list[MonthTarget],
    readable_paths: list[Path],
    parquet_total_rows: int,
) -> dict[str, Any]:
    expected_keys = {(target.year, target.month) for target in targets}
    manifest_total = sum(
        row["n_price_return_rows_total"]
        for row in return_manifest_rows
        if (row["year"], row["month"]) in expected_keys
    )
    endpoint_pair_total = sum(
        row["n_pair_rows_total"]
        for row in pair_manifest_rows
        if (row["year"], row["month"]) in expected_keys
    )
    return {
        "n_manifest_rows": len(return_manifest_rows),
        "n_unique_year_months": len(
            {(row["year"], row["month"]) for row in return_manifest_rows}
        ),
        "n_duplicate_year_months": duplicate_month_count(return_manifest_rows),
        "n_expected_months": len(targets),
        "n_missing_months": len(missing_months(expected_keys, return_manifest_rows)),
        "n_unexpected_months": len(unexpected_months(return_manifest_rows, expected_keys)),
        "n_success": sum(1 for row in return_manifest_rows if row.get("status") == "success"),
        "n_skipped_exists": sum(
            1 for row in return_manifest_rows if row.get("status") == "skipped_exists"
        ),
        "n_failed": sum(1 for row in return_manifest_rows if row.get("status") == "failed"),
        "n_output_files_readable": len(readable_paths),
        "manifest_total_return_rows": manifest_total,
        "parquet_total_return_rows": parquet_total_rows,
        "endpoint_pair_total_rows": endpoint_pair_total,
        "return_rows_match_endpoint_pairs_flag": parquet_total_rows == endpoint_pair_total,
        "totals_match_manifest_flag": parquet_total_rows == manifest_total,
    }


def expected_count_warnings(
    totals: dict[str, Any], rules: list[dict[str, Any]]
) -> list[str]:
    warnings: list[str] = []
    if to_int(totals["n_return_rows"]) != EXPECTED_TOTAL_ROWS:
        warnings.append(
            "total price-return rows differ from expected: "
            f"{to_int(totals['n_return_rows']):,} vs {EXPECTED_TOTAL_ROWS:,}"
        )
    if to_int(totals["n_pair_return_ready_rows"]) != EXPECTED_TOTAL_READY_ROWS:
        warnings.append(
            "total pair-return-ready rows differ from expected: "
            f"{to_int(totals['n_pair_return_ready_rows']):,} "
            f"vs {EXPECTED_TOTAL_READY_ROWS:,}"
        )
    for rule in rules:
        rule_id = rule["rule_id"]
        if to_int(rule["n_return_rows"]) != EXPECTED_RULE_ROWS[rule_id]:
            warnings.append(
                f"{rule_id} rows differ from expected: "
                f"{to_int(rule['n_return_rows']):,} vs {EXPECTED_RULE_ROWS[rule_id]:,}"
            )
        if to_int(rule["n_pair_return_ready_rows"]) != EXPECTED_RULE_READY_ROWS[rule_id]:
            warnings.append(
                f"{rule_id} ready rows differ from expected: "
                f"{to_int(rule['n_pair_return_ready_rows']):,} "
                f"vs {EXPECTED_RULE_READY_ROWS[rule_id]:,}"
            )
    price_map = {
        "positive": "n_price_valid_positive_pairs",
        "valid_1_200": "n_price_valid_1_200_pairs",
        "valid_1_500": "n_price_valid_1_500_pairs",
        "valid_10_200": "n_price_valid_10_200_pairs",
        "valid_10_500": "n_price_valid_10_500_pairs",
    }
    for label, column in price_map.items():
        if to_int(totals[column]) != EXPECTED_PRICE_VALIDITY_TOTALS[label]:
            warnings.append(
                f"{label} price-valid pairs differ from expected: "
                f"{to_int(totals[column]):,} vs {EXPECTED_PRICE_VALIDITY_TOTALS[label]:,}"
            )
    flag_map = {
        "either_endpoint_lt_1": "n_either_endpoint_lt_1",
        "either_endpoint_lt_10": "n_either_endpoint_lt_10",
        "either_endpoint_gt_200": "n_either_endpoint_gt_200",
        "either_endpoint_gt_500": "n_either_endpoint_gt_500",
        "either_endpoint_gt_1000": "n_either_endpoint_gt_1000",
    }
    for label, column in flag_map.items():
        if to_int(totals[column]) != EXPECTED_ENDPOINT_FLAG_TOTALS[label]:
            warnings.append(
                f"{label} differs from expected: "
                f"{to_int(totals[column]):,} vs {EXPECTED_ENDPOINT_FLAG_TOTALS[label]:,}"
            )
    extreme_map = {
        "abs_gt_10pct": "n_abs_return_gt_10pct",
        "abs_gt_20pct": "n_abs_return_gt_20pct",
        "abs_gt_50pct": "n_abs_return_gt_50pct",
        "abs_gt_100pct": "n_abs_return_gt_100pct",
        "price_return_gt_500pct": "n_price_return_gt_500pct",
        "price_return_lt_neg_50pct": "n_price_return_lt_neg_50pct",
        "normal_10_200_abs_gt_50pct": "n_normal_10_200_abs_return_gt_50pct",
        "normal_10_200_abs_gt_100pct": "n_normal_10_200_abs_return_gt_100pct",
    }
    for label, column in extreme_map.items():
        if to_int(totals[column]) != EXPECTED_EXTREME_TOTALS[label]:
            warnings.append(
                f"{label} differs from expected: "
                f"{to_int(totals[column]):,} vs {EXPECTED_EXTREME_TOTALS[label]:,}"
            )
    return warnings


def validation_problems(
    manifest_row: dict[str, Any],
    period_rows: list[dict[str, Any]],
    expected_warnings: list[str],
) -> list[str]:
    problems: list[str] = []
    if to_int(manifest_row["n_unique_year_months"]) < EXPECTED_MONTHS:
        problems.append("fewer than 218 months are present")
    if to_int(manifest_row["n_output_files_readable"]) < EXPECTED_MONTHS:
        problems.append("one or more return files are unreadable")
    if to_int(manifest_row["n_duplicate_year_months"]) > 0:
        problems.append("manifest has duplicate months")
    duplicate_keys = sum(to_int(row["n_duplicate_return_keys"]) for row in period_rows)
    formula_mismatches = sum(to_int(row["n_formula_mismatches"]) for row in period_rows)
    if duplicate_keys:
        problems.append(f"duplicate return keys exist: {duplicate_keys:,}")
    if formula_mismatches:
        problems.append(f"formula mismatches exist: {formula_mismatches:,}")
    row_mismatches = [
        row for row in period_rows
        if row["rows_match_endpoint_pairs"] not in ("", True)
    ]
    if row_mismatches:
        first = row_mismatches[0]
        problems.append(
            "price-return row counts do not match endpoint-pair row counts; "
            f"first mismatch {first['year_month']} {first['rule_id']}"
        )
    forbidden = [
        name for name in FORBIDDEN_OUTPUT_COLUMNS
        if any(row[f"accidental_{name}_column_present"] for row in period_rows)
    ]
    if forbidden:
        problems.append("forbidden columns present: " + ", ".join(forbidden))
    problems.extend(expected_warnings)
    return problems


def format_rule_counts(rows: list[dict[str, Any]], value_column: str) -> str:
    by_rule = {row["rule_id"]: to_int(row[value_column]) for row in rows}
    return ", ".join(f"{rule}: {by_rule.get(rule, 0):,}" for rule in EXPECTED_RULES)


def make_summary_text(
    passed: bool,
    manifest_row: dict[str, Any],
    totals: dict[str, Any],
    rules: list[dict[str, Any]],
    period_rows: list[dict[str, Any]],
    top_extreme: list[dict[str, Any]],
    top_flags: list[dict[str, Any]],
    problems: list[str],
) -> str:
    duplicate_keys = sum(to_int(row["n_duplicate_return_keys"]) for row in period_rows)
    formula_mismatches = sum(to_int(row["n_formula_mismatches"]) for row in period_rows)
    accidental_coupon = any(
        row["accidental_coupon_cash_flow_column_present"] for row in period_rows
    )
    accidental_total = any(row["accidental_total_return_column_present"] for row in period_rows)
    accidental_excess = any(
        row["accidental_excess_return_column_present"] for row in period_rows
    )
    top_extreme_text = "; ".join(
        f"{row['year_month']} abs>50%={to_int(row['n_abs_return_gt_50pct']):,}"
        for row in top_extreme[:5]
    )
    top_flags_text = "; ".join(
        f"{row['year_month']} flags={to_int(row['total_endpoint_flag_events']):,}"
        for row in top_flags[:5]
    )
    recommendation = (
        "Proceed to coupon cash-flow design after reviewing the documented "
        "price-only extreme-return and endpoint-flag diagnostics. Do not cap, "
        "drop, or choose a canonical rule at this validation stage."
    )
    lines = [
        "Monthly Price-Only Return Candidate Validation Summary",
        "",
        f"validation_status: {'PASS' if passed else 'WARN/FAIL'}",
        f"total_months: {to_int(manifest_row['n_unique_year_months']):,}",
        f"total_price_return_rows: {to_int(totals['n_return_rows']):,}",
        f"rows_by_rule: {format_rule_counts(rules, 'n_return_rows')}",
        f"pair_return_ready_by_rule: {format_rule_counts(rules, 'n_pair_return_ready_rows')}",
        f"duplicate_return_keys: {duplicate_keys:,}",
        f"formula_mismatches: {formula_mismatches:,}",
        f"accidental_coupon_cash_flow_column: {str(accidental_coupon).lower()}",
        f"accidental_total_return_column: {str(accidental_total).lower()}",
        f"accidental_excess_return_column: {str(accidental_excess).lower()}",
        "",
        "price_validity_counts:",
        f"  positive: {to_int(totals['n_price_valid_positive_pairs']):,}",
        f"  1-200: {to_int(totals['n_price_valid_1_200_pairs']):,}",
        f"  1-500: {to_int(totals['n_price_valid_1_500_pairs']):,}",
        f"  10-200: {to_int(totals['n_price_valid_10_200_pairs']):,}",
        f"  10-500: {to_int(totals['n_price_valid_10_500_pairs']):,}",
        "",
        "extreme_return_counts:",
        f"  abs > 10%: {to_int(totals['n_abs_return_gt_10pct']):,}",
        f"  abs > 20%: {to_int(totals['n_abs_return_gt_20pct']):,}",
        f"  abs > 50%: {to_int(totals['n_abs_return_gt_50pct']):,}",
        f"  abs > 100%: {to_int(totals['n_abs_return_gt_100pct']):,}",
        f"  price_return > 500%: {to_int(totals['n_price_return_gt_500pct']):,}",
        f"  price_return < -50%: {to_int(totals['n_price_return_lt_neg_50pct']):,}",
        "",
        "normal_range_extreme_counts:",
        "  normal 10-200 abs > 50%: "
        f"{to_int(totals['n_normal_10_200_abs_return_gt_50pct']):,}",
        "  normal 10-200 abs > 100%: "
        f"{to_int(totals['n_normal_10_200_abs_return_gt_100pct']):,}",
        "",
        f"most_extreme_months: {top_extreme_text}",
        f"most_endpoint_flagged_months: {top_flags_text}",
        "",
        "problems_or_warnings:",
    ]
    if problems:
        lines.extend(f"  - {problem}" for problem in problems)
    else:
        lines.append("  - none")
    lines.extend(["", "recommendation:", f"  {recommendation}", ""])
    return "\n".join(lines)


def print_terminal_summary(
    passed: bool,
    manifest_row: dict[str, Any],
    totals: dict[str, Any],
    rules: list[dict[str, Any]],
    top_extreme: list[dict[str, Any]],
    top_flags: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    print("")
    print("Monthly price-only return candidate validation")
    print(f"  status: {'PASS' if passed else 'WARN/FAIL'}")
    print(f"  months: {to_int(manifest_row['n_unique_year_months']):,}")
    print(f"  total rows: {to_int(totals['n_return_rows']):,}")
    print(f"  rows by rule: {format_rule_counts(rules, 'n_return_rows')}")
    print(
        "  pair-return-ready by rule: "
        f"{format_rule_counts(rules, 'n_pair_return_ready_rows')}"
    )
    print(f"  abs return >50%: {to_int(totals['n_abs_return_gt_50pct']):,}")
    print(
        "  normal 10-200 abs return >50%: "
        f"{to_int(totals['n_normal_10_200_abs_return_gt_50pct']):,}"
    )
    print(
        "  duplicate keys / formula mismatches: "
        "see monthly_price_return_period_validation.csv"
    )
    print("  top extreme months:")
    for row in top_extreme[:5]:
        print(
            f"    {row['year_month']}: "
            f"abs>50%={to_int(row['n_abs_return_gt_50pct']):,}, "
            f"abs>100%={to_int(row['n_abs_return_gt_100pct']):,}"
        )
    print("  top endpoint-flagged months:")
    for row in top_flags[:5]:
        print(
            f"    {row['year_month']}: "
            f"flag events={to_int(row['total_endpoint_flag_events']):,}"
        )
    print(f"  output folder: {output_dir}")


def main() -> int:
    args = parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(f"Price-return manifest not found: {args.manifest}")
    if not args.endpoint_pair_manifest.exists():
        raise FileNotFoundError(
            f"Endpoint-pair manifest not found: {args.endpoint_pair_manifest}"
        )

    targets = target_months(args)
    expected_keys = {(target.year, target.month) for target in targets}
    return_manifest_rows = read_return_manifest(args.manifest)
    pair_manifest_rows = read_endpoint_pair_manifest(args.endpoint_pair_manifest)
    return_lookup = manifest_lookup(return_manifest_rows)
    pair_lookup = manifest_lookup(pair_manifest_rows)

    readable_paths: list[Path] = []
    readable_by_month: dict[tuple[int, int], bool] = {}
    for target in targets:
        key = target.year, target.month
        manifest_row = return_lookup.get(key)
        path = (
            Path(str(manifest_row.get("output_path", "")))
            if manifest_row and str(manifest_row.get("output_path", "")).strip()
            else default_return_path(args.manifest, target)
        )
        readable = check_file_readable(path)
        readable_by_month[key] = readable
        if readable:
            readable_paths.append(path)

    con = duckdb.connect()
    configure_duckdb(con, args)
    create_all_returns(con, readable_paths)

    columns = all_return_columns(con)
    forbidden_present = {
        "coupon_cash_flow": "coupon_cash_flow" in columns,
        "total_return": "total_return" in columns,
        "excess_return": "excess_return" in columns,
    }

    period_stats_rows = period_stats(con)
    period_validation = make_period_validation(
        targets,
        return_lookup,
        pair_lookup,
        readable_by_month,
        period_stats_rows,
        forbidden_present,
        args.manifest,
    )
    totals_year = totals_by_year(con)
    rules = rule_totals(con)
    distribution = distribution_full(con)
    extremes_month = extreme_by_month(con)
    transitions = transition_summary(con)
    staleness = staleness_extreme_summary(con)
    comparisons = rule_comparison_full(con)
    outliers = outlier_sample(con, args.outlier_sample_size)
    totals = summarize_totals(con)
    top_extreme = top_months_extreme(con)
    top_flags = top_months_endpoint_flags(con)

    manifest_validation = manifest_validation_row(
        return_manifest_rows,
        pair_manifest_rows,
        targets,
        readable_paths,
        to_int(totals["n_return_rows"]),
    )
    expected_warnings = expected_count_warnings(totals, rules)
    problems = validation_problems(manifest_validation, period_validation, expected_warnings)
    passed = not problems

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_dict_report(
        args.output_dir / "monthly_price_return_manifest_validation.csv",
        [manifest_validation],
        [
            "n_manifest_rows",
            "n_unique_year_months",
            "n_duplicate_year_months",
            "n_expected_months",
            "n_missing_months",
            "n_unexpected_months",
            "n_success",
            "n_skipped_exists",
            "n_failed",
            "n_output_files_readable",
            "manifest_total_return_rows",
            "parquet_total_return_rows",
            "endpoint_pair_total_rows",
            "return_rows_match_endpoint_pairs_flag",
            "totals_match_manifest_flag",
        ],
    )
    period_columns = [
        "year_month",
        "rule_id",
        "manifest_status",
        "file_path",
        "file_exists",
        "file_readable",
        "manifest_return_rows",
        "parquet_return_rows",
        "endpoint_pair_rows",
        "rows_match_manifest",
        "rows_match_endpoint_pairs",
        "n_unique_cusip_id",
        "n_unique_bond_sym_id",
        "n_pair_return_ready_rows",
        "n_duplicate_return_keys",
        "n_formula_mismatches",
        "accidental_coupon_cash_flow_column_present",
        "accidental_total_return_column_present",
        "accidental_excess_return_column_present",
        "n_price_valid_positive_pairs",
        "n_price_valid_1_200_pairs",
        "n_price_valid_1_500_pairs",
        "n_price_valid_10_200_pairs",
        "n_price_valid_10_500_pairs",
        "n_abs_return_gt_10pct",
        "n_abs_return_gt_20pct",
        "n_abs_return_gt_50pct",
        "n_abs_return_gt_100pct",
        "n_price_return_gt_500pct",
        "n_price_return_lt_neg_50pct",
        "n_normal_10_200_abs_return_gt_50pct",
        "n_normal_10_200_abs_return_gt_100pct",
        "n_either_endpoint_lt_1",
        "n_either_endpoint_lt_10",
        "n_either_endpoint_gt_200",
        "n_either_endpoint_gt_500",
        "n_either_endpoint_gt_1000",
    ]
    write_dict_report(
        args.output_dir / "monthly_price_return_period_validation.csv",
        period_validation,
        period_columns,
    )
    total_columns = [
        "year",
        "rule_id",
        "n_return_rows",
        "n_unique_cusip_id",
        "n_unique_bond_sym_id",
        "n_pair_return_ready_rows",
        "n_price_valid_positive_pairs",
        "n_price_valid_1_200_pairs",
        "n_price_valid_1_500_pairs",
        "n_price_valid_10_200_pairs",
        "n_price_valid_10_500_pairs",
        "n_abs_return_gt_10pct",
        "n_abs_return_gt_20pct",
        "n_abs_return_gt_50pct",
        "n_abs_return_gt_100pct",
        "n_price_return_gt_500pct",
        "n_price_return_lt_neg_50pct",
        "n_normal_10_200_abs_return_gt_50pct",
        "n_normal_10_200_abs_return_gt_100pct",
        "n_either_endpoint_lt_1",
        "n_either_endpoint_lt_10",
        "n_either_endpoint_gt_200",
        "n_either_endpoint_gt_500",
        "n_either_endpoint_gt_1000",
    ]
    write_dict_report(
        args.output_dir / "monthly_price_return_totals_by_year.csv",
        totals_year,
        total_columns,
    )
    write_dict_report(
        args.output_dir / "monthly_price_return_rule_totals.csv",
        rules,
        [
            "rule_id",
            "n_return_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_pair_return_ready_rows",
            "return_ready_share",
            "n_price_valid_positive_pairs",
            "n_price_valid_1_200_pairs",
            "n_price_valid_1_500_pairs",
            "n_price_valid_10_200_pairs",
            "n_price_valid_10_500_pairs",
            "n_abs_return_gt_10pct",
            "n_abs_return_gt_20pct",
            "n_abs_return_gt_50pct",
            "n_abs_return_gt_100pct",
            "n_price_return_gt_500pct",
            "n_price_return_lt_neg_50pct",
            "n_normal_10_200_abs_return_gt_50pct",
            "n_normal_10_200_abs_return_gt_100pct",
        ],
    )
    write_dict_report(
        args.output_dir / "monthly_price_return_distribution_full.csv",
        distribution,
        [
            "year",
            "rule_id",
            "validity_subset",
            "n",
            "min",
            "p01",
            "p05",
            "median",
            "p95",
            "p99",
            "max",
            "n_abs_gt_10pct",
            "n_abs_gt_20pct",
            "n_abs_gt_50pct",
            "n_abs_gt_100pct",
        ],
    )
    write_dict_report(
        args.output_dir / "monthly_price_return_extreme_by_month.csv",
        extremes_month,
        [
            "year_month",
            "rule_id",
            "n_return_rows",
            "n_abs_return_gt_10pct",
            "n_abs_return_gt_20pct",
            "n_abs_return_gt_50pct",
            "n_abs_return_gt_100pct",
            "n_price_return_gt_500pct",
            "n_price_return_lt_neg_50pct",
            "n_normal_10_200_abs_return_gt_50pct",
            "n_normal_10_200_abs_return_gt_100pct",
            "share_abs_return_gt_50pct",
            "share_normal_10_200_abs_return_gt_50pct",
        ],
    )
    write_dict_report(
        args.output_dir / "monthly_price_return_transition_summary_full.csv",
        transitions,
        [
            "rule_id",
            "price_transition_category",
            "n_rows",
            "n_abs_gt_10pct",
            "n_abs_gt_20pct",
            "n_abs_gt_50pct",
            "n_abs_gt_100pct",
            "min_return",
            "max_return",
            "max_abs_return",
        ],
    )
    write_dict_report(
        args.output_dir / "monthly_price_return_staleness_extreme_summary.csv",
        staleness,
        [
            "rule_id",
            "n_abs_gt_50pct",
            "n_abs_gt_50pct_with_either_endpoint_stale_gt_5bd",
            "n_abs_gt_50pct_with_either_endpoint_stale_gt_10cal",
            "n_abs_gt_50pct_not_stale",
        ],
    )
    write_dict_report(
        args.output_dir / "monthly_price_return_rule_comparison_full.csv",
        comparisons,
        [
            "comparison",
            "n_common_pairs",
            "p50_abs_return_diff",
            "p95_abs_return_diff",
            "p99_abs_return_diff",
            "max_abs_return_diff",
            "n_median_w5_extreme_other_not",
            "n_other_extreme_median_w5_not",
        ],
    )
    write_dict_report(
        args.output_dir / "monthly_price_return_outlier_sample_full.csv",
        outliers,
        [
            "sample_bucket",
            "cusip_id",
            "bond_sym_id",
            "year_month",
            "rule_id",
            "begin_price",
            "end_price",
            "price_return",
            "price_transition_category",
            "begin_endpoint_trade_date",
            "end_endpoint_trade_date",
            "begin_staleness_weekday_business_days",
            "end_staleness_weekday_business_days",
            "begin_cpn_type_cd",
            "end_cpn_type_cd",
            "begin_grade",
            "end_grade",
            "begin_ind_144a",
            "end_ind_144a",
            "pair_return_ready_flag",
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
    summary_text = make_summary_text(
        passed,
        manifest_validation,
        totals,
        rules,
        period_validation,
        top_extreme,
        top_flags,
        problems,
    )
    write_text_report(
        args.output_dir / "monthly_price_return_validation_summary.txt",
        summary_text,
    )

    print_terminal_summary(
        passed,
        manifest_validation,
        totals,
        rules,
        top_extreme,
        top_flags,
        args.output_dir,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
