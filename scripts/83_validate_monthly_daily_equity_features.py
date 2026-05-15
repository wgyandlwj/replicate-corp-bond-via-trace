#!/usr/bin/env python3
"""Validate the reusable monthly daily-equity feature candidate layer.

This is a read-only validator. It checks the full PERMNO-month daily-equity
feature layer before it is joined into TRACE preliminary-characteristics
candidates. It does not create a final panel, drop production rows, construct
scaled returns, cap/winsorize, apply final filters, modify return candidates,
construct naive DTD, or solve full iterative Merton.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


EXPECTED_START = "2002-08"
EXPECTED_END = "2020-09"
EXPECTED_MONTHS = 218
EXPECTED_PERMNO_UNIVERSE = 2476
EXPECTED_TOTAL_ROWS = 539_768

SELECTED_SPOTCHECK_MONTHS = ["2002-08", "2008-12", "2009-01", "2013-02", "2020-04"]
SPOTCHECK_PERMNOS_PER_MONTH = 8

REQUIRED_COLUMNS = [
    "permno",
    "year_month",
    "asof_date",
    "daily_stock_available_flag",
    "daily_market_equity_available_flag",
    "daily_equity_volatility_21d_candidate",
    "daily_equity_volatility_63d_candidate",
    "daily_equity_volatility_126d_candidate",
    "daily_equity_volatility_252d_candidate",
    "daily_equity_momentum_12_2_candidate",
    "market_beta_63d_candidate",
    "market_beta_126d_candidate",
    "market_beta_252d_candidate",
    "idiosyncratic_volatility_252d_candidate",
    "vix_beta_63d_candidate",
    "vix_beta_126d_candidate",
    "vix_beta_252d_candidate",
    "twofactor_vix_beta_252d_candidate",
]

FEATURES_FOR_DISTRIBUTION = [
    "daily_market_equity_asof_candidate",
    "daily_equity_volatility_21d_candidate",
    "daily_equity_volatility_63d_candidate",
    "daily_equity_volatility_126d_candidate",
    "daily_equity_volatility_252d_candidate",
    "daily_equity_momentum_12_2_candidate",
    "market_beta_63d_candidate",
    "market_beta_126d_candidate",
    "market_beta_252d_candidate",
    "idiosyncratic_volatility_252d_candidate",
    "vix_beta_63d_candidate",
    "vix_beta_126d_candidate",
    "vix_beta_252d_candidate",
    "twofactor_vix_beta_252d_candidate",
]

AVAILABILITY_FLAG_PAIRS = [
    ("daily_market_equity_available_flag", "daily_market_equity_asof_candidate"),
    ("daily_volatility_21d_available_flag", "daily_equity_volatility_21d_candidate"),
    ("daily_volatility_63d_available_flag", "daily_equity_volatility_63d_candidate"),
    ("daily_volatility_126d_available_flag", "daily_equity_volatility_126d_candidate"),
    ("daily_volatility_252d_available_flag", "daily_equity_volatility_252d_candidate"),
    ("daily_momentum_12_2_available_flag", "daily_equity_momentum_12_2_candidate"),
    ("market_beta_63d_available_flag", "market_beta_63d_candidate"),
    ("market_beta_126d_available_flag", "market_beta_126d_candidate"),
    ("market_beta_252d_available_flag", "market_beta_252d_candidate"),
    ("idiosyncratic_volatility_252d_available_flag", "idiosyncratic_volatility_252d_candidate"),
    ("vix_beta_63d_available_flag", "vix_beta_63d_candidate"),
    ("vix_beta_126d_available_flag", "vix_beta_126d_candidate"),
    ("vix_beta_252d_available_flag", "vix_beta_252d_candidate"),
    ("twofactor_vix_beta_252d_available_flag", "twofactor_vix_beta_252d_candidate"),
]

PERIOD_COLUMNS = [
    "year_month",
    "output_file_path",
    "output_file_exists",
    "output_file_readable",
    "output_rows",
    "unique_permnos",
    "duplicate_permno_month_keys",
    "n_daily_stock_available",
    "n_daily_market_equity_available",
    "n_volatility_21d_available",
    "n_volatility_63d_available",
    "n_volatility_126d_available",
    "n_volatility_252d_available",
    "n_momentum_12_2_available",
    "n_market_beta_63d_available",
    "n_market_beta_126d_available",
    "n_market_beta_252d_available",
    "n_idiosyncratic_volatility_252d_available",
    "n_vix_beta_63d_available",
    "n_vix_beta_126d_available",
    "n_vix_beta_252d_available",
    "n_twofactor_vix_beta_252d_available",
    "n_insufficient_daily_stock_history",
    "n_insufficient_market_index_history",
    "n_insufficient_vix_history",
    "n_duplicate_daily_source_cases",
    "n_required_column_missing",
    "accidental_scaled_return_column_present",
    "accidental_final_return_column_present",
    "cap_or_winsor_column_present",
    "n_availability_flag_mismatches",
    "n_asof_date_mismatches",
    "n_future_leakage_rows",
    "n_market_index_availability_issues",
    "n_vix_availability_issues",
    "error_message",
]


@dataclass(frozen=True)
class MonthTarget:
    year: int
    month: int

    @property
    def year_month(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"

    @property
    def file_suffix(self) -> str:
        return f"{self.year:04d}_{self.month:02d}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate monthly daily-equity features.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/monthly_daily_equity_features/"
            "_monthly_daily_equity_features_manifest.csv"
        ),
    )
    parser.add_argument(
        "--feature-root",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/monthly_daily_equity_features"
        ),
    )
    parser.add_argument(
        "--permno-universe",
        type=Path,
        default=Path("data/inputs/crsp_stock/crsp_monthly_stock_permno_upload.txt"),
    )
    parser.add_argument(
        "--daily-stock",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_stock/"
            "crsp_daily_stock_validated.parquet"
        ),
    )
    parser.add_argument(
        "--market-index",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/crsp_index/"
            "crsp_daily_market_index_validated.parquet"
        ),
    )
    parser.add_argument(
        "--vix-input",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/inputs/cboe/"
            "cboe_vix_validated.parquet"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/monthly_daily_equity_features_validation"),
    )
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_monthly_daily_equity_features_validation_duckdb"),
    )
    return parser.parse_args()


def qstr(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value


def to_int(value: Any) -> int:
    if value is None:
        return 0
    text = str(value).strip()
    if not text:
        return 0
    return int(float(text))


def month_index(year: int, month: int) -> int:
    return year * 12 + month


def month_targets(start: str = EXPECTED_START, end: str = EXPECTED_END) -> list[MonthTarget]:
    start_year, start_month = [int(part) for part in start.split("-")]
    end_year, end_month = [int(part) for part in end.split("-")]
    targets: list[MonthTarget] = []
    year, month = start_year, start_month
    while month_index(year, month) <= month_index(end_year, end_month):
        targets.append(MonthTarget(year, month))
        if month == 12:
            year += 1
            month = 1
        else:
            month += 1
    return targets


def feature_path(root: Path, target: MonthTarget) -> Path:
    return (
        root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"crsp_monthly_daily_equity_features_{target.file_suffix}.parquet"
    )


def parquet_list(paths: list[Path]) -> str:
    return "[" + ", ".join(qstr(path) for path in paths) + "]"


def connect(args: argparse.Namespace) -> duckdb.DuckDBPyConnection:
    args.duckdb_temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = {qstr(args.duckdb_memory_limit)}")
    con.execute(f"SET temp_directory = {qstr(args.duckdb_temp_dir)}")
    con.execute("SET preserve_insertion_order = false")
    return con


def fetch_one(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    result = con.execute(sql)
    columns = [item[0] for item in result.description]
    rows = [dict(zip(columns, row)) for row in result.fetchall()]
    if len(rows) != 1:
        raise ValueError(f"Expected one row, got {len(rows)}")
    return rows[0]


def fetch_dicts(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, Any]]:
    result = con.execute(sql)
    columns = [item[0] for item in result.description]
    return [dict(zip(columns, row)) for row in result.fetchall()]


def write_dict_report(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: csv_value(row.get(column, "")) for column in columns})
    print(f"Wrote {path}")


def write_query_report(con: duckdb.DuckDBPyConnection, path: Path, sql: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({sql}) TO {qstr(path)} (HEADER, DELIMITER ',')")
    print(f"Wrote {path}")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"Wrote {path}")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_permno_universe(path: Path) -> list[int]:
    if not path.exists():
        raise FileNotFoundError(f"PERMNO universe file not found: {path}")
    permnos: set[int] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                permnos.add(int(text))
            except ValueError as exc:
                raise ValueError(f"Bad PERMNO on line {line_number}: {text}") from exc
    return sorted(permnos)


def column_names(con: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    rows = con.execute(f"DESCRIBE SELECT * FROM read_parquet({qstr(path)}) LIMIT 0").fetchall()
    return [row[0] for row in rows]


def forbidden_column_flags(columns: list[str]) -> dict[str, bool]:
    lower = [column.lower() for column in columns]
    return {
        "accidental_scaled_return_column_present": any("scaled_return" in column for column in lower),
        "accidental_final_return_column_present": any("final_return" in column for column in lower),
        "cap_or_winsor_column_present": any(
            "winsor" in column
            or "capped" in column
            or column in {"cap", "cap_flag"}
            or "_cap_" in column
            for column in lower
        ),
    }


def validate_periods(
    con: duckdb.DuckDBPyConnection,
    args: argparse.Namespace,
    targets: list[MonthTarget],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    availability_mismatch_expr = " + ".join(
        f"SUM(CASE WHEN COALESCE({flag}, FALSE) <> ({feature} IS NOT NULL) THEN 1 ELSE 0 END)"
        for flag, feature in AVAILABILITY_FLAG_PAIRS
    )
    for target in targets:
        path = feature_path(args.feature_root, target)
        base: dict[str, Any] = {
            "year_month": target.year_month,
            "output_file_path": str(path),
            "output_file_exists": path.exists(),
            "output_file_readable": False,
            "output_rows": 0,
            "unique_permnos": 0,
            "duplicate_permno_month_keys": 0,
            "n_daily_stock_available": 0,
            "n_daily_market_equity_available": 0,
            "n_volatility_21d_available": 0,
            "n_volatility_63d_available": 0,
            "n_volatility_126d_available": 0,
            "n_volatility_252d_available": 0,
            "n_momentum_12_2_available": 0,
            "n_market_beta_63d_available": 0,
            "n_market_beta_126d_available": 0,
            "n_market_beta_252d_available": 0,
            "n_idiosyncratic_volatility_252d_available": 0,
            "n_vix_beta_63d_available": 0,
            "n_vix_beta_126d_available": 0,
            "n_vix_beta_252d_available": 0,
            "n_twofactor_vix_beta_252d_available": 0,
            "n_insufficient_daily_stock_history": 0,
            "n_insufficient_market_index_history": 0,
            "n_insufficient_vix_history": 0,
            "n_duplicate_daily_source_cases": 0,
            "n_required_column_missing": len(REQUIRED_COLUMNS),
            "accidental_scaled_return_column_present": False,
            "accidental_final_return_column_present": False,
            "cap_or_winsor_column_present": False,
            "n_availability_flag_mismatches": 0,
            "n_asof_date_mismatches": 0,
            "n_future_leakage_rows": 0,
            "n_market_index_availability_issues": 0,
            "n_vix_availability_issues": 0,
            "error_message": "",
        }
        if not path.exists():
            rows.append(base)
            continue
        try:
            columns = column_names(con, path)
            lower_columns = {column.lower() for column in columns}
            flags = forbidden_column_flags(columns)
            base.update(flags)
            missing_required = [column for column in REQUIRED_COLUMNS if column.lower() not in lower_columns]
            base["n_required_column_missing"] = len(missing_required)
            stats = fetch_one(
                con,
                f"""
                SELECT
                    COUNT(*) AS output_rows,
                    COUNT(DISTINCT permno) AS unique_permnos,
                    COUNT(*) - COUNT(DISTINCT permno || '|' || year_month) AS duplicate_permno_month_keys,
                    SUM(CASE WHEN daily_stock_available_flag THEN 1 ELSE 0 END) AS n_daily_stock_available,
                    SUM(CASE WHEN daily_market_equity_available_flag THEN 1 ELSE 0 END) AS n_daily_market_equity_available,
                    SUM(CASE WHEN daily_volatility_21d_available_flag THEN 1 ELSE 0 END) AS n_volatility_21d_available,
                    SUM(CASE WHEN daily_volatility_63d_available_flag THEN 1 ELSE 0 END) AS n_volatility_63d_available,
                    SUM(CASE WHEN daily_volatility_126d_available_flag THEN 1 ELSE 0 END) AS n_volatility_126d_available,
                    SUM(CASE WHEN daily_volatility_252d_available_flag THEN 1 ELSE 0 END) AS n_volatility_252d_available,
                    SUM(CASE WHEN daily_momentum_12_2_available_flag THEN 1 ELSE 0 END) AS n_momentum_12_2_available,
                    SUM(CASE WHEN market_beta_63d_available_flag THEN 1 ELSE 0 END) AS n_market_beta_63d_available,
                    SUM(CASE WHEN market_beta_126d_available_flag THEN 1 ELSE 0 END) AS n_market_beta_126d_available,
                    SUM(CASE WHEN market_beta_252d_available_flag THEN 1 ELSE 0 END) AS n_market_beta_252d_available,
                    SUM(CASE WHEN idiosyncratic_volatility_252d_available_flag THEN 1 ELSE 0 END) AS n_idiosyncratic_volatility_252d_available,
                    SUM(CASE WHEN vix_beta_63d_available_flag THEN 1 ELSE 0 END) AS n_vix_beta_63d_available,
                    SUM(CASE WHEN vix_beta_126d_available_flag THEN 1 ELSE 0 END) AS n_vix_beta_126d_available,
                    SUM(CASE WHEN vix_beta_252d_available_flag THEN 1 ELSE 0 END) AS n_vix_beta_252d_available,
                    SUM(CASE WHEN twofactor_vix_beta_252d_available_flag THEN 1 ELSE 0 END) AS n_twofactor_vix_beta_252d_available,
                    SUM(CASE WHEN insufficient_daily_stock_history_flag THEN 1 ELSE 0 END) AS n_insufficient_daily_stock_history,
                    SUM(CASE WHEN insufficient_market_index_history_flag THEN 1 ELSE 0 END) AS n_insufficient_market_index_history,
                    SUM(CASE WHEN insufficient_vix_history_flag THEN 1 ELSE 0 END) AS n_insufficient_vix_history,
                    SUM(CASE WHEN duplicate_daily_source_row_flag THEN 1 ELSE 0 END) AS n_duplicate_daily_source_cases,
                    ({availability_mismatch_expr}) AS n_availability_flag_mismatches,
                    SUM(CASE
                        WHEN asof_date IS DISTINCT FROM CAST(date_trunc('month', strptime(year_month || '-01', '%Y-%m-%d')) - INTERVAL 1 DAY AS DATE)
                        THEN 1 ELSE 0 END
                    ) AS n_asof_date_mismatches,
                    SUM(CASE WHEN latest_daily_date_used IS NOT NULL AND latest_daily_date_used > asof_date THEN 1 ELSE 0 END) AS n_future_leakage_rows,
                    SUM(CASE WHEN COALESCE(daily_equity_return_count_252d, 0) >= 180 AND insufficient_market_index_history_flag THEN 1 ELSE 0 END) AS n_market_index_availability_issues,
                    SUM(CASE WHEN COALESCE(daily_equity_return_count_252d, 0) >= 180 AND insufficient_vix_history_flag THEN 1 ELSE 0 END) AS n_vix_availability_issues
                FROM read_parquet({qstr(path)})
                """
            )
            base.update(stats)
            base["output_file_readable"] = True
        except Exception as exc:
            base["error_message"] = str(exc)
        rows.append(base)
    return rows


def create_feature_layer(con: duckdb.DuckDBPyConnection, readable_paths: list[Path]) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE feature_layer AS
        SELECT *
        FROM read_parquet({parquet_list(readable_paths)}, union_by_name=true)
        """
    )


def write_distribution(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    parts = []
    for feature in FEATURES_FOR_DISTRIBUTION:
        parts.append(
            f"""
            SELECT
                {qstr(feature)} AS feature,
                COUNT({feature}) AS n,
                COUNT(*) - COUNT({feature}) AS missing,
                MIN({feature}) AS min,
                quantile_cont({feature}, 0.01) AS p01,
                quantile_cont({feature}, 0.05) AS p05,
                quantile_cont({feature}, 0.50) AS median,
                AVG({feature}) AS mean,
                quantile_cont({feature}, 0.95) AS p95,
                quantile_cont({feature}, 0.99) AS p99,
                MAX({feature}) AS max,
                stddev_samp({feature}) AS std
            FROM feature_layer
            """
        )
    write_query_report(
        con,
        output_dir / "monthly_daily_equity_features_distribution.csv",
        "\nUNION ALL\n".join(parts) + "\nORDER BY feature",
    )


def create_spotcheck_rows(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    selected_months = ", ".join(qstr(month) for month in SELECTED_SPOTCHECK_MONTHS)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE spotcheck_sample AS
        WITH ranked AS (
            SELECT
                *,
                row_number() OVER (PARTITION BY year_month ORDER BY permno) AS rn
            FROM feature_layer
            WHERE year_month IN ({selected_months})
              AND daily_stock_available_flag
        )
        SELECT *
        FROM ranked
        WHERE rn <= {SPOTCHECK_PERMNOS_PER_MONTH}
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE daily_source AS
        SELECT d.*
        FROM read_parquet({qstr(args.daily_stock)}) d
        WHERE d.permno IN (SELECT DISTINCT permno FROM spotcheck_sample)
          AND d.date BETWEEN (SELECT MIN(asof_date) - INTERVAL 430 DAY FROM spotcheck_sample)
                         AND (SELECT MAX(asof_date) FROM spotcheck_sample)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE market_source AS
        SELECT date, vwretd
        FROM read_parquet({qstr(args.market_index)})
        WHERE date BETWEEN (SELECT MIN(asof_date) - INTERVAL 430 DAY FROM spotcheck_sample)
                       AND (SELECT MAX(asof_date) FROM spotcheck_sample)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE vix_source AS
        SELECT CAST(date AS DATE) AS date, vix_log_change
        FROM read_parquet({qstr(args.vix_input)})
        WHERE CAST(date AS DATE) BETWEEN (SELECT MIN(asof_date) - INTERVAL 430 DAY FROM spotcheck_sample)
                                    AND (SELECT MAX(asof_date) FROM spotcheck_sample)
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE daily_duplicate_groups AS
        SELECT
            permno,
            date,
            COUNT(*) AS n_source_rows,
            COUNT(ret) AS n_parseable_return_rows,
            COUNT(market_equity_raw_prc_shrout) AS n_market_equity_rows
        FROM daily_source
        GROUP BY permno, date
        HAVING COUNT(*) > 1
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE daily_dedup AS
        WITH ranked AS (
            SELECT
                d.*,
                COALESCE(g.n_source_rows, 1) AS n_source_rows,
                COALESCE(g.n_source_rows, 1) > 1 AS duplicate_daily_source_row_flag,
                row_number() OVER (
                    PARTITION BY d.permno, d.date
                    ORDER BY
                        d.ret IS NOT NULL DESC,
                        d.market_equity_raw_prc_shrout IS NOT NULL DESC,
                        d.prc IS NOT NULL DESC,
                        d.shrout IS NOT NULL DESC,
                        d.source_file,
                        d.cusip,
                        d.ticker
                ) AS rn
            FROM daily_source d
            LEFT JOIN daily_duplicate_groups g USING (permno, date)
        )
        SELECT *
        FROM ranked
        WHERE rn = 1
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE latest_daily AS
        WITH ranked AS (
            SELECT
                s.year_month,
                s.permno,
                d.date AS latest_daily_date_used_recomputed,
                d.market_equity_raw_prc_shrout AS daily_market_equity_asof_recomputed,
                row_number() OVER (
                    PARTITION BY s.year_month, s.permno
                    ORDER BY d.date DESC
                ) AS rn
            FROM spotcheck_sample s
            LEFT JOIN daily_dedup d
                ON s.permno = d.permno
                AND d.date <= s.asof_date
        )
        SELECT *
        FROM ranked
        WHERE rn = 1
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE previous_window_ranked AS
        SELECT
            s.year_month,
            s.permno,
            s.asof_date,
            d.date,
            d.ret,
            m.vwretd,
            v.vix_log_change,
            row_number() OVER (
                PARTITION BY s.year_month, s.permno
                ORDER BY d.date DESC
            ) AS trading_day_rank
        FROM spotcheck_sample s
        LEFT JOIN daily_dedup d
            ON s.permno = d.permno
            AND d.date <= s.asof_date
            AND d.date >= s.asof_date - INTERVAL 430 DAY
        LEFT JOIN market_source m ON d.date = m.date
        LEFT JOIN vix_source v ON d.date = v.date
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE momentum_window AS
        SELECT
            s.year_month,
            s.permno,
            d.ret
        FROM spotcheck_sample s
        LEFT JOIN daily_dedup d
            ON s.permno = d.permno
            AND d.date >= s.asof_date - INTERVAL 12 MONTH
            AND d.date <= s.asof_date - INTERVAL 2 MONTH
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE recomputed_features AS
        WITH window_features AS (
            SELECT
                year_month,
                permno,
                stddev_samp(ret) FILTER (WHERE trading_day_rank <= 252) AS daily_equity_volatility_252d_recomputed,
                CASE
                    WHEN COUNT(*) FILTER (WHERE trading_day_rank <= 252 AND ret IS NOT NULL AND vwretd IS NOT NULL) >= 180
                     AND var_samp(vwretd) FILTER (WHERE trading_day_rank <= 252 AND ret IS NOT NULL AND vwretd IS NOT NULL) > 0
                    THEN regr_slope(ret, vwretd) FILTER (WHERE trading_day_rank <= 252 AND ret IS NOT NULL AND vwretd IS NOT NULL)
                    ELSE NULL
                END AS market_beta_252d_recomputed,
                CASE
                    WHEN COUNT(*) FILTER (WHERE trading_day_rank <= 252 AND ret IS NOT NULL AND vix_log_change IS NOT NULL) >= 180
                     AND var_samp(vix_log_change) FILTER (WHERE trading_day_rank <= 252 AND ret IS NOT NULL AND vix_log_change IS NOT NULL) > 0
                    THEN regr_slope(ret, vix_log_change) FILTER (WHERE trading_day_rank <= 252 AND ret IS NOT NULL AND vix_log_change IS NOT NULL)
                    ELSE NULL
                END AS vix_beta_252d_recomputed
            FROM previous_window_ranked
            GROUP BY year_month, permno
        ),
        momentum_features AS (
            SELECT
                year_month,
                permno,
                CASE
                    WHEN COUNT(ret) >= 180 AND MIN(ret) <= -1 THEN -1
                    WHEN COUNT(ret) >= 180 THEN exp(SUM(ln(1 + ret)) FILTER (WHERE ret > -1)) - 1
                    ELSE NULL
                END AS daily_equity_momentum_12_2_recomputed
            FROM momentum_window
            GROUP BY year_month, permno
        )
        SELECT
            s.year_month,
            s.permno,
            w.daily_equity_volatility_252d_recomputed,
            w.market_beta_252d_recomputed,
            w.vix_beta_252d_recomputed,
            m.daily_equity_momentum_12_2_recomputed,
            l.daily_market_equity_asof_recomputed
        FROM spotcheck_sample s
        LEFT JOIN window_features w USING (year_month, permno)
        LEFT JOIN momentum_features m USING (year_month, permno)
        LEFT JOIN latest_daily l USING (year_month, permno)
        """
    )
    feature_pairs = [
        ("daily_equity_volatility_252d_candidate", "daily_equity_volatility_252d_recomputed"),
        ("market_beta_252d_candidate", "market_beta_252d_recomputed"),
        ("vix_beta_252d_candidate", "vix_beta_252d_recomputed"),
        ("daily_equity_momentum_12_2_candidate", "daily_equity_momentum_12_2_recomputed"),
        ("daily_market_equity_asof_candidate", "daily_market_equity_asof_recomputed"),
    ]
    parts = []
    for stored, recomputed in feature_pairs:
        parts.append(
            f"""
            SELECT
                s.year_month,
                s.permno,
                {qstr(stored)} AS feature,
                s.{stored} AS stored_value,
                r.{recomputed} AS recomputed_value,
                abs(s.{stored} - r.{recomputed}) AS abs_diff,
                greatest(1e-10, 1e-12 * greatest(abs(COALESCE(s.{stored}, 0.0)), abs(COALESCE(r.{recomputed}, 0.0)), 1.0)) AS tolerance,
                CASE
                    WHEN s.{stored} IS NULL AND r.{recomputed} IS NULL THEN FALSE
                    WHEN s.{stored} IS NULL OR r.{recomputed} IS NULL THEN TRUE
                    ELSE abs(s.{stored} - r.{recomputed}) > greatest(1e-10, 1e-12 * greatest(abs(s.{stored}), abs(r.{recomputed}), 1.0))
                END AS mismatch_flag
            FROM spotcheck_sample s
            JOIN recomputed_features r USING (year_month, permno)
            """
        )
    con.execute(
        "CREATE OR REPLACE TEMP TABLE formula_spotcheck AS "
        + "\nUNION ALL\n".join(parts)
    )


def write_duplicate_diagnostics(
    con: duckdb.DuckDBPyConnection,
    args: argparse.Namespace,
    period_rows: list[dict[str, Any]],
) -> None:
    duplicate_resolution_path = args.feature_root / "monthly_daily_equity_feature_duplicate_resolution.csv"
    duplicate_resolution_rows = len(read_csv_rows(duplicate_resolution_path))
    duplicate_key_rows = sum(to_int(row.get("duplicate_permno_month_keys")) for row in period_rows)
    duplicate_source_cases = sum(to_int(row.get("n_duplicate_daily_source_cases")) for row in period_rows)
    rows = [
        {
            "diagnostic_type": "duplicate_permno_month_keys",
            "count": duplicate_key_rows,
            "status": "PASS" if duplicate_key_rows == 0 else "FAIL",
            "path": "",
            "notes": "Full-layer duplicate PERMNO-month keys.",
        },
        {
            "diagnostic_type": "duplicate_daily_source_cases",
            "count": duplicate_source_cases,
            "status": "REPORTED",
            "path": "",
            "notes": "Source PERMNO-date duplicate cases retained as diagnostics.",
        },
        {
            "diagnostic_type": "duplicate_resolution_audit_csv",
            "count": duplicate_resolution_rows,
            "status": "FOUND" if duplicate_resolution_path.exists() else "MISSING",
            "path": str(duplicate_resolution_path),
            "notes": "PERMNO-month output duplicate-resolution cases recorded by constructor.",
        },
    ]
    write_dict_report(
        args.output_dir / "monthly_daily_equity_features_duplicate_diagnostics.csv",
        rows,
        ["diagnostic_type", "count", "status", "path", "notes"],
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    con = connect(args)
    targets = month_targets()
    permnos = read_permno_universe(args.permno_universe)
    manifest_rows = read_csv_rows(args.manifest)
    manifest_keys = {(to_int(row.get("year")), to_int(row.get("month"))) for row in manifest_rows}
    duplicate_manifest_keys = len(manifest_rows) - len(manifest_keys)

    period_rows = validate_periods(con, args, targets)
    write_dict_report(
        args.output_dir / "monthly_daily_equity_features_period_validation.csv",
        period_rows,
        PERIOD_COLUMNS,
    )

    readable_paths = [
        feature_path(args.feature_root, target)
        for target, row in zip(targets, period_rows)
        if row.get("output_file_readable")
    ]
    if readable_paths:
        create_feature_layer(con, readable_paths)
        write_distribution(con, args.output_dir)
        create_spotcheck_rows(con, args)
        write_query_report(
            con,
            args.output_dir / "monthly_daily_equity_features_formula_spotcheck.csv",
            """
            SELECT *
            FROM formula_spotcheck
            ORDER BY year_month, permno, feature
            """,
        )
    else:
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE formula_spotcheck(
                year_month VARCHAR,
                permno BIGINT,
                feature VARCHAR,
                stored_value DOUBLE,
                recomputed_value DOUBLE,
                abs_diff DOUBLE,
                tolerance DOUBLE,
                mismatch_flag BOOLEAN
            )
            """
        )
        write_dict_report(
            args.output_dir / "monthly_daily_equity_features_distribution.csv",
            [],
            ["feature", "n", "missing", "min", "p01", "p05", "median", "mean", "p95", "p99", "max", "std"],
        )
        write_dict_report(
            args.output_dir / "monthly_daily_equity_features_formula_spotcheck.csv",
            [],
            ["year_month", "permno", "feature", "stored_value", "recomputed_value", "abs_diff", "tolerance", "mismatch_flag"],
        )

    total_output_rows = sum(to_int(row.get("output_rows")) for row in period_rows)
    total_unique_permno_month_keys = total_output_rows - sum(
        to_int(row.get("duplicate_permno_month_keys")) for row in period_rows
    )
    duplicate_permno_month_keys = sum(to_int(row.get("duplicate_permno_month_keys")) for row in period_rows)
    output_files_readable = sum(1 for row in period_rows if row.get("output_file_readable"))
    required_missing = sum(to_int(row.get("n_required_column_missing")) for row in period_rows)
    formula_mismatches = fetch_one(con, "SELECT COUNT(*) AS n FROM formula_spotcheck WHERE mismatch_flag")["n"]
    future_leakage_rows = sum(to_int(row.get("n_future_leakage_rows")) for row in period_rows)
    asof_mismatch_rows = sum(to_int(row.get("n_asof_date_mismatches")) for row in period_rows)
    availability_mismatch_rows = sum(to_int(row.get("n_availability_flag_mismatches")) for row in period_rows)
    forbidden_scaled = any(bool(row.get("accidental_scaled_return_column_present")) for row in period_rows)
    forbidden_final = any(bool(row.get("accidental_final_return_column_present")) for row in period_rows)
    forbidden_cap = any(bool(row.get("cap_or_winsor_column_present")) for row in period_rows)
    bad_month_rows = sum(
        1
        for row in period_rows
        if to_int(row.get("output_rows")) != EXPECTED_PERMNO_UNIVERSE
        or to_int(row.get("unique_permnos")) != EXPECTED_PERMNO_UNIVERSE
    )
    validation_pass = (
        args.manifest.exists()
        and len(manifest_rows) == EXPECTED_MONTHS
        and len(manifest_keys) == EXPECTED_MONTHS
        and duplicate_manifest_keys == 0
        and output_files_readable == EXPECTED_MONTHS
        and total_output_rows == EXPECTED_TOTAL_ROWS
        and duplicate_permno_month_keys == 0
        and required_missing == 0
        and formula_mismatches == 0
        and future_leakage_rows == 0
        and asof_mismatch_rows == 0
        and availability_mismatch_rows == 0
        and bad_month_rows == 0
        and not forbidden_scaled
        and not forbidden_final
        and not forbidden_cap
    )
    manifest_validation = [{
        "manifest_rows": len(manifest_rows),
        "unique_year_month_keys": len(manifest_keys),
        "duplicate_manifest_keys": duplicate_manifest_keys,
        "expected_months": EXPECTED_MONTHS,
        "expected_permno_universe": EXPECTED_PERMNO_UNIVERSE,
        "expected_total_rows": EXPECTED_TOTAL_ROWS,
        "output_files_readable": output_files_readable,
        "total_output_rows": total_output_rows,
        "total_unique_permno_month_keys": total_unique_permno_month_keys,
        "duplicate_permno_month_keys": duplicate_permno_month_keys,
        "validation_pass": validation_pass,
    }]
    write_dict_report(
        args.output_dir / "monthly_daily_equity_features_manifest_validation.csv",
        manifest_validation,
        [
            "manifest_rows",
            "unique_year_month_keys",
            "duplicate_manifest_keys",
            "expected_months",
            "expected_permno_universe",
            "expected_total_rows",
            "output_files_readable",
            "total_output_rows",
            "total_unique_permno_month_keys",
            "duplicate_permno_month_keys",
            "validation_pass",
        ],
    )

    totals = {
        "total_rows": total_output_rows,
        "unique_permnos": len(permnos),
        "months": len(period_rows),
    }
    for column in [
        "n_daily_stock_available",
        "n_daily_market_equity_available",
        "n_volatility_21d_available",
        "n_volatility_63d_available",
        "n_volatility_126d_available",
        "n_volatility_252d_available",
        "n_momentum_12_2_available",
        "n_market_beta_63d_available",
        "n_market_beta_126d_available",
        "n_market_beta_252d_available",
        "n_idiosyncratic_volatility_252d_available",
        "n_vix_beta_63d_available",
        "n_vix_beta_126d_available",
        "n_vix_beta_252d_available",
        "n_twofactor_vix_beta_252d_available",
        "n_insufficient_daily_stock_history",
        "n_insufficient_market_index_history",
        "n_insufficient_vix_history",
        "n_duplicate_daily_source_cases",
    ]:
        totals[column] = sum(to_int(row.get(column)) for row in period_rows)
    write_dict_report(
        args.output_dir / "monthly_daily_equity_features_totals.csv",
        [totals],
        list(totals.keys()),
    )
    write_duplicate_diagnostics(con, args, period_rows)

    summary = f"""Monthly Daily-Equity Features Validation Summary

Validation status: {'PASS' if validation_pass else 'FAIL'}
Manifest rows: {len(manifest_rows):,}
Unique year/month keys: {len(manifest_keys):,}
Output files readable: {output_files_readable:,}
PERMNO universe size: {len(permnos):,}
Total output rows: {total_output_rows:,}
Duplicate PERMNO-month keys: {duplicate_permno_month_keys:,}

Feature availability totals:
- daily stock available: {totals['n_daily_stock_available']:,}
- daily market equity available: {totals['n_daily_market_equity_available']:,}
- volatility available: 21d={totals['n_volatility_21d_available']:,}; 63d={totals['n_volatility_63d_available']:,}; 126d={totals['n_volatility_126d_available']:,}; 252d={totals['n_volatility_252d_available']:,}
- 12-2 momentum available: {totals['n_momentum_12_2_available']:,}
- market beta available: 63d={totals['n_market_beta_63d_available']:,}; 126d={totals['n_market_beta_126d_available']:,}; 252d={totals['n_market_beta_252d_available']:,}
- 252d idiosyncratic volatility available: {totals['n_idiosyncratic_volatility_252d_available']:,}
- VIX beta available: 63d={totals['n_vix_beta_63d_available']:,}; 126d={totals['n_vix_beta_126d_available']:,}; 252d={totals['n_vix_beta_252d_available']:,}
- two-factor VIX beta 252d available: {totals['n_twofactor_vix_beta_252d_available']:,}
- insufficient daily stock history: {totals['n_insufficient_daily_stock_history']:,}
- insufficient market index history: {totals['n_insufficient_market_index_history']:,}
- insufficient VIX history: {totals['n_insufficient_vix_history']:,}
- duplicate daily-source cases: {totals['n_duplicate_daily_source_cases']:,}

Formula spotcheck:
- rows checked: {fetch_one(con, 'SELECT COUNT(*) AS n FROM formula_spotcheck')['n']:,}
- mismatches: {to_int(formula_mismatches):,}

Timing and leakage checks:
- asof-date mismatches: {asof_mismatch_rows:,}
- future-leakage rows: {future_leakage_rows:,}
- market index availability issues: {sum(to_int(row.get('n_market_index_availability_issues')) for row in period_rows):,}
- VIX availability issues: {sum(to_int(row.get('n_vix_availability_issues')) for row in period_rows):,}

Forbidden-column checks:
- accidental scaled_return column present: {forbidden_scaled}
- accidental final_return column present: {forbidden_final}
- cap/winsor column present: {forbidden_cap}

Recommendation:
- The reusable daily-equity feature layer is ready to be joined into TRACE preliminary-characteristics candidates if validation status is PASS.
- This remains an input/feature candidate layer, not a final panel.
- No final panel, production row drops, scaled returns, caps, winsorization, final filters, return-candidate modifications, naive DTD, or full Merton solver were created by this validator.
"""
    write_text(args.output_dir / "monthly_daily_equity_features_validation_summary.txt", summary)

    print("Monthly daily-equity features validation complete.")
    print(f"Validation status: {'PASS' if validation_pass else 'FAIL'}")
    print(f"Manifest rows: {len(manifest_rows):,}")
    print(f"Output files readable: {output_files_readable:,}")
    print(f"Total rows: {total_output_rows:,}")
    print(f"Duplicate PERMNO-month keys: {duplicate_permno_month_keys:,}")
    print(f"Formula spotcheck mismatches: {to_int(formula_mismatches):,}")
    print(f"Future-leakage rows: {future_leakage_rows:,}")
    print(f"Output folder: {args.output_dir}")


if __name__ == "__main__":
    main()
