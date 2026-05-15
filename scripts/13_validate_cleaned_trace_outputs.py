#!/usr/bin/env python3
"""Validate final Dick-Nielsen cleaned TRACE outputs.

This script is intentionally read-only with respect to cleaned Parquet data. It
does not call or alter the cleaning pipeline, does not overwrite cleaned
outputs, and does not construct prices, returns, or master-file merges.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import duckdb


EXPECTED_TOTAL_ROWS = 178_478_128
BENCHMARK_FINAL_ROWS = {
    (2002, 7): 488_081,
    (2020, 9): 1_229_552,
    (2007, None): 4_362_661,
    (2012, None): 11_524_545,
    (2013, None): 11_564_293,
}

CANONICAL_COLUMNS = [
    "period_label",
    "target_year",
    "target_month",
    "granularity",
    "expected_output_path",
    "actual_output_path",
    "n_matching_final_outputs",
    "status",
    "file_readable",
    "file_size_bytes",
    "n_rows",
    "n_unique_cusip_id",
    "n_unique_bond_sym_id",
    "blank_null_cusip_id_count",
    "blank_null_bond_sym_id_count",
    "min_trd_exctn_dt",
    "max_trd_exctn_dt",
    "date_window_start",
    "date_window_end_exclusive",
    "invalid_trd_exctn_dt_count",
    "date_window_violation_count",
    "agency_customer_no_commission_violation_count",
    "interdealer_buy_side_violation_count",
    "interdealer_sell_side_clean_code_violation_count",
    "rpt_side_cd_clean_d_non_interdealer_sell_violation_count",
    "benchmark_expected_final_rows",
    "benchmark_match",
    "error_message",
]

REPORT_COLUMNS = [
    "check_group",
    "period_label",
    "check_name",
    "status",
    "expected",
    "observed",
    "details",
]

YEARLY_RE = re.compile(
    r"^year=(?P<year>\d{4})/"
    r"trace_enhanced_btds_(?P=year)_clean_dick_nielsen\.parquet$"
)
MONTHLY_RE = re.compile(
    r"^year=(?P<year>\d{4})/month=(?P<month>\d{2})/"
    r"trace_enhanced_btds_(?P=year)_(?P=month)_clean_dick_nielsen\.parquet$"
)


@dataclass(frozen=True)
class Period:
    year: int
    month: int | None = None

    @property
    def label(self) -> str:
        if self.month is None:
            return str(self.year)
        return f"{self.year}-{self.month:02d}"

    @property
    def granularity(self) -> str:
        return "year" if self.month is None else "month"

    @property
    def start_date(self) -> date:
        month = 1 if self.month is None else self.month
        return date(self.year, month, 1)

    @property
    def end_date_exclusive(self) -> date:
        if self.month is None:
            return date(self.year + 1, 1, 1)
        if self.month == 12:
            return date(self.year + 1, 1, 1)
        return date(self.year, self.month + 1, 1)

    def expected_path(self, cleaned_dir: Path) -> Path:
        if self.month is None:
            return (
                cleaned_dir
                / f"year={self.year}"
                / f"trace_enhanced_btds_{self.year}_clean_dick_nielsen.parquet"
            )
        return (
            cleaned_dir
            / f"year={self.year}"
            / f"month={self.month:02d}"
            / (
                f"trace_enhanced_btds_{self.year}_{self.month:02d}"
                "_clean_dick_nielsen.parquet"
            )
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate final cleaned Dick-Nielsen TRACE Parquet outputs."
    )
    parser.add_argument("--cleaned-dir", type=Path, default=Path("data/cleaned/btds"))
    parser.add_argument(
        "--canonical-manifest",
        type=Path,
        default=None,
        help=(
            "Output path for the canonical 32-period manifest. Defaults to "
            "<cleaned-dir>/_dick_nielsen_cleaning_manifest_canonical.csv."
        ),
    )
    parser.add_argument(
        "--validation-report",
        type=Path,
        default=None,
        help=(
            "Output path for check-level validation report. Defaults to "
            "<cleaned-dir>/_cleaned_output_validation_report.csv."
        ),
    )
    parser.add_argument("--duckdb-memory-limit", default="8GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_cleaned_output_validation_duckdb"),
    )
    return parser.parse_args()


def expected_periods() -> list[Period]:
    periods = [Period(2002, month) for month in range(7, 13)]
    periods.extend(Period(year) for year in range(2003, 2020))
    periods.extend(Period(2020, month) for month in range(1, 10))
    return periods


def parse_period_from_path(cleaned_dir: Path, path: Path) -> Period | None:
    rel = path.relative_to(cleaned_dir).as_posix()
    monthly = MONTHLY_RE.match(rel)
    if monthly:
        return Period(int(monthly.group("year")), int(monthly.group("month")))
    yearly = YEARLY_RE.match(rel)
    if yearly:
        return Period(int(yearly.group("year")))
    return None


def discover_final_outputs(cleaned_dir: Path) -> tuple[dict[Period, list[Path]], list[Path]]:
    by_period: dict[Period, list[Path]] = {}
    unparsed: list[Path] = []
    for path in sorted(cleaned_dir.rglob("*_clean_dick_nielsen.parquet")):
        period = parse_period_from_path(cleaned_dir, path)
        if period is None:
            unparsed.append(path)
        else:
            by_period.setdefault(period, []).append(path)
    return by_period, unparsed


def qstr(value: str | Path | date) -> str:
    text = str(value)
    return "'" + text.replace("'", "''") + "'"


def configure_duckdb(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    args.duckdb_temp_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET memory_limit = {qstr(args.duckdb_memory_limit)}")
    con.execute(f"SET temp_directory = {qstr(args.duckdb_temp_dir)}")


def required_columns_present(
    con: duckdb.DuckDBPyConnection, parquet_path: Path
) -> tuple[bool, str]:
    required = {
        "cusip_id",
        "bond_sym_id",
        "trd_exctn_dt",
        "agency_capacity_for_cleaning",
        "cntra_mp_id",
        "cmsn_trd",
        "rpt_side_cd",
        "rpt_side_cd_clean",
    }
    rows = con.execute(
        "DESCRIBE SELECT * FROM read_parquet(?)", [str(parquet_path)]
    ).fetchall()
    columns = {row[0] for row in rows}
    missing = sorted(required - columns)
    if missing:
        return False, "missing required columns: " + ", ".join(missing)
    return True, ""


def validate_parquet(
    con: duckdb.DuckDBPyConnection, period: Period, parquet_path: Path
) -> dict[str, Any]:
    has_columns, column_error = required_columns_present(con, parquet_path)
    if not has_columns:
        raise ValueError(column_error)

    start = period.start_date
    end = period.end_date_exclusive
    query = f"""
        WITH rows AS (
            SELECT
                nullif(trim(cast(cusip_id AS VARCHAR)), '') AS cusip_clean,
                nullif(trim(cast(bond_sym_id AS VARCHAR)), '') AS bond_sym_clean,
                try_cast(nullif(trim(cast(trd_exctn_dt AS VARCHAR)), '') AS DATE)
                    AS exec_dt,
                coalesce(upper(trim(cast(agency_capacity_for_cleaning AS VARCHAR))), '')
                    AS agency_capacity_clean,
                coalesce(upper(trim(cast(cntra_mp_id AS VARCHAR))), '')
                    AS cntra_mp_clean,
                coalesce(upper(trim(cast(cmsn_trd AS VARCHAR))), '')
                    AS cmsn_trd_clean,
                coalesce(upper(trim(cast(rpt_side_cd AS VARCHAR))), '')
                    AS rpt_side_clean,
                coalesce(upper(trim(cast(rpt_side_cd_clean AS VARCHAR))), '')
                    AS rpt_side_cleaned
            FROM read_parquet(?)
        )
        SELECT
            count(*)::BIGINT AS n_rows,
            count(DISTINCT cusip_clean)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT bond_sym_clean)::BIGINT AS n_unique_bond_sym_id,
            count(*) FILTER (WHERE cusip_clean IS NULL)::BIGINT
                AS blank_null_cusip_id_count,
            count(*) FILTER (WHERE bond_sym_clean IS NULL)::BIGINT
                AS blank_null_bond_sym_id_count,
            min(exec_dt) AS min_trd_exctn_dt,
            max(exec_dt) AS max_trd_exctn_dt,
            count(*) FILTER (WHERE exec_dt IS NULL)::BIGINT
                AS invalid_trd_exctn_dt_count,
            count(*) FILTER (
                WHERE exec_dt IS NULL
                   OR exec_dt < DATE {qstr(start)}
                   OR exec_dt >= DATE {qstr(end)}
            )::BIGINT AS date_window_violation_count,
            count(*) FILTER (
                WHERE agency_capacity_clean = 'A'
                  AND cntra_mp_clean = 'C'
                  AND cmsn_trd_clean = 'N'
            )::BIGINT AS agency_customer_no_commission_violation_count,
            count(*) FILTER (
                WHERE cntra_mp_clean = 'D'
                  AND rpt_side_clean = 'B'
            )::BIGINT AS interdealer_buy_side_violation_count,
            count(*) FILTER (
                WHERE cntra_mp_clean = 'D'
                  AND rpt_side_clean = 'S'
                  AND rpt_side_cleaned <> 'D'
            )::BIGINT AS interdealer_sell_side_clean_code_violation_count,
            count(*) FILTER (
                WHERE rpt_side_cleaned = 'D'
                  AND NOT (cntra_mp_clean = 'D' AND rpt_side_clean = 'S')
            )::BIGINT AS rpt_side_cd_clean_d_non_interdealer_sell_violation_count
        FROM rows
    """
    values = con.execute(query, [str(parquet_path)]).fetchone()
    names = [
        "n_rows",
        "n_unique_cusip_id",
        "n_unique_bond_sym_id",
        "blank_null_cusip_id_count",
        "blank_null_bond_sym_id_count",
        "min_trd_exctn_dt",
        "max_trd_exctn_dt",
        "invalid_trd_exctn_dt_count",
        "date_window_violation_count",
        "agency_customer_no_commission_violation_count",
        "interdealer_buy_side_violation_count",
        "interdealer_sell_side_clean_code_violation_count",
        "rpt_side_cd_clean_d_non_interdealer_sell_violation_count",
    ]
    return dict(zip(names, values, strict=True))


def empty_canonical_row(period: Period, cleaned_dir: Path) -> dict[str, Any]:
    return {
        "period_label": period.label,
        "target_year": period.year,
        "target_month": "" if period.month is None else f"{period.month:02d}",
        "granularity": period.granularity,
        "expected_output_path": str(period.expected_path(cleaned_dir)),
        "actual_output_path": "",
        "n_matching_final_outputs": 0,
        "status": "missing",
        "file_readable": "false",
        "file_size_bytes": "",
        "n_rows": "",
        "n_unique_cusip_id": "",
        "n_unique_bond_sym_id": "",
        "blank_null_cusip_id_count": "",
        "blank_null_bond_sym_id_count": "",
        "min_trd_exctn_dt": "",
        "max_trd_exctn_dt": "",
        "date_window_start": str(period.start_date),
        "date_window_end_exclusive": str(period.end_date_exclusive),
        "invalid_trd_exctn_dt_count": "",
        "date_window_violation_count": "",
        "agency_customer_no_commission_violation_count": "",
        "interdealer_buy_side_violation_count": "",
        "interdealer_sell_side_clean_code_violation_count": "",
        "rpt_side_cd_clean_d_non_interdealer_sell_violation_count": "",
        "benchmark_expected_final_rows": BENCHMARK_FINAL_ROWS.get(
            (period.year, period.month), ""
        ),
        "benchmark_match": "",
        "error_message": "",
    }


def build_canonical_manifest(
    args: argparse.Namespace,
    by_period: dict[Period, list[Path]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    con = duckdb.connect()
    configure_duckdb(con, args)
    try:
        for period in expected_periods():
            row = empty_canonical_row(period, args.cleaned_dir)
            paths = by_period.get(period, [])
            row["n_matching_final_outputs"] = len(paths)
            if not paths:
                rows.append(row)
                continue
            row["actual_output_path"] = "|".join(str(path) for path in paths)
            if len(paths) != 1:
                row["status"] = "duplicate"
                row["error_message"] = "multiple final outputs matched period"
                rows.append(row)
                continue

            parquet_path = paths[0]
            row["file_size_bytes"] = parquet_path.stat().st_size
            try:
                metrics = validate_parquet(con, period, parquet_path)
            except Exception as exc:  # report the failed period but keep validating others
                row["status"] = "read_failed"
                row["file_readable"] = "false"
                row["error_message"] = str(exc)
                rows.append(row)
                continue

            row.update(metrics)
            row["file_readable"] = "true"
            row["status"] = "pass"
            benchmark = BENCHMARK_FINAL_ROWS.get((period.year, period.month))
            if benchmark is not None:
                row["benchmark_match"] = str(int(metrics["n_rows"]) == benchmark).lower()
            rows.append(row)
    finally:
        con.close()
    return rows


def status_from_bool(ok: bool) -> str:
    return "pass" if ok else "fail"


def report_row(
    group: str,
    check_name: str,
    ok: bool,
    expected: Any,
    observed: Any,
    details: str = "",
    period_label: str = "",
) -> dict[str, Any]:
    return {
        "check_group": group,
        "period_label": period_label,
        "check_name": check_name,
        "status": status_from_bool(ok),
        "expected": expected,
        "observed": observed,
        "details": details,
    }


def int_value(row: dict[str, Any], column: str) -> int:
    value = row.get(column, "")
    if value == "" or value is None:
        return 0
    return int(value)


def build_validation_report(
    canonical_rows: list[dict[str, Any]],
    by_period: dict[Period, list[Path]],
    unparsed_final_outputs: list[Path],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    expected = expected_periods()
    expected_set = set(expected)
    unexpected_periods = sorted(
        (period for period in by_period if period not in expected_set),
        key=lambda p: (p.year, p.month or 0),
    )
    missing = [row["period_label"] for row in canonical_rows if row["status"] == "missing"]
    duplicates = [
        row["period_label"]
        for row in canonical_rows
        if int(row["n_matching_final_outputs"]) > 1
    ]
    expected_present = [
        row
        for row in canonical_rows
        if int(row["n_matching_final_outputs"]) == 1 and row["status"] != "missing"
    ]
    extra_details = "; ".join(
        [str(path) for path in unparsed_final_outputs]
        + [
            "|".join(str(path) for path in by_period[period])
            for period in unexpected_periods
        ]
    )

    rows.append(
        report_row(
            "coverage",
            "target_output_count",
            len(expected_present) == 32,
            32,
            len(expected_present),
        )
    )
    rows.append(
        report_row("coverage", "missing_periods", not missing, "none", "|".join(missing))
    )
    rows.append(
        report_row(
            "coverage",
            "duplicate_target_periods",
            not duplicates,
            "none",
            "|".join(duplicates),
        )
    )
    rows.append(
        report_row(
            "coverage",
            "extra_final_outputs",
            not extra_details,
            "none",
            extra_details,
        )
    )

    for row in canonical_rows:
        period = row["period_label"]
        rows.append(
            report_row(
                "file_readability",
                "parquet_readable",
                row["status"] == "pass",
                "pass",
                row["status"],
                row.get("error_message", ""),
                period,
            )
        )
        if row["status"] != "pass":
            continue
        rows.append(
            report_row(
                "date_window",
                "trd_exctn_dt_inside_target_window",
                int_value(row, "date_window_violation_count") == 0,
                0,
                row["date_window_violation_count"],
                f"{row['date_window_start']} <= trd_exctn_dt < "
                f"{row['date_window_end_exclusive']}",
                period,
            )
        )
        rows.append(
            report_row(
                "date_window",
                "trd_exctn_dt_parseable",
                int_value(row, "invalid_trd_exctn_dt_count") == 0,
                0,
                row["invalid_trd_exctn_dt_count"],
                "",
                period,
            )
        )
        predicate_checks = [
            (
                "agency_customer_no_commission_removed",
                "agency_customer_no_commission_violation_count",
            ),
            (
                "interdealer_buy_side_removed",
                "interdealer_buy_side_violation_count",
            ),
            (
                "interdealer_sell_side_clean_code",
                "interdealer_sell_side_clean_code_violation_count",
            ),
            (
                "rpt_side_cd_clean_d_only_interdealer_sell",
                "rpt_side_cd_clean_d_non_interdealer_sell_violation_count",
            ),
        ]
        for check_name, column in predicate_checks:
            rows.append(
                report_row(
                    "final_cleaning_predicates",
                    check_name,
                    int_value(row, column) == 0,
                    0,
                    row[column],
                    "",
                    period,
                )
            )

    total_rows = sum(
        int_value(row, "n_rows") for row in canonical_rows if row["status"] == "pass"
    )
    rows.append(
        report_row(
            "total_row_count",
            "canonical_target_total_final_cleaned_rows",
            total_rows == EXPECTED_TOTAL_ROWS,
            EXPECTED_TOTAL_ROWS,
            total_rows,
        )
    )

    for period, benchmark in BENCHMARK_FINAL_ROWS.items():
        label = str(period[0]) if period[1] is None else f"{period[0]}-{period[1]:02d}"
        period_row = next(
            (row for row in canonical_rows if row["period_label"] == label), None
        )
        observed = "" if period_row is None else period_row["n_rows"]
        rows.append(
            report_row(
                "benchmarks",
                "final_cleaned_rows_match_benchmark",
                observed != "" and int(observed) == benchmark,
                benchmark,
                observed,
                "",
                "" if period_row is None else period_row["period_label"],
            )
        )

    overall_ok = all(row["status"] == "pass" for row in rows)
    rows.insert(
        0,
        report_row(
            "overall",
            "all_validation_checks",
            overall_ok,
            "all pass",
            "all pass" if overall_ok else "one or more failures",
        ),
    )
    return rows


def write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})
    tmp_path.replace(path)


def main() -> int:
    args = parse_args()
    if args.canonical_manifest is None:
        args.canonical_manifest = (
            args.cleaned_dir / "_dick_nielsen_cleaning_manifest_canonical.csv"
        )
    if args.validation_report is None:
        args.validation_report = (
            args.cleaned_dir / "_cleaned_output_validation_report.csv"
        )

    if not args.cleaned_dir.exists():
        print(f"cleaned directory not found: {args.cleaned_dir}", file=sys.stderr)
        return 2

    by_period, unparsed = discover_final_outputs(args.cleaned_dir)
    canonical_rows = build_canonical_manifest(args, by_period)
    report_rows = build_validation_report(canonical_rows, by_period, unparsed)
    write_csv(args.canonical_manifest, CANONICAL_COLUMNS, canonical_rows)
    write_csv(args.validation_report, REPORT_COLUMNS, report_rows)

    failures = [row for row in report_rows if row["status"] != "pass"]
    print(f"canonical manifest: {args.canonical_manifest}")
    print(f"validation report: {args.validation_report}")
    print(f"target periods: {len(canonical_rows)}")
    print(
        "readable target outputs: "
        f"{sum(1 for row in canonical_rows if row['status'] == 'pass')}"
    )
    print(
        "total final cleaned rows: "
        f"{sum(int_value(row, 'n_rows') for row in canonical_rows if row['status'] == 'pass')}"
    )
    if failures:
        print(f"validation failures: {len(failures)}", file=sys.stderr)
        return 1
    print("validation failures: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
