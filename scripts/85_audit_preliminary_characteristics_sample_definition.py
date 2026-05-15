#!/usr/bin/env python3
"""Audit preliminary-characteristics sample-definition choices.

This read-only audit uses the validated target-period preliminary-
characteristics candidate layer to compare candidate sample definitions against
the WRDS/TRACE paper anchors. It does not create a final panel, drop production
rows, scale returns, cap/winsorize, apply final filters, modify return
candidate files, choose a final DTD rule, or solve full iterative Merton.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


POLICY_VARIANT = "baseline_median_w5_10_200"
TARGET_START = "2003-08"
TARGET_END = "2020-09"
EXPECTED_MONTHS = 206
PAPER_ROWS = 144_933
PAPER_BONDS = 4_380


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


@dataclass(frozen=True)
class Variant:
    sample_variant: str
    condition: str
    notes: str
    eligible_for_closest_rank: bool = True


@dataclass(frozen=True)
class WaterfallStep:
    path_name: str
    step_number: int
    sample_step: str
    condition: str
    notes: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit sample-definition choices for preliminary-characteristics candidates."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/preliminary_characteristics_candidates/"
            "_preliminary_characteristics_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--preliminary-root",
        type=Path,
        default=Path("data/derived/monthly_returns/trace/preliminary_characteristics_candidates"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/preliminary_characteristics_sample_definition"),
    )
    parser.add_argument("--duckdb-memory-limit", default="16GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_preliminary_characteristics_sample_definition_duckdb"),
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


def month_targets() -> list[MonthTarget]:
    start_year, start_month = [int(part) for part in TARGET_START.split("-")]
    end_year, end_month = [int(part) for part in TARGET_END.split("-")]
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


def preliminary_path(root: Path, target: MonthTarget) -> Path:
    return (
        root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"policy_variant={POLICY_VARIANT}"
        / f"trace_preliminary_characteristics_candidates_{target.file_suffix}_{POLICY_VARIANT}.parquet"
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


def write_query_report(con: duckdb.DuckDBPyConnection, path: Path, sql: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({sql}) TO {qstr(path)} (HEADER, DELIMITER ',')")
    print(f"Wrote {path}")


def write_dict_report(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: csv_value(row.get(column, "")) for column in columns})
    print(f"Wrote {path}")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"Wrote {path}")


def fetch_one(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    result = con.execute(sql)
    columns = [item[0] for item in result.description]
    rows = [dict(zip(columns, row)) for row in result.fetchall()]
    if len(rows) != 1:
        raise ValueError(f"Expected one row, got {len(rows)}")
    return rows[0]


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def describe_columns(con: duckdb.DuckDBPyConnection, path: Path) -> set[str]:
    rows = con.execute(f"DESCRIBE SELECT * FROM read_parquet({qstr(path)}) LIMIT 0").fetchall()
    return {str(row[0]).lower() for row in rows}


def first_existing_column(columns: set[str], candidates: list[str]) -> str | None:
    for candidate in candidates:
        if candidate.lower() in columns:
            return candidate
    return None


def validate_inputs(args: argparse.Namespace) -> list[Path]:
    manifest_rows = read_csv_rows(args.manifest)
    if len(manifest_rows) != EXPECTED_MONTHS:
        raise ValueError(f"Expected {EXPECTED_MONTHS} manifest rows, found {len(manifest_rows)}")
    paths = [preliminary_path(args.preliminary_root, target) for target in month_targets()]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing preliminary-characteristics files: {missing[:5]}")
    return paths


def create_sample_base(
    con: duckdb.DuckDBPyConnection,
    parquet_paths: list[Path],
    columns: set[str],
) -> dict[str, bool]:
    amount_column = first_existing_column(
        columns,
        [
            "amount_outstanding",
            "amt_outstanding",
            "face_value",
            "offering_amt",
            "principal_amt",
            "amount_issued",
            "issue_size",
        ],
    )
    indfmt_column = first_existing_column(columns, ["annual_indfmt", "indfmt", "compustat_indfmt"])
    callable_columns = [
        column
        for column in columns
        if any(token in column for token in ["call", "put", "conv"])
        and "candidate" not in column
        and "available" not in column
    ]
    amount_expr = f"TRY_CAST({amount_column} AS DOUBLE)" if amount_column else "CAST(NULL AS DOUBLE)"
    indfmt_expr = f"UPPER(TRIM(CAST({indfmt_column} AS VARCHAR)))" if indfmt_column else "CAST(NULL AS VARCHAR)"
    security_like_expr = "FALSE"
    if callable_columns:
        security_like_expr = " OR ".join(
            f"COALESCE(CAST({column} AS VARCHAR), '') NOT IN ('', '0', 'N', 'n', 'FALSE', 'False', 'false')"
            for column in callable_columns
        )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE sample_raw AS
        SELECT
            *,
            substr(cusip_id, 1, 6) AS cusip6,
            COALESCE(CAST(gvkey AS VARCHAR), substr(cusip_id, 1, 6)) AS issuer_key,
            COALESCE(cusip_id, '') || '|' || COALESCE(bond_sym_id, '') AS cusip_bond_sym_pair,
            TRY_CAST(substr(year_month, 1, 4) AS INTEGER) AS calendar_year,
            COALESCE(crsp_sic, annual_sic, ccm_sic) AS sic_for_screen,
            {amount_expr} AS amount_outstanding_for_screen,
            {indfmt_expr} AS compustat_indfmt_for_screen,
            CASE
                WHEN UPPER(TRIM(COALESCE(begin_grade, ''))) IN ('', 'UNKNOWN', 'UNK', 'NA', 'N/A', 'NULL', 'NONE', 'NR', 'NOT RATED')
                  OR UPPER(TRIM(COALESCE(end_grade, ''))) IN ('', 'UNKNOWN', 'UNK', 'NA', 'N/A', 'NULL', 'NONE', 'NR', 'NOT RATED')
                THEN FALSE ELSE TRUE
            END AS known_grade_screen_flag,
            CASE
                WHEN UPPER(TRIM(COALESCE(begin_ind_144a, ''))) = 'Y'
                  OR UPPER(TRIM(COALESCE(end_ind_144a, ''))) = 'Y'
                THEN FALSE ELSE TRUE
            END AS no_144a_screen_flag,
            NOT COALESCE(total_return_extreme_flag, FALSE)
              AND NOT COALESCE(simple_rf1m_excess_return_extreme_flag, FALSE)
              AND NOT COALESCE(treasury_tenor_matched_excess_return_extreme_flag, FALSE)
              AS non_extreme_returns_screen_flag,
            COALESCE(bond_crsp_link_available_flag, FALSE)
              AND NOT COALESCE(unresolved_bond_crsp_multiple_flag, FALSE)
              AND COALESCE(ccm_link_available_flag, FALSE)
              AND NOT COALESCE(unresolved_ccm_multiple_flag, FALSE)
              AS clean_link_singleton_screen_flag,
            share_code IN (10, 11) AS common_stock_screen_flag,
            exchange_code IN (1, 2, 3) AS major_exchange_screen_flag,
            COALESCE(crsp_sic, annual_sic, ccm_sic) IS NOT NULL
              AND NOT (COALESCE(crsp_sic, annual_sic, ccm_sic) BETWEEN 6000 AND 6999)
              AS nonfinancial_screen_flag,
            {indfmt_expr} = 'INDL' AS industrial_only_screen_flag,
            annual_total_assets > 0
              AND market_equity_millions_candidate > 0
              AND annual_book_equity_candidate > 0
              AND annual_default_boundary_candidate > 0
              AND daily_equity_volatility_252d_annualized_candidate > 0
              AS positive_accounting_core_screen_flag,
            remaining_maturity_years >= 1 AS maturity_ge_1y_flag,
            remaining_maturity_years >= 2 AS maturity_ge_2y_flag,
            remaining_maturity_years <= 30 AS maturity_le_30y_flag,
            remaining_maturity_years BETWEEN 1 AND 30 AS maturity_1_30y_flag,
            UPPER(TRIM(COALESCE(begin_cpn_type_cd, ''))) LIKE 'FX%'
              AND UPPER(TRIM(COALESCE(end_cpn_type_cd, ''))) LIKE 'FX%'
              AS fixed_coupon_screen_flag,
            TRY_CAST(begin_cpn_rt AS DOUBLE) > 0
              AND TRY_CAST(end_cpn_rt AS DOUBLE) > 0
              AS nonzero_coupon_screen_flag,
            NOT (
                UPPER(TRIM(COALESCE(begin_cpn_type_cd, ''))) LIKE '%FL%'
             OR UPPER(TRIM(COALESCE(end_cpn_type_cd, ''))) LIKE '%FL%'
             OR UPPER(TRIM(COALESCE(begin_cpn_type_cd, ''))) LIKE '%VAR%'
             OR UPPER(TRIM(COALESCE(end_cpn_type_cd, ''))) LIKE '%VAR%'
             OR UPPER(TRIM(COALESCE(begin_cpn_type_cd, ''))) LIKE '%FRN%'
             OR UPPER(TRIM(COALESCE(end_cpn_type_cd, ''))) LIKE '%FRN%'
            ) AS exclude_floating_variable_coupon_flag,
            ({security_like_expr}) AS callable_putable_convertible_like_flag
        FROM read_parquet({parquet_list(parquet_paths)}, union_by_name=true)
        WHERE policy_variant = {qstr(POLICY_VARIANT)}
          AND year_month BETWEEN {qstr(TARGET_START)} AND {qstr(TARGET_END)}
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE sample_history AS
        SELECT
            *,
            COUNT(*) OVER (PARTITION BY cusip_id, bond_sym_id) AS bond_history_months,
            COUNT(*) OVER (PARTITION BY issuer_key) AS issuer_history_months,
            COUNT(*) OVER (PARTITION BY gvkey) AS gvkey_history_months
        FROM sample_raw
        """
    )
    if amount_column:
        amount_order = "amount_outstanding_for_screen DESC NULLS LAST, cusip_id, bond_sym_id"
    else:
        amount_order = "cusip_id, bond_sym_id"
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE sample_base AS
        WITH ranked AS (
            SELECT
                *,
                row_number() OVER (
                    PARTITION BY issuer_key, year_month
                    ORDER BY remaining_maturity_years DESC NULLS LAST, cusip_id, bond_sym_id
                ) AS rn_one_bond_longest_maturity,
                row_number() OVER (
                    PARTITION BY issuer_key, year_month
                    ORDER BY bond_history_months DESC NULLS LAST, cusip_id, bond_sym_id
                ) AS rn_one_bond_most_observed,
                row_number() OVER (
                    PARTITION BY issuer_key, year_month
                    ORDER BY cusip_id, bond_sym_id
                ) AS rn_one_bond_deterministic,
                row_number() OVER (
                    PARTITION BY issuer_key, year_month
                    ORDER BY {amount_order}
                ) AS rn_one_bond_largest_amount
            FROM sample_history
        )
        SELECT
            *,
            {str(bool(amount_column)).upper()} AND rn_one_bond_largest_amount = 1 AS one_bond_largest_amount_flag,
            rn_one_bond_longest_maturity = 1 AS one_bond_longest_maturity_flag,
            rn_one_bond_most_observed = 1 AS one_bond_most_observed_flag,
            rn_one_bond_deterministic = 1 AS one_bond_deterministic_flag
        FROM ranked
        """
    )
    return {
        "amount_available": amount_column is not None,
        "indfmt_available": indfmt_column is not None,
        "security_flags_available": bool(callable_columns),
        "share_code_available": "share_code" in columns,
        "exchange_code_available": "exchange_code" in columns,
        "sic_available": any(column in columns for column in ["crsp_sic", "annual_sic", "ccm_sic"]),
        "coupon_fields_available": {"begin_cpn_type_cd", "end_cpn_type_cd", "begin_cpn_rt", "end_cpn_rt"}.issubset(columns),
    }


def build_variants(availability: dict[str, bool]) -> list[Variant]:
    fixed_coupon_note = (
        "Coupon type/rate fields are available; fixed is audited as begin/end coupon type starting FX and nonzero as begin/end coupon rate > 0."
        if availability["coupon_fields_available"]
        else "Coupon type/rate fields unavailable; screen cannot be audited."
    )
    security_note = (
        "Callable/putable/convertible-like fields detected and audited."
        if availability["security_flags_available"]
        else "Callable/putable/convertible-like flags were not detected in the candidate layer."
    )
    indfmt_note = (
        "Compustat indfmt retained in candidate layer."
        if availability["indfmt_available"]
        else "Compustat indfmt is not retained in the candidate layer; industrial_only is reported as unavailable."
    )
    amount_note = (
        "Amount outstanding field detected; largest-amount representative audited."
        if availability["amount_available"]
        else "Amount outstanding field was not detected; largest-amount representative rule is unavailable."
    )
    return [
        Variant("baseline_all", "TRUE", "All validated target-period preliminary-characteristics rows."),
        Variant("non_extreme_returns", "non_extreme_returns_screen_flag", "Total, simple RF1M excess, and Treasury-matched excess returns are non-extreme."),
        Variant("known_grade", "known_grade_screen_flag", "Begin and end grade present and not unknown-style values."),
        Variant("no_144a", "no_144a_screen_flag", "Begin and end 144A indicators are not Y."),
        Variant("clean_link_singleton", "clean_link_singleton_screen_flag", "Bond CRSP and CCM/GVKEY links available with no unresolved multiple-link flags."),
        Variant("all_original_preliminary_characteristics", "all_preliminary_characteristics_available_flag", "Original preliminary-characteristics availability flag."),
        Variant("all_extended_preliminary_characteristics", "all_extended_preliminary_characteristics_available_flag", "Extended characteristics including daily equity, beta, VIX beta, and annual naive DTD."),
        Variant("all_extended_preliminary_quarterly_dtd", "all_extended_preliminary_characteristics_quarterly_dtd_available_flag", "Extended characteristics with quarterly naive DTD robustness."),
        Variant("common_stock_crsp", "common_stock_screen_flag", "CRSP share code in 10/11 common-stock style values."),
        Variant("major_exchange", "major_exchange_screen_flag", "CRSP exchange code in NYSE/AMEX/NASDAQ style values 1/2/3."),
        Variant("include_financials_reference", "TRUE", "Reference count before excluding SIC 6000-6999."),
        Variant("nonfinancial", "nonfinancial_screen_flag", "SIC available and outside 6000-6999."),
        Variant("industrial_only", "industrial_only_screen_flag", indfmt_note, availability["indfmt_available"]),
        Variant("positive_accounting_core", "positive_accounting_core_screen_flag", "Positive assets, market equity, book equity, debt boundary, and sigma_E."),
        Variant("maturity_ge_1y", "maturity_ge_1y_flag", "Remaining maturity at least 1 year."),
        Variant("maturity_ge_2y", "maturity_ge_2y_flag", "Remaining maturity at least 2 years."),
        Variant("maturity_le_30y", "maturity_le_30y_flag", "Remaining maturity no more than 30 years."),
        Variant("maturity_1_30y", "maturity_1_30y_flag", "Remaining maturity between 1 and 30 years."),
        Variant("fixed_coupon_only", "fixed_coupon_screen_flag", fixed_coupon_note, availability["coupon_fields_available"]),
        Variant("nonzero_coupon_only", "nonzero_coupon_screen_flag", fixed_coupon_note, availability["coupon_fields_available"]),
        Variant("exclude_floating_variable_coupon", "exclude_floating_variable_coupon_flag", fixed_coupon_note, availability["coupon_fields_available"]),
        Variant(
            "exclude_convertible_putable_callable_like",
            "NOT callable_putable_convertible_like_flag",
            security_note,
            availability["security_flags_available"],
        ),
        Variant("minimum_bond_history_12m", "bond_history_months >= 12", "Bond has at least 12 observed target-period months."),
        Variant("minimum_bond_history_24m", "bond_history_months >= 24", "Bond has at least 24 observed target-period months."),
        Variant("minimum_bond_history_36m", "bond_history_months >= 36", "Bond has at least 36 observed target-period months."),
        Variant("minimum_bond_history_60m", "bond_history_months >= 60", "Bond has at least 60 observed target-period months."),
        Variant("minimum_gvkey_history_12m", "gvkey_history_months >= 12", "Issuer/GVKEY has at least 12 observed target-period rows."),
        Variant("minimum_gvkey_history_24m", "gvkey_history_months >= 24", "Issuer/GVKEY has at least 24 observed target-period rows."),
        Variant("minimum_gvkey_history_36m", "gvkey_history_months >= 36", "Issuer/GVKEY has at least 36 observed target-period rows."),
        Variant("one_bond_per_issuer_month_largest_amount", "one_bond_largest_amount_flag", amount_note, availability["amount_available"]),
        Variant("one_bond_per_issuer_month_longest_maturity", "one_bond_longest_maturity_flag", "One representative bond per issuer-month, choosing longest remaining maturity."),
        Variant("one_bond_per_issuer_month_most_observed", "one_bond_most_observed_flag", "One representative bond per issuer-month, choosing bond with most observed months."),
        Variant("one_bond_per_issuer_month_deterministic", "one_bond_deterministic_flag", "One representative bond per issuer-month, deterministic CUSIP/bond symbol fallback."),
        Variant("complete_all_extended_plus_common_stock", "all_extended_preliminary_characteristics_available_flag AND common_stock_screen_flag", "All extended characteristics plus common stock."),
        Variant("complete_plus_common_stock_nonfinancial", "all_extended_preliminary_characteristics_available_flag AND common_stock_screen_flag AND nonfinancial_screen_flag", "All extended plus common stock and nonfinancial."),
        Variant("complete_plus_common_stock_nonfinancial_major_exchange", "all_extended_preliminary_characteristics_available_flag AND common_stock_screen_flag AND nonfinancial_screen_flag AND major_exchange_screen_flag", "All extended plus common stock, nonfinancial, and major exchange."),
        Variant("complete_plus_common_stock_nonfinancial_exchange_maturity_1_30", "all_extended_preliminary_characteristics_available_flag AND common_stock_screen_flag AND nonfinancial_screen_flag AND major_exchange_screen_flag AND maturity_1_30y_flag", "Adds maturity 1-30 years."),
        Variant("complete_plus_fixed_nonzero_coupon", "all_extended_preliminary_characteristics_available_flag AND common_stock_screen_flag AND nonfinancial_screen_flag AND major_exchange_screen_flag AND maturity_1_30y_flag AND fixed_coupon_screen_flag AND nonzero_coupon_screen_flag", fixed_coupon_note, availability["coupon_fields_available"]),
        Variant("complete_plus_min_history_12m", "all_extended_preliminary_characteristics_available_flag AND common_stock_screen_flag AND nonfinancial_screen_flag AND major_exchange_screen_flag AND maturity_1_30y_flag AND fixed_coupon_screen_flag AND nonzero_coupon_screen_flag AND bond_history_months >= 12", "Complete variant plus fixed/nonzero coupon and 12-month bond history.", availability["coupon_fields_available"]),
        Variant("complete_plus_min_history_24m", "all_extended_preliminary_characteristics_available_flag AND common_stock_screen_flag AND nonfinancial_screen_flag AND major_exchange_screen_flag AND maturity_1_30y_flag AND fixed_coupon_screen_flag AND nonzero_coupon_screen_flag AND bond_history_months >= 24", "Complete variant plus fixed/nonzero coupon and 24-month bond history.", availability["coupon_fields_available"]),
        Variant("complete_plus_min_history_36m", "all_extended_preliminary_characteristics_available_flag AND common_stock_screen_flag AND nonfinancial_screen_flag AND major_exchange_screen_flag AND maturity_1_30y_flag AND fixed_coupon_screen_flag AND nonzero_coupon_screen_flag AND bond_history_months >= 36", "Complete variant plus fixed/nonzero coupon and 36-month bond history.", availability["coupon_fields_available"]),
        Variant("complete_plus_min_history_60m", "all_extended_preliminary_characteristics_available_flag AND common_stock_screen_flag AND nonfinancial_screen_flag AND major_exchange_screen_flag AND maturity_1_30y_flag AND fixed_coupon_screen_flag AND nonzero_coupon_screen_flag AND bond_history_months >= 60", "Complete variant plus fixed/nonzero coupon and 60-month bond history.", availability["coupon_fields_available"]),
        Variant("complete_min12_one_bond_longest_maturity", "all_extended_preliminary_characteristics_available_flag AND common_stock_screen_flag AND nonfinancial_screen_flag AND major_exchange_screen_flag AND maturity_1_30y_flag AND fixed_coupon_screen_flag AND nonzero_coupon_screen_flag AND bond_history_months >= 12 AND one_bond_longest_maturity_flag", "Complete 12-month-history variant plus one bond per issuer-month by longest maturity.", availability["coupon_fields_available"]),
        Variant("complete_min12_one_bond_most_observed", "all_extended_preliminary_characteristics_available_flag AND common_stock_screen_flag AND nonfinancial_screen_flag AND major_exchange_screen_flag AND maturity_1_30y_flag AND fixed_coupon_screen_flag AND nonzero_coupon_screen_flag AND bond_history_months >= 12 AND one_bond_most_observed_flag", "Complete 12-month-history variant plus one bond per issuer-month by most observed bond.", availability["coupon_fields_available"]),
        Variant("complete_min12_one_bond_deterministic", "all_extended_preliminary_characteristics_available_flag AND common_stock_screen_flag AND nonfinancial_screen_flag AND major_exchange_screen_flag AND maturity_1_30y_flag AND fixed_coupon_screen_flag AND nonzero_coupon_screen_flag AND bond_history_months >= 12 AND one_bond_deterministic_flag", "Complete 12-month-history variant plus one bond per issuer-month by deterministic fallback.", availability["coupon_fields_available"]),
    ]


def variant_counts_sql(variants: list[Variant]) -> str:
    parts = []
    for variant in variants:
        parts.append(
            f"""
            SELECT
                {qstr(variant.sample_variant)} AS sample_variant,
                COUNT(*) AS n_rows,
                COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
                COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id,
                COUNT(DISTINCT cusip_bond_sym_pair) AS n_unique_cusip_bond_sym_pairs,
                COUNT(DISTINCT cusip6) AS n_unique_cusip6,
                COUNT(DISTINCT permno) AS n_unique_permno,
                COUNT(DISTINCT permco) AS n_unique_permco,
                COUNT(DISTINCT gvkey) AS n_unique_gvkey,
                COUNT(*) - {PAPER_ROWS} AS row_difference_vs_144933,
                CAST(COUNT(*) AS DOUBLE) / {PAPER_ROWS} AS row_ratio_vs_144933,
                COUNT(DISTINCT cusip_id) - {PAPER_BONDS} AS bond_difference_cusip_id_vs_4380,
                COUNT(DISTINCT bond_sym_id) - {PAPER_BONDS} AS bond_difference_bond_sym_id_vs_4380,
                COUNT(DISTINCT cusip_bond_sym_pair) - {PAPER_BONDS} AS bond_difference_cusip_bond_sym_pairs_vs_4380,
                COUNT(DISTINCT cusip6) - {PAPER_BONDS} AS bond_difference_cusip6_vs_4380,
                COUNT(DISTINCT permno) - {PAPER_BONDS} AS bond_difference_permno_vs_4380,
                COUNT(DISTINCT permco) - {PAPER_BONDS} AS bond_difference_permco_vs_4380,
                COUNT(DISTINCT gvkey) - {PAPER_BONDS} AS bond_difference_gvkey_vs_4380,
                {str(variant.eligible_for_closest_rank).upper()} AS eligible_for_closest_rank,
                {qstr(variant.notes)} AS notes
            FROM sample_base
            WHERE {variant.condition}
            """
        )
    return "\nUNION ALL\n".join(parts)


def create_variant_counts(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    variants: list[Variant],
) -> None:
    con.execute(f"CREATE OR REPLACE TEMP TABLE variant_counts AS {variant_counts_sql(variants)}")
    write_query_report(
        con,
        output_dir / "sample_definition_variant_counts.csv",
        "SELECT * FROM variant_counts ORDER BY sample_variant",
    )


def build_waterfall_steps(availability: dict[str, bool]) -> list[WaterfallStep]:
    fixed_condition = "fixed_coupon_screen_flag AND nonzero_coupon_screen_flag"
    fixed_note = (
        "Applied fixed/nonzero coupon audit screen."
        if availability["coupon_fields_available"]
        else "Skipped fixed/nonzero coupon screen because coupon fields are unavailable."
    )
    path1_conditions = [
        ("baseline", "TRUE", "All validated rows."),
        ("non-extreme returns", "non_extreme_returns_screen_flag", "Non-extreme total/simple/Treasury returns."),
        ("known grade", "known_grade_screen_flag", "Known begin/end grade."),
        ("clean link singleton", "clean_link_singleton_screen_flag", "No unresolved Bond CRSP or CCM multiple links."),
        ("all extended preliminary characteristics", "all_extended_preliminary_characteristics_available_flag", "Daily, beta, VIX beta, annual DTD, and original preliminary fields available."),
        ("positive accounting core", "positive_accounting_core_screen_flag", "Positive assets, market equity, book equity, debt, and sigma_E."),
        ("common stock", "common_stock_screen_flag", "CRSP share code 10/11."),
        ("major exchange", "major_exchange_screen_flag", "Exchange code 1/2/3."),
        ("maturity 1-30", "maturity_1_30y_flag", "Remaining maturity between 1 and 30 years."),
        ("nonfinancial", "nonfinancial_screen_flag", "Exclude SIC 6000-6999."),
        ("fixed/nonzero coupon if available", fixed_condition if availability["coupon_fields_available"] else "TRUE", fixed_note),
        ("minimum bond history 12m", "bond_history_months >= 12", "At least 12 observed months for bond."),
        ("minimum bond history 24m", "bond_history_months >= 24", "At least 24 observed months for bond."),
        ("minimum bond history 36m", "bond_history_months >= 36", "At least 36 observed months for bond."),
        ("minimum bond history 60m", "bond_history_months >= 60", "At least 60 observed months for bond."),
        ("one bond per issuer-month longest maturity", "one_bond_longest_maturity_flag", "Representative bond by longest maturity."),
        ("one bond per issuer-month most observed", "one_bond_most_observed_flag", "Representative bond by most observed bond."),
        ("one bond per issuer-month deterministic", "one_bond_deterministic_flag", "Representative bond by deterministic fallback."),
    ]
    path2_conditions = [
        step for step in path1_conditions if step[0] != "nonfinancial"
    ]
    path3_conditions = [
        ("baseline", "TRUE", "All validated rows."),
        ("all extended preliminary characteristics", "all_extended_preliminary_characteristics_available_flag", "Extended characteristics available."),
        ("maturity 1-30", "maturity_1_30y_flag", "Remaining maturity between 1 and 30 years."),
        ("minimum bond history 12m", "bond_history_months >= 12", "At least 12 observed months for bond."),
        ("one bond per issuer-month longest maturity", "one_bond_longest_maturity_flag", "Representative bond by longest maturity."),
        ("one bond per issuer-month most observed", "one_bond_most_observed_flag", "Representative bond by most observed bond."),
        ("one bond per issuer-month deterministic", "one_bond_deterministic_flag", "Representative bond by deterministic fallback."),
    ]
    steps: list[WaterfallStep] = []
    for path_name, conditions in [
        ("conservative_characteristic_path", path1_conditions),
        ("include_financials_path", path2_conditions),
        ("issuer_month_representative_path", path3_conditions),
    ]:
        cumulative = "TRUE"
        for step_number, (label, condition, note) in enumerate(conditions, start=1):
            cumulative = f"({cumulative}) AND ({condition})"
            steps.append(WaterfallStep(path_name, step_number, label, cumulative, note))
    return steps


def create_waterfall(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    steps: list[WaterfallStep],
) -> None:
    parts = []
    for step in steps:
        parts.append(
            f"""
            SELECT
                {qstr(step.path_name)} AS path_name,
                {step.step_number} AS step_number,
                {qstr(step.sample_step)} AS sample_step,
                COUNT(*) AS n_rows,
                COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
                COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id,
                COUNT(DISTINCT cusip_bond_sym_pair) AS n_unique_cusip_bond_sym_pairs,
                COUNT(DISTINCT cusip6) AS n_unique_cusip6,
                COUNT(DISTINCT permno) AS n_unique_permno,
                COUNT(DISTINCT permco) AS n_unique_permco,
                COUNT(DISTINCT gvkey) AS n_unique_gvkey,
                COUNT(*) - {PAPER_ROWS} AS row_difference_vs_paper_anchor,
                COUNT(DISTINCT cusip_id) - {PAPER_BONDS} AS bond_difference_cusip_id_vs_paper_anchor,
                COUNT(DISTINCT cusip_bond_sym_pair) - {PAPER_BONDS} AS bond_difference_cusip_bond_sym_pair_vs_paper_anchor,
                {qstr(step.notes)} AS notes
            FROM sample_base
            WHERE {step.condition}
            """
        )
    write_query_report(
        con,
        output_dir / "sample_definition_waterfall.csv",
        "\nUNION ALL\n".join(parts) + "\nORDER BY path_name, step_number",
    )


def create_closest_variants(con: duckdb.DuckDBPyConnection, output_dir: Path) -> list[dict[str, Any]]:
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE closest_variants AS
        SELECT
            sample_variant,
            'cusip_id' AS bond_identifier_definition,
            n_rows,
            n_unique_cusip_id AS n_unique_bonds,
            row_difference_vs_144933,
            bond_difference_cusip_id_vs_4380 AS bond_difference_vs_4380,
            abs(row_difference_vs_144933) AS absolute_row_difference,
            abs(bond_difference_cusip_id_vs_4380) AS absolute_bond_difference,
            abs(row_difference_vs_144933)::DOUBLE / {PAPER_ROWS}
              + abs(bond_difference_cusip_id_vs_4380)::DOUBLE / {PAPER_BONDS}
              AS combined_normalized_distance,
            notes
        FROM variant_counts
        WHERE eligible_for_closest_rank AND n_rows > 0
        UNION ALL
        SELECT
            sample_variant,
            'cusip_id+bond_sym_id' AS bond_identifier_definition,
            n_rows,
            n_unique_cusip_bond_sym_pairs AS n_unique_bonds,
            row_difference_vs_144933,
            bond_difference_cusip_bond_sym_pairs_vs_4380 AS bond_difference_vs_4380,
            abs(row_difference_vs_144933) AS absolute_row_difference,
            abs(bond_difference_cusip_bond_sym_pairs_vs_4380) AS absolute_bond_difference,
            abs(row_difference_vs_144933)::DOUBLE / {PAPER_ROWS}
              + abs(bond_difference_cusip_bond_sym_pairs_vs_4380)::DOUBLE / {PAPER_BONDS}
              AS combined_normalized_distance,
            notes
        FROM variant_counts
        WHERE eligible_for_closest_rank AND n_rows > 0
        """
    )
    write_query_report(
        con,
        output_dir / "sample_definition_closest_variants.csv",
        """
        SELECT *
        FROM closest_variants
        ORDER BY combined_normalized_distance, absolute_row_difference, absolute_bond_difference
        """,
    )
    result = con.execute(
        """
        SELECT *
        FROM closest_variants
        ORDER BY combined_normalized_distance, absolute_row_difference, absolute_bond_difference
        LIMIT 10
        """
    )
    columns = [item[0] for item in result.description]
    return [dict(zip(columns, row)) for row in result.fetchall()]


def create_by_year(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    variants: list[Variant],
    closest_rows: list[dict[str, Any]],
) -> None:
    key_names = {
        "baseline_all",
        "all_extended_preliminary_characteristics",
        "all_extended_preliminary_quarterly_dtd",
    }
    key_names.update(str(row["sample_variant"]) for row in closest_rows[:5])
    selected = [variant for variant in variants if variant.sample_variant in key_names]
    parts = []
    for variant in selected:
        parts.append(
            f"""
            SELECT
                calendar_year AS year,
                {qstr(variant.sample_variant)} AS sample_variant,
                COUNT(*) AS n_rows,
                COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
                COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id,
                COUNT(DISTINCT gvkey) AS n_unique_gvkey,
                median(total_return_candidate) AS median_total_return,
                median(simple_rf1m_excess_return_candidate) AS median_simple_rf1m_excess_return,
                median(treasury_tenor_matched_excess_return_candidate) AS median_treasury_matched_excess_return,
                median(annual_naive_dtd_candidate) AS median_annual_naive_dtd,
                median(market_beta_252d_candidate) AS median_market_beta,
                median(vix_beta_252d_candidate) AS median_vix_beta
            FROM sample_base
            WHERE {variant.condition}
            GROUP BY calendar_year
            """
        )
    write_query_report(
        con,
        output_dir / "sample_definition_by_year.csv",
        "\nUNION ALL\n".join(parts) + "\nORDER BY sample_variant, year",
    )


def create_identifier_comparison(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    variants: list[Variant],
    closest_rows: list[dict[str, Any]],
) -> None:
    key_names = {
        "baseline_all",
        "all_extended_preliminary_characteristics",
        "all_extended_preliminary_quarterly_dtd",
    }
    key_names.update(str(row["sample_variant"]) for row in closest_rows[:5])
    selected = [variant for variant in variants if variant.sample_variant in key_names]
    identifiers = [
        ("cusip_id", "cusip_id"),
        ("bond_sym_id", "bond_sym_id"),
        ("cusip_id+bond_sym_id", "cusip_bond_sym_pair"),
        ("CUSIP6 issuer", "cusip6"),
        ("PERMNO", "CAST(permno AS VARCHAR)"),
        ("PERMCO", "CAST(permco AS VARCHAR)"),
        ("GVKEY", "CAST(gvkey AS VARCHAR)"),
    ]
    parts = []
    for variant in selected:
        for label, expression in identifiers:
            parts.append(
                f"""
                SELECT
                    {qstr(variant.sample_variant)} AS sample_variant,
                    {qstr(label)} AS identifier_type,
                    COUNT(*) AS n_unique,
                    median(rows_per_identifier) AS median_rows_per_identifier,
                    quantile_cont(rows_per_identifier, 0.95) AS p95_rows_per_identifier,
                    MAX(rows_per_identifier) AS max_rows_per_identifier,
                    COUNT(*) - {PAPER_BONDS} AS comparison_to_paper_4380_bonds
                FROM (
                    SELECT {expression} AS identifier_value, COUNT(*) AS rows_per_identifier
                    FROM sample_base
                    WHERE {variant.condition}
                      AND {expression} IS NOT NULL
                    GROUP BY {expression}
                ) per_identifier
                """
            )
    write_query_report(
        con,
        output_dir / "sample_definition_identifier_comparison.csv",
        "\nUNION ALL\n".join(parts) + "\nORDER BY sample_variant, identifier_type",
    )


def create_missingness_drivers(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    drivers = [
        ("missing_grade", "NOT known_grade_screen_flag"),
        ("missing_link", "NOT COALESCE(bond_crsp_link_available_flag, FALSE) OR NOT COALESCE(ccm_link_available_flag, FALSE)"),
        ("missing_compustat_annual", "NOT COALESCE(annual_compustat_available_flag, FALSE)"),
        ("missing_compustat_quarterly", "NOT COALESCE(quarterly_compustat_available_flag, FALSE)"),
        ("missing_daily_market_equity", "NOT COALESCE(daily_market_equity_available_flag, FALSE)"),
        ("missing_beta_or_vix_beta", "NOT COALESCE(market_beta_252d_available_flag, FALSE) OR NOT COALESCE(vix_beta_252d_available_flag, FALSE)"),
        ("missing_dtd", "NOT COALESCE(annual_naive_dtd_available_flag, FALSE)"),
        ("missing_or_invalid_debt", "COALESCE(missing_or_nonpositive_annual_debt_proxy_flag, FALSE)"),
        ("missing_or_invalid_book_equity", "annual_book_equity_candidate IS NULL OR annual_book_equity_candidate <= 0"),
        ("missing_maturity", "remaining_maturity_years IS NULL"),
        ("missing_or_invalid_coupon", "NOT fixed_coupon_screen_flag OR NOT nonzero_coupon_screen_flag"),
        ("missing_history_12m", "bond_history_months < 12"),
        ("missing_history_24m", "bond_history_months < 24"),
        ("missing_history_36m", "bond_history_months < 36"),
        ("missing_history_60m", "bond_history_months < 60"),
    ]
    parts = []
    for driver, condition in drivers:
        parts.append(
            f"""
            SELECT
                {qstr(driver)} AS missingness_driver,
                'baseline_all' AS scope,
                SUM(CASE WHEN {condition} THEN 1 ELSE 0 END) AS n_rows,
                COUNT(DISTINCT CASE WHEN {condition} THEN cusip_id ELSE NULL END) AS n_unique_cusip_id,
                COUNT(DISTINCT CASE WHEN {condition} THEN bond_sym_id ELSE NULL END) AS n_unique_bond_sym_id,
                COUNT(DISTINCT CASE WHEN {condition} THEN gvkey ELSE NULL END) AS n_unique_gvkey,
                CAST(SUM(CASE WHEN {condition} THEN 1 ELSE 0 END) AS DOUBLE) / COUNT(*) AS share_of_scope
            FROM sample_base
            UNION ALL
            SELECT
                {qstr(driver)} AS missingness_driver,
                'not_all_extended_preliminary' AS scope,
                SUM(CASE WHEN {condition} THEN 1 ELSE 0 END) AS n_rows,
                COUNT(DISTINCT CASE WHEN {condition} THEN cusip_id ELSE NULL END) AS n_unique_cusip_id,
                COUNT(DISTINCT CASE WHEN {condition} THEN bond_sym_id ELSE NULL END) AS n_unique_bond_sym_id,
                COUNT(DISTINCT CASE WHEN {condition} THEN gvkey ELSE NULL END) AS n_unique_gvkey,
                CAST(SUM(CASE WHEN {condition} THEN 1 ELSE 0 END) AS DOUBLE)
                    / NULLIF(COUNT(*), 0) AS share_of_scope
            FROM sample_base
            WHERE NOT COALESCE(all_extended_preliminary_characteristics_available_flag, FALSE)
            """
        )
    write_query_report(
        con,
        output_dir / "sample_definition_missingness_drivers.csv",
        "\nUNION ALL\n".join(parts) + "\nORDER BY scope, n_rows DESC, missingness_driver",
    )


def create_outlier_sample(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    write_query_report(
        con,
        output_dir / "sample_definition_outlier_sample.csv",
        """
        SELECT
            cusip_id,
            bond_sym_id,
            cusip6,
            permno,
            permco,
            gvkey,
            year_month,
            total_return_candidate,
            simple_rf1m_excess_return_candidate,
            treasury_tenor_matched_excess_return_candidate,
            remaining_maturity_years,
            begin_grade,
            end_grade,
            begin_ind_144a,
            end_ind_144a,
            share_code,
            exchange_code,
            sic_for_screen,
            annual_book_to_market_candidate,
            annual_leverage_candidate,
            annual_debt_to_ebitda_candidate,
            annual_profitability_candidate,
            daily_equity_volatility_252d_candidate,
            market_beta_252d_candidate,
            vix_beta_252d_candidate,
            annual_naive_dtd_candidate,
            quarterly_naive_dtd_candidate,
            annual_default_boundary_candidate,
            quarterly_default_boundary_candidate,
            all_extended_preliminary_characteristics_available_flag,
            unresolved_bond_crsp_multiple_flag,
            unresolved_ccm_multiple_flag,
            annual_duplicate_candidate_flag,
            quarterly_duplicate_candidate_flag,
            concat_ws(
                '; ',
                CASE WHEN NOT COALESCE(all_extended_preliminary_characteristics_available_flag, FALSE) THEN 'excluded_by_missing_characteristic' ELSE NULL END,
                CASE WHEN NOT clean_link_singleton_screen_flag THEN 'excluded_by_link_issue' ELSE NULL END,
                CASE WHEN missing_or_nonpositive_market_equity_flag THEN 'excluded_by_nonpositive_market_equity' ELSE NULL END,
                CASE WHEN missing_or_nonpositive_annual_debt_proxy_flag THEN 'excluded_by_nonpositive_annual_debt_proxy' ELSE NULL END,
                CASE WHEN missing_or_nonpositive_sigma_e_flag THEN 'excluded_by_nonpositive_sigma_e' ELSE NULL END,
                CASE WHEN NOT maturity_1_30y_flag THEN 'excluded_by_maturity_1_30_screen' ELSE NULL END,
                CASE WHEN NOT one_bond_deterministic_flag THEN 'excluded_by_one_bond_per_issuer_month_rule' ELSE NULL END,
                CASE WHEN total_return_extreme_flag OR simple_rf1m_excess_return_extreme_flag OR treasury_tenor_matched_excess_return_extreme_flag THEN 'extreme_return' ELSE NULL END,
                CASE WHEN annual_book_equity_candidate <= 0 THEN 'negative_or_zero_book_equity' ELSE NULL END,
                CASE WHEN annual_leverage_candidate > 1 THEN 'high_leverage' ELSE NULL END
            ) AS exclusion_reasons
        FROM sample_base
        WHERE NOT COALESCE(all_extended_preliminary_characteristics_available_flag, FALSE)
           OR NOT clean_link_singleton_screen_flag
           OR missing_or_nonpositive_market_equity_flag
           OR missing_or_nonpositive_annual_debt_proxy_flag
           OR missing_or_nonpositive_sigma_e_flag
           OR NOT maturity_1_30y_flag
           OR NOT one_bond_deterministic_flag
           OR total_return_extreme_flag
           OR simple_rf1m_excess_return_extreme_flag
           OR treasury_tenor_matched_excess_return_extreme_flag
           OR annual_book_equity_candidate <= 0
           OR annual_leverage_candidate > 1
        ORDER BY year_month, cusip_id, bond_sym_id
        LIMIT 1000
        """,
    )


def create_memo(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    availability: dict[str, bool],
    closest_rows: list[dict[str, Any]],
) -> None:
    baseline = fetch_one(
        con,
        "SELECT * FROM variant_counts WHERE sample_variant = 'baseline_all'",
    )
    all_extended = fetch_one(
        con,
        "SELECT * FROM variant_counts WHERE sample_variant = 'all_extended_preliminary_characteristics'",
    )
    closest = closest_rows[0] if closest_rows else {}
    top_drivers = con.execute(
        f"""
        SELECT missingness_driver, n_rows
        FROM read_csv_auto({qstr(output_dir / "sample_definition_missingness_drivers.csv")})
        WHERE scope = 'baseline_all'
        ORDER BY n_rows DESC
        LIMIT 8
        """
    ).fetchall()
    driver_lines = "\n".join(f"- {name}: {count:,}" for name, count in top_drivers)
    unavailable = []
    if not availability["amount_available"]:
        unavailable.append("amount outstanding, so largest-amount issuer-month representative selection cannot be audited directly")
    if not availability["indfmt_available"]:
        unavailable.append("Compustat indfmt in the final candidate output, so industrial-only must be proxied or rejoined later")
    if not availability["security_flags_available"]:
        unavailable.append("callable/putable/convertible-like security flags")
    unavailable_text = "\n".join(f"- {item}" for item in unavailable) if unavailable else "- No major requested optional fields were unavailable."
    memo = f"""# Preliminary Characteristics Sample-Definition Audit Memo

## Current Validated Layer

The validated target-period preliminary-characteristics candidate layer contains {to_int(baseline.get('n_rows')):,} rows, {to_int(baseline.get('n_unique_cusip_id')):,} unique CUSIPs, and {to_int(baseline.get('n_unique_bond_sym_id')):,} unique bond symbols for 2003-08 through 2020-09. The layer has passed validation and remains a candidate layer, not a final panel.

## Why The Sample Is Larger Than The Paper Anchor

The paper anchor is {PAPER_ROWS:,} rows and {PAPER_BONDS:,} unique bonds. Even after requiring all extended preliminary characteristics, the sample has {to_int(all_extended.get('n_rows')):,} rows and {to_int(all_extended.get('n_unique_cusip_id')):,} CUSIPs. This indicates that the remaining gap is mostly sample definition and representativeness, not return construction or preliminary characteristic availability.

## Largest Audited Missingness / Reduction Drivers

{driver_lines}

## Closest Audited Variant

The closest audited variant by combined normalized row and bond distance is `{closest.get('sample_variant', '')}` using `{closest.get('bond_identifier_definition', '')}` as the bond definition. It has {to_int(closest.get('n_rows')):,} rows and {to_int(closest.get('n_unique_bonds')):,} bonds, with row difference {to_int(closest.get('row_difference_vs_144933')):,} and bond difference {to_int(closest.get('bond_difference_vs_4380')):,}.

This should be treated as a diagnostic result only. The closest mechanical count is not automatically an economically defensible final sample.

## Field Availability And Ambiguity

{unavailable_text}

## One-Bond-Per-Issuer-Month

The audit includes representative issuer-month rules based on longest maturity, most observed bond, and deterministic CUSIP/bond-symbol fallback. These screens materially reduce row counts and may be necessary to move toward the paper row count, but they are substantive sample-definition choices and should not be finalized without a separate design approval.

## Additional Paper-Specific Inputs

The current layer has broad return, firm-linkage, daily-equity, beta, VIX-beta, and naive DTD candidates. The paper anchor may still require additional paper-specific screens or variables such as exact rating treatment, issue-level amount outstanding, spread/OAS/duration/DtS fields, or other characteristic availability screens.

## Recommended Next Coding Step

Use this audit to choose a small set of candidate final-sample definitions for an explicit final-panel design memo. The next script should still be audit-only unless a final sample policy is approved.

This audit did not create a final panel, apply final filters, drop production rows, construct scaled returns, cap/winsorize, modify return-candidate files, choose final DTD, or solve full iterative Merton.
"""
    write_text(output_dir / "sample_definition_design_memo.md", memo)


def create_reports(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    availability: dict[str, bool],
) -> dict[str, Any]:
    variants = build_variants(availability)
    create_variant_counts(con, output_dir, variants)
    steps = build_waterfall_steps(availability)
    create_waterfall(con, output_dir, steps)
    closest_rows = create_closest_variants(con, output_dir)
    create_by_year(con, output_dir, variants, closest_rows)
    create_identifier_comparison(con, output_dir, variants, closest_rows)
    create_missingness_drivers(con, output_dir)
    create_outlier_sample(con, output_dir)
    create_memo(con, output_dir, availability, closest_rows)
    baseline = fetch_one(con, "SELECT * FROM variant_counts WHERE sample_variant = 'baseline_all'")
    all_extended = fetch_one(
        con,
        "SELECT * FROM variant_counts WHERE sample_variant = 'all_extended_preliminary_characteristics'",
    )
    closest = closest_rows[0] if closest_rows else {}
    top_drivers = con.execute(
        f"""
        SELECT missingness_driver, n_rows
        FROM read_csv_auto({qstr(output_dir / "sample_definition_missingness_drivers.csv")})
        WHERE scope = 'baseline_all'
        ORDER BY n_rows DESC
        LIMIT 5
        """
    ).fetchall()
    summary = f"""Preliminary Characteristics Sample-Definition Audit Summary

Baseline:
- rows: {to_int(baseline.get('n_rows')):,}
- CUSIPs: {to_int(baseline.get('n_unique_cusip_id')):,}
- bond symbols: {to_int(baseline.get('n_unique_bond_sym_id')):,}

All extended preliminary characteristics:
- rows: {to_int(all_extended.get('n_rows')):,}
- CUSIPs: {to_int(all_extended.get('n_unique_cusip_id')):,}
- bond symbols: {to_int(all_extended.get('n_unique_bond_sym_id')):,}

Closest audited variant:
- variant: {closest.get('sample_variant', '')}
- bond definition: {closest.get('bond_identifier_definition', '')}
- rows: {to_int(closest.get('n_rows')):,}
- bonds: {to_int(closest.get('n_unique_bonds')):,}
- row difference vs {PAPER_ROWS:,}: {to_int(closest.get('row_difference_vs_144933')):,}
- bond difference vs {PAPER_BONDS:,}: {to_int(closest.get('bond_difference_vs_4380')):,}

Main reduction / missingness drivers:
{chr(10).join(f'- {name}: {count:,}' for name, count in top_drivers)}

Recommendation:
- Treat the closest-count variant as diagnostic, not final.
- Review the one-bond-per-issuer-month and history screens before approving any final panel construction.
- No final panel or final filters were created by this audit.
"""
    write_text(output_dir / "sample_definition_terminal_summary.txt", summary)
    return {
        "baseline": baseline,
        "all_extended": all_extended,
        "closest": closest,
        "top_drivers": top_drivers,
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    con = connect(args)
    parquet_paths = validate_inputs(args)
    first_columns = describe_columns(con, parquet_paths[0])
    availability = create_sample_base(con, parquet_paths, first_columns)
    summary = create_reports(con, args.output_dir, availability)

    baseline = summary["baseline"]
    all_extended = summary["all_extended"]
    closest = summary["closest"]
    print("Preliminary-characteristics sample-definition audit complete.")
    print(
        f"Baseline rows/CUSIPs: {to_int(baseline.get('n_rows')):,} / "
        f"{to_int(baseline.get('n_unique_cusip_id')):,}"
    )
    print(
        f"All extended rows/CUSIPs: {to_int(all_extended.get('n_rows')):,} / "
        f"{to_int(all_extended.get('n_unique_cusip_id')):,}"
    )
    print(
        "Closest audited variant: "
        f"{closest.get('sample_variant', '')} "
        f"({closest.get('bond_identifier_definition', '')}) "
        f"rows/bonds {to_int(closest.get('n_rows')):,} / {to_int(closest.get('n_unique_bonds')):,}"
    )
    print("Main filters / missingness drivers:")
    for name, count in summary["top_drivers"]:
        print(f"- {name}: {count:,}")
    print("Recommendation: use this audit for a final-sample design memo; no final panel was created.")
    print(f"Output folder: {args.output_dir}")


if __name__ == "__main__":
    main()
