#!/usr/bin/env python3
"""Audit bracketing sample definitions around the paper anchor.

This read-only audit refines preliminary-characteristics sample-definition
counts by testing intermediate characteristic requirements and stable
representative-bond rules. It does not create a final panel, drop production
rows, construct scaled returns, cap/winsorize, apply final filters, modify
return candidate files, choose final DTD, or solve full iterative Merton.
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
class Choice:
    name: str
    condition: str
    notes: str = ""
    issuer_definition: str = ""
    rule: str = ""


@dataclass(frozen=True)
class VariantSpec:
    sample_variant: str
    base_sample_choice: str
    characteristic_choice: str
    maturity_choice: str
    history_choice: str
    issuer_definition: str
    bond_selection_rule: str
    condition: str
    notes: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit paper-anchor bracketing samples.")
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
        "--prior-audit-dir",
        type=Path,
        default=Path("data/audit/phase2/preliminary_characteristics_sample_definition"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/paper_anchor_bracketing_sample"),
    )
    parser.add_argument("--duckdb-memory-limit", default="16GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_paper_anchor_bracketing_duckdb"),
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


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def fetch_rows(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, Any]]:
    result = con.execute(sql)
    names = [item[0] for item in result.description]
    return [dict(zip(names, row)) for row in result.fetchall()]


def fetch_one(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    rows = fetch_rows(con, sql)
    if len(rows) != 1:
        raise ValueError(f"Expected one row, got {len(rows)}")
    return rows[0]


def validate_inputs(args: argparse.Namespace) -> list[Path]:
    manifest_rows = read_csv_rows(args.manifest)
    if len(manifest_rows) != EXPECTED_MONTHS:
        raise ValueError(f"Expected {EXPECTED_MONTHS} manifest rows, found {len(manifest_rows)}")
    paths = [preliminary_path(args.preliminary_root, target) for target in month_targets()]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing preliminary-characteristics files: {missing[:5]}")
    return paths


def create_prior_top20(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    prior_path = args.prior_audit_dir / "sample_definition_closest_variants.csv"
    if prior_path.exists():
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE prior_closest AS
            SELECT *
            FROM read_csv_auto({qstr(prior_path)}, all_varchar=false)
            """
        )
        write_query_report(
            con,
            args.output_dir / "prior_sample_definition_top20.csv",
            """
            SELECT *
            FROM prior_closest
            ORDER BY combined_normalized_distance, absolute_row_difference, absolute_bond_difference
            LIMIT 20
            """,
        )
    else:
        write_dict_report(
            args.output_dir / "prior_sample_definition_top20.csv",
            [],
            [
                "sample_variant",
                "bond_identifier_definition",
                "n_rows",
                "n_unique_bonds",
                "combined_normalized_distance",
                "notes",
            ],
        )


def create_sample_base(con: duckdb.DuckDBPyConnection, parquet_paths: list[Path]) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE sample_raw AS
        SELECT
            *,
            substr(cusip_id, 1, 6) AS cusip6,
            COALESCE(cusip_id, '') || '|' || COALESCE(bond_sym_id, '') AS cusip_bond_sym_pair,
            TRY_CAST(substr(year_month, 1, 4) AS INTEGER) AS calendar_year,
            COALESCE(crsp_sic, annual_sic, ccm_sic) AS sic_for_screen,
            CASE
                WHEN UPPER(TRIM(COALESCE(begin_grade, ''))) IN ('', 'UNKNOWN', 'UNK', 'NA', 'N/A', 'NULL', 'NONE', 'NR', 'NOT RATED')
                  OR UPPER(TRIM(COALESCE(end_grade, ''))) IN ('', 'UNKNOWN', 'UNK', 'NA', 'N/A', 'NULL', 'NONE', 'NR', 'NOT RATED')
                THEN FALSE ELSE TRUE
            END AS known_grade_screen_flag,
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
            annual_book_equity_candidate > 0 AS positive_book_equity_flag,
            annual_default_boundary_candidate > 0 AS positive_annual_debt_proxy_flag,
            quarterly_default_boundary_candidate > 0 AS positive_quarterly_debt_proxy_flag,
            market_equity_millions_candidate > 0 AS positive_market_equity_flag,
            daily_equity_volatility_252d_annualized_candidate > 0 AS positive_sigma_e_flag,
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
            remaining_maturity_years BETWEEN 2 AND 30 AS maturity_2_30y_flag,
            UPPER(TRIM(COALESCE(begin_cpn_type_cd, ''))) LIKE 'FX%'
              AND UPPER(TRIM(COALESCE(end_cpn_type_cd, ''))) LIKE 'FX%'
              AS fixed_coupon_screen_flag,
            TRY_CAST(begin_cpn_rt AS DOUBLE) > 0
              AND TRY_CAST(end_cpn_rt AS DOUBLE) > 0
              AS nonzero_coupon_screen_flag
        FROM read_parquet({parquet_list(parquet_paths)}, union_by_name=true)
        WHERE policy_variant = {qstr(POLICY_VARIANT)}
          AND year_month BETWEEN {qstr(TARGET_START)} AND {qstr(TARGET_END)}
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE sample_stats AS
        SELECT
            *,
            COUNT(*) OVER (PARTITION BY cusip_id, bond_sym_id) AS bond_history_months,
            COUNT(*) OVER (PARTITION BY cusip6, cusip_id, bond_sym_id) AS cusip6_bond_obs,
            COUNT(*) OVER (PARTITION BY gvkey, cusip_id, bond_sym_id) AS gvkey_bond_obs,
            COUNT(*) OVER (PARTITION BY permco, cusip_id, bond_sym_id) AS permco_bond_obs,
            median(remaining_maturity_years) OVER (PARTITION BY cusip6, cusip_id, bond_sym_id) AS cusip6_bond_median_maturity,
            median(remaining_maturity_years) OVER (PARTITION BY gvkey, cusip_id, bond_sym_id) AS gvkey_bond_median_maturity,
            median(remaining_maturity_years) OVER (PARTITION BY permco, cusip_id, bond_sym_id) AS permco_bond_median_maturity
        FROM sample_raw
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE sample_base AS
        WITH ranked AS (
            SELECT
                *,
                row_number() OVER (PARTITION BY cusip6, year_month ORDER BY cusip_id, bond_sym_id) AS rn_cusip6_month_deterministic,
                row_number() OVER (PARTITION BY gvkey, year_month ORDER BY cusip_id, bond_sym_id) AS rn_gvkey_month_deterministic,
                row_number() OVER (PARTITION BY permco, year_month ORDER BY cusip_id, bond_sym_id) AS rn_permco_month_deterministic,
                row_number() OVER (PARTITION BY cusip6, year_month ORDER BY remaining_maturity_years DESC NULLS LAST, cusip_id, bond_sym_id) AS rn_cusip6_month_longest,
                row_number() OVER (PARTITION BY gvkey, year_month ORDER BY remaining_maturity_years DESC NULLS LAST, cusip_id, bond_sym_id) AS rn_gvkey_month_longest,
                row_number() OVER (PARTITION BY permco, year_month ORDER BY remaining_maturity_years DESC NULLS LAST, cusip_id, bond_sym_id) AS rn_permco_month_longest,
                row_number() OVER (PARTITION BY cusip6, year_month ORDER BY cusip6_bond_obs DESC NULLS LAST, cusip_id, bond_sym_id) AS rn_cusip6_month_most_observed,
                row_number() OVER (PARTITION BY gvkey, year_month ORDER BY gvkey_bond_obs DESC NULLS LAST, cusip_id, bond_sym_id) AS rn_gvkey_month_most_observed,
                row_number() OVER (PARTITION BY permco, year_month ORDER BY permco_bond_obs DESC NULLS LAST, cusip_id, bond_sym_id) AS rn_permco_month_most_observed,
                dense_rank() OVER (PARTITION BY cusip6 ORDER BY cusip6_bond_obs DESC NULLS LAST, cusip_id, bond_sym_id) AS rank_cusip6_stable_most_observed,
                dense_rank() OVER (PARTITION BY gvkey ORDER BY gvkey_bond_obs DESC NULLS LAST, cusip_id, bond_sym_id) AS rank_gvkey_stable_most_observed,
                dense_rank() OVER (PARTITION BY permco ORDER BY permco_bond_obs DESC NULLS LAST, cusip_id, bond_sym_id) AS rank_permco_stable_most_observed,
                dense_rank() OVER (PARTITION BY cusip6 ORDER BY cusip6_bond_median_maturity DESC NULLS LAST, cusip_id, bond_sym_id) AS rank_cusip6_stable_longest_median_maturity,
                dense_rank() OVER (PARTITION BY gvkey ORDER BY gvkey_bond_median_maturity DESC NULLS LAST, cusip_id, bond_sym_id) AS rank_gvkey_stable_longest_median_maturity,
                dense_rank() OVER (PARTITION BY permco ORDER BY permco_bond_median_maturity DESC NULLS LAST, cusip_id, bond_sym_id) AS rank_permco_stable_longest_median_maturity,
                dense_rank() OVER (PARTITION BY cusip6 ORDER BY cusip_id, bond_sym_id) AS rank_cusip6_stable_deterministic,
                dense_rank() OVER (PARTITION BY gvkey ORDER BY cusip_id, bond_sym_id) AS rank_gvkey_stable_deterministic,
                dense_rank() OVER (PARTITION BY permco ORDER BY cusip_id, bond_sym_id) AS rank_permco_stable_deterministic
            FROM sample_stats
        )
        SELECT
            *,
            rn_cusip6_month_deterministic = 1 AS sel_cusip6_one_month_deterministic,
            gvkey IS NOT NULL AND rn_gvkey_month_deterministic = 1 AS sel_gvkey_one_month_deterministic,
            permco IS NOT NULL AND rn_permco_month_deterministic = 1 AS sel_permco_one_month_deterministic,
            rn_cusip6_month_longest = 1 AS sel_cusip6_one_month_longest_maturity,
            gvkey IS NOT NULL AND rn_gvkey_month_longest = 1 AS sel_gvkey_one_month_longest_maturity,
            permco IS NOT NULL AND rn_permco_month_longest = 1 AS sel_permco_one_month_longest_maturity,
            rn_cusip6_month_most_observed = 1 AS sel_cusip6_one_month_most_observed,
            gvkey IS NOT NULL AND rn_gvkey_month_most_observed = 1 AS sel_gvkey_one_month_most_observed,
            permco IS NOT NULL AND rn_permco_month_most_observed = 1 AS sel_permco_one_month_most_observed,
            rank_cusip6_stable_most_observed = 1 AS sel_cusip6_stable_most_observed,
            gvkey IS NOT NULL AND rank_gvkey_stable_most_observed = 1 AS sel_gvkey_stable_most_observed,
            permco IS NOT NULL AND rank_permco_stable_most_observed = 1 AS sel_permco_stable_most_observed,
            rank_cusip6_stable_longest_median_maturity = 1 AS sel_cusip6_stable_longest_median_maturity,
            gvkey IS NOT NULL AND rank_gvkey_stable_longest_median_maturity = 1 AS sel_gvkey_stable_longest_median_maturity,
            permco IS NOT NULL AND rank_permco_stable_longest_median_maturity = 1 AS sel_permco_stable_longest_median_maturity,
            rank_cusip6_stable_deterministic = 1 AS sel_cusip6_stable_deterministic,
            gvkey IS NOT NULL AND rank_gvkey_stable_deterministic = 1 AS sel_gvkey_stable_deterministic,
            permco IS NOT NULL AND rank_permco_stable_deterministic = 1 AS sel_permco_stable_deterministic,
            rank_cusip6_stable_most_observed <= 2 AS sel_cusip6_stable_top2_observed,
            gvkey IS NOT NULL AND rank_gvkey_stable_most_observed <= 2 AS sel_gvkey_stable_top2_observed,
            permco IS NOT NULL AND rank_permco_stable_most_observed <= 2 AS sel_permco_stable_top2_observed,
            rank_cusip6_stable_most_observed <= 3 AS sel_cusip6_stable_top3_observed,
            gvkey IS NOT NULL AND rank_gvkey_stable_most_observed <= 3 AS sel_gvkey_stable_top3_observed,
            permco IS NOT NULL AND rank_permco_stable_most_observed <= 3 AS sel_permco_stable_top3_observed
        FROM ranked
        """
    )


def base_choices() -> list[Choice]:
    return [
        Choice("baseline_all", "TRUE", "All validated rows."),
        Choice("non_extreme_returns", "non_extreme_returns_screen_flag", "Non-extreme total, simple RF1M, and Treasury-matched excess returns."),
        Choice("known_grade", "known_grade_screen_flag", "Known begin/end grade."),
        Choice("clean_link_singleton", "clean_link_singleton_screen_flag", "Bond CRSP and CCM links available with no unresolved multiples."),
        Choice("all_original_preliminary_characteristics", "all_preliminary_characteristics_available_flag", "Original preliminary characteristics available."),
        Choice("all_extended_preliminary_characteristics", "all_extended_preliminary_characteristics_available_flag", "Extended preliminary characteristics with annual naive DTD available."),
        Choice("all_extended_preliminary_characteristics_quarterly_dtd", "all_extended_preliminary_characteristics_quarterly_dtd_available_flag", "Extended preliminary characteristics with quarterly naive DTD available."),
    ]


def characteristic_choices() -> list[Choice]:
    return [
        Choice("no_additional_characteristic_requirement", "TRUE", "No additional characteristic requirement beyond base sample."),
        Choice("exclude_dtd_requirement", "TRUE", "DTD not required beyond base sample."),
        Choice("include_any_dtd_required", "annual_naive_dtd_available_flag OR quarterly_naive_dtd_available_flag", "Annual or quarterly naive DTD available."),
        Choice("annual_dtd_only", "annual_naive_dtd_available_flag", "Annual naive DTD required."),
        Choice("quarterly_dtd_only", "quarterly_naive_dtd_available_flag", "Quarterly naive DTD required."),
        Choice("require_positive_book_equity", "positive_book_equity_flag", "Annual book equity positive."),
        Choice("do_not_require_positive_book_equity", "TRUE", "Positive book equity not required."),
        Choice("require_positive_annual_debt_proxy", "positive_annual_debt_proxy_flag", "Annual default boundary positive."),
        Choice("do_not_require_positive_annual_debt_proxy", "TRUE", "Positive annual debt proxy not required."),
        Choice("require_daily_beta_vix_beta", "market_beta_252d_available_flag AND vix_beta_252d_available_flag", "252d market and VIX betas available."),
        Choice("do_not_require_daily_beta_vix_beta", "TRUE", "Daily market and VIX beta not required."),
        Choice(
            "positive_book_debt_beta_annual_dtd",
            "positive_book_equity_flag AND positive_annual_debt_proxy_flag AND positive_market_equity_flag AND positive_sigma_e_flag AND market_beta_252d_available_flag AND vix_beta_252d_available_flag AND annual_naive_dtd_available_flag",
            "Positive book equity, annual debt, market equity, sigma_E, 252d beta/VIX beta, and annual DTD.",
        ),
    ]


def maturity_choices() -> list[Choice]:
    return [
        Choice("no_maturity_screen", "TRUE", "No maturity screen."),
        Choice("maturity_ge_1y", "maturity_ge_1y_flag", "Remaining maturity >= 1 year."),
        Choice("maturity_ge_2y", "maturity_ge_2y_flag", "Remaining maturity >= 2 years."),
        Choice("maturity_le_30y", "maturity_le_30y_flag", "Remaining maturity <= 30 years."),
        Choice("maturity_1_30y", "maturity_1_30y_flag", "Remaining maturity between 1 and 30 years."),
        Choice("maturity_2_30y", "maturity_2_30y_flag", "Remaining maturity between 2 and 30 years."),
    ]


def history_choices() -> list[Choice]:
    return [
        Choice("no_minimum_history", "TRUE", "No minimum bond history."),
        Choice("min_history_6m", "bond_history_months >= 6", "At least 6 observed months per bond."),
        Choice("min_history_12m", "bond_history_months >= 12", "At least 12 observed months per bond."),
        Choice("min_history_18m", "bond_history_months >= 18", "At least 18 observed months per bond."),
        Choice("min_history_24m", "bond_history_months >= 24", "At least 24 observed months per bond."),
        Choice("min_history_36m", "bond_history_months >= 36", "At least 36 observed months per bond."),
        Choice("min_history_48m", "bond_history_months >= 48", "At least 48 observed months per bond."),
        Choice("min_history_60m", "bond_history_months >= 60", "At least 60 observed months per bond."),
    ]


def selection_choices() -> list[Choice]:
    choices = [Choice("no_representative_bond_selection", "TRUE", "No representative-bond selection.", "none", "none")]
    issuer_defs = ["cusip6", "gvkey", "permco"]
    rule_map = [
        ("one_bond_per_issuer_month_deterministic", "one_month_deterministic"),
        ("one_bond_per_issuer_month_longest_maturity", "one_month_longest_maturity"),
        ("one_bond_per_issuer_month_most_observed", "one_month_most_observed"),
        ("stable_one_bond_most_observed", "stable_most_observed"),
        ("stable_one_bond_longest_median_maturity", "stable_longest_median_maturity"),
        ("stable_one_bond_deterministic", "stable_deterministic"),
        ("stable_top2_bonds_observed", "stable_top2_observed"),
        ("stable_top3_bonds_observed", "stable_top3_observed"),
    ]
    for issuer in issuer_defs:
        for name, suffix in rule_map:
            choices.append(
                Choice(
                    f"{issuer}_{name}",
                    f"sel_{issuer}_{suffix}",
                    f"{name.replace('_', ' ')} using {issuer.upper()} issuer definition.",
                    issuer,
                    name,
                )
            )
    return choices


def combine_conditions(*conditions: str) -> str:
    return " AND ".join(f"({condition})" for condition in conditions if condition and condition != "TRUE") or "TRUE"


def make_variant(
    prefix: str,
    base: Choice,
    char: Choice,
    maturity: Choice,
    history: Choice,
    selection: Choice,
    extra_condition: str = "TRUE",
    extra_note: str = "",
) -> VariantSpec:
    name = "__".join(
        [
            prefix,
            base.name,
            char.name,
            maturity.name,
            history.name,
            selection.name,
        ]
    )
    notes = "; ".join(
        note
        for note in [base.notes, char.notes, maturity.notes, history.notes, selection.notes, extra_note]
        if note
    )
    return VariantSpec(
        sample_variant=name,
        base_sample_choice=base.name,
        characteristic_choice=char.name,
        maturity_choice=maturity.name,
        history_choice=history.name,
        issuer_definition=selection.issuer_definition,
        bond_selection_rule=selection.rule,
        condition=combine_conditions(base.condition, char.condition, maturity.condition, history.condition, selection.condition, extra_condition),
        notes=notes,
    )


def build_variant_grid() -> list[VariantSpec]:
    bases = base_choices()
    chars = characteristic_choices()
    maturities = maturity_choices()
    histories = history_choices()
    selections = selection_choices()
    baseline = bases[0]
    no_char = chars[0]
    no_maturity = maturities[0]
    no_history = histories[0]
    no_selection = selections[0]
    variants: dict[str, VariantSpec] = {}

    def add(spec: VariantSpec) -> None:
        variants.setdefault(spec.sample_variant, spec)

    for base in bases:
        add(make_variant("axis_base", base, no_char, no_maturity, no_history, no_selection))
    for char in chars:
        add(make_variant("axis_char", baseline, char, no_maturity, no_history, no_selection))
    for maturity in maturities:
        add(make_variant("axis_maturity", baseline, no_char, maturity, no_history, no_selection))
    for history in histories:
        add(make_variant("axis_history", baseline, no_char, no_maturity, history, no_selection))
    for selection in selections:
        add(make_variant("axis_selection", baseline, no_char, no_maturity, no_history, selection))

    broad_bases = [base for base in bases if base.name in {
        "all_extended_preliminary_characteristics",
        "all_extended_preliminary_characteristics_quarterly_dtd",
    }]
    broad_chars = [char for char in chars if char.name in {
        "no_additional_characteristic_requirement",
        "exclude_dtd_requirement",
        "annual_dtd_only",
        "quarterly_dtd_only",
        "require_daily_beta_vix_beta",
    }]
    broad_maturities = [maturity for maturity in maturities if maturity.name in {
        "no_maturity_screen",
        "maturity_1_30y",
        "maturity_2_30y",
    }]
    broad_selections = [
        selection
        for selection in selections
        if selection.name in {
            "no_representative_bond_selection",
            "gvkey_stable_one_bond_most_observed",
            "gvkey_one_bond_per_issuer_month_deterministic",
        }
    ]
    for base in broad_bases:
        for char in broad_chars:
            for maturity in broad_maturities:
                for history in histories:
                    for selection in broad_selections:
                        add(make_variant("broad_grid", base, char, maturity, history, selection))

    paper_core = (
        "common_stock_screen_flag AND major_exchange_screen_flag AND nonfinancial_screen_flag "
        "AND fixed_coupon_screen_flag AND nonzero_coupon_screen_flag"
    )
    paper_chars = [char for char in chars if char.name in {
        "exclude_dtd_requirement",
        "annual_dtd_only",
        "quarterly_dtd_only",
    }]
    paper_maturities = [maturity for maturity in maturities if maturity.name in {
        "no_maturity_screen",
        "maturity_1_30y",
        "maturity_2_30y",
    }]
    paper_histories = [history for history in histories if history.name != "no_minimum_history"]
    paper_bases = [
        base
        for base in bases
        if base.name
        in {
            "all_original_preliminary_characteristics",
            "all_extended_preliminary_characteristics",
            "all_extended_preliminary_characteristics_quarterly_dtd",
        }
    ]
    for char in paper_chars:
        for maturity in paper_maturities:
            for history in paper_histories:
                for selection in selections:
                    for paper_base in paper_bases:
                        add(
                            make_variant(
                                "paper_like_grid",
                                paper_base,
                                char,
                                maturity,
                                history,
                                selection,
                                extra_condition=paper_core,
                                extra_note="Paper-like core: common stock, major exchange, nonfinancial, fixed/nonzero coupon.",
                            )
                        )
    return list(variants.values())


VARIANT_COLUMNS = [
    "sample_variant",
    "base_sample_choice",
    "characteristic_choice",
    "maturity_choice",
    "history_choice",
    "issuer_definition",
    "bond_selection_rule",
    "n_rows",
    "n_unique_cusip_id",
    "n_unique_bond_sym_id",
    "n_unique_cusip_bond_sym_pairs",
    "n_unique_cusip6",
    "n_unique_permno",
    "n_unique_permco",
    "n_unique_gvkey",
    "rows_per_cusip_bond_sym_pair",
    "row_difference_vs_144933",
    "row_ratio_vs_144933",
    "bond_difference_cusip_id_vs_4380",
    "bond_difference_bond_sym_id_vs_4380",
    "bond_difference_cusip_bond_sym_pairs_vs_4380",
    "bond_difference_cusip6_vs_4380",
    "bond_difference_permno_vs_4380",
    "bond_difference_permco_vs_4380",
    "bond_difference_gvkey_vs_4380",
    "combined_distance_cusip_bond_sym",
    "combined_distance_cusip_id",
    "notes",
]


def count_variant(con: duckdb.DuckDBPyConnection, spec: VariantSpec) -> dict[str, Any]:
    row = fetch_one(
        con,
        f"""
        SELECT
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
            COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id,
            COUNT(DISTINCT cusip_bond_sym_pair) AS n_unique_cusip_bond_sym_pairs,
            COUNT(DISTINCT cusip6) AS n_unique_cusip6,
            COUNT(DISTINCT permno) AS n_unique_permno,
            COUNT(DISTINCT permco) AS n_unique_permco,
            COUNT(DISTINCT gvkey) AS n_unique_gvkey
        FROM sample_base
        WHERE {spec.condition}
        """,
    )
    n_rows = to_int(row["n_rows"])
    n_pairs = to_int(row["n_unique_cusip_bond_sym_pairs"])
    row_diff = n_rows - PAPER_ROWS
    cusip_diff = to_int(row["n_unique_cusip_id"]) - PAPER_BONDS
    bond_sym_diff = to_int(row["n_unique_bond_sym_id"]) - PAPER_BONDS
    pair_diff = n_pairs - PAPER_BONDS
    cusip6_diff = to_int(row["n_unique_cusip6"]) - PAPER_BONDS
    permno_diff = to_int(row["n_unique_permno"]) - PAPER_BONDS
    permco_diff = to_int(row["n_unique_permco"]) - PAPER_BONDS
    gvkey_diff = to_int(row["n_unique_gvkey"]) - PAPER_BONDS
    return {
        "sample_variant": spec.sample_variant,
        "base_sample_choice": spec.base_sample_choice,
        "characteristic_choice": spec.characteristic_choice,
        "maturity_choice": spec.maturity_choice,
        "history_choice": spec.history_choice,
        "issuer_definition": spec.issuer_definition,
        "bond_selection_rule": spec.bond_selection_rule,
        "n_rows": n_rows,
        "n_unique_cusip_id": to_int(row["n_unique_cusip_id"]),
        "n_unique_bond_sym_id": to_int(row["n_unique_bond_sym_id"]),
        "n_unique_cusip_bond_sym_pairs": n_pairs,
        "n_unique_cusip6": to_int(row["n_unique_cusip6"]),
        "n_unique_permno": to_int(row["n_unique_permno"]),
        "n_unique_permco": to_int(row["n_unique_permco"]),
        "n_unique_gvkey": to_int(row["n_unique_gvkey"]),
        "rows_per_cusip_bond_sym_pair": n_rows / n_pairs if n_pairs else None,
        "row_difference_vs_144933": row_diff,
        "row_ratio_vs_144933": n_rows / PAPER_ROWS if PAPER_ROWS else None,
        "bond_difference_cusip_id_vs_4380": cusip_diff,
        "bond_difference_bond_sym_id_vs_4380": bond_sym_diff,
        "bond_difference_cusip_bond_sym_pairs_vs_4380": pair_diff,
        "bond_difference_cusip6_vs_4380": cusip6_diff,
        "bond_difference_permno_vs_4380": permno_diff,
        "bond_difference_permco_vs_4380": permco_diff,
        "bond_difference_gvkey_vs_4380": gvkey_diff,
        "combined_distance_cusip_bond_sym": abs(row_diff) / PAPER_ROWS + abs(pair_diff) / PAPER_BONDS,
        "combined_distance_cusip_id": abs(row_diff) / PAPER_ROWS + abs(cusip_diff) / PAPER_BONDS,
        "notes": spec.notes,
    }


def create_variant_counts(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    specs: list[VariantSpec],
) -> tuple[list[dict[str, Any]], dict[str, VariantSpec]]:
    rows: list[dict[str, Any]] = []
    spec_by_name = {spec.sample_variant: spec for spec in specs}
    for idx, spec in enumerate(specs, start=1):
        rows.append(count_variant(con, spec))
        if idx % 250 == 0:
            print(f"Counted {idx:,} / {len(specs):,} bracketing variants")
    write_dict_report(output_dir / "paper_anchor_bracketing_variant_counts.csv", rows, VARIANT_COLUMNS)
    return rows, spec_by_name


def register_variant_counts(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE bracketing_variant_counts AS
        SELECT *
        FROM read_csv_auto({qstr(output_dir / "paper_anchor_bracketing_variant_counts.csv")}, all_varchar=false)
        """
    )


def create_top_candidates(con: duckdb.DuckDBPyConnection, output_dir: Path) -> list[dict[str, Any]]:
    write_query_report(
        con,
        output_dir / "paper_anchor_bracketing_top_candidates.csv",
        """
        SELECT *
        FROM bracketing_variant_counts
        WHERE n_rows > 0
        ORDER BY combined_distance_cusip_bond_sym, combined_distance_cusip_id, abs(row_difference_vs_144933)
        LIMIT 50
        """,
    )
    return fetch_rows(
        con,
        """
        SELECT *
        FROM bracketing_variant_counts
        WHERE n_rows > 0
        ORDER BY combined_distance_cusip_bond_sym, combined_distance_cusip_id, abs(row_difference_vs_144933)
        LIMIT 10
        """,
    )


def create_by_year(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    top_specs: list[VariantSpec],
) -> None:
    parts = []
    for spec in top_specs:
        parts.append(
            f"""
            SELECT
                calendar_year AS year,
                {qstr(spec.sample_variant)} AS sample_variant,
                COUNT(*) AS n_rows,
                COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
                COUNT(DISTINCT cusip_bond_sym_pair) AS n_unique_cusip_bond_sym_pairs,
                COUNT(DISTINCT gvkey) AS n_unique_gvkey,
                median(total_return_candidate) AS median_total_return,
                median(simple_rf1m_excess_return_candidate) AS median_simple_rf1m_excess_return,
                median(treasury_tenor_matched_excess_return_candidate) AS median_treasury_matched_excess_return,
                median(annual_naive_dtd_candidate) AS median_annual_naive_dtd,
                median(market_beta_252d_candidate) AS median_market_beta,
                median(vix_beta_252d_candidate) AS median_vix_beta
            FROM sample_base
            WHERE {spec.condition}
            GROUP BY calendar_year
            """
        )
    write_query_report(
        con,
        output_dir / "paper_anchor_bracketing_by_year.csv",
        "\nUNION ALL\n".join(parts) + "\nORDER BY sample_variant, year",
    )


def create_representative_diagnostics(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    selections: list[Choice],
) -> None:
    issuer_expr = {
        "cusip6": "cusip6",
        "gvkey": "CAST(gvkey AS VARCHAR)",
        "permco": "CAST(permco AS VARCHAR)",
    }
    parts = []
    for selection in selections:
        if selection.name == "no_representative_bond_selection":
            continue
        expr = issuer_expr[selection.issuer_definition]
        parts.append(
            f"""
            SELECT
                {qstr(selection.issuer_definition)} AS issuer_definition,
                {qstr(selection.rule)} AS rule,
                COUNT(DISTINCT {expr}) AS n_issuers,
                COUNT(DISTINCT cusip_bond_sym_pair) AS n_selected_bonds,
                COUNT(*) AS n_rows,
                (
                    SELECT median(months_per_selected_bond)
                    FROM (
                        SELECT cusip_bond_sym_pair, COUNT(*) AS months_per_selected_bond
                        FROM sample_base
                        WHERE {selection.condition}
                        GROUP BY cusip_bond_sym_pair
                    ) per_bond
                ) AS median_months_per_selected_bond,
                (
                    SELECT quantile_cont(months_per_selected_bond, 0.05)
                    FROM (
                        SELECT cusip_bond_sym_pair, COUNT(*) AS months_per_selected_bond
                        FROM sample_base
                        WHERE {selection.condition}
                        GROUP BY cusip_bond_sym_pair
                    ) per_bond
                ) AS p05_months_per_selected_bond,
                (
                    SELECT quantile_cont(months_per_selected_bond, 0.95)
                    FROM (
                        SELECT cusip_bond_sym_pair, COUNT(*) AS months_per_selected_bond
                        FROM sample_base
                        WHERE {selection.condition}
                        GROUP BY cusip_bond_sym_pair
                    ) per_bond
                ) AS p95_months_per_selected_bond,
                {qstr(selection.notes)} AS notes
            FROM sample_base
            WHERE {selection.condition}
            """
        )
    write_query_report(
        con,
        output_dir / "representative_bond_selection_diagnostics.csv",
        "\nUNION ALL\n".join(parts) + "\nORDER BY issuer_definition, rule",
    )


def count_condition(con: duckdb.DuckDBPyConnection, condition: str) -> dict[str, int]:
    row = fetch_one(
        con,
        f"""
        SELECT
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_bond_sym_pair) AS n_bonds
        FROM sample_base
        WHERE {condition}
        """,
    )
    return {"rows": to_int(row["n_rows"]), "bonds": to_int(row["n_bonds"])}


def create_reduction_decomposition(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    top_specs: list[VariantSpec],
) -> None:
    rows: list[dict[str, Any]] = []
    columns = [
        "sample_variant",
        "step_number",
        "sequential_screen",
        "rows_before",
        "rows_after",
        "rows_removed",
        "bonds_before",
        "bonds_after",
        "bonds_removed",
        "notes",
    ]
    for spec in top_specs:
        pieces = [
            ("base sample", next(choice.condition for choice in base_choices() if choice.name == spec.base_sample_choice), spec.base_sample_choice),
            ("characteristic choice", next(choice.condition for choice in characteristic_choices() if choice.name == spec.characteristic_choice), spec.characteristic_choice),
            ("maturity choice", next(choice.condition for choice in maturity_choices() if choice.name == spec.maturity_choice), spec.maturity_choice),
            ("history choice", next(choice.condition for choice in history_choices() if choice.name == spec.history_choice), spec.history_choice),
            (
                "bond selection rule",
                next(
                    choice.condition
                    for choice in selection_choices()
                    if (
                        choice.issuer_definition == spec.issuer_definition
                        and choice.rule == spec.bond_selection_rule
                    )
                    or (
                        spec.bond_selection_rule == "none"
                        and choice.name == "no_representative_bond_selection"
                    )
                ),
                spec.bond_selection_rule,
            ),
        ]
        if "paper_like_grid" in spec.sample_variant:
            pieces.insert(2, ("paper-like core", "common_stock_screen_flag AND major_exchange_screen_flag AND nonfinancial_screen_flag AND fixed_coupon_screen_flag AND nonzero_coupon_screen_flag", "common stock, major exchange, nonfinancial, fixed/nonzero coupon"))
        cumulative = "TRUE"
        for step_number, (label, condition, note) in enumerate(pieces, start=1):
            before = count_condition(con, cumulative)
            cumulative = combine_conditions(cumulative, condition)
            after = count_condition(con, cumulative)
            rows.append(
                {
                    "sample_variant": spec.sample_variant,
                    "step_number": step_number,
                    "sequential_screen": label,
                    "rows_before": before["rows"],
                    "rows_after": after["rows"],
                    "rows_removed": before["rows"] - after["rows"],
                    "bonds_before": before["bonds"],
                    "bonds_after": after["bonds"],
                    "bonds_removed": before["bonds"] - after["bonds"],
                    "notes": note,
                }
            )
    write_dict_report(output_dir / "paper_anchor_filter_reduction_decomposition.csv", rows, columns)


def combine_conditions(*conditions: str) -> str:
    return " AND ".join(f"({condition})" for condition in conditions if condition and condition != "TRUE") or "TRUE"


def create_missingness_for_top(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    top_specs: list[VariantSpec],
) -> None:
    drivers = [
        ("missing/unknown grade", "NOT known_grade_screen_flag"),
        ("missing/unclean link", "NOT clean_link_singleton_screen_flag"),
        ("missing annual Compustat", "NOT annual_compustat_available_flag"),
        ("missing quarterly Compustat", "NOT quarterly_compustat_available_flag"),
        ("missing daily market equity", "NOT daily_market_equity_available_flag"),
        ("missing beta or VIX beta", "NOT market_beta_252d_available_flag OR NOT vix_beta_252d_available_flag"),
        ("missing annual DTD", "NOT annual_naive_dtd_available_flag"),
        ("missing/invalid debt", "NOT positive_annual_debt_proxy_flag"),
        ("missing/invalid book equity", "NOT positive_book_equity_flag"),
        ("missing maturity 1-30", "NOT maturity_1_30y_flag"),
        ("missing 12-month bond history", "bond_history_months < 12"),
        ("missing 24-month bond history", "bond_history_months < 24"),
        ("missing 36-month bond history", "bond_history_months < 36"),
    ]
    parts = []
    for spec in top_specs:
        for label, condition in drivers:
            parts.append(
                f"""
                SELECT
                    {qstr(spec.sample_variant)} AS sample_variant,
                    {qstr(label)} AS missing_or_invalid_field,
                    COUNT(*) AS rows_excluded,
                    COUNT(DISTINCT cusip_bond_sym_pair) AS bonds_excluded,
                    'Rows failing this field among rows outside the top-candidate variant.' AS notes
                FROM sample_base
                WHERE NOT ({spec.condition})
                  AND ({condition})
                """
            )
    write_query_report(
        con,
        output_dir / "paper_anchor_missingness_drivers_for_top_candidates.csv",
        "\nUNION ALL\n".join(parts) + "\nORDER BY sample_variant, rows_excluded DESC, missing_or_invalid_field",
    )


def create_outlier_sample(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    top_spec: VariantSpec,
) -> None:
    write_query_report(
        con,
        output_dir / "paper_anchor_top_candidate_outlier_sample.csv",
        f"""
        SELECT
            cusip_id,
            bond_sym_id,
            cusip_bond_sym_pair,
            cusip6,
            permno,
            permco,
            gvkey,
            year_month,
            total_return_candidate,
            simple_rf1m_excess_return_candidate,
            treasury_tenor_matched_excess_return_candidate,
            annual_naive_dtd_candidate,
            quarterly_naive_dtd_candidate,
            market_beta_252d_candidate,
            vix_beta_252d_candidate,
            annual_book_equity_candidate,
            annual_default_boundary_candidate,
            remaining_maturity_years,
            bond_history_months,
            begin_grade,
            end_grade,
            begin_ind_144a,
            end_ind_144a,
            share_code,
            exchange_code,
            sic_for_screen,
            CASE WHEN {top_spec.condition} THEN TRUE ELSE FALSE END AS included_in_top_candidate_flag,
            concat_ws(
                '; ',
                CASE WHEN {top_spec.condition} THEN 'included_top_candidate' ELSE NULL END,
                CASE WHEN NOT ({top_spec.condition}) AND bond_history_months < 12 THEN 'excluded_by_history_threshold' ELSE NULL END,
                CASE WHEN NOT ({top_spec.condition}) AND NOT positive_book_equity_flag THEN 'excluded_by_characteristic_book_equity' ELSE NULL END,
                CASE WHEN NOT ({top_spec.condition}) AND NOT positive_annual_debt_proxy_flag THEN 'excluded_by_characteristic_debt' ELSE NULL END,
                CASE WHEN NOT ({top_spec.condition}) AND NOT annual_naive_dtd_available_flag THEN 'excluded_by_dtd_requirement' ELSE NULL END,
                CASE WHEN NOT ({top_spec.condition}) AND NOT maturity_1_30y_flag THEN 'excluded_by_maturity' ELSE NULL END,
                CASE WHEN NOT ({top_spec.condition}) AND NOT clean_link_singleton_screen_flag THEN 'excluded_by_link_issue' ELSE NULL END
            ) AS inclusion_or_exclusion_reason
        FROM sample_base
        WHERE {top_spec.condition}
           OR bond_history_months < 12
           OR NOT positive_book_equity_flag
           OR NOT positive_annual_debt_proxy_flag
           OR NOT annual_naive_dtd_available_flag
           OR NOT maturity_1_30y_flag
           OR NOT clean_link_singleton_screen_flag
        ORDER BY included_in_top_candidate_flag DESC, year_month, cusip_id, bond_sym_id
        LIMIT 1000
        """,
    )


def create_design_memo(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    prior_closest: dict[str, Any],
    new_closest: dict[str, Any],
) -> None:
    stable_best = fetch_one(
        con,
        """
        SELECT *
        FROM bracketing_variant_counts
        WHERE bond_selection_rule LIKE 'stable%'
          AND n_rows > 0
        ORDER BY combined_distance_cusip_bond_sym, combined_distance_cusip_id
        LIMIT 1
        """,
    )
    memo = f"""# Paper Anchor Bracketing Sample Design Memo

## Prior Closest Variant

The prior sample-definition audit's closest variant was `{prior_closest.get('sample_variant', '')}` using `{prior_closest.get('bond_identifier_definition', '')}`. It had {to_int(prior_closest.get('n_rows')):,} rows and {to_int(prior_closest.get('n_unique_bonds')):,} bonds, with row gap {to_int(prior_closest.get('row_difference_vs_144933')):,} and bond gap {to_int(prior_closest.get('bond_difference_vs_4380')):,}.

That variant was bond-close but row-short because the one-bond-per-issuer-month plus 12-month-history paper-like screen sharply reduced row density.

## New Closest Variant

The closest new bracketing variant is `{new_closest.get('sample_variant', '')}`. It has {to_int(new_closest.get('n_rows')):,} rows and {to_int(new_closest.get('n_unique_cusip_bond_sym_pairs')):,} CUSIP+symbol bonds, with row gap {to_int(new_closest.get('row_difference_vs_144933')):,} and CUSIP+symbol bond gap {to_int(new_closest.get('bond_difference_cusip_bond_sym_pairs_vs_4380')):,}.

## Stable Representative-Bond Rules

The best stable representative-bond rule in this audit is `{stable_best.get('sample_variant', '')}`, with {to_int(stable_best.get('n_rows')):,} rows and {to_int(stable_best.get('n_unique_cusip_bond_sym_pairs')):,} CUSIP+symbol bonds. Stable full-sample representative rules generally preserve all months for chosen bonds and can improve row density relative to one-bond-per-issuer-month rules, but they remain substantive sample-definition choices.

## Economic Defensibility

The closest-count variant should not be treated as final. A representative-bond rule must be justified economically, especially if it chooses a single bond per issuer using most-observed, longest-maturity, or deterministic fallback logic. The row/bond fit alone is not enough.

## Unavailable Or Ambiguous Fields

Issue-level amount outstanding remains unavailable in the current candidate layer, so largest-amount representative selection is not implemented here. Exact paper-specific filters may also depend on rating treatment, spread/OAS/duration/DtS fields, and other characteristic screens not yet present.

## Recommended Next Coding Step

Prepare a final-sample design memo comparing the top bracketing variants and deciding whether a stable representative-bond rule, issuer-month representative rule, or no representative-bond rule is economically appropriate. Keep the next step audit-only unless a final panel policy is explicitly approved.

This audit did not create a final panel, apply final filters, drop production rows, construct scaled returns, cap/winsorize, modify return-candidate files, choose final DTD, or solve full iterative Merton.
"""
    write_text(output_dir / "paper_anchor_bracketing_design_memo.md", memo)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    con = connect(args)
    parquet_paths = validate_inputs(args)
    create_prior_top20(con, args)
    create_sample_base(con, parquet_paths)
    specs = build_variant_grid()
    rows, spec_by_name = create_variant_counts(con, args.output_dir, specs)
    register_variant_counts(con, args.output_dir)
    top_rows = create_top_candidates(con, args.output_dir)
    top_specs = [spec_by_name[str(row["sample_variant"])] for row in top_rows]
    create_by_year(con, args.output_dir, top_specs)
    create_representative_diagnostics(con, args.output_dir, selection_choices())
    create_reduction_decomposition(con, args.output_dir, top_specs)
    create_missingness_for_top(con, args.output_dir, top_specs)
    create_outlier_sample(con, args.output_dir, top_specs[0])
    prior_rows = fetch_rows(
        con,
        f"""
        SELECT *
        FROM read_csv_auto({qstr(args.output_dir / "prior_sample_definition_top20.csv")}, all_varchar=false)
        ORDER BY combined_normalized_distance, absolute_row_difference, absolute_bond_difference
        LIMIT 1
        """,
    )
    prior_closest = prior_rows[0] if prior_rows else {}
    new_closest = top_rows[0] if top_rows else {}
    create_design_memo(con, args.output_dir, prior_closest, new_closest)
    summary_lines = [
        "Paper anchor bracketing sample audit complete.",
        f"Prior closest: {prior_closest.get('sample_variant', '')} rows/bonds {to_int(prior_closest.get('n_rows')):,} / {to_int(prior_closest.get('n_unique_bonds')):,}",
        f"New closest: {new_closest.get('sample_variant', '')} rows/CUSIP+symbol bonds {to_int(new_closest.get('n_rows')):,} / {to_int(new_closest.get('n_unique_cusip_bond_sym_pairs')):,}",
        "Top 5 candidates:",
    ]
    for idx, row in enumerate(top_rows[:5], start=1):
        summary_lines.append(
            f"{idx}. {row['sample_variant']} rows={to_int(row['n_rows']):,} "
            f"pairs={to_int(row['n_unique_cusip_bond_sym_pairs']):,} "
            f"distance={float(row['combined_distance_cusip_bond_sym']):.4f}"
        )
    stable_best = fetch_one(
        con,
        """
        SELECT *
        FROM bracketing_variant_counts
        WHERE bond_selection_rule LIKE 'stable%'
          AND n_rows > 0
        ORDER BY combined_distance_cusip_bond_sym, combined_distance_cusip_id
        LIMIT 1
        """,
    )
    prior_distance = float(prior_closest.get("combined_normalized_distance", 999.0) or 999.0)
    stable_distance = float(stable_best.get("combined_distance_cusip_bond_sym", 999.0) or 999.0)
    summary_lines.append(
        "Stable representative-bond rules improved the match: "
        + ("yes" if stable_distance < prior_distance else "no")
    )
    summary_lines.append(
        "Recommendation: use these counts for a final-sample design memo; no final panel was created."
    )
    summary_lines.append(f"Output folder: {args.output_dir}")
    write_text(args.output_dir / "paper_anchor_bracketing_terminal_summary.txt", "\n".join(summary_lines) + "\n")
    for line in summary_lines:
        print(line)


if __name__ == "__main__":
    main()
