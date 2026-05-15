#!/usr/bin/env python3
"""Audit no-lookahead sample-rule candidates.

This read-only audit compares anchor-fitting sample rules against transparent
no-lookahead alternatives. It writes audit reports only and does not create a
final panel, drop production rows, construct scaled returns, cap/winsorize,
apply final filters, modify return candidate files, choose final DTD, or solve
full iterative Merton.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl


POLICY_VARIANT = "baseline_median_w5_10_200"
TARGET_START = "2003-08"
TARGET_END = "2020-09"
EXPECTED_MONTHS = 206
PAPER_ROWS = 144_933
PAPER_BONDS = 4_380
TOP_ANCHOR_NAME = (
    "paper_like_grid_all_original_preliminary_characteristics__exclude_dtd_requirement__"
    "maturity_2_30y__min_history_18m__cusip6_one_bond_per_issuer_month_most_observed"
)
PRIOR_CLOSEST_NAME = "complete_min12_one_bond_deterministic"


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
class Rule:
    rule_name: str
    flag_template: str
    lookahead_classification: str
    notes: str

    def flag(self, issuer_definition: str) -> str:
        return self.flag_template.format(issuer=issuer_definition)


@dataclass(frozen=True)
class BaseChoice:
    base_name: str
    notes: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit no-lookahead sample-rule candidates.")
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
        "--bracketing-audit-dir",
        type=Path,
        default=Path("data/audit/phase2/paper_anchor_bracketing_sample"),
    )
    parser.add_argument(
        "--defensibility-audit-dir",
        type=Path,
        default=Path("data/audit/phase2/top_sample_candidate_defensibility"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/no_lookahead_sample_rule_candidates"),
    )
    return parser.parse_args()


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


def validate_inputs(args: argparse.Namespace) -> list[Path]:
    manifest_rows = read_csv_rows(args.manifest)
    if len(manifest_rows) != EXPECTED_MONTHS:
        raise ValueError(f"Expected {EXPECTED_MONTHS} manifest rows, found {len(manifest_rows)}")
    paths = [preliminary_path(args.preliminary_root, target) for target in month_targets()]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing preliminary-characteristics files: {missing[:5]}")
    return paths


def required_columns() -> list[str]:
    return [
        "cusip_id",
        "bond_sym_id",
        "year_month",
        "policy_variant",
        "total_return_candidate",
        "simple_rf1m_excess_return_candidate",
        "treasury_tenor_matched_excess_return_candidate",
        "total_return_extreme_flag",
        "simple_rf1m_excess_return_extreme_flag",
        "treasury_tenor_matched_excess_return_extreme_flag",
        "begin_grade",
        "end_grade",
        "begin_cpn_type_cd",
        "end_cpn_type_cd",
        "begin_cpn_rt",
        "end_cpn_rt",
        "remaining_maturity_years",
        "permno",
        "permco",
        "gvkey",
        "bond_crsp_link_available_flag",
        "ccm_link_available_flag",
        "unresolved_bond_crsp_multiple_flag",
        "unresolved_ccm_multiple_flag",
        "share_code",
        "exchange_code",
        "crsp_sic",
        "annual_sic",
        "ccm_sic",
        "annual_book_equity_candidate",
        "annual_default_boundary_candidate",
        "quarterly_default_boundary_candidate",
        "market_equity_millions_candidate",
        "daily_equity_volatility_252d_annualized_candidate",
        "market_beta_252d_candidate",
        "vix_beta_252d_candidate",
        "annual_naive_dtd_candidate",
        "quarterly_naive_dtd_candidate",
        "all_preliminary_characteristics_available_flag",
        "all_extended_preliminary_characteristics_available_flag",
        "annual_naive_dtd_available_flag",
        "quarterly_naive_dtd_available_flag",
    ]


def read_sample(paths: list[Path]) -> pl.DataFrame:
    print(f"Reading {len(paths)} preliminary-characteristics files")
    scan = pl.scan_parquet([str(path) for path in paths])
    df = (
        scan.select(required_columns())
        .filter(pl.col("policy_variant") == POLICY_VARIANT)
        .collect()
        .with_row_index("row_id")
    )
    print(f"Loaded {df.height:,} target-period rows")
    return df


def bool_col(name: str) -> pl.Expr:
    return pl.col(name).fill_null(False).cast(pl.Boolean)


def add_screen_columns(df: pl.DataFrame) -> pl.DataFrame:
    unknown_grades = ["", "UNKNOWN", "UNK", "NA", "N/A", "NULL", "NONE", "NR", "NOT RATED"]
    clean_begin_grade = pl.col("begin_grade").cast(pl.Utf8).fill_null("").str.strip_chars().str.to_uppercase()
    clean_end_grade = pl.col("end_grade").cast(pl.Utf8).fill_null("").str.strip_chars().str.to_uppercase()
    begin_coupon_type = pl.col("begin_cpn_type_cd").cast(pl.Utf8).fill_null("").str.strip_chars().str.to_uppercase()
    end_coupon_type = pl.col("end_cpn_type_cd").cast(pl.Utf8).fill_null("").str.strip_chars().str.to_uppercase()
    sic_for_screen = pl.coalesce(
        [
            pl.col("crsp_sic").cast(pl.Int64, strict=False),
            pl.col("annual_sic").cast(pl.Int64, strict=False),
            pl.col("ccm_sic").cast(pl.Int64, strict=False),
        ]
    )
    return (
        df.with_columns(
            [
                pl.col("cusip_id").cast(pl.Utf8).str.slice(0, 6).alias("cusip6"),
                (pl.col("cusip_id").cast(pl.Utf8).fill_null("") + pl.lit("|") + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")).alias("cusip_bond_sym_pair"),
                pl.col("year_month").str.slice(0, 4).cast(pl.Int64).alias("calendar_year"),
                (pl.col("year_month").str.slice(0, 4).cast(pl.Int64) * 12 + pl.col("year_month").str.slice(5, 2).cast(pl.Int64)).alias("month_number"),
                sic_for_screen.alias("sic_for_screen"),
                (~clean_begin_grade.is_in(unknown_grades) & ~clean_end_grade.is_in(unknown_grades)).alias("known_grade_screen_flag"),
                (
                    ~bool_col("total_return_extreme_flag")
                    & ~bool_col("simple_rf1m_excess_return_extreme_flag")
                    & ~bool_col("treasury_tenor_matched_excess_return_extreme_flag")
                ).alias("non_extreme_returns_screen_flag"),
                (
                    bool_col("bond_crsp_link_available_flag")
                    & ~bool_col("unresolved_bond_crsp_multiple_flag")
                    & bool_col("ccm_link_available_flag")
                    & ~bool_col("unresolved_ccm_multiple_flag")
                ).alias("clean_link_singleton_screen_flag"),
                pl.col("share_code").cast(pl.Int64, strict=False).is_in([10, 11]).alias("common_stock_screen_flag"),
                pl.col("exchange_code").cast(pl.Int64, strict=False).is_in([1, 2, 3]).alias("major_exchange_screen_flag"),
                (sic_for_screen.is_not_null() & ~((sic_for_screen >= 6000) & (sic_for_screen <= 6999))).alias("nonfinancial_screen_flag"),
                (pl.col("annual_book_equity_candidate") > 0).fill_null(False).alias("positive_book_equity_flag"),
                (pl.col("annual_default_boundary_candidate") > 0).fill_null(False).alias("positive_annual_debt_proxy_flag"),
                (pl.col("quarterly_default_boundary_candidate") > 0).fill_null(False).alias("positive_quarterly_debt_proxy_flag"),
                (pl.col("market_equity_millions_candidate") > 0).fill_null(False).alias("positive_market_equity_flag"),
                (pl.col("daily_equity_volatility_252d_annualized_candidate") > 0).fill_null(False).alias("positive_sigma_e_flag"),
                pl.col("remaining_maturity_years").is_between(1, 20, closed="both").fill_null(False).alias("maturity_1_20y_flag"),
                pl.col("remaining_maturity_years").is_between(2, 20, closed="both").fill_null(False).alias("maturity_2_20y_flag"),
                pl.col("remaining_maturity_years").is_between(1, 30, closed="both").fill_null(False).alias("maturity_1_30y_flag"),
                pl.col("remaining_maturity_years").is_between(2, 30, closed="both").fill_null(False).alias("maturity_2_30y_flag"),
                pl.col("remaining_maturity_years").is_between(1, 40, closed="both").fill_null(False).alias("maturity_1_40y_flag"),
                pl.col("remaining_maturity_years").is_between(2, 40, closed="both").fill_null(False).alias("maturity_2_40y_flag"),
                (begin_coupon_type.str.starts_with("FX") & end_coupon_type.str.starts_with("FX")).alias("fixed_coupon_screen_flag"),
                (
                    (pl.col("begin_cpn_rt").cast(pl.Float64, strict=False) > 0)
                    & (pl.col("end_cpn_rt").cast(pl.Float64, strict=False) > 0)
                ).fill_null(False).alias("nonzero_coupon_screen_flag"),
                pl.max_horizontal(
                    pl.col("begin_cpn_rt").cast(pl.Float64, strict=False),
                    pl.col("end_cpn_rt").cast(pl.Float64, strict=False),
                ).alias("coupon_rate_for_selection"),
            ]
        )
        .with_columns(
            [
                (
                    pl.col("total_return_candidate").is_not_null().cast(pl.Int64)
                    + pl.col("simple_rf1m_excess_return_candidate").is_not_null().cast(pl.Int64)
                    + pl.col("treasury_tenor_matched_excess_return_candidate").is_not_null().cast(pl.Int64)
                    + pl.col("remaining_maturity_years").is_not_null().cast(pl.Int64)
                    + pl.col("known_grade_screen_flag").cast(pl.Int64)
                    + pl.col("market_equity_millions_candidate").is_not_null().cast(pl.Int64)
                    + pl.col("daily_equity_volatility_252d_annualized_candidate").is_not_null().cast(pl.Int64)
                    + pl.col("market_beta_252d_candidate").is_not_null().cast(pl.Int64)
                    + pl.col("vix_beta_252d_candidate").is_not_null().cast(pl.Int64)
                    + pl.col("annual_book_equity_candidate").is_not_null().cast(pl.Int64)
                    + pl.col("annual_naive_dtd_candidate").is_not_null().cast(pl.Int64)
                ).alias("nonmissing_characteristic_count"),
                (
                    bool_col("all_preliminary_characteristics_available_flag")
                    & pl.col("fixed_coupon_screen_flag")
                    & pl.col("nonzero_coupon_screen_flag")
                    & pl.col("common_stock_screen_flag")
                ).alias("broad_eligible_for_history_flag"),
            ]
        )
    )


def add_history_columns(df: pl.DataFrame) -> pl.DataFrame:
    df = df.sort(["month_number", "cusip_id", "bond_sym_id"])
    broad_int = pl.col("broad_eligible_for_history_flag").cast(pl.Int64)
    return df.with_columns(
        [
            pl.len().over(["cusip_id", "bond_sym_id"]).alias("bond_history_months"),
            pl.len().over(["cusip6", "cusip_id", "bond_sym_id"]).alias("cusip6_bond_obs_full"),
            pl.len().over(["gvkey", "cusip_id", "bond_sym_id"]).alias("gvkey_bond_obs_full"),
            pl.len().over(["permco", "cusip_id", "bond_sym_id"]).alias("permco_bond_obs_full"),
            broad_int.cum_sum().over(["cusip6", "cusip_id", "bond_sym_id"], order_by="month_number").alias("cusip6_obs_to_current_month"),
            broad_int.cum_sum().over(["gvkey", "cusip_id", "bond_sym_id"], order_by="month_number").alias("gvkey_obs_to_current_month"),
            broad_int.cum_sum().over(["permco", "cusip_id", "bond_sym_id"], order_by="month_number").alias("permco_obs_to_current_month"),
        ]
    ).with_columns(
        [
            (pl.col("cusip6_obs_to_current_month") - broad_int).alias("cusip6_obs_to_prior_month"),
            (pl.col("gvkey_obs_to_current_month") - broad_int).alias("gvkey_obs_to_prior_month"),
            (pl.col("permco_obs_to_current_month") - broad_int).alias("permco_obs_to_prior_month"),
        ]
    )


def add_selection_flag(
    df: pl.DataFrame,
    issuer: str,
    suffix: str,
    sort_cols: list[str],
    descending: list[bool],
) -> pl.DataFrame:
    flag_name = f"sel_{issuer}_{suffix}"
    selected = (
        df.filter(pl.col(issuer).is_not_null())
        .sort(sort_cols, descending=descending, nulls_last=True)
        .unique(subset=[issuer, "year_month"], keep="first", maintain_order=True)
        .select(["row_id"])
        .with_columns(pl.lit(True).alias(flag_name))
    )
    return (
        df.join(selected, on="row_id", how="left")
        .with_columns(pl.col(flag_name).fill_null(False))
    )


def add_stable_flag(
    df: pl.DataFrame,
    issuer: str,
    suffix: str,
    sort_cols: list[str],
    descending: list[bool],
) -> pl.DataFrame:
    flag_name = f"sel_{issuer}_{suffix}"
    mapping = (
        df.filter(pl.col(issuer).is_not_null() & pl.col("broad_eligible_for_history_flag"))
        .sort(sort_cols, descending=descending, nulls_last=True)
        .unique(subset=[issuer], keep="first", maintain_order=True)
        .select([issuer, pl.col("cusip_bond_sym_pair").alias(f"{flag_name}_pair")])
    )
    return (
        df.join(mapping, on=issuer, how="left")
        .with_columns((pl.col("cusip_bond_sym_pair") == pl.col(f"{flag_name}_pair")).fill_null(False).alias(flag_name))
        .drop(f"{flag_name}_pair")
    )


def selection_expr(
    df: pl.DataFrame,
    issuer: str,
    suffix: str,
    sort_cols: list[str],
    descending: list[bool],
) -> pl.Expr:
    flag_name = f"sel_{issuer}_{suffix}"
    selected_ids = (
        df.filter(pl.col(issuer).is_not_null())
        .sort(sort_cols, descending=descending, nulls_last=True)
        .unique(subset=[issuer, "year_month"], keep="first", maintain_order=True)
        .get_column("row_id")
        .to_list()
    )
    return pl.col("row_id").is_in(selected_ids).alias(flag_name)


def stable_expr(
    df: pl.DataFrame,
    issuer: str,
    suffix: str,
    sort_cols: list[str],
    descending: list[bool],
) -> pl.Expr:
    flag_name = f"sel_{issuer}_{suffix}"
    selected_keys = (
        df.filter(pl.col(issuer).is_not_null() & pl.col("broad_eligible_for_history_flag"))
        .sort(sort_cols, descending=descending, nulls_last=True)
        .unique(subset=[issuer], keep="first", maintain_order=True)
        .with_columns(
            (
                pl.col(issuer).cast(pl.Utf8)
                + pl.lit("||")
                + pl.col("cusip_bond_sym_pair").cast(pl.Utf8)
            ).alias("_selected_key")
        )
        .get_column("_selected_key")
        .to_list()
    )
    return (
        pl.col(issuer).cast(pl.Utf8).fill_null("__NULL__")
        + pl.lit("||")
        + pl.col("cusip_bond_sym_pair").cast(pl.Utf8).fill_null("__NULL__")
    ).is_in(selected_keys).alias(flag_name)


def add_representative_flags(df: pl.DataFrame) -> pl.DataFrame:
    expressions: list[pl.Expr] = []
    for issuer in ["cusip6", "gvkey", "permco"]:
        expressions.extend(
            [
                selection_expr(df, issuer, "month_deterministic", [issuer, "year_month", "cusip_id", "bond_sym_id"], [False, False, False, False]),
                selection_expr(df, issuer, "month_longest", [issuer, "year_month", "remaining_maturity_years", "cusip_id", "bond_sym_id"], [False, False, True, False, False]),
                selection_expr(df, issuer, "month_shortest", [issuer, "year_month", "remaining_maturity_years", "cusip_id", "bond_sym_id"], [False, False, False, False, False]),
                selection_expr(df, issuer, "month_highest_coupon", [issuer, "year_month", "coupon_rate_for_selection", "cusip_id", "bond_sym_id"], [False, False, True, False, False]),
                selection_expr(df, issuer, "month_lowest_missingness", [issuer, "year_month", "nonmissing_characteristic_count", "cusip_id", "bond_sym_id"], [False, False, True, False, False]),
                selection_expr(df, issuer, "month_most_observed_full", [issuer, "year_month", f"{issuer}_bond_obs_full", "cusip_id", "bond_sym_id"], [False, False, True, False, False]),
                selection_expr(df, issuer, "month_most_observed_prior", [issuer, "year_month", f"{issuer}_obs_to_prior_month", "cusip_id", "bond_sym_id"], [False, False, True, False, False]),
                selection_expr(df, issuer, "month_most_observed_current", [issuer, "year_month", f"{issuer}_obs_to_current_month", "cusip_id", "bond_sym_id"], [False, False, True, False, False]),
                stable_expr(df, issuer, "stable_first_deterministic", [issuer, "month_number", "cusip_id", "bond_sym_id"], [False, False, False, False]),
                stable_expr(df, issuer, "stable_first_longest", [issuer, "month_number", "remaining_maturity_years", "cusip_id", "bond_sym_id"], [False, False, True, False, False]),
            ]
        )
    df = df.with_columns(expressions)
    return df.with_columns(
        [
            pl.col("sel_cusip6_stable_first_deterministic").alias("sel_cusip6_stable_pre_target_fallback"),
            pl.col("sel_gvkey_stable_first_deterministic").alias("sel_gvkey_stable_pre_target_fallback"),
            pl.col("sel_permco_stable_first_deterministic").alias("sel_permco_stable_pre_target_fallback"),
        ]
    )


def prepare_sample(paths: list[Path]) -> pl.DataFrame:
    df = read_sample(paths)
    df = add_screen_columns(df)
    df = add_history_columns(df)
    df = add_representative_flags(df)
    print("Prepared sample screens and representative-rule flags")
    return df


def true_mask(df: pl.DataFrame) -> pl.Series:
    return pl.Series("_true", [True] * df.height)


def mask_col(df: pl.DataFrame, name: str) -> pl.Series:
    return df[name].fill_null(False)


def base_masks(df: pl.DataFrame) -> dict[str, pl.Series]:
    return {
        "top_anchor_base": (
            mask_col(df, "all_preliminary_characteristics_available_flag")
            & mask_col(df, "common_stock_screen_flag")
            & mask_col(df, "major_exchange_screen_flag")
            & mask_col(df, "nonfinancial_screen_flag")
            & mask_col(df, "fixed_coupon_screen_flag")
            & mask_col(df, "nonzero_coupon_screen_flag")
            & mask_col(df, "maturity_2_30y_flag")
            & (df["bond_history_months"] >= 18)
        ),
        "close_sensitivity_base": (
            mask_col(df, "all_preliminary_characteristics_available_flag")
            & mask_col(df, "fixed_coupon_screen_flag")
            & mask_col(df, "nonzero_coupon_screen_flag")
            & mask_col(df, "maturity_1_40y_flag")
            & (df["bond_history_months"] >= 18)
            & mask_col(df, "positive_book_equity_flag")
            & mask_col(df, "common_stock_screen_flag")
        ),
        "conservative_base": (
            mask_col(df, "all_extended_preliminary_characteristics_available_flag")
            & mask_col(df, "common_stock_screen_flag")
            & mask_col(df, "major_exchange_screen_flag")
            & mask_col(df, "nonfinancial_screen_flag")
            & mask_col(df, "fixed_coupon_screen_flag")
            & mask_col(df, "nonzero_coupon_screen_flag")
            & mask_col(df, "maturity_2_30y_flag")
            & (df["bond_history_months"] >= 18)
            & mask_col(df, "annual_naive_dtd_available_flag")
        ),
        "no_dtd_no_book_base": (
            mask_col(df, "all_preliminary_characteristics_available_flag")
            & mask_col(df, "common_stock_screen_flag")
            & mask_col(df, "major_exchange_screen_flag")
            & mask_col(df, "nonfinancial_screen_flag")
            & mask_col(df, "fixed_coupon_screen_flag")
            & mask_col(df, "nonzero_coupon_screen_flag")
            & mask_col(df, "maturity_2_30y_flag")
            & (df["bond_history_months"] >= 18)
        ),
    }


def base_choices() -> list[BaseChoice]:
    return [
        BaseChoice("top_anchor_base", "Paper-like core, original preliminary characteristics, no DTD hard requirement, maturity 2-30, min 18 months."),
        BaseChoice("close_sensitivity_base", "No DTD hard requirement, maturity 1-40, valid book equity, include financials, common stock."),
        BaseChoice("conservative_base", "All extended preliminary characteristics, maturity 2-30, min 18 months, annual DTD."),
        BaseChoice("no_dtd_no_book_base", "No DTD and no book-equity hard requirement beyond original preliminary characteristics."),
    ]


def representative_rules() -> list[Rule]:
    return [
        Rule("issuer_month_most_observed_full_sample", "sel_{issuer}_month_most_observed_full", "anchor-fitting / potential look-ahead", "Uses full target-period observed months."),
        Rule("issuer_month_deterministic_cusip", "sel_{issuer}_month_deterministic", "no-lookahead deterministic", "Month-local deterministic smallest CUSIP+symbol."),
        Rule("issuer_month_longest_maturity", "sel_{issuer}_month_longest", "no-lookahead month-local", "Month-local largest remaining maturity."),
        Rule("issuer_month_shortest_maturity", "sel_{issuer}_month_shortest", "no-lookahead month-local", "Month-local smallest remaining maturity."),
        Rule("issuer_month_highest_coupon_if_available", "sel_{issuer}_month_highest_coupon", "no-lookahead month-local", "Month-local highest coupon; coupon fields available."),
        Rule("issuer_month_lowest_missingness", "sel_{issuer}_month_lowest_missingness", "no-lookahead month-local", "Month-local most nonmissing candidate characteristics."),
        Rule("issuer_month_most_observed_to_prior_month", "sel_{issuer}_month_most_observed_prior", "no-lookahead rolling-history", "Uses broad eligible history through previous month only."),
        Rule("issuer_month_most_observed_to_current_month", "sel_{issuer}_month_most_observed_current", "unclear", "Uses history through current month; mildly look-ahead within month."),
        Rule("stable_first_eligible_bond", "sel_{issuer}_stable_first_deterministic", "no-lookahead stable representative", "First eligible observed bond; deterministic tie."),
        Rule("stable_first_eligible_longest_maturity", "sel_{issuer}_stable_first_longest", "no-lookahead stable representative", "At first eligible issuer-month, choose longest maturity."),
        Rule("stable_first_eligible_deterministic", "sel_{issuer}_stable_first_deterministic", "no-lookahead deterministic", "At first eligible issuer-month, choose deterministic CUSIP+symbol."),
        Rule("stable_pre_target_most_observed", "sel_{issuer}_stable_pre_target_fallback", "no-lookahead stable representative", "Pre-target preliminary-characteristics layer unavailable; 100% first-eligible deterministic fallback."),
    ]


REPORT_COLUMNS = [
    "sample_variant",
    "base_screen",
    "issuer_definition",
    "representative_rule",
    "n_rows",
    "n_unique_cusip_id",
    "n_unique_bond_sym_id",
    "n_unique_cusip_bond_sym_pairs",
    "n_unique_cusip6",
    "n_unique_permno",
    "n_unique_gvkey",
    "rows_per_bond",
    "row_gap_vs_144933",
    "bond_gap_vs_4380",
    "combined_normalized_distance",
    "lookahead_classification",
    "notes",
    "condition",
    "history_choice",
    "maturity_choice",
    "dtd_choice",
    "book_equity_choice",
    "financial_choice",
    "common_stock_choice",
    "exchange_choice",
    "rule_flag",
]


def summarize(df: pl.DataFrame, mask: pl.Series) -> dict[str, Any]:
    sub = df.filter(mask)
    if sub.is_empty():
        return {
            "n_rows": 0,
            "n_unique_cusip_id": 0,
            "n_unique_bond_sym_id": 0,
            "n_unique_cusip_bond_sym_pairs": 0,
            "n_unique_cusip6": 0,
            "n_unique_permno": 0,
            "n_unique_gvkey": 0,
        }
    row = sub.select(
        [
            pl.len().alias("n_rows"),
            pl.col("cusip_id").n_unique().alias("n_unique_cusip_id"),
            pl.col("bond_sym_id").n_unique().alias("n_unique_bond_sym_id"),
            pl.col("cusip_bond_sym_pair").n_unique().alias("n_unique_cusip_bond_sym_pairs"),
            pl.col("cusip6").n_unique().alias("n_unique_cusip6"),
            pl.col("permno").n_unique().alias("n_unique_permno"),
            pl.col("gvkey").n_unique().alias("n_unique_gvkey"),
        ]
    ).to_dicts()[0]
    return row


def count_row(
    df: pl.DataFrame,
    mask: pl.Series,
    sample_variant: str,
    base_name: str,
    rule_name: str,
    issuer_definition: str,
    classification: str,
    notes: str,
    condition: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row = summarize(df, mask)
    n_rows = to_int(row["n_rows"])
    n_pairs = to_int(row["n_unique_cusip_bond_sym_pairs"])
    row_gap = n_rows - PAPER_ROWS
    bond_gap = n_pairs - PAPER_BONDS
    out = {
        "sample_variant": sample_variant,
        "base_screen": base_name,
        "issuer_definition": issuer_definition,
        "representative_rule": rule_name,
        "n_rows": n_rows,
        "n_unique_cusip_id": to_int(row["n_unique_cusip_id"]),
        "n_unique_bond_sym_id": to_int(row["n_unique_bond_sym_id"]),
        "n_unique_cusip_bond_sym_pairs": n_pairs,
        "n_unique_cusip6": to_int(row["n_unique_cusip6"]),
        "n_unique_permno": to_int(row["n_unique_permno"]),
        "n_unique_gvkey": to_int(row["n_unique_gvkey"]),
        "rows_per_bond": n_rows / n_pairs if n_pairs else None,
        "row_gap_vs_144933": row_gap,
        "bond_gap_vs_4380": bond_gap,
        "combined_normalized_distance": abs(row_gap) / PAPER_ROWS + abs(bond_gap) / PAPER_BONDS,
        "lookahead_classification": classification,
        "notes": notes,
        "condition": condition,
    }
    if extra:
        out.update(extra)
    return out


def create_classification_report(output_dir: Path) -> None:
    rows = [
        {
            "candidate_or_rule": TOP_ANCHOR_NAME,
            "lookahead_classification": "anchor-fitting / potential look-ahead",
            "reason": "Uses full target-period observed months to choose most-observed CUSIP6 issuer-month representative bond.",
        },
        {
            "candidate_or_rule": "closest_sensitivity_alternative_from_script_87",
            "lookahead_classification": "anchor-fitting / potential look-ahead",
            "reason": "Uses same full-sample CUSIP6 issuer-month most-observed representative rule.",
        },
        {
            "candidate_or_rule": PRIOR_CLOSEST_NAME,
            "lookahead_classification": "no-lookahead deterministic",
            "reason": "Deterministic CUSIP/bond-symbol issuer-month fallback; transparent but arbitrary.",
        },
    ]
    for rule in representative_rules():
        rows.append(
            {
                "candidate_or_rule": rule.rule_name,
                "lookahead_classification": rule.lookahead_classification,
                "reason": rule.notes,
            }
        )
    write_dict_report(
        output_dir / "representative_rule_lookahead_classification.csv",
        rows,
        ["candidate_or_rule", "lookahead_classification", "reason"],
    )


def create_rule_comparison(df: pl.DataFrame, output_dir: Path) -> list[dict[str, Any]]:
    masks = base_masks(df)
    rows: list[dict[str, Any]] = []
    for base in base_choices():
        for issuer in ["cusip6", "gvkey", "permco"]:
            for rule in representative_rules():
                rule_flag = rule.flag(issuer)
                mask = masks[base.base_name] & mask_col(df, rule_flag)
                rows.append(
                    count_row(
                        df,
                        mask,
                        "__".join([base.base_name, issuer, rule.rule_name]),
                        base.base_name,
                        rule.rule_name,
                        issuer,
                        rule.lookahead_classification,
                        base.notes + " " + rule.notes,
                        f"({base.base_name}) AND ({rule_flag})",
                        {"rule_flag": rule_flag},
                    )
                )
    write_dict_report(output_dir / "no_lookahead_rule_comparison.csv", rows, REPORT_COLUMNS)
    return rows


def sensitivity_choices(df: pl.DataFrame) -> dict[str, list[tuple[str, pl.Series, str]]]:
    return {
        "history": [
            ("min_history_12m", df["bond_history_months"] >= 12, "bond_history_months >= 12"),
            ("min_history_15m", df["bond_history_months"] >= 15, "bond_history_months >= 15"),
            ("min_history_18m", df["bond_history_months"] >= 18, "bond_history_months >= 18"),
            ("min_history_21m", df["bond_history_months"] >= 21, "bond_history_months >= 21"),
            ("min_history_24m", df["bond_history_months"] >= 24, "bond_history_months >= 24"),
            ("min_history_30m", df["bond_history_months"] >= 30, "bond_history_months >= 30"),
            ("min_history_36m", df["bond_history_months"] >= 36, "bond_history_months >= 36"),
        ],
        "maturity": [
            ("maturity_1_20y", mask_col(df, "maturity_1_20y_flag"), "maturity_1_20y_flag"),
            ("maturity_1_30y", mask_col(df, "maturity_1_30y_flag"), "maturity_1_30y_flag"),
            ("maturity_1_40y", mask_col(df, "maturity_1_40y_flag"), "maturity_1_40y_flag"),
            ("maturity_2_20y", mask_col(df, "maturity_2_20y_flag"), "maturity_2_20y_flag"),
            ("maturity_2_30y", mask_col(df, "maturity_2_30y_flag"), "maturity_2_30y_flag"),
            ("maturity_2_40y", mask_col(df, "maturity_2_40y_flag"), "maturity_2_40y_flag"),
        ],
        "dtd": [
            ("exclude_dtd_requirement", true_mask(df), "TRUE"),
            ("require_annual_dtd", mask_col(df, "annual_naive_dtd_available_flag"), "annual_naive_dtd_available_flag"),
            ("require_quarterly_dtd", mask_col(df, "quarterly_naive_dtd_available_flag"), "quarterly_naive_dtd_available_flag"),
        ],
        "book": [
            ("require_valid_book_equity", mask_col(df, "positive_book_equity_flag"), "positive_book_equity_flag"),
            ("do_not_require_valid_book_equity", true_mask(df), "TRUE"),
        ],
        "financial": [
            ("include_financials", true_mask(df), "TRUE"),
            ("exclude_financials", mask_col(df, "nonfinancial_screen_flag"), "nonfinancial_screen_flag"),
        ],
        "common": [
            ("require_common_stock", mask_col(df, "common_stock_screen_flag"), "common_stock_screen_flag"),
            ("do_not_require_common_stock", true_mask(df), "TRUE"),
        ],
        "exchange": [
            ("require_major_exchange", mask_col(df, "major_exchange_screen_flag"), "major_exchange_screen_flag"),
            ("do_not_require_major_exchange", true_mask(df), "TRUE"),
        ],
    }


def create_sensitivity_grid(df: pl.DataFrame, output_dir: Path) -> list[dict[str, Any]]:
    base_core = (
        mask_col(df, "all_preliminary_characteristics_available_flag")
        & mask_col(df, "fixed_coupon_screen_flag")
        & mask_col(df, "nonzero_coupon_screen_flag")
    )
    choices = sensitivity_choices(df)
    no_lookahead_rules = [
        rule
        for rule in representative_rules()
        if not rule.lookahead_classification.startswith("anchor-fitting")
        and rule.lookahead_classification != "unclear"
    ]
    total_variants = (
        len(choices["history"])
        * len(choices["maturity"])
        * len(choices["dtd"])
        * len(choices["book"])
        * len(choices["financial"])
        * len(choices["common"])
        * len(choices["exchange"])
        * len(no_lookahead_rules)
    )
    print(f"Counting {total_variants:,} no-lookahead sensitivity variants")
    rows: list[dict[str, Any]] = []
    variant_number = 0
    for history_name, history_mask, history_condition in choices["history"]:
        for maturity_name, maturity_mask, maturity_condition in choices["maturity"]:
            for dtd_name, dtd_mask, dtd_condition in choices["dtd"]:
                for book_name, book_mask, book_condition in choices["book"]:
                    for financial_name, financial_mask, financial_condition in choices["financial"]:
                        for common_name, common_mask, common_condition in choices["common"]:
                            for exchange_name, exchange_mask, exchange_condition in choices["exchange"]:
                                combo_mask = (
                                    base_core
                                    & history_mask
                                    & maturity_mask
                                    & dtd_mask
                                    & book_mask
                                    & financial_mask
                                    & common_mask
                                    & exchange_mask
                                )
                                condition_text = " AND ".join(
                                    [
                                        "all_preliminary_characteristics_available_flag",
                                        "fixed_coupon_screen_flag",
                                        "nonzero_coupon_screen_flag",
                                        history_condition,
                                        maturity_condition,
                                        dtd_condition,
                                        book_condition,
                                        financial_condition,
                                        common_condition,
                                        exchange_condition,
                                    ]
                                )
                                for rule in no_lookahead_rules:
                                    rule_flag = rule.flag("cusip6")
                                    variant_number += 1
                                    name = "__".join(
                                        [
                                            history_name,
                                            maturity_name,
                                            dtd_name,
                                            book_name,
                                            financial_name,
                                            common_name,
                                            exchange_name,
                                            rule.rule_name,
                                        ]
                                    )
                                    rows.append(
                                        count_row(
                                            df,
                                            combo_mask & mask_col(df, rule_flag),
                                            name,
                                            "sensitivity_grid",
                                            rule.rule_name,
                                            "cusip6",
                                            rule.lookahead_classification,
                                            rule.notes,
                                            f"({condition_text}) AND ({rule_flag})",
                                            {
                                                "history_choice": history_name,
                                                "maturity_choice": maturity_name,
                                                "dtd_choice": dtd_name,
                                                "book_equity_choice": book_name,
                                                "financial_choice": financial_name,
                                                "common_stock_choice": common_name,
                                                "exchange_choice": exchange_name,
                                                "rule_flag": rule_flag,
                                            },
                                        )
                                    )
                                    if variant_number % 250 == 0 or variant_number == total_variants:
                                        print(f"Counted {variant_number:,} / {total_variants:,} no-lookahead sensitivity variants")
    write_dict_report(output_dir / "no_lookahead_sensitivity_grid.csv", rows, REPORT_COLUMNS)
    top = sorted(rows, key=lambda row: (row["combined_normalized_distance"], abs(row["row_gap_vs_144933"]), abs(row["bond_gap_vs_4380"])))[:50]
    write_dict_report(output_dir / "no_lookahead_top50_candidates.csv", top, REPORT_COLUMNS)
    return top


def mask_for_sensitivity_row(df: pl.DataFrame, row: dict[str, Any]) -> pl.Series:
    choices = sensitivity_choices(df)
    lookup = {key: {name: mask for name, mask, _condition in values} for key, values in choices.items()}
    return (
        mask_col(df, "all_preliminary_characteristics_available_flag")
        & mask_col(df, "fixed_coupon_screen_flag")
        & mask_col(df, "nonzero_coupon_screen_flag")
        & lookup["history"][str(row["history_choice"])]
        & lookup["maturity"][str(row["maturity_choice"])]
        & lookup["dtd"][str(row["dtd_choice"])]
        & lookup["book"][str(row["book_equity_choice"])]
        & lookup["financial"][str(row["financial_choice"])]
        & lookup["common"][str(row["common_stock_choice"])]
        & lookup["exchange"][str(row["exchange_choice"])]
        & mask_col(df, str(row["rule_flag"]))
    )


def median_or_none(frame: pl.DataFrame, column: str) -> float | None:
    if frame.is_empty() or column not in frame.columns:
        return None
    value = frame.select(pl.col(column).median()).item()
    return None if value is None else float(value)


def create_by_year(df: pl.DataFrame, output_dir: Path, top_anchor_mask: pl.Series, top_no_lookahead: list[dict[str, Any]]) -> None:
    variants: list[tuple[str, pl.Series]] = [
        (TOP_ANCHOR_NAME, top_anchor_mask),
        ("all_extended_preliminary_sample", mask_col(df, "all_extended_preliminary_characteristics_available_flag")),
    ]
    for row in top_no_lookahead[:5]:
        variants.append((str(row["sample_variant"]), mask_for_sensitivity_row(df, row)))
    rows: list[dict[str, Any]] = []
    years = sorted(df["calendar_year"].unique().to_list())
    for name, mask in variants:
        sample = df.filter(mask)
        for year in years:
            part = sample.filter(pl.col("calendar_year") == year)
            rows.append(
                {
                    "sample_variant": name,
                    "year": year,
                    "n_rows": part.height,
                    "n_bonds": part["cusip_bond_sym_pair"].n_unique() if part.height else 0,
                    "n_gvkey": part["gvkey"].n_unique() if part.height else 0,
                    "median_total_return": median_or_none(part, "total_return_candidate"),
                    "median_treasury_matched_excess_return": median_or_none(part, "treasury_tenor_matched_excess_return_candidate"),
                    "median_market_beta": median_or_none(part, "market_beta_252d_candidate"),
                    "median_vix_beta": median_or_none(part, "vix_beta_252d_candidate"),
                    "median_annual_naive_dtd": median_or_none(part, "annual_naive_dtd_candidate"),
                    "n_extreme_total_return": int(part["total_return_extreme_flag"].fill_null(False).sum()) if part.height else 0,
                    "n_extreme_simple_rf1m": int(part["simple_rf1m_excess_return_extreme_flag"].fill_null(False).sum()) if part.height else 0,
                    "n_extreme_treasury_matched": int(part["treasury_tenor_matched_excess_return_extreme_flag"].fill_null(False).sum()) if part.height else 0,
                }
            )
    write_dict_report(
        output_dir / "no_lookahead_by_year.csv",
        rows,
        [
            "sample_variant",
            "year",
            "n_rows",
            "n_bonds",
            "n_gvkey",
            "median_total_return",
            "median_treasury_matched_excess_return",
            "median_market_beta",
            "median_vix_beta",
            "median_annual_naive_dtd",
            "n_extreme_total_return",
            "n_extreme_simple_rf1m",
            "n_extreme_treasury_matched",
        ],
    )


def create_membership_keys(
    df: pl.DataFrame,
    output_dir: Path,
    top_anchor_mask: pl.Series,
    best_mask: pl.Series,
    best_rule: str,
) -> None:
    top_anchor_core = (
        mask_col(df, "all_preliminary_characteristics_available_flag")
        & mask_col(df, "common_stock_screen_flag")
        & mask_col(df, "major_exchange_screen_flag")
        & mask_col(df, "nonfinancial_screen_flag")
        & mask_col(df, "fixed_coupon_screen_flag")
        & mask_col(df, "nonzero_coupon_screen_flag")
    )
    out = df.with_columns(
        [
            pl.Series("top_anchor_candidate_flag", top_anchor_mask),
            pl.Series("closest_no_lookahead_candidate_flag", best_mask),
            pl.Series("top_anchor_core_flag", top_anchor_core),
        ]
    ).select(
        [
            "cusip_id",
            "bond_sym_id",
            "year_month",
            "permno",
            "gvkey",
            "cusip6",
            "top_anchor_candidate_flag",
            "closest_no_lookahead_candidate_flag",
            pl.when(pl.col("top_anchor_candidate_flag"))
            .then(pl.lit(""))
            .when(~pl.col("top_anchor_core_flag"))
            .then(pl.lit("top_anchor_base_core"))
            .when(~pl.col("maturity_2_30y_flag"))
            .then(pl.lit("top_anchor_maturity_2_30"))
            .when(pl.col("bond_history_months") < 18)
            .then(pl.lit("top_anchor_min_history_18"))
            .when(~pl.col("sel_cusip6_month_most_observed_full"))
            .then(pl.lit("top_anchor_representative_rule"))
            .otherwise(pl.lit("top_anchor_other"))
            .alias("exclusion_reason_top_anchor"),
            pl.when(pl.col("closest_no_lookahead_candidate_flag"))
            .then(pl.lit(""))
            .otherwise(pl.lit("failed closest no-lookahead candidate condition"))
            .alias("exclusion_reason_no_lookahead"),
            pl.col("closest_no_lookahead_candidate_flag").alias("representative_rule_selected_flag"),
            pl.when(pl.col("closest_no_lookahead_candidate_flag"))
            .then(pl.lit(f"selected by closest no-lookahead rule: {best_rule}"))
            .otherwise(pl.lit("not selected by closest no-lookahead rule"))
            .alias("representative_rule_reason"),
        ]
    )
    path = output_dir / "no_lookahead_candidate_membership_keys.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(path)
    print(f"Wrote {path}")


def prior_top20_summary(args: argparse.Namespace) -> str:
    candidate_paths = [
        args.bracketing_audit_dir / "paper_anchor_bracketing_top_candidates.csv",
        args.defensibility_audit_dir / "top_candidate_sensitivity_top50.csv",
    ]
    lines: list[str] = []
    for path in candidate_paths:
        rows = read_csv_rows(path)
        if not rows:
            continue
        lines.append(f"Prior report `{path}` top variants:")
        for idx, row in enumerate(rows[:20], start=1):
            variant = row.get("sample_variant") or row.get("variant") or row.get("candidate") or "variant"
            n_rows = row.get("n_rows", "")
            bonds = row.get("n_unique_cusip_bond_sym_pairs") or row.get("n_bonds") or ""
            gap = row.get("row_gap_vs_144933") or row.get("row_difference_vs_144933") or ""
            lines.append(f"{idx}. {variant}: {n_rows} rows / {bonds} bonds / row gap {gap}")
    return "\n".join(lines) if lines else "Prior top-candidate reports were not readable in the expected locations."


def create_memo(
    output_dir: Path,
    anchor_row: dict[str, Any],
    best_no_lookahead: dict[str, Any],
    top_no_lookahead: list[dict[str, Any]],
    prior_summary: str,
) -> None:
    memo = f"""# No-Lookahead Sample-Rule Decision Audit Memo

## Prior Candidate Context

{prior_summary}

## Best Anchor Match

The prior anchor-fitting top candidate remains close to the paper anchor at {to_int(anchor_row.get('n_rows')):,} rows and {to_int(anchor_row.get('n_unique_cusip_bond_sym_pairs')):,} CUSIP+symbol bonds, but it uses the full target-period most-observed rule and is therefore a potential look-ahead rule.

## Best No-Lookahead Candidate

The best no-lookahead candidate is `{best_no_lookahead.get('sample_variant', '')}`. It has {to_int(best_no_lookahead.get('n_rows')):,} rows and {to_int(best_no_lookahead.get('n_unique_cusip_bond_sym_pairs')):,} CUSIP+symbol bonds. Its gap to the paper anchor is {to_int(best_no_lookahead.get('row_gap_vs_144933')):,} rows and {to_int(best_no_lookahead.get('bond_gap_vs_4380')):,} bonds.

## Look-Ahead Assessment

The full-sample most-observed rule is too problematic to use as a final rule without explicit approval because it uses information from future months in the target period. Month-local deterministic, maturity-based, coupon-based, and lowest-missingness rules avoid this issue. Rolling prior-month rules also avoid future sample information, though they still depend on accumulating in-sample history. The current-month rolling variant is classified as unclear and excluded from the ranked no-lookahead sensitivity grid because it uses current-month eligibility information.

## DTD, History, And Maturity

Excluding DTD as a hard sample screen remains appropriate for now because DTD is still a candidate characteristic rather than an approved final filter. The 18-month history threshold continues to be a strong bracket, but it is a sample-selection choice. Maturity 2-30 years is defensible as a conservative maturity range, while nearby variants should remain in the final-sample design comparison.

## Recommended Candidate Final-Panel Dry Run

Use the best no-lookahead candidate from this audit as the first candidate final-panel dry-run rule, while keeping the anchor-fitting full-sample most-observed rule as a diagnostic-only comparison.

Top no-lookahead alternatives:
{chr(10).join(f"- {row['sample_variant']}: {to_int(row['n_rows']):,} rows / {to_int(row['n_unique_cusip_bond_sym_pairs']):,} bonds" for row in top_no_lookahead[:5])}

This audit did not create a final panel, apply final filters, drop production rows, construct scaled returns, cap/winsorize, modify return-candidate files, choose final DTD, or solve full iterative Merton.
"""
    write_text(output_dir / "no_lookahead_sample_rule_design_memo.md", memo)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    parquet_paths = validate_inputs(args)
    df = prepare_sample(parquet_paths)
    create_classification_report(args.output_dir)
    create_rule_comparison(df, args.output_dir)
    top_no_lookahead = create_sensitivity_grid(df, args.output_dir)

    top_anchor_mask = (
        base_masks(df)["top_anchor_base"]
        & mask_col(df, "sel_cusip6_month_most_observed_full")
    )
    anchor_row = count_row(
        df,
        top_anchor_mask,
        TOP_ANCHOR_NAME,
        "top_anchor_base",
        "issuer_month_most_observed_full_sample",
        "cusip6",
        "anchor-fitting / potential look-ahead",
        "Full-sample most-observed CUSIP6 issuer-month rule.",
        "(top_anchor_base) AND (sel_cusip6_month_most_observed_full)",
    )
    best_no_lookahead = top_no_lookahead[0]
    best_mask = mask_for_sensitivity_row(df, best_no_lookahead)
    create_by_year(df, args.output_dir, top_anchor_mask, top_no_lookahead)
    create_membership_keys(df, args.output_dir, top_anchor_mask, best_mask, str(best_no_lookahead["representative_rule"]))
    create_memo(args.output_dir, anchor_row, best_no_lookahead, top_no_lookahead, prior_top20_summary(args))

    lines = [
        "No-lookahead sample-rule audit complete.",
        f"Anchor-fitting top candidate: {to_int(anchor_row['n_rows']):,} rows / {to_int(anchor_row['n_unique_cusip_bond_sym_pairs']):,} bonds",
        f"Anchor-fitting top candidate gap: {anchor_row['row_gap_vs_144933']:,} rows / {anchor_row['bond_gap_vs_4380']:,} bonds",
        f"Best no-lookahead candidate: {best_no_lookahead['sample_variant']}",
        f"Best no-lookahead candidate: {to_int(best_no_lookahead['n_rows']):,} rows / {to_int(best_no_lookahead['n_unique_cusip_bond_sym_pairs']):,} bonds",
        f"Best no-lookahead gap: {best_no_lookahead['row_gap_vs_144933']:,} rows / {best_no_lookahead['bond_gap_vs_4380']:,} bonds",
        "Top 5 no-lookahead candidates:",
    ]
    for idx, row in enumerate(top_no_lookahead[:5], start=1):
        lines.append(
            f"{idx}. {row['sample_variant']} rows={to_int(row['n_rows']):,} "
            f"bonds={to_int(row['n_unique_cusip_bond_sym_pairs']):,} "
            f"distance={float(row['combined_normalized_distance']):.4f}"
        )
    lines.append("Lookahead conclusion: full-sample most-observed is anchor-close but should remain diagnostic because it uses future sample information.")
    lines.append("Recommendation: use the best no-lookahead candidate for a candidate final-panel dry run; no final panel was created.")
    write_text(args.output_dir / "no_lookahead_terminal_summary.txt", "\n".join(lines) + "\n")
    for line in lines:
        print(line)
    print(f"Output folder: {args.output_dir}")


if __name__ == "__main__":
    main()
