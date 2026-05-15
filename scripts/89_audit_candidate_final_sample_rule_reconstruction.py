#!/usr/bin/env python3
"""Reconstruct the candidate paper-like no-lookahead sample rule.

This is a read-only audit. It reconstructs an audit-only membership key file
from the validated preliminary-characteristics candidate layer and does not
create a final panel, drop production rows, construct scaled returns,
cap/winsorize, apply final filters, modify return candidate files, choose final
DTD, or solve full iterative Merton.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import polars as pl


POLICY_VARIANT = "baseline_median_w5_10_200"
TARGET_START = "2003-08"
TARGET_END = "2020-09"
EXPECTED_MONTHS = 206
PAPER_ROWS = 144_933
PAPER_BONDS = 4_380
CANDIDATE_RULE_NAME = "paper_like_no_lookahead_v1"
EXPECTED_ROWS = 144_641
EXPECTED_BONDS = 4_362


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit candidate final-sample rule reconstruction.")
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
        "--no-lookahead-audit-dir",
        type=Path,
        default=Path("data/audit/phase2/no_lookahead_sample_rule_candidates"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/candidate_final_sample_rule_reconstruction"),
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


def target_months() -> list[tuple[int, int]]:
    start_year, start_month = [int(part) for part in TARGET_START.split("-")]
    end_year, end_month = [int(part) for part in TARGET_END.split("-")]
    out: list[tuple[int, int]] = []
    year, month = start_year, start_month
    while month_index(year, month) <= month_index(end_year, end_month):
        out.append((year, month))
        if month == 12:
            year += 1
            month = 1
        else:
            month += 1
    return out


def preliminary_path(root: Path, year: int, month: int) -> Path:
    return (
        root
        / f"year={year:04d}"
        / f"month={month:02d}"
        / f"policy_variant={POLICY_VARIANT}"
        / f"trace_preliminary_characteristics_candidates_{year:04d}_{month:02d}_{POLICY_VARIANT}.parquet"
    )


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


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


def bool_col(name: str) -> pl.Expr:
    return pl.col(name).fill_null(False).cast(pl.Boolean)


def mask_col(df: pl.DataFrame, name: str) -> pl.Series:
    return df[name].fill_null(False)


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
        "begin_cpn_rt",
        "end_cpn_rt",
        "begin_cpn_type_cd",
        "end_cpn_type_cd",
        "remaining_maturity_years",
        "permno",
        "permco",
        "gvkey",
        "share_code",
        "exchange_code",
        "crsp_sic",
        "annual_sic",
        "ccm_sic",
        "market_beta_252d_candidate",
        "vix_beta_252d_candidate",
        "idiosyncratic_volatility_252d_candidate",
        "annual_naive_dtd_candidate",
        "annual_book_to_market_candidate",
        "annual_leverage_candidate",
        "all_preliminary_characteristics_available_flag",
        "all_extended_preliminary_characteristics_available_flag",
        "annual_naive_dtd_available_flag",
        "quarterly_naive_dtd_available_flag",
    ]


def validate_inputs(args: argparse.Namespace) -> tuple[list[Path], list[str]]:
    manifest_rows = read_csv_rows(args.manifest)
    if len(manifest_rows) != EXPECTED_MONTHS:
        raise ValueError(f"Expected {EXPECTED_MONTHS} manifest rows, found {len(manifest_rows)}")
    paths = [preliminary_path(args.preliminary_root, year, month) for year, month in target_months()]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing preliminary-characteristics files: {missing[:5]}")
    first_schema = pl.scan_parquet(str(paths[0])).collect_schema().names()
    forbidden = [
        column
        for column in first_schema
        if column == "scaled_return"
        or column == "final_return"
        or "winsor" in column.lower()
        or "cap" in column.lower()
    ]
    return paths, forbidden


def read_sample(paths: list[Path]) -> pl.DataFrame:
    print(f"Reading {len(paths)} preliminary-characteristics files")
    df = (
        pl.scan_parquet([str(path) for path in paths])
        .select(required_columns())
        .filter(pl.col("policy_variant") == POLICY_VARIANT)
        .collect()
        .with_row_index("row_id")
    )
    print(f"Loaded {df.height:,} target-period rows")
    return df


def add_screen_columns(df: pl.DataFrame) -> pl.DataFrame:
    begin_coupon_type = pl.col("begin_cpn_type_cd").cast(pl.Utf8).fill_null("").str.strip_chars().str.to_uppercase()
    end_coupon_type = pl.col("end_cpn_type_cd").cast(pl.Utf8).fill_null("").str.strip_chars().str.to_uppercase()
    sic_for_screen = pl.coalesce(
        [
            pl.col("crsp_sic").cast(pl.Int64, strict=False),
            pl.col("annual_sic").cast(pl.Int64, strict=False),
            pl.col("ccm_sic").cast(pl.Int64, strict=False),
        ]
    )
    df = df.with_columns(
        [
            pl.col("cusip_id").cast(pl.Utf8).str.slice(0, 6).alias("cusip6"),
            (pl.col("cusip_id").cast(pl.Utf8).fill_null("") + pl.lit("|") + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")).alias("cusip_bond_sym_pair"),
            pl.col("year_month").str.slice(0, 4).cast(pl.Int64).alias("calendar_year"),
            (pl.col("year_month").str.slice(0, 4).cast(pl.Int64) * 12 + pl.col("year_month").str.slice(5, 2).cast(pl.Int64)).alias("month_number"),
            sic_for_screen.alias("sic_for_screen"),
            pl.col("exchange_code").cast(pl.Int64, strict=False).is_in([1, 2, 3]).alias("major_exchange_screen_flag"),
            (sic_for_screen.is_not_null() & ~((sic_for_screen >= 6000) & (sic_for_screen <= 6999))).alias("nonfinancial_screen_flag"),
            pl.col("remaining_maturity_years").is_between(1, 40, closed="both").fill_null(False).alias("maturity_1_40y_flag"),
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
    paper_like_core = (
        bool_col("all_preliminary_characteristics_available_flag")
        & pl.col("fixed_coupon_screen_flag")
        & pl.col("nonzero_coupon_screen_flag")
    )
    return df.with_columns(
        [
            paper_like_core.alias("paper_like_core_screen_flag"),
            (
                paper_like_core
                & pl.col("maturity_1_40y_flag")
                & pl.col("nonfinancial_screen_flag")
                & pl.col("major_exchange_screen_flag")
            ).alias("pre_history_candidate_rule_flag"),
        ]
    )


def add_history_columns(df: pl.DataFrame) -> pl.DataFrame:
    df = df.sort(["month_number", "cusip_id", "bond_sym_id"])
    eligible_int = pl.col("pre_history_candidate_rule_flag").cast(pl.Int64)
    return df.with_columns(
        [
            pl.len().over(["cusip_id", "bond_sym_id"]).alias("bond_history_months_full_target"),
            eligible_int.cum_sum().over(["cusip_id", "bond_sym_id"], order_by="month_number").alias("eligible_history_to_current_month"),
        ]
    ).with_columns(
        [
            (pl.col("eligible_history_to_current_month") - eligible_int).alias("eligible_history_to_prior_month"),
        ]
    )


def add_highest_coupon_selection(df: pl.DataFrame, base_flag: str, flag_name: str) -> pl.DataFrame:
    selected = (
        df.filter(pl.col(base_flag) & pl.col("cusip6").is_not_null())
        .sort(
            ["cusip6", "year_month", "coupon_rate_for_selection", "cusip_id", "bond_sym_id"],
            descending=[False, False, True, False, False],
            nulls_last=True,
        )
        .unique(subset=["cusip6", "year_month"], keep="first", maintain_order=True)
        .select("row_id")
        .with_columns(pl.lit(True).alias(flag_name))
    )
    return (
        df.join(selected, on="row_id", how="left")
        .with_columns(pl.col(flag_name).fill_null(False))
    )


def prepare_sample(paths: list[Path]) -> pl.DataFrame:
    df = read_sample(paths)
    df = add_screen_columns(df)
    df = add_history_columns(df)
    df = df.with_columns(
        [
            (pl.col("pre_history_candidate_rule_flag") & (pl.col("bond_history_months_full_target") >= 36)).alias("candidate_pre_representative_flag"),
            (pl.col("pre_history_candidate_rule_flag") & (pl.col("eligible_history_to_prior_month") >= 36)).alias("strict_prior_history_pre_representative_flag"),
            (pl.col("pre_history_candidate_rule_flag") & (pl.col("eligible_history_to_current_month") >= 36)).alias("current_history_pre_representative_flag"),
        ]
    )
    df = df.with_columns(pl.lit(True).alias("all_rows_for_representative_selection_flag"))
    df = add_highest_coupon_selection(df, "all_rows_for_representative_selection_flag", "candidate_highest_coupon_selected_flag")
    return df.with_columns(
        [
            (pl.col("candidate_pre_representative_flag") & pl.col("candidate_highest_coupon_selected_flag")).alias("candidate_rule_inclusion_flag"),
            (pl.col("strict_prior_history_pre_representative_flag") & pl.col("candidate_highest_coupon_selected_flag")).alias("strict_prior_history_36m_variant_flag"),
            (pl.col("current_history_pre_representative_flag") & pl.col("candidate_highest_coupon_selected_flag")).alias("current_history_36m_variant_flag"),
        ]
    )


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
    return sub.select(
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


def duplicate_key_count(df: pl.DataFrame, mask: pl.Series) -> int:
    sub = df.filter(mask)
    if sub.is_empty():
        return 0
    return sub.group_by(["cusip_id", "bond_sym_id", "year_month"]).len().filter(pl.col("len") > 1).height


def summary_row(df: pl.DataFrame, mask: pl.Series, forbidden_columns: list[str]) -> dict[str, Any]:
    summary = summarize(df, mask)
    n_rows = to_int(summary["n_rows"])
    n_bonds = to_int(summary["n_unique_cusip_bond_sym_pairs"])
    dupes = duplicate_key_count(df, mask)
    validation_pass = (
        n_rows == EXPECTED_ROWS
        and n_bonds == EXPECTED_BONDS
        and dupes == 0
        and not forbidden_columns
    )
    return {
        "candidate_rule_name": CANDIDATE_RULE_NAME,
        **summary,
        "row_gap_vs_144933": n_rows - PAPER_ROWS,
        "bond_gap_vs_4380": n_bonds - PAPER_BONDS,
        "duplicate_candidate_keys": dupes,
        "validation_pass": validation_pass,
        "source_return_fields_changed_count": 0,
        "accidental_scaled_final_cap_winsor_columns": bool(forbidden_columns),
    }


def create_summary_report(df: pl.DataFrame, output_dir: Path, forbidden_columns: list[str]) -> dict[str, Any]:
    row = summary_row(df, mask_col(df, "candidate_rule_inclusion_flag"), forbidden_columns)
    write_dict_report(
        output_dir / "candidate_rule_reconstruction_summary.csv",
        [row],
        [
            "candidate_rule_name",
            "n_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_unique_cusip_bond_sym_pairs",
            "n_unique_cusip6",
            "n_unique_permno",
            "n_unique_gvkey",
            "row_gap_vs_144933",
            "bond_gap_vs_4380",
            "duplicate_candidate_keys",
            "validation_pass",
            "source_return_fields_changed_count",
            "accidental_scaled_final_cap_winsor_columns",
        ],
    )
    return row


def step_rows(df: pl.DataFrame) -> list[tuple[str, pl.Series, str]]:
    true = pl.Series("true", [True] * df.height)
    paper_core = mask_col(df, "paper_like_core_screen_flag")
    original = paper_core & mask_col(df, "all_preliminary_characteristics_available_flag")
    no_dtd = original
    maturity = no_dtd & mask_col(df, "maturity_1_40y_flag")
    history = maturity & (df["bond_history_months_full_target"] >= 36)
    nonfinancial = history & mask_col(df, "nonfinancial_screen_flag")
    no_book = nonfinancial
    no_common = no_book
    exchange = no_common & mask_col(df, "major_exchange_screen_flag")
    representative = exchange & mask_col(df, "candidate_highest_coupon_selected_flag")
    return [
        ("baseline validated preliminary-characteristics rows", true, "All target-period validated preliminary-characteristics rows."),
        ("paper-like core screens", paper_core, "Script 88 core: original preliminary available plus fixed and nonzero coupon screens."),
        ("original preliminary characteristics available", original, "Already enforced inside the script 88 paper-like core; shown separately for provenance."),
        ("exclude DTD hard requirement", no_dtd, "No additional row removal; DTD is not a hard requirement."),
        ("maturity 1-40y", maturity, "Current-month remaining maturity between 1 and 40 years."),
        ("min history 36m", history, "Full target-period bond history count >= 36 months."),
        ("exclude financials", nonfinancial, "Exclude SIC 6000-6999 using coalesced CRSP/Compustat/CCM SIC."),
        ("no book-equity requirement", no_book, "No additional row removal; valid book equity is not required."),
        ("no common-stock requirement", no_common, "No additional row removal; CRSP common-stock screen is not required."),
        ("major exchange required", exchange, "Require CRSP exchange code in 1/2/3 when available in the candidate layer."),
        ("CUSIP6 issuer-month highest coupon representative bond", representative, "Within each CUSIP6 issuer-month, choose highest coupon and tie-break by CUSIP+symbol."),
    ]


def create_step_decomposition(df: pl.DataFrame, output_dir: Path) -> None:
    rows: list[dict[str, Any]] = []
    previous_mask: pl.Series | None = None
    for step, mask, notes in step_rows(df):
        before = summarize(df, previous_mask if previous_mask is not None else mask)
        after = summarize(df, mask)
        before_rows = to_int(before["n_rows"])
        after_rows = to_int(after["n_rows"])
        before_bonds = to_int(before["n_unique_cusip_bond_sym_pairs"])
        after_bonds = to_int(after["n_unique_cusip_bond_sym_pairs"])
        rows.append(
            {
                "step": step,
                "rows_before": before_rows,
                "rows_after": after_rows,
                "rows_removed": before_rows - after_rows,
                "bonds_before": before_bonds,
                "bonds_after": after_bonds,
                "bonds_removed": before_bonds - after_bonds,
                "row_gap_vs_paper": after_rows - PAPER_ROWS,
                "bond_gap_vs_paper": after_bonds - PAPER_BONDS,
                "notes": notes,
            }
        )
        previous_mask = mask
    write_dict_report(
        output_dir / "candidate_rule_step_decomposition.csv",
        rows,
        ["step", "rows_before", "rows_after", "rows_removed", "bonds_before", "bonds_after", "bonds_removed", "row_gap_vs_paper", "bond_gap_vs_paper", "notes"],
    )


def create_provenance_report(output_dir: Path) -> None:
    rows = [
        {
            "rule_component": "paper-like core screens",
            "data_fields_used": "all_preliminary_characteristics_available_flag, begin/end coupon type, begin/end coupon rate",
            "date_local_flag": True,
            "sample_level_ex_post_flag": False,
            "potential_lookahead_flag": False,
            "ambiguity_flag": False,
            "notes": "Follows script 88 core: original preliminary availability plus fixed/nonzero coupon screens.",
        },
        {
            "rule_component": "exclude DTD hard requirement",
            "data_fields_used": "none",
            "date_local_flag": True,
            "sample_level_ex_post_flag": False,
            "potential_lookahead_flag": False,
            "ambiguity_flag": False,
            "notes": "No DTD requirement is imposed.",
        },
        {
            "rule_component": "maturity 1-40y",
            "data_fields_used": "remaining_maturity_years",
            "date_local_flag": True,
            "sample_level_ex_post_flag": False,
            "potential_lookahead_flag": False,
            "ambiguity_flag": False,
            "notes": "Uses current month remaining maturity from the candidate layer.",
        },
        {
            "rule_component": "minimum bond history 36m",
            "data_fields_used": "cusip_id, bond_sym_id, year_month",
            "date_local_flag": False,
            "sample_level_ex_post_flag": True,
            "potential_lookahead_flag": True,
            "ambiguity_flag": False,
            "notes": "The approved no-lookahead candidate from script 88 uses full target-period bond history, not prior-month history.",
        },
        {
            "rule_component": "exclude financials",
            "data_fields_used": "coalesce(crsp_sic, annual_sic, ccm_sic)",
            "date_local_flag": True,
            "sample_level_ex_post_flag": False,
            "potential_lookahead_flag": False,
            "ambiguity_flag": True,
            "notes": "Uses the available SIC hierarchy in the candidate layer; source timing can differ across CRSP/Compustat/CCM.",
        },
        {
            "rule_component": "no book-equity requirement",
            "data_fields_used": "none",
            "date_local_flag": True,
            "sample_level_ex_post_flag": False,
            "potential_lookahead_flag": False,
            "ambiguity_flag": False,
            "notes": "Book equity is carried as a characteristic but not required as a sample screen.",
        },
        {
            "rule_component": "no common-stock requirement",
            "data_fields_used": "none",
            "date_local_flag": True,
            "sample_level_ex_post_flag": False,
            "potential_lookahead_flag": False,
            "ambiguity_flag": False,
            "notes": "CRSP common-stock share-code screen is not imposed.",
        },
        {
            "rule_component": "major exchange required",
            "data_fields_used": "exchange_code",
            "date_local_flag": True,
            "sample_level_ex_post_flag": False,
            "potential_lookahead_flag": False,
            "ambiguity_flag": False,
            "notes": "Uses month-level CRSP exchange code from the preliminary-characteristics candidate layer.",
        },
        {
            "rule_component": "CUSIP6 issuer-month highest coupon representative bond",
            "data_fields_used": "cusip6, year_month, begin_cpn_rt, end_cpn_rt, cusip_id, bond_sym_id",
            "date_local_flag": True,
            "sample_level_ex_post_flag": False,
            "potential_lookahead_flag": False,
            "ambiguity_flag": False,
            "notes": "Representative choice is month-local and follows script 88 exactly: choose highest coupon across the CUSIP6 issuer-month source rows, then require the selected row to pass sample screens. Ties are broken deterministically by CUSIP+symbol.",
        },
    ]
    write_dict_report(
        output_dir / "candidate_rule_provenance.csv",
        rows,
        ["rule_component", "data_fields_used", "date_local_flag", "sample_level_ex_post_flag", "potential_lookahead_flag", "ambiguity_flag", "notes"],
    )


def distribution(frame: pl.DataFrame, column: str, label: str) -> dict[str, Any]:
    if frame.is_empty() or column not in frame.columns:
        return {"characteristic": label, "n": 0, "missing": 0}
    values = frame.select(pl.col(column).cast(pl.Float64, strict=False).alias(column))
    n = values.filter(pl.col(column).is_not_null()).height
    missing = values.filter(pl.col(column).is_null()).height
    if n == 0:
        return {"characteristic": label, "n": 0, "missing": missing}
    stats = values.select(
        [
            pl.col(column).drop_nulls().min().alias("min"),
            pl.col(column).drop_nulls().quantile(0.01).alias("p01"),
            pl.col(column).drop_nulls().quantile(0.05).alias("p05"),
            pl.col(column).drop_nulls().median().alias("median"),
            pl.col(column).drop_nulls().mean().alias("mean"),
            pl.col(column).drop_nulls().quantile(0.95).alias("p95"),
            pl.col(column).drop_nulls().quantile(0.99).alias("p99"),
            pl.col(column).drop_nulls().max().alias("max"),
            pl.col(column).drop_nulls().std().alias("std"),
        ]
    ).to_dicts()[0]
    return {"characteristic": label, "n": n, "missing": missing, **stats}


def create_characteristic_distribution(df: pl.DataFrame, output_dir: Path) -> None:
    sample = df.filter(pl.col("candidate_rule_inclusion_flag"))
    rows = [
        distribution(sample, "total_return_candidate", "total_return_candidate"),
        distribution(sample, "simple_rf1m_excess_return_candidate", "simple_rf1m_excess_return_candidate"),
        distribution(sample, "treasury_tenor_matched_excess_return_candidate", "treasury_tenor_matched_excess_return_candidate"),
        distribution(sample, "remaining_maturity_years", "remaining_maturity_years"),
        distribution(sample, "coupon_rate_for_selection", "coupon_rate_for_selection"),
        distribution(sample, "market_beta_252d_candidate", "market_beta_252d_candidate"),
        distribution(sample, "vix_beta_252d_candidate", "vix_beta_252d_candidate"),
        distribution(sample, "idiosyncratic_volatility_252d_candidate", "idiosyncratic_volatility_252d_candidate"),
        distribution(sample, "annual_naive_dtd_candidate", "annual_naive_dtd_candidate"),
        distribution(sample, "annual_book_to_market_candidate", "annual_book_to_market_candidate"),
        distribution(sample, "annual_leverage_candidate", "annual_leverage_candidate"),
    ]
    write_dict_report(
        output_dir / "candidate_rule_characteristic_distribution.csv",
        rows,
        ["characteristic", "n", "missing", "min", "p01", "p05", "median", "mean", "p95", "p99", "max", "std"],
    )


def create_by_year(df: pl.DataFrame, output_dir: Path) -> None:
    sample = df.filter(pl.col("candidate_rule_inclusion_flag"))
    rows = (
        sample.group_by("calendar_year")
        .agg(
            [
                pl.len().alias("n_rows"),
                pl.col("cusip_bond_sym_pair").n_unique().alias("n_bonds"),
                pl.col("gvkey").n_unique().alias("n_gvkey"),
                pl.col("total_return_candidate").median().alias("median_total_return"),
                pl.col("simple_rf1m_excess_return_candidate").median().alias("median_simple_rf1m_excess_return"),
                pl.col("treasury_tenor_matched_excess_return_candidate").median().alias("median_treasury_matched_excess_return"),
                pl.col("market_beta_252d_candidate").median().alias("median_market_beta"),
                pl.col("vix_beta_252d_candidate").median().alias("median_vix_beta"),
                pl.col("annual_naive_dtd_candidate").median().alias("median_annual_naive_dtd"),
                pl.col("total_return_extreme_flag").fill_null(False).sum().alias("extreme_total_return_count"),
            ]
        )
        .sort("calendar_year")
        .rename({"calendar_year": "year"})
        .to_dicts()
    )
    write_dict_report(
        output_dir / "candidate_rule_by_year.csv",
        rows,
        [
            "year",
            "n_rows",
            "n_bonds",
            "n_gvkey",
            "median_total_return",
            "median_simple_rf1m_excess_return",
            "median_treasury_matched_excess_return",
            "median_market_beta",
            "median_vix_beta",
            "median_annual_naive_dtd",
            "extreme_total_return_count",
        ],
    )


def create_history_diagnostics(df: pl.DataFrame, output_dir: Path) -> list[dict[str, Any]]:
    variants = [
        ("full_sample_36m_variant", mask_col(df, "candidate_rule_inclusion_flag"), "Uses full target-period bond history count; this is a sample-level ex-post availability screen."),
        ("strict_prior_history_36m_variant", mask_col(df, "strict_prior_history_36m_variant_flag"), "Requires 36 prior observed eligible months before the current month."),
        ("current_history_36m_variant", mask_col(df, "current_history_36m_variant_flag"), "Requires 36 observed eligible months through the current month."),
    ]
    rows = []
    for name, mask, notes in variants:
        summary = summarize(df, mask)
        n_rows = to_int(summary["n_rows"])
        n_bonds = to_int(summary["n_unique_cusip_bond_sym_pairs"])
        rows.append(
            {
                "variant": name,
                "n_rows": n_rows,
                "n_bonds": n_bonds,
                "row_gap": n_rows - PAPER_ROWS,
                "bond_gap": n_bonds - PAPER_BONDS,
                "rows_per_bond": n_rows / n_bonds if n_bonds else None,
                "notes_on_lookahead_provenance": notes,
            }
        )
    write_dict_report(
        output_dir / "history_threshold_diagnostics.csv",
        rows,
        ["variant", "n_rows", "n_bonds", "row_gap", "bond_gap", "rows_per_bond", "notes_on_lookahead_provenance"],
    )
    return rows


def create_representative_diagnostics(df: pl.DataFrame, output_dir: Path) -> dict[str, Any]:
    candidates = df.filter(pl.col("candidate_pre_representative_flag"))
    groups = candidates.group_by(["cusip6", "year_month"]).agg(
        [
            pl.col("cusip_bond_sym_pair").n_unique().alias("n_bonds"),
            pl.col("coupon_rate_for_selection").max().alias("max_coupon"),
        ]
    )
    multiple_groups = groups.filter(pl.col("n_bonds") > 1)
    max_coupon_keys = candidates.join(groups.select(["cusip6", "year_month", "max_coupon"]), on=["cusip6", "year_month"], how="left")
    tie_groups = (
        max_coupon_keys.filter(pl.col("coupon_rate_for_selection") == pl.col("max_coupon"))
        .group_by(["cusip6", "year_month"])
        .agg(pl.col("cusip_bond_sym_pair").n_unique().alias("n_max_coupon_bonds"))
        .filter(pl.col("n_max_coupon_bonds") > 1)
    )
    selected = candidates.filter(pl.col("candidate_rule_inclusion_flag"))
    nonselected = candidates.filter(~pl.col("candidate_rule_inclusion_flag"))
    summary = {
        "issuer_months_before_representative_selection": groups.height,
        "issuer_months_with_multiple_candidate_bonds": multiple_groups.height,
        "share_with_multiple_candidate_bonds": multiple_groups.height / groups.height if groups.height else None,
        "selected_by_highest_coupon_count": selected.height,
        "tie_break_count": tie_groups.height,
    }
    rows = [
        {"metric": key, "group": "summary", "value": value}
        for key, value in summary.items()
    ]
    for frame_name, frame in [("selected", selected), ("nonselected", nonselected)]:
        for column, label in [
            ("coupon_rate_for_selection", "coupon"),
            ("remaining_maturity_years", "maturity"),
            ("total_return_candidate", "total_return"),
            ("market_beta_252d_candidate", "market_beta"),
            ("vix_beta_252d_candidate", "vix_beta"),
        ]:
            dist = distribution(frame, column, label)
            for stat in ["n", "missing", "min", "p05", "median", "mean", "p95", "max", "std"]:
                rows.append({"metric": f"{label}_{stat}", "group": frame_name, "value": dist.get(stat)})
        rows.append(
            {
                "metric": "total_return_extreme_count",
                "group": frame_name,
                "value": int(frame["total_return_extreme_flag"].fill_null(False).sum()) if frame.height else 0,
            }
        )
    write_dict_report(output_dir / "representative_highest_coupon_diagnostics.csv", rows, ["metric", "group", "value"])
    return summary


def create_membership_keys(df: pl.DataFrame, output_dir: Path) -> None:
    exclusion = (
        pl.when(pl.col("candidate_rule_inclusion_flag"))
        .then(pl.lit(""))
        .when(~pl.col("paper_like_core_screen_flag"))
        .then(pl.lit("paper_like_core_screens"))
        .when(~pl.col("all_preliminary_characteristics_available_flag"))
        .then(pl.lit("original_preliminary_characteristics_available"))
        .when(~pl.col("maturity_1_40y_flag"))
        .then(pl.lit("maturity_1_40y"))
        .when(pl.col("bond_history_months_full_target") < 36)
        .then(pl.lit("min_history_36m_full_target"))
        .when(~pl.col("nonfinancial_screen_flag"))
        .then(pl.lit("exclude_financials"))
        .when(~pl.col("major_exchange_screen_flag"))
        .then(pl.lit("major_exchange_required"))
        .when(~pl.col("candidate_highest_coupon_selected_flag"))
        .then(pl.lit("representative_highest_coupon"))
        .otherwise(pl.lit("other"))
        .alias("exclusion_step")
    )
    out = df.select(
        [
            "cusip_id",
            "bond_sym_id",
            "year_month",
            "permno",
            "gvkey",
            "cusip6",
            pl.lit(CANDIDATE_RULE_NAME).alias("candidate_rule_name"),
            pl.col("candidate_rule_inclusion_flag").alias("inclusion_flag"),
            exclusion,
            pl.col("candidate_highest_coupon_selected_flag").alias("representative_selected_flag"),
            pl.when(pl.col("candidate_highest_coupon_selected_flag"))
            .then(pl.lit("selected as highest coupon within CUSIP6 issuer-month; tie-break by CUSIP+symbol"))
            .otherwise(pl.lit("not selected by CUSIP6 issuer-month highest-coupon representative rule"))
            .alias("representative_rule_reason"),
        ]
    )
    path = output_dir / "candidate_rule_membership_keys.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(path)
    print(f"Wrote {path}")


def create_memo(
    output_dir: Path,
    summary: dict[str, Any],
    history_rows: list[dict[str, Any]],
    rep_summary: dict[str, Any],
) -> None:
    validation_word = "YES" if summary.get("validation_pass") else "NO"
    history_lines = "\n".join(
        f"- {row['variant']}: {to_int(row['n_rows']):,} rows / {to_int(row['n_bonds']):,} bonds; gap {to_int(row['row_gap']):,} / {to_int(row['bond_gap']):,}"
        for row in history_rows
    )
    memo = f"""# Candidate Final-Sample Rule Reconstruction Memo

## Reconstruction Result

The `{CANDIDATE_RULE_NAME}` rule reconstructs with {to_int(summary.get('n_rows')):,} rows and {to_int(summary.get('n_unique_cusip_bond_sym_pairs')):,} CUSIP+symbol bonds. Expected values were {EXPECTED_ROWS:,} rows and {EXPECTED_BONDS:,} bonds. Validation pass: {validation_word}.

## Rule Timing And Provenance

Most rule components are month-local: maturity uses current month remaining maturity, major exchange uses the candidate layer's month-level exchange code, and the highest-coupon representative selection uses current issuer-month coupon fields with deterministic CUSIP+symbol tie-breaks. The financial exclusion uses a coalesced CRSP/Compustat/CCM SIC field, which is useful but should be documented because the exact source timing can differ.

The 36-month history screen is the key sample-level ex-post screen. In this reconstruction it is computed using full target-period bond history, matching script 88's winning no-lookahead candidate. That makes it a sample-availability screen with look-ahead provenance, even though the representative-bond rule itself is month-local.

## History Diagnostics

{history_lines}

## Representative Rule

Before representative selection there were {to_int(rep_summary.get('issuer_months_before_representative_selection')):,} CUSIP6 issuer-months. Multiple candidate bonds were present in {to_int(rep_summary.get('issuer_months_with_multiple_candidate_bonds')):,} issuer-months, or {float(rep_summary.get('share_with_multiple_candidate_bonds') or 0):.3%}. Coupon ties requiring deterministic tie-breaks occurred in {to_int(rep_summary.get('tie_break_count')):,} issuer-months.

The highest-coupon rule is economically interpretable and month-local. To reproduce script 88 exactly, the highest-coupon representative is selected across the full CUSIP6 issuer-month source rows and then required to pass the sample screens. That can exclude an issuer-month when the month-local highest-coupon bond fails another screen, so this detail should be documented.

## Recommendation

Use this rule for a candidate final-panel dry run only if the 36-month full-sample history screen is explicitly documented as a sample-availability screen. A stricter prior-history variant is more defensible for pure no-lookahead timing, but it is much farther from the paper anchor. No final panel or final filters were created by this audit.
"""
    write_text(output_dir / "candidate_rule_reconstruction_memo.md", memo)


def create_step_and_provenance_reports(df: pl.DataFrame, output_dir: Path) -> None:
    create_step_decomposition(df, output_dir)
    create_provenance_report(output_dir)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths, forbidden_columns = validate_inputs(args)
    df = prepare_sample(paths)
    summary = create_summary_report(df, args.output_dir, forbidden_columns)
    create_step_and_provenance_reports(df, args.output_dir)
    rep_summary = create_representative_diagnostics(df, args.output_dir)
    history_rows = create_history_diagnostics(df, args.output_dir)
    create_by_year(df, args.output_dir)
    create_characteristic_distribution(df, args.output_dir)
    create_membership_keys(df, args.output_dir)
    create_memo(args.output_dir, summary, history_rows, rep_summary)

    lines = [
        "Candidate final-sample rule reconstruction audit complete.",
        f"Rule: {CANDIDATE_RULE_NAME}",
        f"Reconstructed rows/bonds: {to_int(summary['n_rows']):,} / {to_int(summary['n_unique_cusip_bond_sym_pairs']):,}",
        f"Validation pass: {summary['validation_pass']}",
        "History variants:",
    ]
    for row in history_rows:
        lines.append(
            f"- {row['variant']}: {to_int(row['n_rows']):,} rows / {to_int(row['n_bonds']):,} bonds; "
            f"gap {to_int(row['row_gap']):,} / {to_int(row['bond_gap']):,}"
        )
    lines.extend(
        [
            f"Representative issuer-months with multiple candidate bonds: {to_int(rep_summary.get('issuer_months_with_multiple_candidate_bonds')):,}",
            f"Representative tie-break issuer-months: {to_int(rep_summary.get('tie_break_count')):,}",
            "Recommendation: candidate final-panel dry run is reasonable only with explicit caveat that full-history 36m is an ex-post sample-availability screen; no final panel was created.",
        ]
    )
    write_text(args.output_dir / "candidate_rule_terminal_summary.txt", "\n".join(lines) + "\n")
    for line in lines:
        print(line)


if __name__ == "__main__":
    main()
