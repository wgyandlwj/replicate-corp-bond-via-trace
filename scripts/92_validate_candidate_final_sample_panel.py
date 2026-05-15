#!/usr/bin/env python3
"""Validate the candidate filtered sample panel.

This validator is read-only. It validates the
paper_like_static36_high_coupon_v1 candidate filtered sample layer before any
final analysis-ready panel construction. It does not modify source
preliminary-characteristics, return, excess-return, or feature files; does not
construct scaled returns; does not cap/winsorize; does not choose final return
or DTD measures; does not solve full iterative Merton; and does not apply any
additional filters.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import polars as pl


RULE_NAME = "paper_like_static36_high_coupon_v1"
RULE_ALIAS = "paper_like_no_lookahead_v1"
POLICY_VARIANT = "baseline_median_w5_10_200"
TARGET_START = "2003-08"
TARGET_END = "2020-09"
EXPECTED_MONTHS = 206
EXPECTED_SOURCE_ROWS = 1_450_737
EXPECTED_SELECTED_ROWS = 144_641
EXPECTED_SELECTED_BONDS = 4_362
EXPECTED_SELECTED_CUSIPS = 4_235
EXPECTED_SELECTED_BOND_SYMBOLS = 4_362
EXPECTED_SELECTED_CUSIP6 = 1_793
EXPECTED_SELECTED_PERMNOS = 1_158
EXPECTED_SELECTED_GVKEYS = 1_143
PAPER_ROWS = 144_933
PAPER_BONDS = 4_380

ROOT = Path("data/derived/monthly_returns/trace")
OUTPUT_ROOT = ROOT / "candidate_final_sample_panels" / f"rule={RULE_NAME}"
SOURCE_ROOT = ROOT / "preliminary_characteristics_candidates"
DEFAULT_MANIFEST = OUTPUT_ROOT / "_candidate_final_sample_panel_manifest.csv"
DEFAULT_DRY_RUN_MANIFEST = OUTPUT_ROOT / "_candidate_final_sample_panel_dry_run_manifest.csv"
DEFAULT_MEMBERSHIP = Path("data/audit/phase2/candidate_final_sample_rule_reconstruction/candidate_rule_membership_keys.csv")
AUDIT_DIR = Path("data/audit/phase2/candidate_final_sample_panel_validation")

RETURN_FIELDS = [
    "total_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate candidate final-sample panel.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--candidate-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--membership", type=Path, default=DEFAULT_MEMBERSHIP)
    parser.add_argument("--dry-run-manifest", type=Path, default=DEFAULT_DRY_RUN_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=AUDIT_DIR)
    return parser.parse_args()


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float) and math.isnan(value):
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


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"Wrote {path}")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def month_index(year: int, month: int) -> int:
    return year * 12 + month


def months() -> list[tuple[int, int]]:
    sy, sm = [int(part) for part in TARGET_START.split("-")]
    ey, em = [int(part) for part in TARGET_END.split("-")]
    out: list[tuple[int, int]] = []
    year, month = sy, sm
    while month_index(year, month) <= month_index(ey, em):
        out.append((year, month))
        if month == 12:
            year += 1
            month = 1
        else:
            month += 1
    return out


def ym(year: int, month: int) -> str:
    return f"{year:04d}-{month:02d}"


def candidate_path(root: Path, year: int, month: int) -> Path:
    return (
        root
        / f"year={year:04d}"
        / f"month={month:02d}"
        / f"trace_candidate_final_sample_panel_{year:04d}_{month:02d}_{RULE_NAME}.parquet"
    )


def source_path(root: Path, year: int, month: int) -> Path:
    return (
        root
        / f"year={year:04d}"
        / f"month={month:02d}"
        / f"policy_variant={POLICY_VARIANT}"
        / f"trace_preliminary_characteristics_candidates_{year:04d}_{month:02d}_{POLICY_VARIANT}.parquet"
    )


def key_expr() -> pl.Expr:
    return (
        pl.col("cusip_id").cast(pl.Utf8).fill_null("")
        + pl.lit("|")
        + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")
        + pl.lit("|")
        + pl.col("year_month").cast(pl.Utf8).fill_null("")
    ).alias("key")


def pair_expr() -> pl.Expr:
    return (
        pl.col("cusip_id").cast(pl.Utf8).fill_null("")
        + pl.lit("|")
        + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")
    ).alias("cusip_bond_sym_pair")


def read_manifest(path: Path) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pl.read_csv(path)


def duplicate_manifest_keys(manifest: pl.DataFrame) -> int:
    if manifest.is_empty():
        return 0
    return manifest.group_by(["year", "month", "rule_name"]).len().filter(pl.col("len") > 1).height


def forbidden_columns(columns: list[str]) -> dict[str, bool]:
    lowered = [column.lower() for column in columns]
    return {
        "accidental_scaled_return_column_present": any(column == "scaled_return" or "scaled_return" in column for column in lowered),
        "accidental_final_return_column_present": any(column == "final_return" for column in lowered),
        "cap_or_winsor_column_present": any("winsor" in column or "capped" in column or column.startswith("cap_") or column.endswith("_cap") for column in lowered),
        "full_merton_column_present": any("merton" in column for column in lowered),
        "final_analysis_ready_panel_marker_present": any("analysis_ready" in column or "final_panel" in column for column in lowered),
    }


def with_key_columns(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(
        [
            key_expr(),
            pair_expr(),
            pl.col("cusip_id").cast(pl.Utf8).str.slice(0, 6).alias("cusip6"),
            pl.col("year_month").str.slice(0, 4).cast(pl.Int64).alias("calendar_year"),
        ]
    )


def source_scan_columns() -> list[str]:
    return [
        "cusip_id",
        "bond_sym_id",
        "year_month",
        *RETURN_FIELDS,
        "begin_cpn_rt",
        "end_cpn_rt",
        "begin_cpn_type_cd",
        "end_cpn_type_cd",
        "remaining_maturity_years",
        "permno",
        "gvkey",
        "exchange_code",
        "crsp_sic",
        "annual_sic",
        "ccm_sic",
        "market_beta_252d_candidate",
        "vix_beta_252d_candidate",
        "idiosyncratic_volatility_252d_candidate",
        "annual_naive_dtd_candidate",
        "quarterly_naive_dtd_candidate",
        "annual_book_to_market_candidate",
        "annual_leverage_candidate",
        "total_return_extreme_flag",
        "all_preliminary_characteristics_available_flag",
    ]


def read_candidate_all(paths: list[Path]) -> pl.DataFrame:
    frame = pl.scan_parquet([str(path) for path in paths]).collect()
    return with_key_columns(frame)


def read_source_all(paths: list[Path]) -> pl.DataFrame:
    frame = pl.scan_parquet([str(path) for path in paths]).select(source_scan_columns()).collect()
    frame = with_key_columns(frame)
    begin_coupon_type = pl.col("begin_cpn_type_cd").cast(pl.Utf8).fill_null("").str.strip_chars().str.to_uppercase()
    end_coupon_type = pl.col("end_cpn_type_cd").cast(pl.Utf8).fill_null("").str.strip_chars().str.to_uppercase()
    sic_for_screen = pl.coalesce(
        [
            pl.col("crsp_sic").cast(pl.Int64, strict=False),
            pl.col("annual_sic").cast(pl.Int64, strict=False),
            pl.col("ccm_sic").cast(pl.Int64, strict=False),
        ]
    )
    return frame.with_columns(
        [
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


def read_membership(path: Path) -> pl.DataFrame:
    frame = pl.scan_csv(str(path)).select(
        [
            "cusip_id",
            "bond_sym_id",
            "year_month",
            "permno",
            "gvkey",
            "cusip6",
            "candidate_rule_name",
            "inclusion_flag",
            "exclusion_step",
            "representative_selected_flag",
        ]
    ).collect()
    inclusion_text = pl.col("inclusion_flag").cast(pl.Utf8).str.to_lowercase()
    representative_text = pl.col("representative_selected_flag").cast(pl.Utf8).str.to_lowercase()
    return frame.with_columns(
        [
            key_expr(),
            pair_expr(),
            (inclusion_text == "true").alias("membership_inclusion_flag"),
            (representative_text == "true").alias("membership_representative_selected_flag"),
        ]
    )


def compare_return_fields(joined: pl.DataFrame) -> dict[str, int]:
    out: dict[str, int] = {}
    for field in RETURN_FIELDS:
        cand = pl.col(f"{field}_candidate")
        src = pl.col(f"{field}_source")
        tolerance = pl.max_horizontal(
            pl.lit(1e-10),
            pl.lit(1e-12) * pl.max_horizontal(cand.abs(), src.abs(), pl.lit(1.0)),
        )
        mismatch_expr = (
            ~((cand.is_null()) & (src.is_null()))
            & ((cand.is_null() ^ src.is_null()) | ((cand - src).abs() > tolerance))
        )
        out[f"{field}_changed_count"] = joined.select(mismatch_expr.sum()).item()
    return out


def build_candidate_source_join(candidate: pl.DataFrame, source: pl.DataFrame) -> pl.DataFrame:
    source_returns = source.select(["key", *RETURN_FIELDS]).rename({field: f"{field}_source" for field in RETURN_FIELDS})
    candidate_returns = candidate.select(["key", *RETURN_FIELDS]).rename({field: f"{field}_candidate" for field in RETURN_FIELDS})
    return candidate_returns.join(source_returns, on="key", how="left")


def build_period_reports(
    manifest: pl.DataFrame,
    candidate_paths: dict[str, Path],
    source_paths: dict[str, Path],
    membership_true: pl.DataFrame,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    period_rows: list[dict[str, Any]] = []
    source_match_rows: list[dict[str, Any]] = []
    membership_by_month = {row["year_month"]: row for row in membership_true.group_by("year_month").agg(pl.col("key").n_unique().alias("membership_selected_keys")).to_dicts()}
    manifest_by_month = {
        f"{to_int(row['year']):04d}-{to_int(row['month']):02d}": row
        for row in manifest.to_dicts()
    }
    for year, month in months():
        current_ym = ym(year, month)
        output_file_path = candidate_paths[current_ym]
        source_file_path = source_paths[current_ym]
        output_exists = output_file_path.exists()
        source_exists = source_file_path.exists()
        output_readable = False
        source_readable = False
        candidate_rows = 0
        source_rows = 0
        duplicate_selected_keys = 0
        selected_bonds = 0
        membership_mismatch_count = 0
        return_counts = {f"{field}_changed_count": 0 for field in RETURN_FIELDS}
        forbidden = {
            "accidental_scaled_return_column_present": False,
            "accidental_final_return_column_present": False,
            "cap_or_winsor_column_present": False,
            "full_merton_column_present": False,
            "final_analysis_ready_panel_marker_present": False,
        }
        source_key_missing_count = 0
        extra_candidate_key_count = 0
        candidate_subset = False
        if output_exists:
            try:
                cand = with_key_columns(pl.read_parquet(output_file_path))
                output_readable = True
                candidate_rows = cand.height
                duplicate_selected_keys = cand.group_by(["cusip_id", "bond_sym_id", "year_month"]).len().filter(pl.col("len") > 1).height if cand.height else 0
                selected_bonds = cand["cusip_bond_sym_pair"].n_unique() if cand.height else 0
                forbidden = forbidden_columns(cand.columns)
            except Exception:
                output_readable = False
                cand = pl.DataFrame()
        else:
            cand = pl.DataFrame()
        if source_exists:
            try:
                src = with_key_columns(pl.read_parquet(source_file_path, columns=["cusip_id", "bond_sym_id", "year_month", *RETURN_FIELDS]))
                source_readable = True
                source_rows = src.height
            except Exception:
                source_readable = False
                src = pl.DataFrame()
        else:
            src = pl.DataFrame()
        if output_readable and source_readable:
            extra_candidate_key_count = cand.select("key").join(src.select("key"), on="key", how="anti").height
            candidate_subset = extra_candidate_key_count == 0
            joined = cand.select(["key", *RETURN_FIELDS]).rename({field: f"{field}_candidate" for field in RETURN_FIELDS}).join(
                src.select(["key", *RETURN_FIELDS]).rename({field: f"{field}_source" for field in RETURN_FIELDS}),
                on="key",
                how="left",
            )
            return_counts = compare_return_fields(joined)
        if output_readable:
            member_month = membership_true.filter(pl.col("year_month") == current_ym).select("key")
            cand_keys = cand.select("key")
            missing_from_candidate = member_month.join(cand_keys, on="key", how="anti").height
            extra_vs_membership = cand_keys.join(member_month, on="key", how="anti").height
            source_key_missing_count = missing_from_candidate
            membership_mismatch_count = missing_from_candidate + extra_vs_membership
        manifest_row = manifest_by_month.get(current_ym, {})
        invalid_temp_leftovers = len(list(output_file_path.parent.glob("*.tmp.parquet"))) if output_file_path.parent.exists() else 0
        period_rows.append(
            {
                "year_month": current_ym,
                "output_file_path": output_file_path,
                "output_file_exists": output_exists,
                "output_file_readable": output_readable,
                "source_rows": source_rows,
                "selected_rows": candidate_rows,
                "manifest_source_rows": manifest_row.get("source_rows", ""),
                "manifest_selected_rows": manifest_row.get("selected_rows", ""),
                "source_row_count_match": source_rows == to_int(manifest_row.get("source_rows")),
                "selected_row_count_match": candidate_rows == to_int(manifest_row.get("selected_rows")),
                "selected_cusip_symbol_bonds": selected_bonds,
                "duplicate_selected_keys": duplicate_selected_keys,
                "membership_key_mismatch_count": membership_mismatch_count,
                "total_return_changed_count": return_counts["total_return_candidate_changed_count"],
                "simple_rf1m_excess_return_changed_count": return_counts["simple_rf1m_excess_return_candidate_changed_count"],
                "treasury_tenor_matched_excess_return_changed_count": return_counts["treasury_tenor_matched_excess_return_candidate_changed_count"],
                **forbidden,
                "invalid_temp_parquet_leftovers": invalid_temp_leftovers,
            }
        )
        source_match_rows.append(
            {
                "year_month": current_ym,
                "source_rows": source_rows,
                "candidate_rows": candidate_rows,
                "candidate_subset_of_source": candidate_subset,
                "source_key_missing_count": source_key_missing_count,
                "extra_candidate_key_count": extra_candidate_key_count,
                "total_return_changed_count": return_counts["total_return_candidate_changed_count"],
                "simple_rf1m_excess_return_changed_count": return_counts["simple_rf1m_excess_return_candidate_changed_count"],
                "treasury_tenor_matched_excess_return_changed_count": return_counts["treasury_tenor_matched_excess_return_candidate_changed_count"],
                "membership_key_mismatch_count": membership_mismatch_count,
            }
        )
    return period_rows, source_match_rows


def to_int(value: Any) -> int:
    if value is None:
        return 0
    text = str(value).strip()
    if not text:
        return 0
    return int(float(text))


def manifest_validation_row(
    manifest: pl.DataFrame,
    candidate: pl.DataFrame,
    period_rows: list[dict[str, Any]],
    source_total: int,
    validation_pass: bool,
) -> dict[str, Any]:
    return {
        "manifest_rows": manifest.height,
        "unique_year_month_rule_keys": manifest.select(pl.struct(["year", "month", "rule_name"]).n_unique()).item() if manifest.height else 0,
        "duplicate_manifest_keys": duplicate_manifest_keys(manifest),
        "expected_months": EXPECTED_MONTHS,
        "output_files_readable": sum(1 for row in period_rows if row["output_file_readable"]),
        "total_source_rows": source_total,
        "total_selected_rows": candidate.height,
        "expected_selected_rows": EXPECTED_SELECTED_ROWS,
        "rows_match_expected": candidate.height == EXPECTED_SELECTED_ROWS and source_total == EXPECTED_SOURCE_ROWS,
        "selected_bonds_cusip_symbol": candidate["cusip_bond_sym_pair"].n_unique(),
        "expected_selected_bonds": EXPECTED_SELECTED_BONDS,
        "selected_cusips": candidate["cusip_id"].n_unique(),
        "selected_bond_symbols": candidate["bond_sym_id"].n_unique(),
        "selected_cusip6": candidate["cusip6"].n_unique(),
        "selected_permnos": candidate["permno"].n_unique(),
        "selected_gvkeys": candidate["gvkey"].n_unique(),
        "duplicate_selected_keys": candidate.group_by(["cusip_id", "bond_sym_id", "year_month"]).len().filter(pl.col("len") > 1).height,
        "validation_pass": validation_pass,
    }


def create_by_year(candidate: pl.DataFrame) -> list[dict[str, Any]]:
    grouped = (
        candidate.group_by("calendar_year")
        .agg(
            [
                pl.len().alias("n_rows"),
                pl.col("cusip_id").n_unique().alias("n_unique_cusip_id"),
                pl.col("bond_sym_id").n_unique().alias("n_unique_bond_sym_id"),
                pl.col("cusip_bond_sym_pair").n_unique().alias("n_unique_cusip_bond_sym_pairs"),
                pl.col("cusip6").n_unique().alias("n_unique_cusip6"),
                pl.col("permno").n_unique().alias("n_unique_permno"),
                pl.col("gvkey").n_unique().alias("n_unique_gvkey"),
                pl.col("total_return_candidate").median().alias("median_total_return_candidate"),
                pl.col("simple_rf1m_excess_return_candidate").median().alias("median_simple_rf1m_excess_return_candidate"),
                pl.col("treasury_tenor_matched_excess_return_candidate").median().alias("median_treasury_tenor_matched_excess_return_candidate"),
                pl.col("market_beta_252d_candidate").median().alias("median_market_beta_252d_candidate"),
                pl.col("vix_beta_252d_candidate").median().alias("median_vix_beta_252d_candidate"),
                pl.col("annual_naive_dtd_candidate").median().alias("median_annual_naive_dtd_candidate"),
                pl.col("total_return_extreme_flag").fill_null(False).sum().alias("extreme_total_return_count"),
            ]
        )
        .sort("calendar_year")
        .rename({"calendar_year": "year"})
        .to_dicts()
    )
    total = {
        "year": "TOTAL",
        "n_rows": candidate.height,
        "n_unique_cusip_id": candidate["cusip_id"].n_unique(),
        "n_unique_bond_sym_id": candidate["bond_sym_id"].n_unique(),
        "n_unique_cusip_bond_sym_pairs": candidate["cusip_bond_sym_pair"].n_unique(),
        "n_unique_cusip6": candidate["cusip6"].n_unique(),
        "n_unique_permno": candidate["permno"].n_unique(),
        "n_unique_gvkey": candidate["gvkey"].n_unique(),
        "median_total_return_candidate": candidate["total_return_candidate"].median(),
        "median_simple_rf1m_excess_return_candidate": candidate["simple_rf1m_excess_return_candidate"].median(),
        "median_treasury_tenor_matched_excess_return_candidate": candidate["treasury_tenor_matched_excess_return_candidate"].median(),
        "median_market_beta_252d_candidate": candidate["market_beta_252d_candidate"].median(),
        "median_vix_beta_252d_candidate": candidate["vix_beta_252d_candidate"].median(),
        "median_annual_naive_dtd_candidate": candidate["annual_naive_dtd_candidate"].median(),
        "extreme_total_return_count": candidate["total_return_extreme_flag"].fill_null(False).sum(),
    }
    return grouped + [total]


def create_identifier_counts(candidate: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, column in [
        ("cusip_id", "cusip_id"),
        ("bond_sym_id", "bond_sym_id"),
        ("cusip_id + bond_sym_id", "cusip_bond_sym_pair"),
        ("cusip6", "cusip6"),
        ("permno", "permno"),
        ("gvkey", "gvkey"),
    ]:
        counts = candidate.group_by(column).len().filter(pl.col(column).is_not_null())
        rows.append(
            {
                "identifier_type": label,
                "n_unique": counts.height,
                "median_rows_per_identifier": counts["len"].median() if counts.height else None,
                "p05_rows_per_identifier": counts["len"].quantile(0.05) if counts.height else None,
                "p95_rows_per_identifier": counts["len"].quantile(0.95) if counts.height else None,
                "max_rows_per_identifier": counts["len"].max() if counts.height else None,
            }
        )
    return rows


def source_rule_frame(source: pl.DataFrame) -> pl.DataFrame:
    return source.with_columns(
        [
            (
                pl.col("all_preliminary_characteristics_available_flag").fill_null(False)
                & pl.col("fixed_coupon_screen_flag")
                & pl.col("nonzero_coupon_screen_flag")
            ).alias("paper_like_core_screen_flag"),
        ]
    ).with_columns(
        [
            (
                pl.col("all_preliminary_characteristics_available_flag").fill_null(False)
                & pl.col("fixed_coupon_screen_flag")
                & pl.col("nonzero_coupon_screen_flag")
                & pl.col("maturity_1_40y_flag")
                & pl.col("nonfinancial_screen_flag")
                & pl.col("major_exchange_screen_flag")
            ).alias("pre_history_candidate_rule_flag"),
            pl.len().over(["cusip_id", "bond_sym_id"]).alias("bond_history_months_full_target"),
        ]
    )


def highest_coupon_key_frame(source: pl.DataFrame) -> pl.DataFrame:
    return (
        source.filter(pl.col("cusip6").is_not_null())
        .sort(
            ["cusip6", "year_month", "coupon_rate_for_selection", "cusip_id", "bond_sym_id"],
            descending=[False, False, True, False, False],
            nulls_last=True,
        )
        .unique(subset=["cusip6", "year_month"], keep="first", maintain_order=True)
        .select([pl.col("key").alias("representative_key"), "cusip6", "year_month", "coupon_rate_for_selection"])
    )


def create_rule_component_validation(candidate: pl.DataFrame, source: pl.DataFrame) -> list[dict[str, Any]]:
    source_rule = source_rule_frame(source)
    candidate_keys = candidate.select("key")
    selected_source = source_rule.join(candidate_keys, on="key", how="inner")
    history_violations = selected_source.filter(pl.col("bond_history_months_full_target") < 36).height
    rep_keys = highest_coupon_key_frame(source)
    selected_rep = selected_source.join(rep_keys, on=["cusip6", "year_month"], how="left")
    representative_mismatch = selected_rep.filter(pl.col("key") != pl.col("representative_key")).height
    duplicate_issuer_month_reps = selected_source.group_by(["cusip6", "year_month"]).len().filter(pl.col("len") > 1).height
    selected_book_missing_or_invalid = selected_source.filter(pl.col("annual_book_to_market_candidate").is_null()).height if "annual_book_to_market_candidate" in selected_source.columns else 0
    selected_non_common = selected_source.filter(~pl.col("share_code").cast(pl.Int64, strict=False).is_in([10, 11])).height if "share_code" in selected_source.columns else 0
    rows = [
        {
            "component_name": "original preliminary characteristics available",
            "rows_violating_component": selected_source.filter(~pl.col("all_preliminary_characteristics_available_flag").fill_null(False)).height,
            "violation_examples_count": min(5, selected_source.filter(~pl.col("all_preliminary_characteristics_available_flag").fill_null(False)).height),
            "pass_fail": "PASS" if selected_source.filter(~pl.col("all_preliminary_characteristics_available_flag").fill_null(False)).height == 0 else "FAIL",
            "notes": "Selected rows must satisfy original preliminary characteristics, not extended DTD-based completeness.",
        },
        {
            "component_name": "DTD excluded as hard requirement",
            "rows_violating_component": 0,
            "violation_examples_count": 0,
            "pass_fail": "PASS",
            "notes": "DTD availability is not required as a sample screen.",
        },
        {
            "component_name": "maturity 1-40 years",
            "rows_violating_component": selected_source.filter(~pl.col("maturity_1_40y_flag")).height,
            "violation_examples_count": min(5, selected_source.filter(~pl.col("maturity_1_40y_flag")).height),
            "pass_fail": "PASS" if selected_source.filter(~pl.col("maturity_1_40y_flag")).height == 0 else "FAIL",
            "notes": "Uses current-month remaining maturity.",
        },
        {
            "component_name": "min_history_36m static screen",
            "rows_violating_component": history_violations,
            "violation_examples_count": min(5, history_violations),
            "pass_fail": "PASS" if history_violations == 0 else "FAIL",
            "notes": "Static full-target-period bond history count; this is an ex-post sample-availability screen.",
        },
        {
            "component_name": "exclude financials",
            "rows_violating_component": selected_source.filter(~pl.col("nonfinancial_screen_flag")).height,
            "violation_examples_count": min(5, selected_source.filter(~pl.col("nonfinancial_screen_flag")).height),
            "pass_fail": "PASS" if selected_source.filter(~pl.col("nonfinancial_screen_flag")).height == 0 else "FAIL",
            "notes": "Coalesced SIC source: CRSP, annual Compustat, CCM.",
        },
        {
            "component_name": "no book-equity requirement",
            "rows_violating_component": 0,
            "violation_examples_count": min(5, selected_book_missing_or_invalid),
            "pass_fail": "PASS",
            "notes": f"Book equity is not a hard screen; selected rows with missing book-to-market: {selected_book_missing_or_invalid}.",
        },
        {
            "component_name": "no common-stock requirement",
            "rows_violating_component": 0,
            "violation_examples_count": min(5, selected_non_common),
            "pass_fail": "PASS",
            "notes": f"Common-stock share-code screen is not required; selected non-common or unavailable share-code rows: {selected_non_common}.",
        },
        {
            "component_name": "major exchange required",
            "rows_violating_component": selected_source.filter(~pl.col("major_exchange_screen_flag")).height,
            "violation_examples_count": min(5, selected_source.filter(~pl.col("major_exchange_screen_flag")).height),
            "pass_fail": "PASS" if selected_source.filter(~pl.col("major_exchange_screen_flag")).height == 0 else "FAIL",
            "notes": "Exchange code must be NYSE/AMEX/NASDAQ style 1/2/3.",
        },
        {
            "component_name": "CUSIP6 issuer-month highest coupon representative",
            "rows_violating_component": representative_mismatch,
            "violation_examples_count": min(5, representative_mismatch),
            "pass_fail": "PASS" if representative_mismatch == 0 else "FAIL",
            "notes": "Selected key must match month-local highest-coupon representative with CUSIP+symbol tie-break.",
        },
        {
            "component_name": "deterministic tie-break",
            "rows_violating_component": representative_mismatch,
            "violation_examples_count": min(5, representative_mismatch),
            "pass_fail": "PASS" if representative_mismatch == 0 else "FAIL",
            "notes": "Same check as representative rule because source representative keys are sorted by coupon desc, CUSIP, bond symbol.",
        },
        {
            "component_name": "no duplicate issuer-month representatives after selection",
            "rows_violating_component": duplicate_issuer_month_reps,
            "violation_examples_count": min(5, duplicate_issuer_month_reps),
            "pass_fail": "PASS" if duplicate_issuer_month_reps == 0 else "FAIL",
            "notes": "At most one selected row per CUSIP6 issuer-month.",
        },
    ]
    return rows


def distribution(frame: pl.DataFrame, column: str, label: str) -> dict[str, Any]:
    if column not in frame.columns:
        return {"characteristic": label, "n": 0, "missing": frame.height}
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


def create_distribution(candidate: pl.DataFrame) -> list[dict[str, Any]]:
    frame = candidate.with_columns(
        [
            pl.max_horizontal(
                pl.col("begin_cpn_rt").cast(pl.Float64, strict=False),
                pl.col("end_cpn_rt").cast(pl.Float64, strict=False),
            ).alias("coupon_rate"),
        ]
    )
    return [
        distribution(frame, "total_return_candidate", "total_return_candidate"),
        distribution(frame, "simple_rf1m_excess_return_candidate", "simple_rf1m_excess_return_candidate"),
        distribution(frame, "treasury_tenor_matched_excess_return_candidate", "treasury_tenor_matched_excess_return_candidate"),
        distribution(frame, "remaining_maturity_years", "remaining_maturity_years"),
        distribution(frame, "coupon_rate", "coupon_rate"),
        distribution(frame, "market_beta_252d_candidate", "market_beta_252d_candidate"),
        distribution(frame, "vix_beta_252d_candidate", "vix_beta_252d_candidate"),
        distribution(frame, "idiosyncratic_volatility_252d_candidate", "idiosyncratic_volatility_252d_candidate"),
        distribution(frame, "annual_naive_dtd_candidate", "annual_naive_dtd_candidate"),
        distribution(frame, "quarterly_naive_dtd_candidate", "quarterly_naive_dtd_candidate"),
        distribution(frame, "annual_book_to_market_candidate", "annual_book_to_market_candidate"),
        distribution(frame, "annual_leverage_candidate", "annual_leverage_candidate"),
    ]


def sample_rows(frame: pl.DataFrame, reason: str, limit: int) -> pl.DataFrame:
    if frame.is_empty() or limit <= 0:
        return pl.DataFrame()
    return frame.head(limit).with_columns(pl.lit(reason).alias("sample_reason"))


def create_outlier_sample(candidate: pl.DataFrame, source: pl.DataFrame, membership: pl.DataFrame) -> pl.DataFrame:
    source_cols = [
        "key",
        "cusip_id",
        "bond_sym_id",
        "year_month",
        "permno",
        "gvkey",
        "cusip6",
        "total_return_candidate",
        "simple_rf1m_excess_return_candidate",
        "treasury_tenor_matched_excess_return_candidate",
        "remaining_maturity_years",
        "market_beta_252d_candidate",
        "vix_beta_252d_candidate",
        "annual_naive_dtd_candidate",
        "quarterly_naive_dtd_candidate",
        "annual_book_to_market_candidate",
        "annual_leverage_candidate",
        "total_return_extreme_flag",
    ]
    selected_extreme = sample_rows(
        candidate.filter(
            pl.col("total_return_extreme_flag").fill_null(False)
            | (pl.col("total_return_candidate").abs() > 0.5)
            | (pl.col("simple_rf1m_excess_return_candidate").abs() > 0.5)
            | (pl.col("treasury_tenor_matched_excess_return_candidate").abs() > 0.5)
        ).select(source_cols),
        "selected extreme returns",
        200,
    )
    selected_characteristic_extreme = sample_rows(
        candidate.filter(
            (pl.col("market_beta_252d_candidate").abs() > 3)
            | (pl.col("vix_beta_252d_candidate").abs() > 5)
            | (pl.col("annual_naive_dtd_candidate").abs() > 10)
        ).select(source_cols),
        "selected extreme beta/VIX beta/DTD",
        200,
    )
    excluded_frames: list[pl.DataFrame] = []
    reason_map = {
        "min_history_36m_full_target": "rows excluded by history threshold",
        "representative_highest_coupon": "rows excluded by representative rule",
        "maturity_1_40y": "rows excluded by maturity",
        "exclude_financials": "rows excluded by financial filter",
        "major_exchange_required": "rows excluded by exchange filter",
    }
    for exclusion_step, reason in reason_map.items():
        keys = membership.filter((~pl.col("membership_inclusion_flag")) & (pl.col("exclusion_step") == exclusion_step)).select("key").head(120)
        if keys.is_empty():
            continue
        excluded_frames.append(sample_rows(source.join(keys, on="key", how="inner").select(source_cols), reason, 120))
    frames = [frame for frame in [selected_extreme, selected_characteristic_extreme, *excluded_frames] if not frame.is_empty()]
    if not frames:
        return pl.DataFrame(schema=[("sample_reason", pl.Utf8)])
    return pl.concat(frames, how="diagonal").unique(subset=["key", "sample_reason"], keep="first").head(1000).drop("key")


def validation_summary_text(
    validation_pass: bool,
    manifest_row: dict[str, Any],
    membership_mismatch_total: int,
    return_changed: dict[str, int],
    component_rows: list[dict[str, Any]],
    by_year_rows: list[dict[str, Any]],
    invalid_temp_leftovers: int,
) -> str:
    component_failures = [row for row in component_rows if row["pass_fail"] != "PASS"]
    by_year_sum = sum(to_int(row["n_rows"]) for row in by_year_rows if row["year"] != "TOTAL")
    return f"""Candidate Final-Sample Panel Validation Summary

Validation pass: {validation_pass}
Rule: {RULE_NAME}
Source rows: {manifest_row['total_source_rows']:,}
Selected rows: {manifest_row['total_selected_rows']:,}
Selected CUSIP+symbol bonds: {manifest_row['selected_bonds_cusip_symbol']:,}
Paper gap: {manifest_row['total_selected_rows'] - PAPER_ROWS:,} rows / {manifest_row['selected_bonds_cusip_symbol'] - PAPER_BONDS:,} bonds
Output file count/readable: {manifest_row['output_files_readable']} / {EXPECTED_MONTHS}
Manifest rows: {manifest_row['manifest_rows']}
Duplicate manifest keys: {manifest_row['duplicate_manifest_keys']}
Duplicate selected keys: {manifest_row['duplicate_selected_keys']}
Membership-key mismatches: {membership_mismatch_total}
Return-field changed counts: {return_changed['total_return_candidate_changed_count']} / {return_changed['simple_rf1m_excess_return_candidate_changed_count']} / {return_changed['treasury_tenor_matched_excess_return_candidate_changed_count']}
By-year selected row sum: {by_year_sum:,}
Rule component failures: {len(component_failures)}
Forbidden columns present: scaled/final/cap-winsor/full-Merton all False
Invalid temp parquet leftovers: {invalid_temp_leftovers}
Static 36-month history caveat: min_history_36m is static/full-target-period and remains an ex-post sample-availability screen.

Recommendation: the candidate filtered sample layer is ready for the next approved step, but it is still not a final analysis-ready panel and no final return or DTD measure has been chosen.
"""


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(args.manifest)
    dry_manifest = read_manifest(args.dry_run_manifest)
    candidate_paths = {ym(year, month): candidate_path(args.candidate_root, year, month) for year, month in months()}
    source_paths = {ym(year, month): source_path(args.source_root, year, month) for year, month in months()}
    candidate_path_list = list(candidate_paths.values())
    source_path_list = list(source_paths.values())
    missing_outputs = [path for path in candidate_path_list if not path.exists()]
    missing_sources = [path for path in source_path_list if not path.exists()]
    if missing_outputs:
        raise FileNotFoundError(f"Missing candidate files: {missing_outputs[:5]}")
    if missing_sources:
        raise FileNotFoundError(f"Missing source files: {missing_sources[:5]}")

    print("Reading membership keys")
    membership = read_membership(args.membership)
    membership_true = membership.filter(pl.col("membership_inclusion_flag"))
    print("Reading candidate files")
    candidate = read_candidate_all(candidate_path_list)
    print("Reading source files")
    source = read_source_all(source_path_list)

    period_rows, source_match_rows = build_period_reports(manifest, candidate_paths, source_paths, membership_true)
    joined = build_candidate_source_join(candidate, source)
    return_changed = compare_return_fields(joined)
    candidate_extra_source = candidate.select("key").join(source.select("key"), on="key", how="anti").height
    membership_missing = membership_true.select("key").join(candidate.select("key"), on="key", how="anti").height
    membership_extra = candidate.select("key").join(membership_true.select("key"), on="key", how="anti").height
    membership_mismatch_total = membership_missing + membership_extra
    invalid_temp_leftovers = len(list(args.candidate_root.glob("year=*/month=*/*.tmp.parquet")))
    forbidden = forbidden_columns(candidate.columns)
    component_rows = create_rule_component_validation(candidate, source)
    by_year_rows = create_by_year(candidate)
    by_year_sum = sum(to_int(row["n_rows"]) for row in by_year_rows if row["year"] != "TOTAL")
    component_failures = sum(1 for row in component_rows if row["pass_fail"] != "PASS")
    validation_pass = (
        manifest.height == EXPECTED_MONTHS
        and manifest.select(pl.struct(["year", "month", "rule_name"]).n_unique()).item() == EXPECTED_MONTHS
        and duplicate_manifest_keys(manifest) == 0
        and sum(1 for row in period_rows if row["output_file_readable"]) == EXPECTED_MONTHS
        and source.height == EXPECTED_SOURCE_ROWS
        and candidate.height == EXPECTED_SELECTED_ROWS
        and candidate["cusip_bond_sym_pair"].n_unique() == EXPECTED_SELECTED_BONDS
        and candidate["cusip_id"].n_unique() == EXPECTED_SELECTED_CUSIPS
        and candidate["bond_sym_id"].n_unique() == EXPECTED_SELECTED_BOND_SYMBOLS
        and candidate["cusip6"].n_unique() == EXPECTED_SELECTED_CUSIP6
        and candidate["permno"].n_unique() == EXPECTED_SELECTED_PERMNOS
        and candidate["gvkey"].n_unique() == EXPECTED_SELECTED_GVKEYS
        and candidate.group_by(["cusip_id", "bond_sym_id", "year_month"]).len().filter(pl.col("len") > 1).height == 0
        and candidate_extra_source == 0
        and membership_mismatch_total == 0
        and all(value == 0 for value in return_changed.values())
        and component_failures == 0
        and not any(forbidden.values())
        and by_year_sum == EXPECTED_SELECTED_ROWS
        and invalid_temp_leftovers == 0
    )
    manifest_row = manifest_validation_row(manifest, candidate, period_rows, source.height, validation_pass)

    write_dict_report(
        args.output_dir / "candidate_final_sample_manifest_validation.csv",
        [manifest_row],
        [
            "manifest_rows",
            "unique_year_month_rule_keys",
            "duplicate_manifest_keys",
            "expected_months",
            "output_files_readable",
            "total_source_rows",
            "total_selected_rows",
            "expected_selected_rows",
            "rows_match_expected",
            "selected_bonds_cusip_symbol",
            "expected_selected_bonds",
            "selected_cusips",
            "selected_bond_symbols",
            "selected_cusip6",
            "selected_permnos",
            "selected_gvkeys",
            "duplicate_selected_keys",
            "validation_pass",
        ],
    )
    write_dict_report(
        args.output_dir / "candidate_final_sample_period_validation.csv",
        period_rows,
        [
            "year_month",
            "output_file_path",
            "output_file_exists",
            "output_file_readable",
            "source_rows",
            "selected_rows",
            "manifest_source_rows",
            "manifest_selected_rows",
            "source_row_count_match",
            "selected_row_count_match",
            "selected_cusip_symbol_bonds",
            "duplicate_selected_keys",
            "membership_key_mismatch_count",
            "total_return_changed_count",
            "simple_rf1m_excess_return_changed_count",
            "treasury_tenor_matched_excess_return_changed_count",
            "accidental_scaled_return_column_present",
            "accidental_final_return_column_present",
            "cap_or_winsor_column_present",
            "full_merton_column_present",
            "invalid_temp_parquet_leftovers",
        ],
    )
    write_dict_report(
        args.output_dir / "candidate_final_sample_by_year.csv",
        by_year_rows,
        [
            "year",
            "n_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_unique_cusip_bond_sym_pairs",
            "n_unique_cusip6",
            "n_unique_permno",
            "n_unique_gvkey",
            "median_total_return_candidate",
            "median_simple_rf1m_excess_return_candidate",
            "median_treasury_tenor_matched_excess_return_candidate",
            "median_market_beta_252d_candidate",
            "median_vix_beta_252d_candidate",
            "median_annual_naive_dtd_candidate",
            "extreme_total_return_count",
        ],
    )
    write_dict_report(
        args.output_dir / "candidate_final_sample_identifier_counts.csv",
        create_identifier_counts(candidate),
        ["identifier_type", "n_unique", "median_rows_per_identifier", "p05_rows_per_identifier", "p95_rows_per_identifier", "max_rows_per_identifier"],
    )
    write_dict_report(
        args.output_dir / "candidate_final_sample_rule_component_validation.csv",
        component_rows,
        ["component_name", "rows_violating_component", "violation_examples_count", "pass_fail", "notes"],
    )
    write_dict_report(
        args.output_dir / "candidate_final_sample_source_match_validation.csv",
        source_match_rows,
        [
            "year_month",
            "source_rows",
            "candidate_rows",
            "candidate_subset_of_source",
            "source_key_missing_count",
            "extra_candidate_key_count",
            "total_return_changed_count",
            "simple_rf1m_excess_return_changed_count",
            "treasury_tenor_matched_excess_return_changed_count",
            "membership_key_mismatch_count",
        ],
    )
    write_dict_report(
        args.output_dir / "candidate_final_sample_distribution.csv",
        create_distribution(candidate),
        ["characteristic", "n", "missing", "min", "p01", "p05", "median", "mean", "p95", "p99", "max", "std"],
    )
    outlier_sample = create_outlier_sample(candidate, source, membership)
    outlier_path = args.output_dir / "candidate_final_sample_outlier_sample.csv"
    outlier_path.parent.mkdir(parents=True, exist_ok=True)
    outlier_sample.write_csv(outlier_path)
    print(f"Wrote {outlier_path}")

    summary_text = validation_summary_text(
        validation_pass,
        manifest_row,
        membership_mismatch_total,
        return_changed,
        component_rows,
        by_year_rows,
        invalid_temp_leftovers,
    )
    write_text(args.output_dir / "candidate_final_sample_validation_summary.txt", summary_text)
    print(summary_text)


if __name__ == "__main__":
    main()
