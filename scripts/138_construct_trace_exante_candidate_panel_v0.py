#!/usr/bin/env python3
"""Construct one month of the TRACE ex-ante diagnostic candidate panel."""

from __future__ import annotations

import argparse
import os
import re
import time
from pathlib import Path
from typing import Any

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
PRELIM_ROOT = ROOT / "data/derived/monthly_returns/trace/preliminary_characteristics_candidates"
OUTPUT_ROOT = ROOT / (
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    "panel=candidate_analysis_panel_exante_v0_diagnostic/"
    "rule=trace_exante_rolling36_high_coupon_v0_diagnostic"
)

POLICY_VARIANT = "baseline_median_w5_10_200"
DEFAULT_PANEL_NAME = "candidate_analysis_panel_exante_v0_diagnostic"
DEFAULT_RULE_NAME = "trace_exante_rolling36_high_coupon_v0_diagnostic"

KEY_COLS = ["cusip_id", "bond_sym_id", "year_month"]
RETURN_FIELDS = [
    "total_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
]
HISTORY_THRESHOLDS = [12, 18, 24, 36]


def ym_str(year: int, month: int) -> str:
    return f"{year}-{month:02d}"


def month_index_from_ym(year_month: str) -> int:
    year, month = year_month.split("-")
    return int(year) * 12 + int(month)


def month_index(year: int, month: int) -> int:
    return year * 12 + month


def prelim_path(year: int, month: int, policy_variant: str = POLICY_VARIANT) -> Path:
    return (
        PRELIM_ROOT
        / f"year={year}"
        / f"month={month:02d}"
        / f"policy_variant={policy_variant}"
        / f"trace_preliminary_characteristics_candidates_{year}_{month:02d}_{policy_variant}.parquet"
    )


def output_path(year: int, month: int, panel_name: str, rule_name: str) -> Path:
    return (
        OUTPUT_ROOT
        / f"year={year}"
        / f"month={month:02d}"
        / f"{panel_name}_{year}_{month:02d}_{rule_name}.parquet"
    )


def parse_month_from_prelim_path(path: Path) -> tuple[int, int] | None:
    text = str(path)
    match = re.search(r"year=(\d{4})/month=(\d{2})", text)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def available_prelim_paths(policy_variant: str = POLICY_VARIANT) -> list[tuple[int, int, Path]]:
    rows: list[tuple[int, int, Path]] = []
    for path in sorted(PRELIM_ROOT.glob(f"year=*/month=*/policy_variant={policy_variant}/*.parquet")):
        parsed = parse_month_from_prelim_path(path)
        if parsed:
            rows.append((parsed[0], parsed[1], path))
    return rows


def bool_col(name: str) -> pl.Expr:
    return pl.col(name).fill_null(False).cast(pl.Boolean)


def add_rule_screen_columns(df: pl.DataFrame) -> pl.DataFrame:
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
            (
                pl.col("cusip_id").cast(pl.Utf8).fill_null("")
                + pl.lit("|")
                + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")
            ).alias("cusip_bond_sym_pair"),
            pl.col("year_month").str.slice(0, 4).cast(pl.Int64).alias("calendar_year"),
            (
                pl.col("year_month").str.slice(0, 4).cast(pl.Int64) * 12
                + pl.col("year_month").str.slice(5, 2).cast(pl.Int64)
            ).alias("month_number"),
            sic_for_screen.alias("sic_for_screen"),
            pl.col("exchange_code").cast(pl.Int64, strict=False).is_in([1, 2, 3]).alias("major_exchange_screen_flag"),
            (sic_for_screen.is_not_null() & ~((sic_for_screen >= 6000) & (sic_for_screen <= 6999))).alias(
                "nonfinancial_screen_flag"
            ),
            pl.col("remaining_maturity_years").is_between(1, 40, closed="both").fill_null(False).alias(
                "maturity_1_40y_flag"
            ),
            (begin_coupon_type.str.starts_with("FX") & end_coupon_type.str.starts_with("FX")).alias(
                "fixed_coupon_screen_flag"
            ),
            (
                (pl.col("begin_cpn_rt").cast(pl.Float64, strict=False) > 0)
                & (pl.col("end_cpn_rt").cast(pl.Float64, strict=False) > 0)
            )
            .fill_null(False)
            .alias("nonzero_coupon_screen_flag"),
            pl.max_horizontal(
                pl.col("begin_cpn_rt").cast(pl.Float64, strict=False),
                pl.col("end_cpn_rt").cast(pl.Float64, strict=False),
            ).alias("coupon_rate_for_selection"),
            pl.col("begin_price").is_not_null().alias("formation_price_available_flag")
            if "begin_price" in df.columns
            else pl.lit(None).cast(pl.Boolean).alias("formation_price_available_flag"),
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
            ).alias("exante_pre_history_candidate_flag"),
        ]
    )


def forbidden_output_columns(columns: list[str]) -> list[str]:
    forbidden: list[str] = []
    for col in columns:
        lower = col.lower()
        if lower in {"final_return", "scaled_return"}:
            forbidden.append(col)
        elif "winsor" in lower:
            forbidden.append(col)
        elif lower.startswith("cap_") or lower.endswith("_cap") or "capped" in lower:
            forbidden.append(col)
        elif "full_iterative_merton" in lower or "full_merton" in lower:
            forbidden.append(col)
    return forbidden


def drop_forbidden_columns(df: pl.DataFrame) -> pl.DataFrame:
    drops = forbidden_output_columns(df.columns)
    return df.drop(drops) if drops else df


def duplicate_key_count(df: pl.DataFrame) -> int:
    if df.is_empty():
        return 0
    return df.group_by(KEY_COLS).len().filter(pl.col("len") > 1).height


def selected_bond_count(df: pl.DataFrame) -> int:
    if df.is_empty():
        return 0
    return df.select(
        (pl.col("cusip_id").cast(pl.Utf8).fill_null("") + pl.lit("|") + pl.col("bond_sym_id").cast(pl.Utf8).fill_null(""))
        .n_unique()
        .alias("n")
    ).item()


def load_preliminary_month(year: int, month: int, policy_variant: str = POLICY_VARIANT) -> pl.DataFrame:
    path = prelim_path(year, month, policy_variant)
    if not path.exists():
        raise FileNotFoundError(f"Missing preliminary-characteristics file: {path}")
    df = pl.read_parquet(path)
    if "policy_variant" in df.columns:
        df = df.filter(pl.col("policy_variant") == policy_variant)
    return df.with_row_index("row_id")


def load_history_counts_for_month(
    year: int,
    month: int,
    policy_variant: str = POLICY_VARIANT,
) -> pl.DataFrame:
    target_idx = month_index(year, month)
    paths = [(y, m, p) for y, m, p in available_prelim_paths(policy_variant) if month_index(y, m) <= target_idx]
    if not paths:
        raise FileNotFoundError(f"No preliminary-characteristics files found for policy {policy_variant}")

    frames: list[pl.DataFrame] = []
    for y, m, path in paths:
        cols = ["cusip_id", "bond_sym_id", "year_month", "total_return_candidate"]
        df = pl.read_parquet(path, columns=cols)
        frames.append(df)
    base = pl.concat(frames, how="vertical_relaxed").unique(subset=KEY_COLS, keep="first")
    base = base.with_columns(
        [
            pl.col("cusip_id").cast(pl.Utf8).str.slice(0, 6).alias("cusip6"),
            (
                pl.col("year_month").str.slice(0, 4).cast(pl.Int64) * 12
                + pl.col("year_month").str.slice(5, 2).cast(pl.Int64)
            ).alias("month_number"),
            pl.col("total_return_candidate").is_not_null().cast(pl.Int64).alias("return_observation_available"),
        ]
    )
    bond_counts = (
        base.sort(["cusip_id", "bond_sym_id", "month_number"])
        .with_columns(
            (
                pl.col("return_observation_available").cum_sum().over(["cusip_id", "bond_sym_id"])
                - pl.col("return_observation_available")
            ).alias("prior_bond_return_history_count")
        )
        .select(KEY_COLS + ["cusip6", "prior_bond_return_history_count"])
    )
    issuer_counts = (
        base.group_by(["cusip6", "year_month", "month_number"])
        .agg(pl.col("return_observation_available").max().alias("issuer_return_observation_available"))
        .sort(["cusip6", "month_number"])
        .with_columns(
            (
                pl.col("issuer_return_observation_available").cum_sum().over("cusip6")
                - pl.col("issuer_return_observation_available")
            ).alias("prior_issuer_return_history_count")
        )
        .select(["cusip6", "year_month", "prior_issuer_return_history_count"])
    )
    return bond_counts.join(issuer_counts, on=["cusip6", "year_month"], how="left")


def add_history_counts(df: pl.DataFrame, history_counts: pl.DataFrame | None = None) -> pl.DataFrame:
    if history_counts is None:
        if df.select("calendar_year").n_unique() != 1 or df.select("year_month").n_unique() != 1:
            raise ValueError("Standalone history loading expects a single-month frame")
        ym = df.select("year_month").item(0, 0)
        year = int(str(ym)[:4])
        month = int(str(ym)[5:7])
        history_counts = load_history_counts_for_month(year, month)
    cols = KEY_COLS + ["prior_bond_return_history_count"]
    joined = df.join(history_counts.select(cols), on=KEY_COLS, how="left")
    if "prior_issuer_return_history_count" in history_counts.columns:
        joined = joined.join(
            history_counts.select(["cusip6", "year_month", "prior_issuer_return_history_count"]).unique(
                subset=["cusip6", "year_month"], keep="first"
            ),
            on=["cusip6", "year_month"],
            how="left",
        )
    else:
        joined = joined.with_columns(pl.lit(None).cast(pl.Int64).alias("prior_issuer_return_history_count"))
    return joined.with_columns(
        [
            pl.col("prior_bond_return_history_count").fill_null(0).cast(pl.Int64),
            pl.col("prior_issuer_return_history_count").fill_null(0).cast(pl.Int64),
        ]
    )


def add_history_threshold_flags(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        [
            (pl.col("prior_bond_return_history_count") >= threshold).alias(
                f"rolling_history_{threshold}m_asof_flag"
            )
            for threshold in HISTORY_THRESHOLDS
        ]
    )


def add_highest_coupon_selection(df: pl.DataFrame, history_min_months: int) -> pl.DataFrame:
    eligible_flag = (
        pl.col("exante_pre_history_candidate_flag") & (pl.col("prior_bond_return_history_count") >= history_min_months)
    )
    eligible = df.with_columns(eligible_flag.alias("exante_history_eligible_flag")).filter(
        pl.col("exante_history_eligible_flag")
    )
    selected = (
        eligible.filter(pl.col("cusip6").is_not_null())
        .sort(
            ["cusip6", "year_month", "coupon_rate_for_selection", "cusip_id", "bond_sym_id"],
            descending=[False, False, True, False, False],
            nulls_last=True,
        )
        .unique(subset=["cusip6", "year_month"], keep="first", maintain_order=True)
        .select("row_id")
        .with_columns(pl.lit(True).alias("exante_highest_coupon_selected_flag"))
    )
    return (
        df.with_columns(eligible_flag.alias("exante_history_eligible_flag"))
        .join(selected, on="row_id", how="left")
        .with_columns(pl.col("exante_highest_coupon_selected_flag").fill_null(False))
        .with_columns(
            (
                pl.col("exante_history_eligible_flag") & pl.col("exante_highest_coupon_selected_flag")
            ).alias("exante_rule_inclusion_flag")
        )
    )


def add_provenance(df: pl.DataFrame, panel_name: str, rule_name: str, history_min_months: int) -> pl.DataFrame:
    caveat = (
        "Diagnostic ex-ante branch: rolling prior bond return-history screen uses only observations "
        "strictly before current year_month; highest-coupon representative uses month-local coupon/id fields; "
        "no non-extreme policy membership, return tail filter, final return choice, scaling, caps, winsorization, "
        "or full-Merton construction is applied."
    )
    return df.with_columns(
        [
            pl.lit(panel_name).alias("panel_name"),
            pl.lit(rule_name).alias("rule_name"),
            pl.lit(True).alias("exante_branch_flag"),
            pl.lit(True).alias("rolling_history_asof_flag"),
            pl.lit(False).alias("ex_post_return_filter_used_flag"),
            pl.lit(False).alias("static_full_sample_history_used_flag"),
            pl.lit(False).alias("non_extreme_policy_membership_used_flag"),
            pl.lit("highest_coupon_month_local").alias("representative_rule"),
            pl.lit(history_min_months).alias("history_min_months_required"),
            pl.lit(caveat).alias("exante_caveat_note"),
        ]
    )


def prepare_exante_frame(
    year: int,
    month: int,
    history_min_months: int,
    panel_name: str = DEFAULT_PANEL_NAME,
    rule_name: str = DEFAULT_RULE_NAME,
    history_counts: pl.DataFrame | None = None,
) -> pl.DataFrame:
    df = load_preliminary_month(year, month)
    df = add_rule_screen_columns(df)
    df = add_history_counts(df, history_counts)
    df = add_history_threshold_flags(df)
    df = add_highest_coupon_selection(df, history_min_months)
    df = add_provenance(df, panel_name, rule_name, history_min_months)
    selected = df.filter(pl.col("exante_rule_inclusion_flag"))
    selected = drop_forbidden_columns(selected)
    return selected


def threshold_waterfall(df: pl.DataFrame) -> dict[str, Any]:
    rows: dict[str, Any] = {
        "source_rows": df.height,
        "pre_history_candidate_rows": df.filter(pl.col("exante_pre_history_candidate_flag")).height
        if "exante_pre_history_candidate_flag" in df.columns
        else 0,
    }
    for threshold in HISTORY_THRESHOLDS:
        flag = f"rolling_history_{threshold}m_asof_flag"
        eligible = df.filter(pl.col("exante_pre_history_candidate_flag") & pl.col(flag))
        selected = (
            eligible.filter(pl.col("cusip6").is_not_null())
            .sort(
                ["cusip6", "year_month", "coupon_rate_for_selection", "cusip_id", "bond_sym_id"],
                descending=[False, False, True, False, False],
                nulls_last=True,
            )
            .unique(subset=["cusip6", "year_month"], keep="first", maintain_order=True)
        )
        rows[f"history_{threshold}m_eligible_rows"] = eligible.height
        rows[f"history_{threshold}m_selected_rows"] = selected.height
    return rows


def summarize_month(frame: pl.DataFrame, source_frame: pl.DataFrame | None = None) -> dict[str, Any]:
    forbidden = forbidden_output_columns(frame.columns)
    summary = {
        "selected_v0_rows": frame.height,
        "selected_cusip_symbol_bonds": selected_bond_count(frame),
        "duplicate_selected_keys": duplicate_key_count(frame),
        "forbidden_column_present": bool(forbidden),
        "forbidden_columns": ";".join(forbidden),
        "mean_total_return": frame.select(pl.col("total_return_candidate").mean()).item()
        if frame.height and "total_return_candidate" in frame.columns
        else None,
        "mean_maturity": frame.select(pl.col("remaining_maturity_years").mean()).item()
        if frame.height and "remaining_maturity_years" in frame.columns
        else None,
    }
    if source_frame is not None:
        summary.update(threshold_waterfall(source_frame))
    return summary


def validate_output(frame: pl.DataFrame) -> None:
    duplicate_keys = duplicate_key_count(frame)
    if duplicate_keys:
        raise ValueError(f"Duplicate selected keys detected: {duplicate_keys}")
    forbidden = forbidden_output_columns(frame.columns)
    if forbidden:
        raise ValueError(f"Forbidden output columns detected: {forbidden}")


def write_safe_parquet(frame: pl.DataFrame, final_path: Path) -> None:
    final_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = final_path.with_suffix(final_path.suffix + ".tmp")
    if temp_path.exists():
        temp_path.unlink()
    frame.write_parquet(temp_path)
    temp = pl.read_parquet(temp_path)
    validate_output(temp)
    os.replace(temp_path, final_path)


def construct_month(
    year: int,
    month: int,
    history_min_months: int = 36,
    panel_name: str = DEFAULT_PANEL_NAME,
    rule_name: str = DEFAULT_RULE_NAME,
    history_counts: pl.DataFrame | None = None,
    write_output: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    start = time.time()
    out_path = output_path(year, month, panel_name, rule_name)
    if out_path.exists() and not overwrite and write_output:
        frame = pl.read_parquet(out_path)
        summary = summarize_month(frame)
        summary.update(
            {
                "year": year,
                "month": month,
                "panel_name": panel_name,
                "rule_name": rule_name,
                "status": "skipped_existing",
                "output_path": str(out_path),
                "runtime_seconds": round(time.time() - start, 4),
                "error_message": "",
            }
        )
        return summary

    raw = load_preliminary_month(year, month)
    source = add_rule_screen_columns(raw)
    source = add_history_counts(source, history_counts)
    source = add_history_threshold_flags(source)
    source = add_highest_coupon_selection(source, history_min_months)
    selected = add_provenance(source.filter(pl.col("exante_rule_inclusion_flag")), panel_name, rule_name, history_min_months)
    selected = drop_forbidden_columns(selected)
    validate_output(selected)

    if write_output:
        write_safe_parquet(selected, out_path)

    summary = summarize_month(selected, source)
    summary.update(
        {
            "year": year,
            "month": month,
            "panel_name": panel_name,
            "rule_name": rule_name,
            "status": "dry_run" if not write_output else "succeeded",
            "output_path": str(out_path),
            "runtime_seconds": round(time.time() - start, 4),
            "error_message": "",
        }
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--month", type=int, required=True)
    parser.add_argument("--history-min-months", type=int, default=36)
    parser.add_argument("--panel-name", default=DEFAULT_PANEL_NAME)
    parser.add_argument("--rule-name", default=DEFAULT_RULE_NAME)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    row = construct_month(
        args.year,
        args.month,
        history_min_months=args.history_min_months,
        panel_name=args.panel_name,
        rule_name=args.rule_name,
        write_output=not args.dry_run,
        overwrite=args.overwrite,
    )
    print(
        "exante month status:",
        row["status"],
        "year_month:",
        ym_str(args.year, args.month),
        "rows:",
        row["selected_v0_rows"],
        "bonds:",
        row["selected_cusip_symbol_bonds"],
        "duplicates:",
        row["duplicate_selected_keys"],
    )


if __name__ == "__main__":
    main()
