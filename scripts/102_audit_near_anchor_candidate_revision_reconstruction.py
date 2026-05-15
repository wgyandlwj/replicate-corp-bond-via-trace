#!/usr/bin/env python3
"""Reconstruct the near-anchor candidate revision as a read-only audit.

This audit reconstructs the best near-anchor no-cleaning diagnostic variant from
script 101 before any candidate-panel revision. It writes audit reports only
under data/audit/phase2/near_anchor_candidate_revision_reconstruction/ and does
not write production outputs, modify source files, create a final panel, scale
returns, winsorize/cap, choose final return/excess-return/DTD measures, apply
production filters, or construct full iterative Merton.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import polars as pl


SCRIPT101_PATH = Path(__file__).resolve().parent / "101_audit_trace_table1_candidate_revision_grid.py"

PAPER_ROWS = 144_933
PAPER_BONDS = 4_380
CURRENT_ROWS = 144_641
CURRENT_BONDS = 4_362
EXPECTED_TARGET_ROWS = 143_881
EXPECTED_TARGET_BONDS = 4_353
POLICY_BASELINE = "baseline_median_w5_10_200"
POLICY_NON_EXTREME = "baseline_median_w5_10_200_non_extreme"
TARGET_VARIANT_NAME = "paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic"
TARGET_GRID_VARIANT = "current_highest_coupon__min_history_36m__maturity_1_30y__baseline_median_w5_10_200_non_extreme__no_tail_cleaning"

ANALYSIS_PANEL_MANIFEST = Path(
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    "panel=candidate_analysis_panel_v1/rule=paper_like_static36_high_coupon_v1/_candidate_analysis_panel_manifest.csv"
)
CANDIDATE_SAMPLE_MANIFEST = Path(
    "data/derived/monthly_returns/trace/candidate_final_sample_panels/"
    "rule=paper_like_static36_high_coupon_v1/_candidate_final_sample_panel_manifest.csv"
)
PRELIM_MANIFEST = Path("data/derived/monthly_returns/trace/preliminary_characteristics_candidates/_preliminary_characteristics_candidates_manifest.csv")
OUTPUT_DIR = Path("data/audit/phase2/near_anchor_candidate_revision_reconstruction")

KEY_COLUMNS = ["cusip_id", "bond_sym_id", "year_month"]
STAT_ORDER = ["mean", "std", "p10", "p25", "median", "p75", "p90"]
SUMMARY_COLUMNS = [
    "rule_step",
    "rows",
    "cusip_symbol_bonds",
    "row_gap",
    "bond_gap",
    "sample_anchor_score",
    "total_return_table1_distance",
    "rf_table1_distance",
    "simple_excess_table1_distance",
    "treasury_excess_table1_distance",
    "best_excess_return_candidate",
    "best_excess_table1_distance",
    "table1_score",
    "combined_score",
    "total_return_mean_percent",
    "total_return_median_percent",
    "total_return_std_percent",
    "total_return_p10_percent",
    "total_return_p90_percent",
    "inferred_rf_mean_percent",
    "inferred_rf_median_percent",
    "simple_excess_mean_percent",
    "simple_excess_median_percent",
    "treasury_excess_mean_percent",
    "treasury_excess_median_percent",
    "coupon_component_mean_percent",
    "price_return_mean_percent",
    "selected_coupon_mean",
    "selected_maturity_mean",
    "notes",
]


def load_script101() -> Any:
    spec = importlib.util.spec_from_file_location("trace_revision_grid", SCRIPT101_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {SCRIPT101_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


grid = load_script101()
helper = grid.helper
diag = grid.diag


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit near-anchor candidate revision reconstruction.")
    parser.add_argument("--analysis-panel-manifest", type=Path, default=ANALYSIS_PANEL_MANIFEST)
    parser.add_argument("--candidate-sample-manifest", type=Path, default=CANDIDATE_SAMPLE_MANIFEST)
    parser.add_argument("--prelim-manifest", type=Path, default=PRELIM_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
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


def unique_count(df: pl.DataFrame, columns: list[str]) -> int:
    return diag.unique_count(df, columns)


def duplicate_keys(df: pl.DataFrame) -> int:
    return diag.duplicate_keys(df)


def sample_keys(rule_frame: pl.DataFrame, representative_rule: str, history: int, maturity_band: str) -> pl.DataFrame:
    columns = [
        "cusip_id",
        "bond_sym_id",
        "year_month",
        "panel_key",
        "cusip_bond_sym_pair",
        "cusip6",
        "calendar_year",
        "month_number",
        "permno",
        "gvkey",
        "coupon_rate_for_selection",
        "remaining_maturity_years",
        "bond_history_months_full_target",
        "paper_like_base_no_maturity_flag",
        f"{maturity_band}_flag",
        f"rep_{representative_rule}_flag",
    ]
    available = [column for column in columns if column in rule_frame.columns]
    return rule_frame.filter(
        pl.col("paper_like_base_no_maturity_flag")
        & pl.col(f"{maturity_band}_flag")
        & (pl.col("bond_history_months_full_target") >= history)
        & grid.representative_filter_expr(representative_rule)
    ).select(available)


def reconstruct_variant(
    rule_frame: pl.DataFrame,
    policy_frames: dict[str, pl.DataFrame],
    *,
    representative_rule: str,
    history: int,
    maturity_band: str,
    return_policy: str,
) -> pl.DataFrame:
    keys = sample_keys(rule_frame, representative_rule, history, maturity_band)
    return helper.prepare_returns(keys.join(policy_frames[return_policy], on=KEY_COLUMNS, how="inner"))


def stat_value(stats: dict[str, Any], field: str, stat: str) -> Any:
    return stats.get(f"{field}__{stat}")


def frame_summary(frame: pl.DataFrame, rule_step: str, notes: str) -> dict[str, Any]:
    score = grid.score_frame(frame)
    stats = grid.aggregate_stats(
        frame,
        {
            "total_return_candidate": True,
            "inferred_treasury_matched_return": True,
            "simple_rf1m_excess_return_candidate": True,
            "treasury_tenor_matched_excess_return_candidate": True,
            "coupon_return_component": True,
            "price_return": True,
            "coupon_rate_for_selection": False,
            "remaining_maturity_years": False,
        },
    )
    return {
        "rule_step": rule_step,
        **score,
        "total_return_median_percent": stat_value(stats, "total_return_candidate", "median"),
        "total_return_std_percent": stat_value(stats, "total_return_candidate", "std"),
        "total_return_p10_percent": stat_value(stats, "total_return_candidate", "p10"),
        "total_return_p90_percent": stat_value(stats, "total_return_candidate", "p90"),
        "inferred_rf_mean_percent": stat_value(stats, "inferred_treasury_matched_return", "mean"),
        "inferred_rf_median_percent": stat_value(stats, "inferred_treasury_matched_return", "median"),
        "simple_excess_mean_percent": stat_value(stats, "simple_rf1m_excess_return_candidate", "mean"),
        "simple_excess_median_percent": stat_value(stats, "simple_rf1m_excess_return_candidate", "median"),
        "treasury_excess_mean_percent": stat_value(stats, "treasury_tenor_matched_excess_return_candidate", "mean"),
        "treasury_excess_median_percent": stat_value(stats, "treasury_tenor_matched_excess_return_candidate", "median"),
        "notes": notes,
    }


def reconstruction_summary(target: pl.DataFrame) -> list[dict[str, Any]]:
    return [
        {
            "target_variant_name": TARGET_VARIANT_NAME,
            "grid_variant_name": TARGET_GRID_VARIANT,
            "n_rows": target.height,
            "n_unique_cusip_id": unique_count(target, ["cusip_id"]),
            "n_unique_bond_sym_id": unique_count(target, ["bond_sym_id"]),
            "n_unique_cusip_bond_sym_pairs": unique_count(target, ["cusip_id", "bond_sym_id"]),
            "n_unique_cusip6": unique_count(target, ["cusip6"]),
            "n_unique_permno": unique_count(target, ["permno"]),
            "n_unique_gvkey": unique_count(target, ["gvkey"]),
            "row_gap_vs_144933": target.height - PAPER_ROWS,
            "bond_gap_vs_4380": unique_count(target, ["cusip_id", "bond_sym_id"]) - PAPER_BONDS,
            "duplicate_keys": duplicate_keys(target),
            "expected_rows_match_script101": target.height == EXPECTED_TARGET_ROWS,
            "expected_bonds_match_script101": unique_count(target, ["cusip_id", "bond_sym_id"]) == EXPECTED_TARGET_BONDS,
            "validation_pass": target.height == EXPECTED_TARGET_ROWS
            and unique_count(target, ["cusip_id", "bond_sym_id"]) == EXPECTED_TARGET_BONDS
            and duplicate_keys(target) == 0,
        }
    ]


def nested_decomposition(rule_frame: pl.DataFrame, policy_frames: dict[str, pl.DataFrame]) -> tuple[list[dict[str, Any]], dict[str, pl.DataFrame]]:
    specs = [
        (
            "current_v1",
            "current panel: highest coupon, min_history_36m, maturity 1-40y, baseline policy, no tail cleaning",
            "maturity_1_40y",
            POLICY_BASELINE,
        ),
        (
            "maturity_1_30_only",
            "same as current, but maturity 1-30y",
            "maturity_1_30y",
            POLICY_BASELINE,
        ),
        (
            "non_extreme_policy_only",
            "same as current, but existing baseline_median_w5_10_200_non_extreme policy files",
            "maturity_1_40y",
            POLICY_NON_EXTREME,
        ),
        (
            "maturity_1_30_plus_non_extreme_policy",
            "target near-anchor diagnostic variant",
            "maturity_1_30y",
            POLICY_NON_EXTREME,
        ),
    ]
    frames: dict[str, pl.DataFrame] = {}
    rows: list[dict[str, Any]] = []
    for step, notes, maturity_band, policy in specs:
        frame = reconstruct_variant(
            rule_frame,
            policy_frames,
            representative_rule="current_highest_coupon",
            history=36,
            maturity_band=maturity_band,
            return_policy=policy,
        )
        frames[step] = frame
        rows.append(frame_summary(frame, step, notes))
    return rows, frames


def membership_comparison(current: pl.DataFrame, target: pl.DataFrame) -> list[dict[str, Any]]:
    current_keys = current.select([*KEY_COLUMNS, "panel_key"]).unique()
    target_keys = target.select([*KEY_COLUMNS, "panel_key"]).unique()
    current_labeled = current_keys.with_columns(pl.lit(True).alias("in_current"))
    target_labeled = target_keys.with_columns(pl.lit(True).alias("in_target"))
    joined = current_labeled.join(target_labeled, on=[*KEY_COLUMNS, "panel_key"], how="full", coalesce=True).with_columns(
        [
            pl.col("in_current").fill_null(False),
            pl.col("in_target").fill_null(False),
        ]
    )
    current_only_keys = joined.filter(pl.col("in_current") & ~pl.col("in_target")).select("panel_key")
    target_only_keys = joined.filter(~pl.col("in_current") & pl.col("in_target")).select("panel_key")
    both_keys = joined.filter(pl.col("in_current") & pl.col("in_target")).select("panel_key")
    current_only = current.join(current_only_keys, on="panel_key", how="inner")
    target_only = target.join(target_only_keys, on="panel_key", how="inner")
    both = current.join(both_keys, on="panel_key", how="inner")
    rows: list[dict[str, Any]] = [
        {
            "section": "overall",
            "year": "",
            "membership_group": "both",
            "rows": both.height,
            "bonds": unique_count(both, ["cusip_id", "bond_sym_id"]),
            "total_return_mean_percent": helper.summarize_field(both, "total_return_candidate", percent=True)["mean"],
            "coupon_component_mean_percent": helper.summarize_field(both, "coupon_return_component", percent=True)["mean"],
            "price_return_mean_percent": helper.summarize_field(both, "price_return", percent=True)["mean"],
            "coupon_mean": helper.summarize_field(both, "coupon_rate_for_selection", percent=False)["mean"],
            "maturity_mean": helper.summarize_field(both, "remaining_maturity_years", percent=False)["mean"],
            "notes": "Rows present in both current_v1 and target.",
        },
        {
            "section": "overall",
            "year": "",
            "membership_group": "current_only_removed",
            "rows": current_only.height,
            "bonds": unique_count(current_only, ["cusip_id", "bond_sym_id"]),
            "total_return_mean_percent": helper.summarize_field(current_only, "total_return_candidate", percent=True)["mean"],
            "coupon_component_mean_percent": helper.summarize_field(current_only, "coupon_return_component", percent=True)["mean"],
            "price_return_mean_percent": helper.summarize_field(current_only, "price_return", percent=True)["mean"],
            "coupon_mean": helper.summarize_field(current_only, "coupon_rate_for_selection", percent=False)["mean"],
            "maturity_mean": helper.summarize_field(current_only, "remaining_maturity_years", percent=False)["mean"],
            "notes": "Rows removed by maturity 1-30 and/or existing non-extreme policy.",
        },
        {
            "section": "overall",
            "year": "",
            "membership_group": "target_only_added",
            "rows": target_only.height,
            "bonds": unique_count(target_only, ["cusip_id", "bond_sym_id"]),
            "total_return_mean_percent": helper.summarize_field(target_only, "total_return_candidate", percent=True)["mean"],
            "coupon_component_mean_percent": helper.summarize_field(target_only, "coupon_return_component", percent=True)["mean"],
            "price_return_mean_percent": helper.summarize_field(target_only, "price_return", percent=True)["mean"],
            "coupon_mean": helper.summarize_field(target_only, "coupon_rate_for_selection", percent=False)["mean"],
            "maturity_mean": helper.summarize_field(target_only, "remaining_maturity_years", percent=False)["mean"],
            "notes": "Rows added in target but absent in current_v1.",
        },
    ]
    for label, frame in [("current_only_removed", current_only), ("target_only_added", target_only)]:
        for year, part in sorted(frame.partition_by("calendar_year", as_dict=True).items()):
            year_value = int(year[0] if isinstance(year, tuple) else year)
            rows.append(
                {
                    "section": "by_year",
                    "year": year_value,
                    "membership_group": label,
                    "rows": part.height,
                    "bonds": unique_count(part, ["cusip_id", "bond_sym_id"]),
                    "total_return_mean_percent": helper.summarize_field(part, "total_return_candidate", percent=True)["mean"],
                    "coupon_component_mean_percent": helper.summarize_field(part, "coupon_return_component", percent=True)["mean"],
                    "price_return_mean_percent": helper.summarize_field(part, "price_return", percent=True)["mean"],
                    "coupon_mean": helper.summarize_field(part, "coupon_rate_for_selection", percent=False)["mean"],
                    "maturity_mean": helper.summarize_field(part, "remaining_maturity_years", percent=False)["mean"],
                    "notes": "By-year membership change.",
                }
            )
    return rows


def table1_stats_rows(frames: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    fields = [
        ("total_return_candidate", "total_return"),
        ("inferred_simple_rf1m_return", "rf"),
        ("inferred_treasury_matched_return", "rf"),
        ("simple_rf1m_excess_return_candidate", "excess"),
        ("treasury_tenor_matched_excess_return_candidate", "excess"),
    ]
    rows: list[dict[str, Any]] = []
    for variant, frame in frames.items():
        for field, target in fields:
            stats = grid.aggregate_stats(frame, {field: True})
            distance = grid.distance_from_stats(stats, field, target)
            for stat in STAT_ORDER:
                candidate = stats.get(f"{field}__{stat}")
                paper = diag.PAPER_TABLE1[target][stat]
                rows.append(
                    {
                        "variant": variant,
                        "field": field,
                        "paper_target": target,
                        "statistic": stat,
                        "candidate_value_percent": candidate,
                        "paper_value_percent": paper,
                        "difference": candidate - paper if candidate is not None else None,
                        "absolute_difference": abs(candidate - paper) if candidate is not None else None,
                        "table1_distance": distance,
                        "notes": "Stored returns remain decimals; comparison reports percentage units.",
                    }
                )
        simple_stats = grid.aggregate_stats(frame, {"simple_rf1m_excess_return_candidate": True})
        treasury_stats = grid.aggregate_stats(frame, {"treasury_tenor_matched_excess_return_candidate": True})
        simple_mean_median = abs(simple_stats["simple_rf1m_excess_return_candidate__mean"] - diag.PAPER_TABLE1["excess"]["mean"]) + abs(
            simple_stats["simple_rf1m_excess_return_candidate__median"] - diag.PAPER_TABLE1["excess"]["median"]
        )
        treasury_mean_median = abs(treasury_stats["treasury_tenor_matched_excess_return_candidate__mean"] - diag.PAPER_TABLE1["excess"]["mean"]) + abs(
            treasury_stats["treasury_tenor_matched_excess_return_candidate__median"] - diag.PAPER_TABLE1["excess"]["median"]
        )
        simple_distance = grid.distance_from_stats(simple_stats, "simple_rf1m_excess_return_candidate", "excess")
        treasury_distance = grid.distance_from_stats(treasury_stats, "treasury_tenor_matched_excess_return_candidate", "excess")
        rows.append(
            {
                "variant": variant,
                "field": "best_excess_definition",
                "paper_target": "excess",
                "statistic": "mean_median_closeness",
                "candidate_value_percent": "",
                "paper_value_percent": "",
                "difference": "",
                "absolute_difference": min(simple_mean_median, treasury_mean_median),
                "table1_distance": "",
                "notes": "simple_rf1m_excess_return_candidate"
                if simple_mean_median <= treasury_mean_median
                else "treasury_tenor_matched_excess_return_candidate",
            }
        )
        rows.append(
            {
                "variant": variant,
                "field": "best_excess_definition",
                "paper_target": "excess",
                "statistic": "full_distribution_closeness",
                "candidate_value_percent": "",
                "paper_value_percent": "",
                "difference": "",
                "absolute_difference": min(simple_distance, treasury_distance),
                "table1_distance": min(simple_distance, treasury_distance),
                "notes": "simple_rf1m_excess_return_candidate" if simple_distance <= treasury_distance else "treasury_tenor_matched_excess_return_candidate",
            }
        )
    return rows


def coupon_bias_diagnostic(rule_frame: pl.DataFrame, policy_frames: dict[str, pl.DataFrame], target: pl.DataFrame) -> list[dict[str, Any]]:
    joined_policy = grid.policy_rule_frame(rule_frame, policy_frames[POLICY_NON_EXTREME])
    eligible = grid.filter_sample_frame(joined_policy, "no_representative_selection", 36, "maturity_1_30y")
    target_keys = target.select("panel_key").with_columns(pl.lit(True).alias("target_selected_flag"))
    eligible = eligible.join(target_keys, on="panel_key", how="left").with_columns(pl.col("target_selected_flag").fill_null(False))
    selected_issuer_months = eligible.filter(pl.col("target_selected_flag")).select(["cusip6", "year_month"]).unique()
    eligible = eligible.join(selected_issuer_months, on=["cusip6", "year_month"], how="inner")
    selected = eligible.filter(pl.col("target_selected_flag"))
    nonselected = eligible.filter(~pl.col("target_selected_flag"))
    rows: list[dict[str, Any]] = []
    for sample, frame in [("target_selected", selected), ("eligible_nonselected", nonselected)]:
        for field, percent in [
            ("coupon_rate_for_selection", False),
            ("coupon_return_component", True),
            ("price_return", True),
            ("total_return_candidate", True),
        ]:
            stats = helper.summarize_field(frame, field, percent=percent)
            rows.append(
                {
                    "section": "distribution",
                    "sample": sample,
                    "bucket": "",
                    "field": field,
                    **stats,
                    "notes": "Return-like fields are reported in percentage units.",
                }
            )
    ranked = selected.sort("coupon_rate_for_selection").with_row_index("coupon_rank")
    ranked = ranked.with_columns(((pl.col("coupon_rank") * 10 / max(ranked.height, 1)).floor().cast(pl.Int64) + 1).clip(1, 10).alias("coupon_decile"))
    for row in (
        ranked.group_by("coupon_decile")
        .agg(
            [
                pl.len().alias("n"),
                pl.col("coupon_rate_for_selection").mean().alias("coupon_mean"),
                (pl.col("total_return_candidate").mean() * 100).alias("total_return_mean_percent"),
                (pl.col("coupon_return_component").mean() * 100).alias("coupon_component_mean_percent"),
                (pl.col("price_return").mean() * 100).alias("price_return_mean_percent"),
            ]
        )
        .sort("coupon_decile")
        .to_dicts()
    ):
        rows.append(
            {
                "section": "coupon_decile",
                "sample": "target_selected",
                "bucket": row["coupon_decile"],
                "field": "coupon_decile_return_profile",
                "n": row["n"],
                "missing": "",
                "mean": row["total_return_mean_percent"],
                "std": "",
                "p10": "",
                "p25": "",
                "median": "",
                "p75": "",
                "p90": "",
                "min": "",
                "max": "",
                "notes": f"coupon_mean={row['coupon_mean']}; coupon_component_mean={row['coupon_component_mean_percent']}; price_return_mean={row['price_return_mean_percent']}",
            }
        )
    nonselected_avg = (
        nonselected.group_by(["cusip6", "year_month"])
        .agg(
            [
                pl.col("total_return_candidate").mean().alias("nonselected_total_return_mean"),
                pl.col("coupon_return_component").mean().alias("nonselected_coupon_component_mean"),
                pl.col("price_return").mean().alias("nonselected_price_return_mean"),
            ]
        )
    )
    paired = selected.join(nonselected_avg, on=["cusip6", "year_month"], how="inner").with_columns(
        [
            (pl.col("total_return_candidate") - pl.col("nonselected_total_return_mean")).alias("diff_total_return"),
            (pl.col("coupon_return_component") - pl.col("nonselected_coupon_component_mean")).alias("diff_coupon_component"),
            (pl.col("price_return") - pl.col("nonselected_price_return_mean")).alias("diff_price_return"),
        ]
    )
    for field in ["diff_total_return", "diff_coupon_component", "diff_price_return"]:
        stats = helper.summarize_field(paired, field, percent=True)
        rows.append(
            {
                "section": "paired_selected_minus_nonselected",
                "sample": "target_selected_vs_nonselected",
                "bucket": "overall",
                "field": field,
                **stats,
                "notes": "Target selected highest-coupon row minus average nonselected eligible rows in same CUSIP6 issuer-month.",
            }
        )
    return rows


def return_policy_provenance(policy_frames: dict[str, pl.DataFrame], current: pl.DataFrame) -> list[dict[str, Any]]:
    baseline = policy_frames[POLICY_BASELINE]
    non_extreme = policy_frames[POLICY_NON_EXTREME]
    current_keys = current.select(KEY_COLUMNS).unique()
    baseline_current = baseline.join(current_keys, on=KEY_COLUMNS, how="inner")
    non_extreme_current = non_extreme.join(current_keys, on=KEY_COLUMNS, how="inner")
    matched = baseline_current.join(non_extreme_current, on=KEY_COLUMNS, how="inner", suffix="_non_extreme")
    rows: list[dict[str, Any]] = []
    for field in [
        "total_return_candidate",
        "simple_rf1m_excess_return_candidate",
        "treasury_tenor_matched_excess_return_candidate",
    ]:
        if field in matched.columns and f"{field}_non_extreme" in matched.columns:
            changed = int(
                matched.select(
                    (
                        (pl.col(field).cast(pl.Float64, strict=False) - pl.col(f"{field}_non_extreme").cast(pl.Float64, strict=False)).abs()
                        > 1e-12
                    )
                    .fill_null(False)
                    .sum()
                ).item()
                or 0
            )
        else:
            changed = None
        rows.append(
            {
                "component": field,
                "classification": "existing_precomputed_return_policy_variant",
                "files_used": "data/derived/monthly_returns/trace/excess_return_candidates/year=YYYY/month=MM/policy_variant=baseline_median_w5_10_200_non_extreme/",
                "baseline_current_keys": baseline_current.height,
                "non_extreme_current_keys": non_extreme_current.height,
                "matched_keys": matched.height,
                "baseline_keys_not_in_non_extreme": baseline_current.height - matched.height,
                "return_value_changed_on_matched_keys": changed,
                "consistent_with_no_new_tail_cleaning_instruction": True,
                "requires_new_candidate_panel_branch_if_used": True,
                "notes": "The non-extreme policy is read from an existing precomputed excess-return candidate policy_variant. This audit does not create new tail cleaning or overwrite source returns.",
            }
        )
    rows.append(
        {
            "component": "policy_provenance_summary",
            "classification": "A_existing_precomputed_return_policy_variant",
            "files_used": "existing excess_return_candidates policy_variant directories",
            "baseline_current_keys": baseline_current.height,
            "non_extreme_current_keys": non_extreme_current.height,
            "matched_keys": matched.height,
            "baseline_keys_not_in_non_extreme": baseline_current.height - matched.height,
            "return_value_changed_on_matched_keys": "",
            "consistent_with_no_new_tail_cleaning_instruction": True,
            "requires_new_candidate_panel_branch_if_used": True,
            "notes": "Not treated as a final filter here. It would require an explicit new candidate-panel branch before any production revision.",
        }
    )
    return rows


def write_memo(
    path: Path,
    nested_rows: list[dict[str, Any]],
    summary: dict[str, Any],
    membership_rows: list[dict[str, Any]],
    provenance_rows: list[dict[str, Any]],
) -> None:
    nested = {row["rule_step"]: row for row in nested_rows}
    current = nested["current_v1"]
    maturity = nested["maturity_1_30_only"]
    non_extreme = nested["non_extreme_policy_only"]
    target = nested["maturity_1_30_plus_non_extreme_policy"]
    current_only = next(row for row in membership_rows if row["section"] == "overall" and row["membership_group"] == "current_only_removed")
    target_only = next(row for row in membership_rows if row["section"] == "overall" and row["membership_group"] == "target_only_added")
    provenance_summary = next(row for row in provenance_rows if row["component"] == "policy_provenance_summary")
    text = f"""# Near-Anchor Candidate Revision Reconstruction Memo

## Reconstruction

Target diagnostic variant:

`{TARGET_VARIANT_NAME}`

Grid alias:

`{TARGET_GRID_VARIANT}`

The variant reconstructs to {summary['n_rows']:,} rows and
{summary['n_unique_cusip_bond_sym_pairs']:,} CUSIP+symbol bonds. Expected
script-101 counts match: rows={summary['expected_rows_match_script101']},
bonds={summary['expected_bonds_match_script101']}. Duplicate keys:
{summary['duplicate_keys']}.

## Nested Changes

- Current v1: {current['rows']:,} rows / {current['cusip_symbol_bonds']:,} bonds; Table I score {current['table1_score']}
- Maturity 1-30 only: {maturity['rows']:,} rows / {maturity['cusip_symbol_bonds']:,} bonds; Table I score {maturity['table1_score']}
- Non-extreme policy only: {non_extreme['rows']:,} rows / {non_extreme['cusip_symbol_bonds']:,} bonds; Table I score {non_extreme['table1_score']}
- Target combined change: {target['rows']:,} rows / {target['cusip_symbol_bonds']:,} bonds; Table I score {target['table1_score']}

The improvement comes from both components, with the maturity 1-30 screen
removing long-maturity/high-coupon exposure and the existing non-extreme policy
removing a smaller set of extreme return rows.

## Membership Change

- Rows in current only: {current_only['rows']:,}
- Rows in target only: {target_only['rows']:,}
- Current-only total-return mean: {current_only['total_return_mean_percent']} percent
- Current-only coupon component mean: {current_only['coupon_component_mean_percent']} percent
- Current-only maturity mean: {current_only['maturity_mean']} years

The removed rows help explain the Table I improvement if they have higher return
dispersion and/or coupon/maturity exposure than the retained rows.

## Return-Policy Provenance

The non-extreme policy classification is:

`{provenance_summary['classification']}`

It is read from existing precomputed excess-return candidate files, not created
as a new tail-cleaning rule in this audit. On matched current keys, the audit
reports whether return values changed; keys absent from the non-extreme policy
are the source of row reduction. Using this policy in a produced candidate panel
would require a new explicit candidate-panel branch.

## Recommendation

The near-anchor variant is a plausible next dry-run candidate, but not a final
choice. A dry run should use exactly:

`{TARGET_VARIANT_NAME}`

with highest-coupon representative selection, static full-target-period
36-month history, maturity 1-30 years, and the existing
`baseline_median_w5_10_200_non_extreme` return-policy input.

This audit did not create production outputs, a final panel, scaling,
caps/winsorization, a final return choice, a final excess-return choice, a final
DTD choice, source edits, row drops, or a full Merton solver.
"""
    write_text(path, text)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    panel_manifest = helper.read_manifest(args.analysis_panel_manifest)
    sample_manifest = helper.read_manifest(args.candidate_sample_manifest)
    prelim_manifest = helper.read_manifest(args.prelim_manifest)

    current_panel = grid.validate_current_panel(panel_manifest)
    if current_panel.height != CURRENT_ROWS or unique_count(current_panel, ["cusip_id", "bond_sym_id"]) != CURRENT_BONDS:
        raise RuntimeError("Current candidate analysis panel failed approved validation.")
    current_sample_layer = grid.read_current_sample(sample_manifest)
    if current_sample_layer.height != CURRENT_ROWS:
        raise RuntimeError("Current candidate sample layer failed approved row-count validation.")

    rule_frame = grid.read_preliminary_rule_frame(prelim_manifest)
    policy_paths = grid.discover_policy_paths()
    for policy in [POLICY_BASELINE, POLICY_NON_EXTREME]:
        if policy not in policy_paths:
            raise RuntimeError(f"Missing required policy_variant files: {policy}")
    policy_frames = {policy: grid.read_policy_frame(policy_paths[policy]) for policy in [POLICY_BASELINE, POLICY_NON_EXTREME]}

    nested_rows, nested_frames = nested_decomposition(rule_frame, policy_frames)
    target = nested_frames["maturity_1_30_plus_non_extreme_policy"]
    summary = reconstruction_summary(target)[0]
    if not summary["validation_pass"]:
        raise RuntimeError(f"Target reconstruction failed expected validation: {summary}")

    membership_rows = membership_comparison(nested_frames["current_v1"], target)
    table_rows = table1_stats_rows({"current_v1": nested_frames["current_v1"], "target_near_anchor": target})
    coupon_rows = coupon_bias_diagnostic(rule_frame, policy_frames, target)
    provenance_rows = return_policy_provenance(policy_frames, nested_frames["current_v1"])

    write_dict_report(
        args.output_dir / "near_anchor_variant_reconstruction_summary.csv",
        [summary],
        [
            "target_variant_name",
            "grid_variant_name",
            "n_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_unique_cusip_bond_sym_pairs",
            "n_unique_cusip6",
            "n_unique_permno",
            "n_unique_gvkey",
            "row_gap_vs_144933",
            "bond_gap_vs_4380",
            "duplicate_keys",
            "expected_rows_match_script101",
            "expected_bonds_match_script101",
            "validation_pass",
        ],
    )
    write_dict_report(args.output_dir / "near_anchor_nested_rule_decomposition.csv", nested_rows, SUMMARY_COLUMNS)
    write_dict_report(
        args.output_dir / "near_anchor_current_vs_target_membership.csv",
        membership_rows,
        [
            "section",
            "year",
            "membership_group",
            "rows",
            "bonds",
            "total_return_mean_percent",
            "coupon_component_mean_percent",
            "price_return_mean_percent",
            "coupon_mean",
            "maturity_mean",
            "notes",
        ],
    )
    write_dict_report(
        args.output_dir / "near_anchor_table1_reconciliation.csv",
        table_rows,
        [
            "variant",
            "field",
            "paper_target",
            "statistic",
            "candidate_value_percent",
            "paper_value_percent",
            "difference",
            "absolute_difference",
            "table1_distance",
            "notes",
        ],
    )
    write_dict_report(
        args.output_dir / "near_anchor_coupon_bias_diagnostic.csv",
        coupon_rows,
        ["section", "sample", "bucket", "field", "n", "missing", "mean", "std", "p10", "p25", "median", "p75", "p90", "min", "max", "notes"],
    )
    write_dict_report(
        args.output_dir / "near_anchor_return_policy_provenance.csv",
        provenance_rows,
        [
            "component",
            "classification",
            "files_used",
            "baseline_current_keys",
            "non_extreme_current_keys",
            "matched_keys",
            "baseline_keys_not_in_non_extreme",
            "return_value_changed_on_matched_keys",
            "consistent_with_no_new_tail_cleaning_instruction",
            "requires_new_candidate_panel_branch_if_used",
            "notes",
        ],
    )
    write_memo(
        args.output_dir / "near_anchor_revision_recommendation_memo.md",
        nested_rows,
        summary,
        membership_rows,
        provenance_rows,
    )

    nested = {row["rule_step"]: row for row in nested_rows}
    current_score = nested["current_v1"]["table1_score"]
    target_score = nested["maturity_1_30_plus_non_extreme_policy"]["table1_score"]
    maturity_score = nested["maturity_1_30_only"]["table1_score"]
    nonextreme_score = nested["non_extreme_policy_only"]["table1_score"]
    high_coupon_pair = next(
        (row for row in coupon_rows if row["section"] == "paired_selected_minus_nonselected" and row["field"] == "diff_total_return"),
        None,
    )
    policy_summary = next(row for row in provenance_rows if row["component"] == "policy_provenance_summary")

    print("\nNear-anchor candidate revision reconstruction summary")
    print(f"Target variant rows/bonds: {summary['n_rows']:,} / {summary['n_unique_cusip_bond_sym_pairs']:,}")
    print(f"Current vs target Table I score: {current_score:.4f} -> {target_score:.4f}")
    print(f"Source of improvement: maturity-only score={maturity_score:.4f}; non-extreme-only score={nonextreme_score:.4f}")
    print(f"Non-extreme policy provenance: {policy_summary['classification']}")
    print(
        "High-coupon bias remains: "
        + (
            f"paired selected-minus-nonselected total-return mean={high_coupon_pair['mean']:.4f}%"
            if high_coupon_pair and high_coupon_pair["mean"] is not None
            else "inconclusive"
        )
    )
    print(f"Recommendation: dry-run {TARGET_VARIANT_NAME} as a diagnostic candidate branch before any panel revision.")
    print("No production outputs or final panel were created.")


if __name__ == "__main__":
    main()
