#!/usr/bin/env python3
"""Audit candidate sample-rule revisions against TRACE Table I.

This is a read-only diagnostic audit. It writes reports only under
data/audit/phase2/trace_table1_candidate_revision_grid/ and does not write
production outputs, modify source files, create a final panel, scale returns,
winsorize/cap, choose final return/excess-return/DTD measures, apply additional
filters to production data, or construct full iterative Merton.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl


PANEL_NAME = "candidate_analysis_panel_v1"
RULE_NAME = "paper_like_static36_high_coupon_v1"
POLICY_VARIANT = "baseline_median_w5_10_200"
PAPER_ROWS = 144_933
PAPER_BONDS = 4_380
CURRENT_ROWS = 144_641
CURRENT_BONDS = 4_362

ANALYSIS_PANEL_MANIFEST = Path(
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    f"panel={PANEL_NAME}/rule={RULE_NAME}/_candidate_analysis_panel_manifest.csv"
)
CANDIDATE_SAMPLE_MANIFEST = Path(
    "data/derived/monthly_returns/trace/candidate_final_sample_panels/"
    f"rule={RULE_NAME}/_candidate_final_sample_panel_manifest.csv"
)
PRELIM_MANIFEST = Path("data/derived/monthly_returns/trace/preliminary_characteristics_candidates/_preliminary_characteristics_candidates_manifest.csv")
EXCESS_RETURN_ROOT = Path("data/derived/monthly_returns/trace/excess_return_candidates")
OUTPUT_DIR = Path("data/audit/phase2/trace_table1_candidate_revision_grid")
SCRIPT100_PATH = Path(__file__).resolve().parent / "100_audit_trace_return_construction_endpoint_cleaning.py"

REPRESENTATIVE_RULES = [
    "current_highest_coupon",
    "shortest_maturity",
    "longest_maturity",
    "deterministic_cusip_symbol",
    "lowest_coupon",
    "median_coupon_closest",
    "no_representative_selection",
    "most_observed_full_sample",
]
HISTORY_THRESHOLDS = [18, 24, 30, 36, 42, 48, 60]
MATURITY_BANDS = {
    "maturity_1_30y": (1.0, 30.0),
    "maturity_1_40y": (1.0, 40.0),
    "maturity_2_30y": (2.0, 30.0),
    "maturity_2_40y": (2.0, 40.0),
}
REQUESTED_POLICIES = [
    "baseline_median_w5_10_200",
    "baseline_median_w5_10_200_non_extreme",
    "baseline_median_w5_1_200",
    "robustness_vwap_w5_10_200",
    "comparison_last_w5_10_200",
    "coverage_median_w10_10_200",
]
TAIL_RULES = [
    "no_tail_cleaning",
    "exclude_abs_total_return_gt_10pct",
    "exclude_abs_total_return_gt_20pct",
    "exclude_abs_total_return_gt_50pct",
    "exclude_total_return_outside_p1_p99",
    "exclude_total_return_outside_p005_p995",
]
STAT_ORDER = ["mean", "std", "p10", "p25", "median", "p75", "p90"]
KEY_COLUMNS = ["cusip_id", "bond_sym_id", "year_month"]
POLICY_COLUMNS = [
    "cusip_id",
    "bond_sym_id",
    "year_month",
    "policy_variant",
    "total_return_candidate",
    "price_return",
    "coupon_return_component",
    "coupon_cash_flow_candidate",
    "begin_price",
    "end_price",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
]
POLICY_RETURN_COLUMNS = [
    "total_return_candidate",
    "price_return",
    "coupon_return_component",
    "coupon_cash_flow_candidate",
    "begin_price",
    "end_price",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
    "inferred_simple_rf1m_return",
    "inferred_treasury_matched_return",
    "total_minus_inferred_simple_rf1m_return",
    "total_minus_inferred_treasury_matched_return",
    "coupon_cash_flow_over_begin_price",
]
RULE_JOIN_COLUMNS = [
    "cusip_id",
    "bond_sym_id",
    "year_month",
    "panel_key",
    "cusip_bond_sym_pair",
    "cusip6",
    "calendar_year",
    "coupon_rate_for_selection",
    "remaining_maturity_years",
    "bond_history_months_full_target",
    "paper_like_base_no_maturity_flag",
    *[f"{band}_flag" for band in MATURITY_BANDS],
    "rep_current_highest_coupon_flag",
    "rep_shortest_maturity_flag",
    "rep_longest_maturity_flag",
    "rep_deterministic_cusip_symbol_flag",
    "rep_lowest_coupon_flag",
    "rep_median_coupon_closest_flag",
    "rep_most_observed_full_sample_flag",
]
GRID_COLUMNS = [
    "variant_id",
    "representative_rule",
    "history_threshold_months",
    "maturity_band",
    "return_policy_variant",
    "tail_cleaning_rule",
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
    "normalized_total_return_table1_distance",
    "normalized_rf_table1_distance",
    "normalized_best_excess_table1_distance",
    "table1_score",
    "combined_score",
    "total_return_mean_percent",
    "price_return_mean_percent",
    "coupon_component_mean_percent",
    "selected_coupon_mean",
    "selected_maturity_mean",
    "lookahead_classification",
    "static_history_flag",
    "notes",
]


@dataclass(frozen=True)
class VariantSpec:
    representative_rule: str
    history_threshold_months: int
    maturity_band: str
    return_policy_variant: str
    tail_cleaning_rule: str

    @property
    def variant_id(self) -> str:
        return (
            f"{self.representative_rule}__min_history_{self.history_threshold_months}m__"
            f"{self.maturity_band}__{self.return_policy_variant}__{self.tail_cleaning_rule}"
        )


def load_script100() -> Any:
    spec = importlib.util.spec_from_file_location("trace_endpoint_diag", SCRIPT100_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {SCRIPT100_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


helper = load_script100()
diag = helper.diag


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit candidate sample revision grid against TRACE Table I.")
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


def target_manifest_rows(manifest: pl.DataFrame) -> pl.DataFrame:
    return manifest.filter((pl.col("year") >= 2003) & (pl.col("year") <= 2020)).filter(
        ~((pl.col("year") == 2003) & (pl.col("month") < 8))
        & ~((pl.col("year") == 2020) & (pl.col("month") > 9))
    )


def discover_policy_paths() -> dict[str, list[str]]:
    paths: dict[str, list[str]] = {}
    if not EXCESS_RETURN_ROOT.exists():
        return paths
    for variant_dir in sorted(EXCESS_RETURN_ROOT.glob("year=*/month=*/policy_variant=*")):
        if not variant_dir.is_dir():
            continue
        year = int(variant_dir.parts[-3].split("=")[1])
        month = int(variant_dir.parts[-2].split("=")[1])
        if year < 2003 or (year == 2003 and month < 8) or year > 2020 or (year == 2020 and month > 9):
            continue
        variant = variant_dir.parts[-1].split("=", 1)[1]
        if variant not in REQUESTED_POLICIES:
            continue
        files = sorted(str(path) for path in variant_dir.glob("*.parquet"))
        if files:
            paths.setdefault(variant, []).extend(files)
    return {variant: paths[variant] for variant in REQUESTED_POLICIES if variant in paths}


def read_policy_frame(paths: list[str]) -> pl.DataFrame:
    first_columns = set(pl.read_parquet(paths[0], n_rows=0).columns)
    columns = [column for column in POLICY_COLUMNS if column in first_columns]
    return helper.prepare_returns(
        pl.scan_parquet(paths)
        .select(columns)
        .collect()
        .with_columns(helper.base_key_exprs())
    )


def read_preliminary_rule_frame(prelim_manifest: pl.DataFrame) -> pl.DataFrame:
    frame = helper.read_preliminary(prelim_manifest)
    maturity = pl.col("remaining_maturity_years").cast(pl.Float64, strict=False)
    expressions: list[pl.Expr] = []
    for band, (lower, upper) in MATURITY_BANDS.items():
        expressions.append(maturity.is_between(lower, upper, closed="both").fill_null(False).alias(f"{band}_flag"))
    base_no_maturity = (
        pl.col("paper_like_core_screen_flag").fill_null(False).cast(pl.Boolean)
        & pl.col("nonfinancial_screen_flag").fill_null(False).cast(pl.Boolean)
        & pl.col("major_exchange_screen_flag").fill_null(False).cast(pl.Boolean)
    )
    expressions.append(base_no_maturity.alias("paper_like_base_no_maturity_flag"))
    return add_representative_flags(frame.with_columns(expressions))


def add_selected_flag(df: pl.DataFrame, selected: pl.DataFrame, flag: str) -> pl.DataFrame:
    return df.join(selected.select("row_id").with_columns(pl.lit(True).alias(flag)), on="row_id", how="left").with_columns(
        pl.col(flag).fill_null(False)
    )


def add_representative_flags(df: pl.DataFrame) -> pl.DataFrame:
    highest = df.filter(pl.col("cusip6").is_not_null()).sort(
        ["cusip6", "year_month", "coupon_rate_for_selection", "cusip_id", "bond_sym_id"],
        descending=[False, False, True, False, False],
        nulls_last=True,
    ).unique(["cusip6", "year_month"], keep="first", maintain_order=True)
    lowest = df.filter(pl.col("cusip6").is_not_null()).sort(
        ["cusip6", "year_month", "coupon_rate_for_selection", "cusip_id", "bond_sym_id"],
        descending=[False, False, False, False, False],
        nulls_last=True,
    ).unique(["cusip6", "year_month"], keep="first", maintain_order=True)
    deterministic = df.filter(pl.col("cusip6").is_not_null()).sort(["cusip6", "year_month", "cusip_id", "bond_sym_id"]).unique(
        ["cusip6", "year_month"], keep="first", maintain_order=True
    )
    shortest = df.filter(pl.col("cusip6").is_not_null()).sort(
        ["cusip6", "year_month", "remaining_maturity_years", "cusip_id", "bond_sym_id"],
        descending=[False, False, False, False, False],
        nulls_last=True,
    ).unique(["cusip6", "year_month"], keep="first", maintain_order=True)
    longest = df.filter(pl.col("cusip6").is_not_null()).sort(
        ["cusip6", "year_month", "remaining_maturity_years", "cusip_id", "bond_sym_id"],
        descending=[False, False, True, False, False],
        nulls_last=True,
    ).unique(["cusip6", "year_month"], keep="first", maintain_order=True)
    most_observed = df.filter(pl.col("cusip6").is_not_null()).sort(
        ["cusip6", "year_month", "bond_history_months_full_target", "cusip_id", "bond_sym_id"],
        descending=[False, False, True, False, False],
        nulls_last=True,
    ).unique(["cusip6", "year_month"], keep="first", maintain_order=True)
    median = (
        df.filter(pl.col("cusip6").is_not_null())
        .sort(["cusip6", "year_month", "coupon_rate_for_selection", "cusip_id", "bond_sym_id"], nulls_last=True)
        .with_columns(
            [
                pl.len().over(["cusip6", "year_month"]).alias("_issuer_month_n"),
                pl.int_range(pl.len()).over(["cusip6", "year_month"]).alias("_issuer_month_rank0"),
            ]
        )
        .filter(pl.col("_issuer_month_rank0") == ((pl.col("_issuer_month_n") - 1) // 2))
    )
    flags = [
        (highest, "rep_current_highest_coupon_flag"),
        (shortest, "rep_shortest_maturity_flag"),
        (longest, "rep_longest_maturity_flag"),
        (deterministic, "rep_deterministic_cusip_symbol_flag"),
        (lowest, "rep_lowest_coupon_flag"),
        (median, "rep_median_coupon_closest_flag"),
        (most_observed, "rep_most_observed_full_sample_flag"),
    ]
    out = df
    for selected, flag in flags:
        out = add_selected_flag(out, selected, flag)
    return out


def representative_filter_expr(rule: str) -> pl.Expr:
    if rule == "no_representative_selection":
        return pl.lit(True)
    return pl.col(f"rep_{rule}_flag").fill_null(False).cast(pl.Boolean)


def build_sample(rule_frame: pl.DataFrame, representative_rule: str, history: int, maturity_band: str) -> pl.DataFrame:
    frame = rule_frame.filter(
        pl.col("paper_like_base_no_maturity_flag")
        & pl.col(f"{maturity_band}_flag")
        & (pl.col("bond_history_months_full_target") >= history)
        & representative_filter_expr(representative_rule)
    )
    return frame.select(
        [
            "cusip_id",
            "bond_sym_id",
            "year_month",
            "panel_key",
            "cusip_bond_sym_pair",
            "cusip6",
            "calendar_year",
            "coupon_rate_for_selection",
            "remaining_maturity_years",
        ]
    )


def policy_rule_frame(rule_frame: pl.DataFrame, policy_frame: pl.DataFrame) -> pl.DataFrame:
    rule_columns = [column for column in RULE_JOIN_COLUMNS if column in rule_frame.columns]
    return_columns = [column for column in [*KEY_COLUMNS, *POLICY_RETURN_COLUMNS] if column in policy_frame.columns]
    return rule_frame.select(rule_columns).join(policy_frame.select(return_columns), on=KEY_COLUMNS, how="inner")


def filter_sample_frame(policy_frame: pl.DataFrame, representative_rule: str, history: int, maturity_band: str) -> pl.DataFrame:
    return policy_frame.filter(
        pl.col("paper_like_base_no_maturity_flag")
        & pl.col(f"{maturity_band}_flag")
        & (pl.col("bond_history_months_full_target") >= history)
        & representative_filter_expr(representative_rule)
    )


def tail_filter_expr(frame: pl.DataFrame, rule: str) -> pl.Expr:
    total = pl.col("total_return_candidate").cast(pl.Float64, strict=False)
    if rule == "no_tail_cleaning":
        return pl.lit(True)
    if rule == "exclude_abs_total_return_gt_10pct":
        return total.abs() <= 0.10
    if rule == "exclude_abs_total_return_gt_20pct":
        return total.abs() <= 0.20
    if rule == "exclude_abs_total_return_gt_50pct":
        return total.abs() <= 0.50
    if rule == "exclude_total_return_outside_p1_p99":
        low = frame["total_return_candidate"].cast(pl.Float64, strict=False).quantile(0.01, "nearest")
        high = frame["total_return_candidate"].cast(pl.Float64, strict=False).quantile(0.99, "nearest")
        return total.is_between(float(low), float(high), closed="both")
    if rule == "exclude_total_return_outside_p005_p995":
        low = frame["total_return_candidate"].cast(pl.Float64, strict=False).quantile(0.005, "nearest")
        high = frame["total_return_candidate"].cast(pl.Float64, strict=False).quantile(0.995, "nearest")
        return total.is_between(float(low), float(high), closed="both")
    raise ValueError(f"Unknown tail rule {rule}")


def paper_denominator(target: str) -> float:
    values = [abs(float(diag.PAPER_TABLE1[target][stat])) for stat in STAT_ORDER]
    denom = sum(values) / len(values)
    return denom if denom else 1.0


def normalized_distance(raw_distance: float, target: str) -> float:
    if not math.isfinite(raw_distance):
        return float("inf")
    return raw_distance / paper_denominator(target)


def aggregate_stats(frame: pl.DataFrame, fields: dict[str, bool]) -> dict[str, Any]:
    if frame.is_empty():
        out: dict[str, Any] = {}
        for field in fields:
            for stat in ["n", "mean", "std", "p10", "p25", "median", "p75", "p90"]:
                out[f"{field}__{stat}"] = 0 if stat == "n" else None
        return out
    expressions: list[pl.Expr] = []
    for field, percent in fields.items():
        if field not in frame.columns:
            for stat in ["n", "mean", "std", "p10", "p25", "median", "p75", "p90"]:
                expressions.append((pl.lit(0) if stat == "n" else pl.lit(None).cast(pl.Float64)).alias(f"{field}__{stat}"))
            continue
        expr = pl.col(field).cast(pl.Float64, strict=False)
        if percent:
            expr = expr * 100.0
        expressions.extend(
            [
                expr.count().alias(f"{field}__n"),
                expr.mean().alias(f"{field}__mean"),
                expr.std().alias(f"{field}__std"),
                expr.quantile(0.10, "nearest").alias(f"{field}__p10"),
                expr.quantile(0.25, "nearest").alias(f"{field}__p25"),
                expr.median().alias(f"{field}__median"),
                expr.quantile(0.75, "nearest").alias(f"{field}__p75"),
                expr.quantile(0.90, "nearest").alias(f"{field}__p90"),
            ]
        )
    return frame.select(expressions).row(0, named=True)


def distance_from_stats(stats: dict[str, Any], field: str, target: str) -> float:
    if not stats.get(f"{field}__n"):
        return float("inf")
    distance = 0.0
    for stat in STAT_ORDER:
        value = stats.get(f"{field}__{stat}")
        if value is None:
            return float("inf")
        distance += abs(float(value) - float(diag.PAPER_TABLE1[target][stat]))
    return distance / len(STAT_ORDER)


def unique_bonds(frame: pl.DataFrame) -> int:
    return diag.unique_count(frame, ["cusip_id", "bond_sym_id"])


def score_frame(frame: pl.DataFrame) -> dict[str, Any]:
    rows = frame.height
    bonds = unique_bonds(frame)
    row_gap = rows - PAPER_ROWS
    bond_gap = bonds - PAPER_BONDS
    sample_score = abs(row_gap) / PAPER_ROWS + abs(bond_gap) / PAPER_BONDS
    stats = aggregate_stats(
        frame,
        {
            "total_return_candidate": True,
            "inferred_simple_rf1m_return": True,
            "inferred_treasury_matched_return": True,
            "simple_rf1m_excess_return_candidate": True,
            "treasury_tenor_matched_excess_return_candidate": True,
            "price_return": True,
            "coupon_return_component": True,
            "coupon_rate_for_selection": False,
            "remaining_maturity_years": False,
        },
    )
    total_distance = distance_from_stats(stats, "total_return_candidate", "total_return")
    rf_simple = distance_from_stats(stats, "inferred_simple_rf1m_return", "rf")
    rf_treasury = distance_from_stats(stats, "inferred_treasury_matched_return", "rf")
    rf_distance = min(rf_simple, rf_treasury)
    simple_distance = distance_from_stats(stats, "simple_rf1m_excess_return_candidate", "excess")
    treasury_distance = distance_from_stats(stats, "treasury_tenor_matched_excess_return_candidate", "excess")
    if simple_distance <= treasury_distance:
        best_excess = "simple_rf1m_excess_return_candidate"
        best_excess_distance = simple_distance
    else:
        best_excess = "treasury_tenor_matched_excess_return_candidate"
        best_excess_distance = treasury_distance
    normalized_total = normalized_distance(total_distance, "total_return")
    normalized_rf = normalized_distance(rf_distance, "rf")
    normalized_excess = normalized_distance(best_excess_distance, "excess")
    table1_score = normalized_total + normalized_rf + normalized_excess
    return {
        "rows": rows,
        "cusip_symbol_bonds": bonds,
        "row_gap": row_gap,
        "bond_gap": bond_gap,
        "sample_anchor_score": sample_score,
        "total_return_table1_distance": total_distance,
        "rf_table1_distance": rf_distance,
        "simple_excess_table1_distance": simple_distance,
        "treasury_excess_table1_distance": treasury_distance,
        "best_excess_return_candidate": best_excess,
        "best_excess_table1_distance": best_excess_distance,
        "normalized_total_return_table1_distance": normalized_total,
        "normalized_rf_table1_distance": normalized_rf,
        "normalized_best_excess_table1_distance": normalized_excess,
        "table1_score": table1_score,
        "combined_score": sample_score + table1_score,
        "total_return_mean_percent": stats.get("total_return_candidate__mean"),
        "price_return_mean_percent": stats.get("price_return__mean"),
        "coupon_component_mean_percent": stats.get("coupon_return_component__mean"),
        "selected_coupon_mean": stats.get("coupon_rate_for_selection__mean"),
        "selected_maturity_mean": stats.get("remaining_maturity_years__mean"),
    }


def lookahead_classification(representative_rule: str) -> str:
    if representative_rule == "most_observed_full_sample":
        return "representative_lookahead"
    if representative_rule == "no_representative_selection":
        return "diagnostic_no_representative_rule"
    return "month_local_representative_static_history"


def variant_notes(spec: VariantSpec) -> str:
    notes = ["Static/full-target-period history threshold; diagnostic only."]
    if spec.representative_rule == "most_observed_full_sample":
        notes.append("Representative rule uses full-sample observed history and is look-ahead.")
    if spec.tail_cleaning_rule != "no_tail_cleaning":
        notes.append("Tail rule is hypothetical and not applied to production data.")
    if spec.return_policy_variant != POLICY_VARIANT:
        notes.append("Return-policy comparison uses matched keys only; source files unchanged.")
    return " ".join(notes)


def score_variant(sample: pl.DataFrame, spec: VariantSpec) -> tuple[dict[str, Any], pl.DataFrame]:
    cleaned = sample.filter(tail_filter_expr(sample, spec.tail_cleaning_rule).fill_null(False))
    row = {
        "variant_id": spec.variant_id,
        "representative_rule": spec.representative_rule,
        "history_threshold_months": spec.history_threshold_months,
        "maturity_band": spec.maturity_band,
        "return_policy_variant": spec.return_policy_variant,
        "tail_cleaning_rule": spec.tail_cleaning_rule,
        **score_frame(cleaned),
        "lookahead_classification": lookahead_classification(spec.representative_rule),
        "static_history_flag": True,
        "notes": variant_notes(spec),
    }
    return row, cleaned


def top_rows(rows: list[dict[str, Any]], score: str, n: int = 50) -> list[dict[str, Any]]:
    valid = [row for row in rows if row.get(score) not in ("", None) and math.isfinite(float(row[score]))]
    return sorted(valid, key=lambda row: float(row[score]))[:n]


def best_by_group(rows: list[dict[str, Any]], group: str, score: str = "combined_score") -> list[dict[str, Any]]:
    best: dict[Any, dict[str, Any]] = {}
    for row in rows:
        key = row[group]
        if row.get(score) in ("", None) or not math.isfinite(float(row[score])):
            continue
        if key not in best or float(row[score]) < float(best[key][score]):
            best[key] = row
    return [best[key] for key in sorted(best)]


def read_current_sample(sample_manifest: pl.DataFrame) -> pl.DataFrame:
    return helper.read_candidate_sample(sample_manifest)


def validate_current_panel(panel_manifest: pl.DataFrame) -> pl.DataFrame:
    panel = helper.read_analysis_panel(panel_manifest)
    forbidden = diag.forbidden_columns(panel.columns)
    if panel.height != CURRENT_ROWS or unique_bonds(panel) != CURRENT_BONDS or diag.duplicate_keys(panel) != 0 or any(forbidden.values()):
        raise RuntimeError("Current candidate analysis panel failed approved validation expectations.")
    return panel


def grid_reports(rule_frame: pl.DataFrame, policy_frames: dict[str, pl.DataFrame]) -> tuple[list[dict[str, Any]], dict[str, VariantSpec]]:
    rows: list[dict[str, Any]] = []
    specs_by_id: dict[str, VariantSpec] = {}
    for policy_variant, raw_policy_frame in policy_frames.items():
        joined_policy_frame = policy_rule_frame(rule_frame, raw_policy_frame)
        for maturity_band in MATURITY_BANDS:
            for history in HISTORY_THRESHOLDS:
                for representative_rule in REPRESENTATIVE_RULES:
                    sample = filter_sample_frame(joined_policy_frame, representative_rule, history, maturity_band)
                    for tail_rule in TAIL_RULES:
                        spec = VariantSpec(
                            representative_rule=representative_rule,
                            history_threshold_months=history,
                            maturity_band=maturity_band,
                            return_policy_variant=policy_variant,
                            tail_cleaning_rule=tail_rule,
                        )
                        row, _ = score_variant(sample, spec)
                        rows.append(row)
                        specs_by_id[spec.variant_id] = spec
    return rows, specs_by_id


def reconstruct_variant(rule_frame: pl.DataFrame, policy_frames: dict[str, pl.DataFrame], spec: VariantSpec) -> pl.DataFrame:
    joined_policy_frame = policy_rule_frame(rule_frame, policy_frames[spec.return_policy_variant])
    sample = filter_sample_frame(joined_policy_frame, spec.representative_rule, spec.history_threshold_months, spec.maturity_band)
    _, frame = score_variant(sample, spec)
    return frame


def by_year_report(
    current_sample: pl.DataFrame,
    top_specs: list[VariantSpec],
    rule_frame: pl.DataFrame,
    policy_frames: dict[str, pl.DataFrame],
) -> list[dict[str, Any]]:
    frames: list[tuple[str, pl.DataFrame]] = [("current_candidate", current_sample)]
    for spec in top_specs:
        frames.append((spec.variant_id, reconstruct_variant(rule_frame, policy_frames, spec)))
    rows: list[dict[str, Any]] = []
    for variant, frame in frames:
        for year, part in sorted(frame.partition_by("calendar_year", as_dict=True).items()):
            year_value = int(year[0] if isinstance(year, tuple) else year)
            rows.append(
                {
                    "variant_id": variant,
                    "year": year_value,
                    "rows": part.height,
                    "bonds": unique_bonds(part),
                    "total_return_mean_percent": helper.summarize_field(part, "total_return_candidate", percent=True)["mean"],
                    "total_return_median_percent": helper.summarize_field(part, "total_return_candidate", percent=True)["median"],
                    "coupon_component_mean_percent": helper.summarize_field(part, "coupon_return_component", percent=True)["mean"],
                    "coupon_component_median_percent": helper.summarize_field(part, "coupon_return_component", percent=True)["median"],
                    "price_return_mean_percent": helper.summarize_field(part, "price_return", percent=True)["mean"],
                    "price_return_median_percent": helper.summarize_field(part, "price_return", percent=True)["median"],
                    "simple_excess_mean_percent": helper.summarize_field(part, "simple_rf1m_excess_return_candidate", percent=True)["mean"],
                    "simple_excess_median_percent": helper.summarize_field(part, "simple_rf1m_excess_return_candidate", percent=True)["median"],
                    "treasury_excess_mean_percent": helper.summarize_field(part, "treasury_tenor_matched_excess_return_candidate", percent=True)["mean"],
                    "treasury_excess_median_percent": helper.summarize_field(part, "treasury_tenor_matched_excess_return_candidate", percent=True)["median"],
                    "abs_total_return_gt_10pct": helper.return_extreme_counts(part, "total_return_candidate")["abs_gt_10pct"],
                    "abs_total_return_gt_20pct": helper.return_extreme_counts(part, "total_return_candidate")["abs_gt_20pct"],
                    "abs_total_return_gt_50pct": helper.return_extreme_counts(part, "total_return_candidate")["abs_gt_50pct"],
                }
            )
    return rows


def return_policy_comparison(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in best_by_group(rows, "return_policy_variant"):
        out.append(
            {
                "return_policy_variant": row["return_policy_variant"],
                "best_variant": row["variant_id"],
                "matched_rows": row["rows"],
                "matched_bonds": row["cusip_symbol_bonds"],
                "row_gap": row["row_gap"],
                "bond_gap": row["bond_gap"],
                "total_return_mean_percent": row["total_return_mean_percent"],
                "total_return_table1_distance": row["total_return_table1_distance"],
                "simple_excess_table1_distance": row["simple_excess_table1_distance"],
                "treasury_excess_table1_distance": row["treasury_excess_table1_distance"],
                "best_excess_return_candidate": row["best_excess_return_candidate"],
                "table1_score": row["table1_score"],
                "sample_anchor_score": row["sample_anchor_score"],
                "combined_score": row["combined_score"],
                "notes": "Best grid variant under this return-policy source; source return files unchanged.",
            }
        )
    return out


def tail_cleaning_comparison(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in best_by_group(rows, "tail_cleaning_rule"):
        out.append(
            {
                "tail_cleaning_rule": row["tail_cleaning_rule"],
                "best_variant": row["variant_id"],
                "rows_retained": row["rows"],
                "bonds_retained": row["cusip_symbol_bonds"],
                "row_gap": row["row_gap"],
                "bond_gap": row["bond_gap"],
                "total_return_table1_distance": row["total_return_table1_distance"],
                "rf_table1_distance": row["rf_table1_distance"],
                "best_excess_table1_distance": row["best_excess_table1_distance"],
                "table1_score": row["table1_score"],
                "combined_score": row["combined_score"],
                "notes": "Hypothetical only; no cleaned panel written.",
            }
        )
    return out


def representative_comparison(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in best_by_group(rows, "representative_rule"):
        out.append(
            {
                "representative_rule": row["representative_rule"],
                "best_variant": row["variant_id"],
                "rows": row["rows"],
                "bonds": row["cusip_symbol_bonds"],
                "total_return_mean_percent": row["total_return_mean_percent"],
                "coupon_mean": row["selected_coupon_mean"],
                "table1_score": row["table1_score"],
                "sample_anchor_score": row["sample_anchor_score"],
                "combined_score": row["combined_score"],
                "notes": row["notes"],
            }
        )
    return out


def history_comparison(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in best_by_group(rows, "history_threshold_months"):
        out.append(
            {
                "history_threshold_months": row["history_threshold_months"],
                "best_variant": row["variant_id"],
                "rows": row["rows"],
                "bonds": row["cusip_symbol_bonds"],
                "total_return_mean_percent": row["total_return_mean_percent"],
                "table1_score": row["table1_score"],
                "sample_anchor_score": row["sample_anchor_score"],
                "combined_score": row["combined_score"],
                "notes": row["notes"],
            }
        )
    return out


def find_current_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    for row in rows:
        if (
            row["representative_rule"] == "current_highest_coupon"
            and row["history_threshold_months"] == 36
            and row["maturity_band"] == "maturity_1_40y"
            and row["return_policy_variant"] == POLICY_VARIANT
            and row["tail_cleaning_rule"] == "no_tail_cleaning"
        ):
            return row
    raise RuntimeError("Current candidate cell not found in grid.")


def best_near_anchor(rows: list[dict[str, Any]], max_row_gap: int = 2_000, max_bond_gap: int = 100) -> dict[str, Any] | None:
    candidates = [
        row
        for row in rows
        if abs(int(row["row_gap"])) <= max_row_gap
        and abs(int(row["bond_gap"])) <= max_bond_gap
        and row["tail_cleaning_rule"] == "no_tail_cleaning"
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda row: float(row["combined_score"]))


def write_memo(
    path: Path,
    current: dict[str, Any],
    best_combined: dict[str, Any],
    best_sample: dict[str, Any],
    best_table1: dict[str, Any],
    near_anchor: dict[str, Any] | None,
    representative_rows: list[dict[str, Any]],
    policy_rows: list[dict[str, Any]],
) -> None:
    current_rep_best = next((row for row in representative_rows if row["representative_rule"] == "current_highest_coupon"), None)
    shortest_best = next((row for row in representative_rows if row["representative_rule"] == "shortest_maturity"), None)
    non_extreme_best = next((row for row in policy_rows if row["return_policy_variant"] == "baseline_median_w5_10_200_non_extreme"), None)
    near_text = (
        f"`{near_anchor['variant_id']}` with {near_anchor['rows']:,} rows / {near_anchor['cusip_symbol_bonds']:,} bonds"
        if near_anchor
        else "No no-cleaning variant within 2,000 rows and 100 bonds of the paper anchor was found."
    )
    text = f"""# TRACE Table I Candidate Revision Grid Memo

## Scope

This read-only grid tests whether revised candidate sample rules can preserve
the WRDS/TRACE paper row/bond anchor while improving Table I return statistics.
No production panel is written and no source files are changed.

## Current Candidate

- Current grid cell: `{current['variant_id']}`
- Rows/bonds: {current['rows']:,} / {current['cusip_symbol_bonds']:,}
- Sample anchor score: {current['sample_anchor_score']}
- Table I score: {current['table1_score']}
- Combined score: {current['combined_score']}
- Total-return mean: {current['total_return_mean_percent']} percent

## Best Grid Variants

- Best combined score: `{best_combined['variant_id']}` with {best_combined['rows']:,} rows / {best_combined['cusip_symbol_bonds']:,} bonds.
- Best sample-anchor score: `{best_sample['variant_id']}` with {best_sample['rows']:,} rows / {best_sample['cusip_symbol_bonds']:,} bonds.
- Best Table-I-only score: `{best_table1['variant_id']}` with {best_table1['rows']:,} rows / {best_table1['cusip_symbol_bonds']:,} bonds.
- Best no-cleaning near-anchor variant within 2,000 rows and 100 bonds: {near_text}.

## Interpretation

Highest-coupon selection remains a plausible source of total-return inflation:
the best current-highest-coupon variant has total-return mean
{current_rep_best['total_return_mean_percent'] if current_rep_best else ''} percent, while the best shortest-maturity
variant has total-return mean {shortest_best['total_return_mean_percent'] if shortest_best else ''} percent.

Endpoint-price construction did not appear to be the primary issue in the prior
endpoint audit because endpoint price < 10 and > 200 warnings were zero in the
selected sample. The remaining mismatch is more consistent with coupon-heavy
representative selection, return tail handling, and return-policy definition.

The non-extreme return-policy variant improves Table I fit in the prior audit
and in this grid its best variant is:
`{non_extreme_best['best_variant'] if non_extreme_best else 'unavailable'}`.
This is still diagnostic only and should not be treated as a final return
choice.

Shortest-maturity and longer static-history thresholds generally improve Table I
fit, but some combinations move away from the paper row/bond anchor. The grid
should be used to choose a next dry-run candidate rule, not to revise production
outputs silently.

## Recommendation

Dry-run the best near-anchor no-cleaning revised rule first if the goal is to
preserve sample size while reducing Table I mismatch. If Table I fit is the sole
diagnostic target, inspect the best Table-I-only variant separately, but do not
promote it without checking economic defensibility and paper-text alignment.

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

    validate_current_panel(panel_manifest)
    current_sample = read_current_sample(sample_manifest)
    if current_sample.height != CURRENT_ROWS or unique_bonds(current_sample) != CURRENT_BONDS:
        raise RuntimeError("Candidate sample layer failed current row/bond validation.")

    rule_frame = read_preliminary_rule_frame(prelim_manifest)
    policy_paths = discover_policy_paths()
    missing_policies = [policy for policy in REQUESTED_POLICIES if policy not in policy_paths]
    if missing_policies:
        print(f"Warning: missing return-policy variants: {missing_policies}")
    policy_frames = {policy: read_policy_frame(paths) for policy, paths in policy_paths.items()}
    if POLICY_VARIANT not in policy_frames:
        raise RuntimeError(f"Required baseline return-policy variant missing: {POLICY_VARIANT}")

    grid_rows, specs_by_id = grid_reports(rule_frame, policy_frames)
    current_row = find_current_row(grid_rows)
    if current_row["rows"] != CURRENT_ROWS or current_row["cusip_symbol_bonds"] != CURRENT_BONDS:
        raise RuntimeError(
            f"Current grid cell did not reconstruct current sample: {current_row['rows']} / {current_row['cusip_symbol_bonds']}"
        )

    top_combined = top_rows(grid_rows, "combined_score")
    top_sample = top_rows(grid_rows, "sample_anchor_score")
    top_table1 = top_rows(grid_rows, "table1_score")
    rep_rows = representative_comparison(grid_rows)
    hist_rows = history_comparison(grid_rows)
    policy_rows = return_policy_comparison(grid_rows)
    tail_rows = tail_cleaning_comparison(grid_rows)
    top10_specs = [specs_by_id[row["variant_id"]] for row in top_combined[:10] if row["variant_id"] in specs_by_id]
    by_year_rows = by_year_report(current_sample, top10_specs, rule_frame, policy_frames)
    near_anchor = best_near_anchor(grid_rows)

    write_dict_report(args.output_dir / "candidate_revision_variant_grid.csv", grid_rows, GRID_COLUMNS)
    write_dict_report(args.output_dir / "candidate_revision_top_by_combined_score.csv", top_combined, GRID_COLUMNS)
    write_dict_report(args.output_dir / "candidate_revision_top_by_sample_anchor.csv", top_sample, GRID_COLUMNS)
    write_dict_report(args.output_dir / "candidate_revision_top_by_table1_score.csv", top_table1, GRID_COLUMNS)
    write_dict_report(
        args.output_dir / "candidate_revision_representative_rule_comparison.csv",
        rep_rows,
        [
            "representative_rule",
            "best_variant",
            "rows",
            "bonds",
            "total_return_mean_percent",
            "coupon_mean",
            "table1_score",
            "sample_anchor_score",
            "combined_score",
            "notes",
        ],
    )
    write_dict_report(
        args.output_dir / "candidate_revision_history_threshold_comparison.csv",
        hist_rows,
        [
            "history_threshold_months",
            "best_variant",
            "rows",
            "bonds",
            "total_return_mean_percent",
            "table1_score",
            "sample_anchor_score",
            "combined_score",
            "notes",
        ],
    )
    write_dict_report(
        args.output_dir / "candidate_revision_return_policy_comparison.csv",
        policy_rows,
        [
            "return_policy_variant",
            "best_variant",
            "matched_rows",
            "matched_bonds",
            "row_gap",
            "bond_gap",
            "total_return_mean_percent",
            "total_return_table1_distance",
            "simple_excess_table1_distance",
            "treasury_excess_table1_distance",
            "best_excess_return_candidate",
            "table1_score",
            "sample_anchor_score",
            "combined_score",
            "notes",
        ],
    )
    write_dict_report(
        args.output_dir / "candidate_revision_tail_cleaning_diagnostics.csv",
        tail_rows,
        [
            "tail_cleaning_rule",
            "best_variant",
            "rows_retained",
            "bonds_retained",
            "row_gap",
            "bond_gap",
            "total_return_table1_distance",
            "rf_table1_distance",
            "best_excess_table1_distance",
            "table1_score",
            "combined_score",
            "notes",
        ],
    )
    write_dict_report(
        args.output_dir / "candidate_revision_by_year_for_top_variants.csv",
        by_year_rows,
        [
            "variant_id",
            "year",
            "rows",
            "bonds",
            "total_return_mean_percent",
            "total_return_median_percent",
            "coupon_component_mean_percent",
            "coupon_component_median_percent",
            "price_return_mean_percent",
            "price_return_median_percent",
            "simple_excess_mean_percent",
            "simple_excess_median_percent",
            "treasury_excess_mean_percent",
            "treasury_excess_median_percent",
            "abs_total_return_gt_10pct",
            "abs_total_return_gt_20pct",
            "abs_total_return_gt_50pct",
        ],
    )
    write_memo(
        args.output_dir / "candidate_revision_memo.md",
        current_row,
        top_combined[0],
        top_sample[0],
        top_table1[0],
        near_anchor,
        rep_rows,
        policy_rows,
    )

    print("\nTRACE Table I candidate revision grid summary")
    print(f"Current candidate rows/bonds: {current_row['rows']:,} / {current_row['cusip_symbol_bonds']:,}")
    print(f"Current combined/Table I score: {current_row['combined_score']:.4f} / {current_row['table1_score']:.4f}")
    print(
        "Best combined revised variant: "
        f"{top_combined[0]['variant_id']} ({top_combined[0]['rows']:,} rows / {top_combined[0]['cusip_symbol_bonds']:,} bonds)"
    )
    print(
        "Best near-anchor revised variant: "
        f"{near_anchor['variant_id'] if near_anchor else 'none'}"
        + (f" ({near_anchor['rows']:,} rows / {near_anchor['cusip_symbol_bonds']:,} bonds)" if near_anchor else "")
    )
    print(
        "Best Table-I-only variant: "
        f"{top_table1[0]['variant_id']} ({top_table1[0]['rows']:,} rows / {top_table1[0]['cusip_symbol_bonds']:,} bonds)"
    )
    replace_high_coupon = top_combined[0]["representative_rule"] != "current_highest_coupon"
    print(f"Highest-coupon should be replaced in next diagnostic dry run: {replace_high_coupon}")
    print(f"Recommended next dry-run rule: {near_anchor['variant_id'] if near_anchor else top_combined[0]['variant_id']}")
    print("No production outputs or final panel were created.")


if __name__ == "__main__":
    main()
