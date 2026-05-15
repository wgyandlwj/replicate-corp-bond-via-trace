#!/usr/bin/env python3
"""Audit TRACE return construction, endpoint prices, coupons, and tail rules.

This is a read-only diagnostic audit. It writes reports only under
data/audit/phase2/trace_return_construction_endpoint_cleaning/ and does not
write production outputs, modify source files, create a final panel, scale
returns, winsorize/cap, choose final return/excess-return/DTD measures, apply
additional filters, or construct full iterative Merton.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
from pathlib import Path
from typing import Any

import polars as pl


PANEL_NAME = "candidate_analysis_panel_v1"
RULE_NAME = "paper_like_static36_high_coupon_v1"
POLICY_VARIANT = "baseline_median_w5_10_200"
PAPER_ROWS = 144_933
PAPER_BONDS = 4_380
EXPECTED_PANEL_ROWS = 144_641
EXPECTED_PANEL_BONDS = 4_362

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
TOTAL_RETURN_POLICY_MANIFEST = Path(
    "data/derived/monthly_returns/trace/total_return_policy_applied_candidates/_total_return_policy_applied_candidates_manifest.csv"
)
TOTAL_RETURN_CANDIDATE_MANIFEST = Path(
    "data/derived/monthly_returns/trace/total_return_candidates/_monthly_total_return_candidates_manifest.csv"
)
OUTPUT_DIR = Path("data/audit/phase2/trace_return_construction_endpoint_cleaning")
SCRIPT99_PATH = Path(__file__).resolve().parent / "99_audit_trace_table1_return_definition_diagnostics.py"

KEY_COLUMNS = ["cusip_id", "bond_sym_id", "year_month"]
RETURN_FIELDS = [
    "total_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
]
RETURN_DECOMPOSITION_FIELDS = [
    ("total_return_candidate", "return", "TRACE total-return candidate"),
    ("price_return", "return", "Price return component, if present"),
    ("coupon_return_component", "return", "Coupon return component, if present"),
    ("coupon_cash_flow_over_begin_price", "return", "Coupon cash flow divided by begin price"),
    ("begin_price", "price", "Beginning endpoint price"),
    ("end_price", "price", "Ending endpoint price"),
    ("coupon_cash_flow_candidate", "cash_flow", "Coupon cash-flow candidate"),
    ("inferred_simple_rf1m_return", "return", "Total return minus simple RF1M excess"),
    ("inferred_treasury_matched_return", "return", "Total return minus Treasury-matched excess"),
    ("simple_rf1m_excess_return_candidate", "return", "Simple RF1M excess-return candidate"),
    ("treasury_tenor_matched_excess_return_candidate", "return", "Treasury tenor-matched excess-return candidate"),
]
FLAG_COLUMNS = [
    "price_valid_positive_pair_flag",
    "price_valid_1_200_pair_flag",
    "price_valid_1_500_pair_flag",
    "price_valid_10_200_pair_flag",
    "price_valid_10_500_pair_flag",
    "begin_endpoint_price_lt_1",
    "begin_endpoint_price_lt_10",
    "begin_endpoint_price_gt_200",
    "begin_endpoint_price_gt_500",
    "begin_endpoint_price_gt_1000",
    "end_endpoint_price_lt_1",
    "end_endpoint_price_lt_10",
    "end_endpoint_price_gt_200",
    "end_endpoint_price_gt_500",
    "end_endpoint_price_gt_1000",
    "either_endpoint_price_flagged_lt_1",
    "either_endpoint_price_flagged_lt_10",
    "either_endpoint_price_flagged_gt_200",
    "either_endpoint_price_flagged_gt_500",
    "either_endpoint_price_flagged_gt_1000",
    "total_return_extreme_flag",
    "total_extreme_but_price_not_extreme",
    "price_extreme_but_total_not_extreme",
]
PRELIM_COLUMNS = [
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
    "begin_endpoint_trade_date",
    "end_endpoint_trade_date",
    "price_transition_category",
    "coupon_feasibility_category",
    "begin_cpn_rt",
    "end_cpn_rt",
    "begin_cpn_type_cd",
    "end_cpn_type_cd",
    "begin_grade",
    "end_grade",
    "remaining_maturity_years",
    "matched_treasury_tenor",
    "rf1m_monthly_return_duration",
    "rf1m_monthly_return_30d",
    "rf3m_monthly_return_duration",
    "matched_treasury_monthly_return",
    "simple_rf1m_excess_return_candidate",
    "simple_rf1m_30d_excess_return_check",
    "treasury_tenor_matched_excess_return_candidate",
    "permno",
    "gvkey",
    "share_code",
    "exchange_code",
    "crsp_sic",
    "annual_sic",
    "ccm_sic",
    "all_preliminary_characteristics_available_flag",
    *FLAG_COLUMNS,
]
STAT_COLUMNS = ["n", "missing", "mean", "std", "p10", "p25", "median", "p75", "p90", "min", "max"]
PAPER_TABLE1_TARGETS = {
    "total_return_candidate": "total_return",
    "inferred_simple_rf1m_return": "rf",
    "inferred_treasury_matched_return": "rf",
    "simple_rf1m_excess_return_candidate": "excess",
    "treasury_tenor_matched_excess_return_candidate": "excess",
}


def load_script99() -> Any:
    spec = importlib.util.spec_from_file_location("trace_table1_diag", SCRIPT99_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {SCRIPT99_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


diag = load_script99()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit TRACE endpoint/coupon/return-cleaning diagnostics.")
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


def read_manifest(path: Path) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pl.read_csv(path)


def target_manifest_rows(manifest: pl.DataFrame) -> pl.DataFrame:
    return manifest.filter((pl.col("year") >= 2003) & (pl.col("year") <= 2020)).filter(
        ~((pl.col("year") == 2003) & (pl.col("month") < 8))
        & ~((pl.col("year") == 2020) & (pl.col("month") > 9))
    )


def output_paths(manifest: pl.DataFrame) -> list[str]:
    return [str(path) for path in target_manifest_rows(manifest)["output_path"].to_list()]


def available_columns(path: str | Path, wanted: list[str]) -> list[str]:
    columns = set(pl.read_parquet(path, n_rows=0).columns)
    return [column for column in wanted if column in columns]


def base_key_exprs() -> list[pl.Expr]:
    return [
        pl.col("cusip_id").cast(pl.Utf8).str.slice(0, 6).alias("cusip6"),
        (pl.col("cusip_id").cast(pl.Utf8).fill_null("") + pl.lit("|") + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")).alias(
            "cusip_bond_sym_pair"
        ),
        (
            pl.col("cusip_id").cast(pl.Utf8).fill_null("")
            + pl.lit("|")
            + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")
            + pl.lit("|")
            + pl.col("year_month").cast(pl.Utf8).fill_null("")
        ).alias("panel_key"),
        pl.col("year_month").cast(pl.Utf8).str.slice(0, 4).cast(pl.Int64).alias("calendar_year"),
        (
            pl.col("year_month").cast(pl.Utf8).str.slice(0, 4).cast(pl.Int64) * 12
            + pl.col("year_month").cast(pl.Utf8).str.slice(5, 2).cast(pl.Int64)
        ).alias("month_number"),
    ]


def prepare_returns(df: pl.DataFrame) -> pl.DataFrame:
    expressions: list[pl.Expr] = []
    if all(column in df.columns for column in ["total_return_candidate", "simple_rf1m_excess_return_candidate"]):
        expressions.append((pl.col("total_return_candidate") - pl.col("simple_rf1m_excess_return_candidate")).alias("inferred_simple_rf1m_return"))
        expressions.append(
            (pl.col("total_return_candidate") - (pl.col("total_return_candidate") - pl.col("simple_rf1m_excess_return_candidate"))).alias(
                "total_minus_inferred_simple_rf1m_return"
            )
        )
    if all(column in df.columns for column in ["total_return_candidate", "treasury_tenor_matched_excess_return_candidate"]):
        expressions.append(
            (pl.col("total_return_candidate") - pl.col("treasury_tenor_matched_excess_return_candidate")).alias("inferred_treasury_matched_return")
        )
        expressions.append(
            (
                pl.col("total_return_candidate")
                - (pl.col("total_return_candidate") - pl.col("treasury_tenor_matched_excess_return_candidate"))
            ).alias("total_minus_inferred_treasury_matched_return")
        )
    if all(column in df.columns for column in ["coupon_cash_flow_candidate", "begin_price"]):
        expressions.append(
            (
                pl.col("coupon_cash_flow_candidate").cast(pl.Float64, strict=False)
                / pl.col("begin_price").cast(pl.Float64, strict=False)
            ).alias("coupon_cash_flow_over_begin_price")
        )
    elif "coupon_cash_flow_over_begin_price" not in df.columns:
        expressions.append(pl.lit(None).cast(pl.Float64).alias("coupon_cash_flow_over_begin_price"))
    for field in ["price_return", "coupon_return_component"]:
        if field not in df.columns:
            expressions.append(pl.lit(None).cast(pl.Float64).alias(field))
    return df.with_columns(expressions) if expressions else df


def read_candidate_sample(manifest: pl.DataFrame) -> pl.DataFrame:
    paths = output_paths(manifest)
    df = pl.concat([pl.read_parquet(path) for path in paths], how="diagonal_relaxed")
    return prepare_returns(df.with_columns(base_key_exprs()))


def read_analysis_panel(manifest: pl.DataFrame) -> pl.DataFrame:
    paths = output_paths(manifest)
    return prepare_returns(pl.concat([pl.read_parquet(path) for path in paths], how="diagonal_relaxed").with_columns(base_key_exprs()))


def read_preliminary(manifest: pl.DataFrame) -> pl.DataFrame:
    paths = output_paths(manifest)
    columns = available_columns(paths[0], PRELIM_COLUMNS)
    frame = (
        pl.scan_parquet(paths)
        .select(columns)
        .filter(pl.col("policy_variant") == POLICY_VARIANT)
        .collect()
        .with_row_index("row_id")
        .with_columns(base_key_exprs())
    )
    return diag.prepare_rule_frame(prepare_returns(frame))


def quantile(series: pl.Series, q: float) -> float | None:
    clean = series.drop_nulls()
    if clean.is_empty():
        return None
    value = clean.quantile(q, "nearest")
    return float(value) if value is not None else None


def summarize_field(df: pl.DataFrame, field: str, *, percent: bool) -> dict[str, Any]:
    if field not in df.columns:
        return {column: 0 if column in {"n", "missing"} else None for column in STAT_COLUMNS}
    series = df[field].cast(pl.Float64, strict=False)
    if percent:
        series = series * 100.0
    clean = series.drop_nulls().filter(series.drop_nulls().is_finite())
    return {
        "n": clean.len(),
        "missing": df.height - clean.len(),
        "mean": float(clean.mean()) if clean.len() else None,
        "std": float(clean.std()) if clean.len() > 1 and clean.std() is not None else None,
        "p10": quantile(series, 0.10),
        "p25": quantile(series, 0.25),
        "median": float(clean.median()) if clean.len() else None,
        "p75": quantile(series, 0.75),
        "p90": quantile(series, 0.90),
        "min": float(clean.min()) if clean.len() else None,
        "max": float(clean.max()) if clean.len() else None,
    }


def return_extreme_counts(df: pl.DataFrame, field: str) -> dict[str, int]:
    if field not in df.columns:
        return {"abs_gt_10pct": 0, "abs_gt_20pct": 0, "abs_gt_50pct": 0, "abs_gt_100pct": 0}
    value = pl.col(field).cast(pl.Float64, strict=False).abs()
    row = df.select(
        [
            (value > 0.10).sum().alias("abs_gt_10pct"),
            (value > 0.20).sum().alias("abs_gt_20pct"),
            (value > 0.50).sum().alias("abs_gt_50pct"),
            (value > 1.00).sum().alias("abs_gt_100pct"),
        ]
    ).row(0, named=True)
    return {key: int(row[key] or 0) for key in row}


def table_distance(df: pl.DataFrame, field: str, target: str) -> float:
    if field not in df.columns:
        return float("inf")
    return diag.table_distance(df, field, target)


def anchor_distance(rows: int, bonds: int) -> float:
    return abs(rows - PAPER_ROWS) / PAPER_ROWS + abs(bonds - PAPER_BONDS) / PAPER_BONDS


def best_rf_distance(df: pl.DataFrame) -> tuple[str, float]:
    candidates = [
        ("inferred_simple_rf1m_return", table_distance(df, "inferred_simple_rf1m_return", "rf")),
        ("inferred_treasury_matched_return", table_distance(df, "inferred_treasury_matched_return", "rf")),
    ]
    return min(candidates, key=lambda item: item[1])


def best_excess_distance(df: pl.DataFrame) -> tuple[str, float]:
    candidates = [
        ("simple_rf1m_excess_return_candidate", table_distance(df, "simple_rf1m_excess_return_candidate", "excess")),
        ("treasury_tenor_matched_excess_return_candidate", table_distance(df, "treasury_tenor_matched_excess_return_candidate", "excess")),
    ]
    return min(candidates, key=lambda item: item[1])


def score_frame(df: pl.DataFrame) -> dict[str, Any]:
    rows = df.height
    bonds = diag.unique_count(df, ["cusip_id", "bond_sym_id"])
    rf_field, rf_distance = best_rf_distance(df)
    excess_field, excess_distance = best_excess_distance(df)
    total_distance = table_distance(df, "total_return_candidate", "total_return")
    anchor = anchor_distance(rows, bonds)
    return {
        "rows": rows,
        "bonds": bonds,
        "row_gap": rows - PAPER_ROWS,
        "bond_gap": bonds - PAPER_BONDS,
        "anchor_distance": anchor,
        "total_return_table1_distance": total_distance,
        "rf_table1_distance": rf_distance,
        "rf_best_definition": rf_field,
        "excess_return_table1_distance": excess_distance,
        "excess_best_definition": excess_field,
        "combined_score": anchor + total_distance + rf_distance + excess_distance,
    }


def return_decomposition_report(selected: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for field, role, notes in RETURN_DECOMPOSITION_FIELDS:
        percent = role == "return"
        stats = summarize_field(selected, field, percent=percent)
        row: dict[str, Any] = {
            "field": field,
            "component_role": role,
            "reported_units": "percent" if percent else "raw",
            **stats,
            **(return_extreme_counts(selected, field) if percent else {"abs_gt_10pct": "", "abs_gt_20pct": "", "abs_gt_50pct": "", "abs_gt_100pct": ""}),
            "paper_target": PAPER_TABLE1_TARGETS.get(field, ""),
            "table1_distance": table_distance(selected, field, PAPER_TABLE1_TARGETS[field]) if field in PAPER_TABLE1_TARGETS else "",
            "notes": notes,
        }
        rows.append(row)

    price_mean = summarize_field(selected, "price_return", percent=True)["mean"]
    coupon_mean = summarize_field(selected, "coupon_return_component", percent=True)["mean"]
    total_mean = summarize_field(selected, "total_return_candidate", percent=True)["mean"]
    rows.append(
        {
            "field": "mean_contribution_diagnostic",
            "component_role": "diagnostic",
            "reported_units": "percent",
            "n": selected.height,
            "missing": "",
            "mean": total_mean,
            "std": "",
            "p10": "",
            "p25": "",
            "median": "",
            "p75": "",
            "p90": "",
            "min": "",
            "max": "",
            "abs_gt_10pct": "",
            "abs_gt_20pct": "",
            "abs_gt_50pct": "",
            "abs_gt_100pct": "",
            "paper_target": "total_return",
            "table1_distance": "",
            "notes": f"Mean total return decomposes to price_return={price_mean} and coupon_return_component={coupon_mean} where components are available.",
        }
    )
    return rows


def flag_count(df: pl.DataFrame, column: str) -> int:
    if column not in df.columns:
        return 0
    return int(df.select(pl.col(column).fill_null(False).cast(pl.Boolean).sum()).item() or 0)


def mask_count(df: pl.DataFrame, expr: pl.Expr) -> int:
    if df.is_empty():
        return 0
    return int(df.select(expr.fill_null(False).sum()).item() or 0)


def add_endpoint_jump(df: pl.DataFrame) -> pl.DataFrame:
    if "begin_price" not in df.columns or "end_price" not in df.columns:
        return df.with_columns(pl.lit(None).cast(pl.Float64).alias("endpoint_price_jump"))
    return df.with_columns(
        (
            pl.col("end_price").cast(pl.Float64, strict=False) / pl.col("begin_price").cast(pl.Float64, strict=False) - 1.0
        ).alias("endpoint_price_jump")
    )


def endpoint_price_report(selected: pl.DataFrame, eligible_nonselected: pl.DataFrame) -> list[dict[str, Any]]:
    samples = [("selected", add_endpoint_jump(selected)), ("eligible_nonselected", add_endpoint_jump(eligible_nonselected))]
    rows: list[dict[str, Any]] = []
    for sample_name, frame in samples:
        for field in ["begin_price", "end_price", "endpoint_price_jump", "price_return", "coupon_return_component", "total_return_candidate"]:
            if field not in frame.columns:
                continue
            percent = field in {"endpoint_price_jump", "price_return", "coupon_return_component", "total_return_candidate"}
            stats = summarize_field(frame, field, percent=percent)
            rows.append(
                {
                    "section": "distribution",
                    "sample": sample_name,
                    "metric": field,
                    **stats,
                    "count": "",
                    "share": "",
                    "notes": "Return-like fields are reported in percentage units; prices are raw endpoint prices.",
                }
            )
        for flag in FLAG_COLUMNS:
            rows.append(
                {
                    "section": "flag_count",
                    "sample": sample_name,
                    "metric": flag,
                    "n": frame.height,
                    "missing": "" if flag in frame.columns else frame.height,
                    "mean": "",
                    "std": "",
                    "p10": "",
                    "p25": "",
                    "median": "",
                    "p75": "",
                    "p90": "",
                    "min": "",
                    "max": "",
                    "count": flag_count(frame, flag),
                    "share": flag_count(frame, flag) / frame.height if frame.height else None,
                    "notes": "Endpoint/return diagnostic flag.",
                }
            )
        diagnostics = {
            "begin_price_lt_10": pl.col("begin_price").cast(pl.Float64, strict=False) < 10 if "begin_price" in frame.columns else pl.lit(False),
            "begin_price_lt_20": pl.col("begin_price").cast(pl.Float64, strict=False) < 20 if "begin_price" in frame.columns else pl.lit(False),
            "abs_endpoint_price_jump_gt_50pct": pl.col("endpoint_price_jump").cast(pl.Float64, strict=False).abs() > 0.50,
            "high_total_return_with_begin_price_lt_20": (
                (pl.col("total_return_candidate").cast(pl.Float64, strict=False) > 0.10)
                & (pl.col("begin_price").cast(pl.Float64, strict=False) < 20)
                if {"total_return_candidate", "begin_price"}.issubset(frame.columns)
                else pl.lit(False)
            ),
            "price_return_extreme_coupon_normal": (
                (pl.col("price_return").cast(pl.Float64, strict=False).abs() > 0.20)
                & (pl.col("coupon_return_component").cast(pl.Float64, strict=False).abs() <= 0.05)
                if {"price_return", "coupon_return_component"}.issubset(frame.columns)
                else pl.lit(False)
            ),
            "coupon_component_extreme_price_normal": (
                (pl.col("coupon_return_component").cast(pl.Float64, strict=False).abs() > 0.05)
                & (pl.col("price_return").cast(pl.Float64, strict=False).abs() <= 0.20)
                if {"price_return", "coupon_return_component"}.issubset(frame.columns)
                else pl.lit(False)
            ),
        }
        for metric, expr in diagnostics.items():
            count = mask_count(frame, expr)
            rows.append(
                {
                    "section": "diagnostic_count",
                    "sample": sample_name,
                    "metric": metric,
                    "n": frame.height,
                    "missing": "",
                    "mean": "",
                    "std": "",
                    "p10": "",
                    "p25": "",
                    "median": "",
                    "p75": "",
                    "p90": "",
                    "min": "",
                    "max": "",
                    "count": count,
                    "share": count / frame.height if frame.height else None,
                    "notes": "Diagnostic count; no rows removed.",
                }
            )
    return rows


def selected_and_nonselected(rule_frame: pl.DataFrame, selected: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    selected_keys = selected.select(["panel_key"]).with_columns(pl.lit(True).alias("selected_flag"))
    eligible = rule_frame.filter(pl.col("pre_history_candidate_rule_flag") & (pl.col("bond_history_months_full_target") >= 36))
    eligible = eligible.join(selected_keys, on="panel_key", how="left").with_columns(pl.col("selected_flag").fill_null(False))
    issuer_months = eligible.filter(pl.col("selected_flag")).select(["cusip6", "year_month"]).unique()
    comparison = eligible.join(issuer_months, on=["cusip6", "year_month"], how="inner")
    return comparison.filter(pl.col("selected_flag")), comparison.filter(~pl.col("selected_flag"))


def score_variant_row(label: str, frame: pl.DataFrame, notes: str, lookahead: str = "diagnostic") -> dict[str, Any]:
    scores = score_frame(frame)
    total_stats = summarize_field(frame, "total_return_candidate", percent=True)
    simple_stats = summarize_field(frame, "simple_rf1m_excess_return_candidate", percent=True)
    treasury_stats = summarize_field(frame, "treasury_tenor_matched_excess_return_candidate", percent=True)
    coupon_stats = summarize_field(frame, "coupon_rate_for_selection", percent=False)
    maturity_stats = summarize_field(frame, "remaining_maturity_years", percent=False)
    return {
        "variant": label,
        **scores,
        "total_return_mean_percent": total_stats["mean"],
        "total_return_median_percent": total_stats["median"],
        "total_return_std_percent": total_stats["std"],
        "total_return_p10_percent": total_stats["p10"],
        "total_return_p90_percent": total_stats["p90"],
        "simple_excess_mean_percent": simple_stats["mean"],
        "simple_excess_median_percent": simple_stats["median"],
        "treasury_excess_mean_percent": treasury_stats["mean"],
        "treasury_excess_median_percent": treasury_stats["median"],
        "coupon_mean": coupon_stats["mean"],
        "coupon_median": coupon_stats["median"],
        "maturity_mean": maturity_stats["mean"],
        "maturity_median": maturity_stats["median"],
        "lookahead_classification": lookahead,
        "notes": notes,
    }


def select_median_coupon(base: pl.DataFrame) -> pl.DataFrame:
    ranked = base.sort(["cusip6", "year_month", "coupon_rate_for_selection", "cusip_id", "bond_sym_id"], nulls_last=True).with_columns(
        [
            pl.len().over(["cusip6", "year_month"]).alias("issuer_month_n"),
            pl.int_range(pl.len()).over(["cusip6", "year_month"]).alias("issuer_month_rank0"),
        ]
    )
    return ranked.filter(pl.col("issuer_month_rank0") == ((pl.col("issuer_month_n") - 1) // 2)).drop(["issuer_month_n", "issuer_month_rank0"])


def select_representative(rule_frame: pl.DataFrame, rule: str, history: int = 36) -> pl.DataFrame:
    base = rule_frame.filter(pl.col("pre_history_candidate_rule_flag") & (pl.col("bond_history_months_full_target") >= history))
    if rule == "no_representative_selection":
        return base
    if rule == "issuer_month_lowest_coupon":
        return base.sort(["cusip6", "year_month", "coupon_rate_for_selection", "cusip_id", "bond_sym_id"], nulls_last=True).unique(
            subset=["cusip6", "year_month"], keep="first", maintain_order=True
        )
    if rule == "issuer_month_median_coupon":
        return select_median_coupon(base)
    return diag.select_variant(rule_frame, history, rule)


def representative_rule_report(rule_frame: pl.DataFrame, selected: pl.DataFrame) -> tuple[list[dict[str, Any]], dict[str, pl.DataFrame]]:
    rules = [
        ("current_highest_coupon_candidate", None, "month_local", "Produced candidate selected sample."),
        ("issuer_month_deterministic_cusip", "issuer_month_deterministic_cusip", "month_local", "Smallest deterministic CUSIP+symbol."),
        ("issuer_month_shortest_maturity", "issuer_month_shortest_maturity", "month_local", "Shortest remaining maturity."),
        ("issuer_month_longest_maturity", "issuer_month_longest_maturity", "month_local", "Longest remaining maturity."),
        ("issuer_month_lowest_coupon", "issuer_month_lowest_coupon", "month_local", "Lowest coupon among eligible issuer-month rows."),
        ("issuer_month_median_coupon", "issuer_month_median_coupon", "month_local", "Approximate median coupon among eligible issuer-month rows."),
        ("issuer_month_highest_coupon", "issuer_month_highest_coupon", "month_local", "Highest coupon among eligible issuer-month rows."),
        ("issuer_month_most_observed_full_sample", "issuer_month_most_observed_full_sample", "lookahead", "Uses full-sample observed months."),
        ("no_representative_selection", "no_representative_selection", "none", "No one-bond-per-CUSIP6 issuer-month representative selection."),
    ]
    rows: list[dict[str, Any]] = []
    frames: dict[str, pl.DataFrame] = {}
    for label, rule, lookahead, notes in rules:
        frame = selected if rule is None else select_representative(rule_frame, rule, 36)
        frames[label] = frame
        rows.append(score_variant_row(label, frame, notes, lookahead))
    return rows, frames


def history_threshold_report(rule_frame: pl.DataFrame) -> tuple[list[dict[str, Any]], dict[str, pl.DataFrame]]:
    rows: list[dict[str, Any]] = []
    frames: dict[str, pl.DataFrame] = {}
    for history in [12, 18, 24, 30, 36, 48, 60]:
        for rule in ["issuer_month_highest_coupon", "issuer_month_shortest_maturity", "issuer_month_deterministic_cusip"]:
            label = f"{rule}_min_history_{history}m"
            frame = select_representative(rule_frame, rule, history)
            frames[label] = frame
            rows.append(score_variant_row(label, frame, f"{history}-month full-sample history diagnostic with {rule}.", "static_full_period"))
    return rows, frames


def tail_cleaning_report(selected: pl.DataFrame) -> tuple[list[dict[str, Any]], dict[str, pl.DataFrame]]:
    selected = add_endpoint_jump(selected)
    clean_total = pl.col("total_return_candidate").cast(pl.Float64, strict=False)
    p005 = selected["total_return_candidate"].cast(pl.Float64, strict=False).quantile(0.005, "nearest")
    p995 = selected["total_return_candidate"].cast(pl.Float64, strict=False).quantile(0.995, "nearest")
    p01 = selected["total_return_candidate"].cast(pl.Float64, strict=False).quantile(0.01, "nearest")
    p99 = selected["total_return_candidate"].cast(pl.Float64, strict=False).quantile(0.99, "nearest")
    coupon_p99 = selected["coupon_return_component"].cast(pl.Float64, strict=False).quantile(0.99, "nearest") if "coupon_return_component" in selected.columns else None
    price_p99 = selected["price_return"].cast(pl.Float64, strict=False).quantile(0.99, "nearest") if "price_return" in selected.columns else None
    rules: list[tuple[str, pl.Expr, str]] = [
        ("no_cleaning", pl.lit(True), "No hypothetical tail cleaning."),
        ("exclude_abs_total_return_gt_10pct", clean_total.abs() <= 0.10, "Exclude abs(total_return)>10%."),
        ("exclude_abs_total_return_gt_20pct", clean_total.abs() <= 0.20, "Exclude abs(total_return)>20%."),
        ("exclude_abs_total_return_gt_50pct", clean_total.abs() <= 0.50, "Exclude abs(total_return)>50%."),
        ("exclude_abs_total_return_gt_100pct", clean_total.abs() <= 1.00, "Exclude abs(total_return)>100%."),
        ("exclude_total_return_outside_p005_p995", clean_total.is_between(float(p005), float(p995), closed="both"), "Keep central p0.5-p99.5."),
        ("exclude_total_return_outside_p01_p99", clean_total.is_between(float(p01), float(p99), closed="both"), "Keep central p1-p99."),
        (
            "exclude_endpoint_price_lt10_or_gt200",
            (pl.col("begin_price").cast(pl.Float64, strict=False).is_between(10, 200, closed="both"))
            & (pl.col("end_price").cast(pl.Float64, strict=False).is_between(10, 200, closed="both")),
            "Require begin and end endpoint prices between 10 and 200.",
        ),
        ("exclude_begin_price_lt20", pl.col("begin_price").cast(pl.Float64, strict=False) >= 20, "Require begin price >= 20."),
        ("exclude_endpoint_price_jump_gt_50pct", pl.col("endpoint_price_jump").cast(pl.Float64, strict=False).abs() <= 0.50, "Exclude abs(endpoint price jump)>50%."),
    ]
    if coupon_p99 is not None:
        rules.append(("exclude_coupon_component_gt_p99", pl.col("coupon_return_component").cast(pl.Float64, strict=False) <= float(coupon_p99), "Exclude coupon component above selected-sample p99."))
    if price_p99 is not None:
        rules.append(("exclude_price_return_gt_p99", pl.col("price_return").cast(pl.Float64, strict=False) <= float(price_p99), "Exclude price return above selected-sample p99."))

    rows: list[dict[str, Any]] = []
    frames: dict[str, pl.DataFrame] = {}
    for label, expr, notes in rules:
        frame = selected.filter(expr.fill_null(False))
        frames[label] = frame
        score = score_frame(frame)
        rows.append(
            {
                "hypothetical_rule": label,
                "rows_retained": frame.height,
                "bonds_retained": diag.unique_count(frame, ["cusip_id", "bond_sym_id"]),
                "rows_removed": selected.height - frame.height,
                "row_gap": score["row_gap"],
                "bond_gap": score["bond_gap"],
                "anchor_distance": score["anchor_distance"],
                "total_return_table1_distance": score["total_return_table1_distance"],
                "rf_table1_distance": score["rf_table1_distance"],
                "excess_return_table1_distance": score["excess_return_table1_distance"],
                "combined_score": score["combined_score"],
                "notes": notes,
            }
        )
    return rows, frames


def discover_excess_variants() -> dict[str, list[str]]:
    variants: dict[str, list[str]] = {}
    if not EXCESS_RETURN_ROOT.exists():
        return variants
    for variant_dir in sorted(EXCESS_RETURN_ROOT.glob("year=*/month=*/policy_variant=*")):
        if not variant_dir.is_dir():
            continue
        year = int(variant_dir.parts[-3].split("=")[1])
        month = int(variant_dir.parts[-2].split("=")[1])
        if year < 2003 or (year == 2003 and month < 8) or year > 2020 or (year == 2020 and month > 9):
            continue
        variant = variant_dir.parts[-1].split("=", 1)[1]
        files = sorted(str(path) for path in variant_dir.glob("*.parquet"))
        if files:
            variants.setdefault(variant, []).extend(files)
    return variants


def read_variant_files(paths: list[str], selected_keys: pl.DataFrame) -> pl.DataFrame:
    first_columns = set(pl.read_parquet(paths[0], n_rows=0).columns)
    wanted = [
        *KEY_COLUMNS,
        "policy_variant",
        "total_return_candidate",
        "price_return",
        "coupon_return_component",
        "coupon_cash_flow_candidate",
        "begin_price",
        "end_price",
        "simple_rf1m_excess_return_candidate",
        "treasury_tenor_matched_excess_return_candidate",
        "begin_cpn_rt",
        "end_cpn_rt",
        "remaining_maturity_years",
    ]
    columns = [column for column in wanted if column in first_columns]
    frame = pl.scan_parquet(paths).select(columns).collect().with_columns(base_key_exprs())
    return prepare_returns(frame.join(selected_keys, on=KEY_COLUMNS, how="inner"))


def return_policy_variant_report(selected: pl.DataFrame) -> list[dict[str, Any]]:
    selected_keys = selected.select(KEY_COLUMNS).unique()
    rows: list[dict[str, Any]] = []
    for variant, paths in sorted(discover_excess_variants().items()):
        try:
            frame = read_variant_files(paths, selected_keys)
            score = score_frame(frame)
            rows.append(
                {
                    "source_root": str(EXCESS_RETURN_ROOT),
                    "policy_variant": variant,
                    "matched_selected_rows": frame.height,
                    "matched_cusip_symbol_bonds": diag.unique_count(frame, ["cusip_id", "bond_sym_id"]),
                    **score,
                    "notes": "Matched candidate selected keys to excess-return policy variant.",
                }
            )
        except Exception as exc:  # noqa: BLE001 - audit should report variant failures.
            rows.append(
                {
                    "source_root": str(EXCESS_RETURN_ROOT),
                    "policy_variant": variant,
                    "matched_selected_rows": 0,
                    "matched_cusip_symbol_bonds": 0,
                    "rows": "",
                    "bonds": "",
                    "row_gap": "",
                    "bond_gap": "",
                    "anchor_distance": "",
                    "total_return_table1_distance": "",
                    "rf_table1_distance": "",
                    "rf_best_definition": "",
                    "excess_return_table1_distance": "",
                    "excess_best_definition": "",
                    "combined_score": "",
                    "notes": f"Variant read failed: {exc}",
                }
            )

    if TOTAL_RETURN_POLICY_MANIFEST.exists():
        manifest = target_manifest_rows(read_manifest(TOTAL_RETURN_POLICY_MANIFEST))
        for variant in sorted(manifest["policy_variant"].unique().to_list()):
            paths = manifest.filter(pl.col("policy_variant") == variant)["output_path"].to_list()
            if not paths:
                continue
            try:
                frame = read_variant_files([str(path) for path in paths], selected_keys)
                score = score_frame(frame)
                rows.append(
                    {
                        "source_root": str(TOTAL_RETURN_POLICY_MANIFEST.parent),
                        "policy_variant": variant,
                        "matched_selected_rows": frame.height,
                        "matched_cusip_symbol_bonds": diag.unique_count(frame, ["cusip_id", "bond_sym_id"]),
                        **score,
                        "notes": "Matched candidate selected keys to total-return policy-applied variant; RF/excess fields may be unavailable.",
                    }
                )
            except Exception as exc:  # noqa: BLE001
                rows.append(
                    {
                        "source_root": str(TOTAL_RETURN_POLICY_MANIFEST.parent),
                        "policy_variant": variant,
                        "matched_selected_rows": 0,
                        "matched_cusip_symbol_bonds": 0,
                        "rows": "",
                        "bonds": "",
                        "row_gap": "",
                        "bond_gap": "",
                        "anchor_distance": "",
                        "total_return_table1_distance": "",
                        "rf_table1_distance": "",
                        "rf_best_definition": "",
                        "excess_return_table1_distance": "",
                        "excess_best_definition": "",
                        "combined_score": "",
                        "notes": f"Policy-applied variant read failed: {exc}",
                    }
                )
    return rows


def paired_coupon_bias_report(rule_frame: pl.DataFrame, selected: pl.DataFrame) -> list[dict[str, Any]]:
    selected_keys = selected.select(["panel_key"]).with_columns(pl.lit(True).alias("selected_flag"))
    eligible = rule_frame.filter(pl.col("pre_history_candidate_rule_flag") & (pl.col("bond_history_months_full_target") >= 36))
    eligible = eligible.join(selected_keys, on="panel_key", how="left").with_columns(pl.col("selected_flag").fill_null(False))
    multi = eligible.group_by(["cusip6", "year_month"]).len().filter(pl.col("len") > 1).select(["cusip6", "year_month"])
    eligible = eligible.join(multi, on=["cusip6", "year_month"], how="inner")
    selected_rows = eligible.filter(pl.col("selected_flag"))
    nonselected_avg = (
        eligible.filter(~pl.col("selected_flag"))
        .group_by(["cusip6", "year_month"])
        .agg(
            [
                pl.col("total_return_candidate").mean().alias("nonselected_total_return_mean"),
                pl.col("coupon_return_component").mean().alias("nonselected_coupon_component_mean"),
                pl.col("price_return").mean().alias("nonselected_price_return_mean"),
                pl.col("simple_rf1m_excess_return_candidate").mean().alias("nonselected_simple_excess_mean"),
                pl.col("treasury_tenor_matched_excess_return_candidate").mean().alias("nonselected_treasury_excess_mean"),
                pl.len().alias("nonselected_rows"),
            ]
        )
    )
    paired = selected_rows.join(nonselected_avg, on=["cusip6", "year_month"], how="inner").with_columns(
        [
            (pl.col("total_return_candidate") - pl.col("nonselected_total_return_mean")).alias("diff_total_return"),
            (pl.col("coupon_return_component") - pl.col("nonselected_coupon_component_mean")).alias("diff_coupon_component"),
            (pl.col("price_return") - pl.col("nonselected_price_return_mean")).alias("diff_price_return"),
            (pl.col("simple_rf1m_excess_return_candidate") - pl.col("nonselected_simple_excess_mean")).alias("diff_simple_excess"),
            (pl.col("treasury_tenor_matched_excess_return_candidate") - pl.col("nonselected_treasury_excess_mean")).alias("diff_treasury_excess"),
            pl.coalesce([pl.col("end_grade"), pl.col("begin_grade")]).alias("rating_bucket"),
            pl.when(pl.col("remaining_maturity_years") < 5)
            .then(pl.lit("lt5y"))
            .when(pl.col("remaining_maturity_years") < 10)
            .then(pl.lit("5_10y"))
            .when(pl.col("remaining_maturity_years") < 20)
            .then(pl.lit("10_20y"))
            .otherwise(pl.lit("20y_plus"))
            .alias("maturity_bucket"),
        ]
    )

    rows: list[dict[str, Any]] = []
    for section, group_cols in [("overall", []), ("rating_bucket", ["rating_bucket"]), ("maturity_bucket", ["maturity_bucket"])]:
        if group_cols:
            parts = paired.partition_by(group_cols, as_dict=True)
            iterable = [(key[0] if isinstance(key, tuple) else key, part) for key, part in parts.items()]
        else:
            iterable = [("all", paired)]
        for group_value, part in iterable:
            for field in ["diff_total_return", "diff_coupon_component", "diff_price_return", "diff_simple_excess", "diff_treasury_excess"]:
                stats = summarize_field(part, field, percent=True)
                rows.append(
                    {
                        "section": section,
                        "group_value": group_value,
                        "paired_difference_field": field,
                        **stats,
                        "issuer_months": part.height,
                        "notes": "Selected highest-coupon row minus average nonselected eligible rows in same CUSIP6 issuer-month.",
                    }
                )
    return rows


def by_year_and_crisis_report(frames: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    windows = {"full_year": None, "gfc_2008_09_2009_03": ("2008-09", "2009-03"), "covid_2020_03_2020_04": ("2020-03", "2020-04")}
    rows: list[dict[str, Any]] = []
    for label, frame in frames.items():
        for window_name, bounds in windows.items():
            if bounds is None:
                parts = [(str(year[0] if isinstance(year, tuple) else year), part) for year, part in sorted(frame.partition_by("calendar_year", as_dict=True).items())]
            else:
                start, end = bounds
                part = frame.filter((pl.col("year_month") >= start) & (pl.col("year_month") <= end))
                parts = [(window_name, part)]
            for period, part in parts:
                rows.append(
                    {
                        "variant": label,
                        "period_type": window_name if bounds is not None else "year",
                        "period": period,
                        "rows": part.height,
                        "bonds": diag.unique_count(part, ["cusip_id", "bond_sym_id"]),
                        "total_return_mean_percent": summarize_field(part, "total_return_candidate", percent=True)["mean"],
                        "total_return_median_percent": summarize_field(part, "total_return_candidate", percent=True)["median"],
                        "total_return_std_percent": summarize_field(part, "total_return_candidate", percent=True)["std"],
                        "price_return_mean_percent": summarize_field(part, "price_return", percent=True)["mean"],
                        "coupon_component_mean_percent": summarize_field(part, "coupon_return_component", percent=True)["mean"],
                        "rf_treasury_mean_percent": summarize_field(part, "inferred_treasury_matched_return", percent=True)["mean"],
                        "simple_excess_mean_percent": summarize_field(part, "simple_rf1m_excess_return_candidate", percent=True)["mean"],
                        "treasury_excess_mean_percent": summarize_field(part, "treasury_tenor_matched_excess_return_candidate", percent=True)["mean"],
                        "abs_total_return_gt_10pct": return_extreme_counts(part, "total_return_candidate")["abs_gt_10pct"],
                    }
                )
    return rows


def best_rows(rows: list[dict[str, Any]], score_field: str = "combined_score", n: int = 5) -> list[dict[str, Any]]:
    valid = [row for row in rows if row.get(score_field) not in ("", None) and math.isfinite(float(row[score_field]))]
    return sorted(valid, key=lambda row: float(row[score_field]))[:n]


def write_memo(
    path: Path,
    selected: pl.DataFrame,
    selected_nonselected_rows: list[dict[str, Any]],
    policy_rows: list[dict[str, Any]],
    tail_rows: list[dict[str, Any]],
    representative_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
) -> None:
    selected_total = summarize_field(selected, "total_return_candidate", percent=True)
    selected_price = summarize_field(selected, "price_return", percent=True)
    selected_coupon = summarize_field(selected, "coupon_return_component", percent=True)
    selected_rf = summarize_field(selected, "inferred_treasury_matched_return", percent=True)
    selected_excess = summarize_field(selected, "simple_rf1m_excess_return_candidate", percent=True)
    endpoint_lt10 = flag_count(selected, "either_endpoint_price_flagged_lt_10")
    endpoint_gt200 = flag_count(selected, "either_endpoint_price_flagged_gt_200")
    best_policy = best_rows(policy_rows, n=1)
    best_tail = best_rows(tail_rows, n=1)
    best_rep = best_rows(representative_rows, n=1)
    paired_overall = [row for row in paired_rows if row["section"] == "overall" and row["paired_difference_field"] in {"diff_total_return", "diff_coupon_component", "diff_price_return"}]
    paired_summary = "\n".join(
        f"- {row['paired_difference_field']}: mean {row['mean']}, median {row['median']}" for row in paired_overall
    )
    selected_vs_non = {row["sample"]: row for row in selected_nonselected_rows if row.get("metric") == "total_return_candidate" and row.get("section") == "distribution"}
    text = f"""# TRACE Return Construction, Endpoint, and Cleaning Diagnostic Memo

## Scope

This audit diagnoses endpoint price construction, coupon return construction,
tail handling, and representative-bond return bias for the validated
`{PANEL_NAME}` / `{RULE_NAME}` candidate layer. It is read-only and writes no
production panel.

## Current Selected Sample

- Rows: {selected.height:,}
- CUSIP+symbol bonds: {diag.unique_count(selected, ["cusip_id", "bond_sym_id"]):,}
- Total-return mean: {selected_total['mean']} percent
- Price-return mean: {selected_price['mean']} percent
- Coupon-component mean: {selected_coupon['mean']} percent
- Inferred Treasury-matched RF mean: {selected_rf['mean']} percent
- Simple RF1M excess mean: {selected_excess['mean']} percent

The total-return mismatch remains primarily a total-return/excess-return issue;
the inferred RF proxy is comparatively close to Table I.

## Endpoint Prices

- Selected rows with endpoint price flagged below 10: {endpoint_lt10:,}
- Selected rows with endpoint price flagged above 200: {endpoint_gt200:,}

The endpoint diagnostics should be used to inspect whether remaining high-tail
returns are driven by endpoint price jumps or small beginning prices. No rows
were removed here.

## Coupon and Representative Selection

Selected versus nonselected eligible total-return means in the same CUSIP6
issuer-months:

- selected mean: {selected_vs_non.get('selected', {}).get('mean', '')}
- eligible nonselected mean: {selected_vs_non.get('eligible_nonselected', {}).get('mean', '')}

Paired highest-coupon minus average nonselected differences:

{paired_summary}

Highest-coupon selection continues to look return-relevant, with the coupon and
price decomposition above showing whether the gap is coupon-driven, price-driven,
or both.

## Return Policy and Tail Diagnostics

Best return-policy variant by audited combined score:

`{best_policy[0]['policy_variant'] if best_policy else 'unavailable'}` from
`{best_policy[0]['source_root'] if best_policy else ''}`.

Best hypothetical tail-cleaning rule by audited combined score:

`{best_tail[0]['hypothetical_rule'] if best_tail else 'unavailable'}`.

Best representative-rule diagnostic by audited combined score:

`{best_rep[0]['variant'] if best_rep else 'unavailable'}`.

These are diagnostics only. No return variant, cleaning rule, or representative
rule is chosen as final.

## Recommendation

Before managed portfolios, inspect the endpoint-price construction and the
paper-specific tail/return-cleaning convention in the WRDS/TRACE reconciliation
paper. The current sample is close to the row/bond anchor, but Table I excess
return is still too far from the paper benchmark to proceed as if reconciled.

This audit did not create production outputs, a final panel, scaled returns,
caps/winsorization, a final return choice, a final excess-return choice, a final
DTD choice, source edits, additional filters, row drops, or a full Merton solver.
"""
    write_text(path, text)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    analysis_manifest = read_manifest(args.analysis_panel_manifest)
    sample_manifest = read_manifest(args.candidate_sample_manifest)
    prelim_manifest = read_manifest(args.prelim_manifest)
    analysis_panel = read_analysis_panel(analysis_manifest)
    selected = read_candidate_sample(sample_manifest)
    preliminary = read_preliminary(prelim_manifest)

    selected_panel_keys = analysis_panel.select("panel_key").unique()
    selected = selected.join(selected_panel_keys, on="panel_key", how="inner")
    selected_current, eligible_nonselected = selected_and_nonselected(preliminary, selected)
    if selected_current.height == selected.height:
        selected_for_comparison = selected_current
    else:
        selected_for_comparison = selected

    forbidden = diag.forbidden_columns(analysis_panel.columns)
    validation_pass = (
        analysis_panel.height == EXPECTED_PANEL_ROWS
        and selected.height == EXPECTED_PANEL_ROWS
        and diag.unique_count(analysis_panel, ["cusip_id", "bond_sym_id"]) == EXPECTED_PANEL_BONDS
        and diag.duplicate_keys(analysis_panel) == 0
        and not any(forbidden.values())
    )
    if not validation_pass:
        raise RuntimeError(
            "Validation failed: candidate panel/sample did not match approved row/bond/key/forbidden-column expectations."
        )

    decomposition_rows = return_decomposition_report(selected)
    endpoint_rows = endpoint_price_report(selected_for_comparison, eligible_nonselected)
    policy_rows = return_policy_variant_report(selected)
    tail_rows, tail_frames = tail_cleaning_report(selected)
    representative_rows, representative_frames = representative_rule_report(preliminary, selected)
    history_rows, history_frames = history_threshold_report(preliminary)
    representative_rows.extend(history_rows)
    paired_rows = paired_coupon_bias_report(preliminary, selected)

    top_alt_frames: dict[str, pl.DataFrame] = {"current_selected_sample": selected}
    for row in best_rows(representative_rows, n=3):
        frame = representative_frames.get(row["variant"])
        if frame is None:
            frame = history_frames.get(row["variant"])
        if frame is not None:
            top_alt_frames[f"representative__{row['variant']}"] = frame
    for row in best_rows(tail_rows, n=2):
        frame = tail_frames.get(row["hypothetical_rule"])
        if frame is not None:
            top_alt_frames[f"tail__{row['hypothetical_rule']}"] = frame
    by_year_rows = by_year_and_crisis_report(top_alt_frames)

    write_dict_report(
        args.output_dir / "return_decomposition_selected_sample.csv",
        decomposition_rows,
        [
            "field",
            "component_role",
            "reported_units",
            *STAT_COLUMNS,
            "abs_gt_10pct",
            "abs_gt_20pct",
            "abs_gt_50pct",
            "abs_gt_100pct",
            "paper_target",
            "table1_distance",
            "notes",
        ],
    )
    write_dict_report(
        args.output_dir / "endpoint_price_diagnostics.csv",
        endpoint_rows,
        ["section", "sample", "metric", *STAT_COLUMNS, "count", "share", "notes"],
    )
    write_dict_report(
        args.output_dir / "return_policy_variant_table1_comparison.csv",
        policy_rows,
        [
            "source_root",
            "policy_variant",
            "matched_selected_rows",
            "matched_cusip_symbol_bonds",
            "rows",
            "bonds",
            "row_gap",
            "bond_gap",
            "anchor_distance",
            "total_return_table1_distance",
            "rf_table1_distance",
            "rf_best_definition",
            "excess_return_table1_distance",
            "excess_best_definition",
            "combined_score",
            "notes",
        ],
    )
    write_dict_report(
        args.output_dir / "hypothetical_tail_cleaning_table1_impact.csv",
        tail_rows,
        [
            "hypothetical_rule",
            "rows_retained",
            "bonds_retained",
            "rows_removed",
            "row_gap",
            "bond_gap",
            "anchor_distance",
            "total_return_table1_distance",
            "rf_table1_distance",
            "excess_return_table1_distance",
            "combined_score",
            "notes",
        ],
    )
    write_dict_report(
        args.output_dir / "representative_rule_return_bias.csv",
        representative_rows,
        [
            "variant",
            "rows",
            "bonds",
            "row_gap",
            "bond_gap",
            "anchor_distance",
            "total_return_table1_distance",
            "rf_table1_distance",
            "rf_best_definition",
            "excess_return_table1_distance",
            "excess_best_definition",
            "combined_score",
            "total_return_mean_percent",
            "total_return_median_percent",
            "total_return_std_percent",
            "total_return_p10_percent",
            "total_return_p90_percent",
            "simple_excess_mean_percent",
            "simple_excess_median_percent",
            "treasury_excess_mean_percent",
            "treasury_excess_median_percent",
            "coupon_mean",
            "coupon_median",
            "maturity_mean",
            "maturity_median",
            "lookahead_classification",
            "notes",
        ],
    )
    write_dict_report(
        args.output_dir / "coupon_component_bias_diagnostic.csv",
        paired_rows,
        ["section", "group_value", "paired_difference_field", *STAT_COLUMNS, "issuer_months", "notes"],
    )
    write_dict_report(
        args.output_dir / "table1_by_year_and_crisis_diagnostics.csv",
        by_year_rows,
        [
            "variant",
            "period_type",
            "period",
            "rows",
            "bonds",
            "total_return_mean_percent",
            "total_return_median_percent",
            "total_return_std_percent",
            "price_return_mean_percent",
            "coupon_component_mean_percent",
            "rf_treasury_mean_percent",
            "simple_excess_mean_percent",
            "treasury_excess_mean_percent",
            "abs_total_return_gt_10pct",
        ],
    )
    write_memo(
        args.output_dir / "return_construction_endpoint_cleaning_memo.md",
        selected,
        endpoint_rows,
        policy_rows,
        tail_rows,
        representative_rows,
        paired_rows,
    )

    best_policy = best_rows(policy_rows, n=1)
    best_tail = best_rows(tail_rows, n=1)
    best_rep = best_rows(representative_rows, n=1)
    selected_total = summarize_field(selected, "total_return_candidate", percent=True)
    selected_price = summarize_field(selected, "price_return", percent=True)
    selected_coupon = summarize_field(selected, "coupon_return_component", percent=True)
    print("\nTRACE return construction / endpoint-cleaning diagnostic summary")
    print(f"Validation status: {'PASS' if validation_pass else 'FAIL'}")
    print(f"Selected sample rows/bonds: {selected.height:,} / {diag.unique_count(selected, ['cusip_id', 'bond_sym_id']):,}")
    print(
        "Selected return decomposition mean (%): "
        f"total={selected_total['mean']:.4f}, price={selected_price['mean']:.4f}, coupon={selected_coupon['mean']:.4f}"
    )
    print(
        "Endpoint warning counts: "
        f"lt10={flag_count(selected, 'either_endpoint_price_flagged_lt_10'):,}, "
        f"gt200={flag_count(selected, 'either_endpoint_price_flagged_gt_200'):,}"
    )
    if best_policy:
        print(
            "Best return-policy variant by Table I distance: "
            f"{best_policy[0]['policy_variant']} ({best_policy[0]['source_root']})"
        )
    if best_tail:
        print(f"Best hypothetical tail-cleaning rule: {best_tail[0]['hypothetical_rule']}")
    if best_rep:
        print(f"Best representative/history diagnostic: {best_rep[0]['variant']}")
    paired_total = next(
        (row for row in paired_rows if row["section"] == "overall" and row["paired_difference_field"] == "diff_total_return"),
        None,
    )
    paired_coupon = next(
        (row for row in paired_rows if row["section"] == "overall" and row["paired_difference_field"] == "diff_coupon_component"),
        None,
    )
    paired_price = next(
        (row for row in paired_rows if row["section"] == "overall" and row["paired_difference_field"] == "diff_price_return"),
        None,
    )
    if paired_total:
        print(
            "Highest-coupon paired bias mean (%): "
            f"total={paired_total['mean']:.4f}, "
            f"coupon={(paired_coupon or {}).get('mean', '')}, "
            f"price={(paired_price or {}).get('mean', '')}"
        )
    print("Recommendation: inspect endpoint-return construction and paper-specific return cleaning before managed portfolios.")


if __name__ == "__main__":
    main()
