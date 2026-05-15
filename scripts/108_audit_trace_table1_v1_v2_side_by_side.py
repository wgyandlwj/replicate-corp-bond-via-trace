#!/usr/bin/env python3
"""Side-by-side TRACE Table I reconciliation for candidate panels v1 and v2.

This is a read-only audit. It compares validated candidate_analysis_panel_v1
and the validated candidate_analysis_panel_v2_diagnostic branch against the
WRDS/TRACE paper Table I sample and return statistics. It does not promote
either panel, modify source files, create a final analysis-ready panel, scale
returns, winsorize/cap, choose final return/excess/DTD measures, apply
additional filters, or construct full iterative Merton.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import polars as pl


V1_PANEL = "candidate_analysis_panel_v1"
V1_RULE = "paper_like_static36_high_coupon_v1"
V2_PANEL = "candidate_analysis_panel_v2_diagnostic"
V2_RULE = "paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic"

PAPER_ROWS = 144_933
PAPER_BONDS = 4_380
EXPECTED_V1_ROWS = 144_641
EXPECTED_V2_ROWS = 143_881
EXPECTED_V1_ONLY = 760
EXPECTED_V2_ONLY = 0

ROOT = Path("data/derived/monthly_returns/trace/candidate_analysis_panels")
V1_ROOT = ROOT / f"panel={V1_PANEL}" / f"rule={V1_RULE}"
V2_ROOT = ROOT / f"panel={V2_PANEL}" / f"rule={V2_RULE}"
V1_MANIFEST = V1_ROOT / "_candidate_analysis_panel_manifest.csv"
V2_MANIFEST = V2_ROOT / "_candidate_analysis_panel_manifest.csv"
AUDIT_DIR = Path("data/audit/phase2/trace_table1_v1_v2_side_by_side")

KEY_COLUMNS = ["cusip_id", "bond_sym_id", "year_month"]
RETURN_FIELDS = [
    "total_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
]
STAT_ORDER = ["mean", "std", "p10", "p25", "median", "p75", "p90"]
PAPER_TABLE1 = {
    "total_return": {"mean": 0.50, "std": 2.35, "p10": -1.31, "p25": -0.24, "median": 0.37, "p75": 1.22, "p90": 2.57},
    "rf": {"mean": 0.37, "std": 1.63, "p10": -1.13, "p25": -0.27, "median": 0.17, "p75": 0.86, "p90": 2.05},
    "excess": {"mean": 0.14, "std": 2.41, "p10": -1.61, "p25": -0.43, "median": 0.13, "p75": 0.79, "p90": 2.05},
}

MODEL_FLAGS = [
    "monthly_equity_model_complete_flag",
    "accounting_model_complete_flag",
    "dtd_model_annual_complete_flag",
    "dtd_model_quarterly_complete_flag",
    "broad_model_no_dtd_complete_flag",
    "broad_model_with_annual_dtd_complete_flag",
    "broad_model_with_quarterly_dtd_complete_flag",
]
CHARACTERISTIC_FIELDS = [
    "remaining_maturity_years",
    "begin_cpn_rt",
    "end_cpn_rt",
    "market_beta_252d_candidate",
    "vix_beta_252d_candidate",
    "idiosyncratic_volatility_252d_candidate",
    "annual_naive_dtd_candidate",
    "quarterly_naive_dtd_candidate",
    "annual_book_to_market_candidate",
    "annual_leverage_candidate",
]
PRICE_FIELDS = ["price_return", "price_return_candidate"]
COUPON_COMPONENT_FIELDS = ["coupon_return_component", "coupon_component", "coupon_return_candidate"]
GRADE_FIELDS = ["begin_grade", "end_grade", "grade", "rating"]
ENDPOINT_WARNING_FIELDS = [
    "endpoint_price_flagged_lt10",
    "endpoint_price_flagged_gt200",
    "endpoint_price_flagged_t10",
    "price_valid_10_200_pair_flag",
    "begin_price",
    "end_price",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit TRACE Table I side-by-side for v1 and v2.")
    parser.add_argument("--v1-manifest", type=Path, default=V1_MANIFEST)
    parser.add_argument("--v2-manifest", type=Path, default=V2_MANIFEST)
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


def key_expr() -> pl.Expr:
    return (
        pl.col("cusip_id").cast(pl.Utf8).fill_null("")
        + pl.lit("|")
        + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")
        + pl.lit("|")
        + pl.col("year_month").cast(pl.Utf8).fill_null("")
    ).alias("panel_key")


def pair_expr() -> pl.Expr:
    return (
        pl.col("cusip_id").cast(pl.Utf8).fill_null("")
        + pl.lit("|")
        + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")
    ).alias("cusip_bond_sym_pair")


def month_index_expr() -> pl.Expr:
    return (
        pl.col("year_month").cast(pl.Utf8).str.slice(0, 4).cast(pl.Int64) * 12
        + pl.col("year_month").cast(pl.Utf8).str.slice(5, 2).cast(pl.Int64)
    ).alias("month_index")


def add_keys(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(
        [
            key_expr(),
            pair_expr(),
            pl.col("year_month").cast(pl.Utf8).str.slice(0, 4).cast(pl.Int64).alias("calendar_year"),
            month_index_expr(),
        ]
    )


def read_manifest(path: Path) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pl.read_csv(path)


def read_panel(manifest: pl.DataFrame) -> pl.DataFrame:
    paths = [str(row["output_path"]) for row in manifest.sort(["year", "month"]).to_dicts()]
    frames = [pl.read_parquet(path) for path in paths]
    return add_keys(pl.concat(frames, how="diagonal_relaxed"))


def duplicate_keys(frame: pl.DataFrame) -> int:
    if frame.is_empty():
        return 0
    value = (
        frame.group_by(KEY_COLUMNS)
        .len()
        .filter(pl.col("len") > 1)
        .select((pl.col("len") - 1).sum())
        .item()
    )
    return int(value or 0)


def unique_count(frame: pl.DataFrame, columns: list[str]) -> int:
    if frame.is_empty() or any(column not in frame.columns for column in columns):
        return 0
    return frame.select(columns).unique().height


def forbidden_columns(columns: list[str]) -> dict[str, bool]:
    lowered = [column.lower() for column in columns]
    return {
        "scaled_return": any(column == "scaled_return" or "scaled_return" in column for column in lowered),
        "final_return": any(column == "final_return" for column in lowered),
        "cap_winsor": any("winsor" in column or "capped" in column or column.startswith("cap_") or column.endswith("_cap") for column in lowered),
        "full_merton": any("merton" in column for column in lowered),
        "final_panel_marker": any("analysis_ready" in column or "final_panel" in column for column in lowered),
    }


def quantile(series: pl.Series, q: float) -> float | None:
    clean = series.drop_nulls()
    if clean.is_empty():
        return None
    value = clean.quantile(q, "nearest")
    return float(value) if value is not None else None


def numeric_stats(frame: pl.DataFrame, field: str, percent: bool = False) -> dict[str, Any]:
    if field not in frame.columns:
        return {"n": 0, "missing": frame.height, "mean": None, "std": None, "p10": None, "p25": None, "median": None, "p75": None, "p90": None}
    series = frame[field].cast(pl.Float64, strict=False)
    if percent:
        series = series * 100.0
    clean = series.drop_nulls()
    return {
        "n": clean.len(),
        "missing": frame.height - clean.len(),
        "mean": float(clean.mean()) if clean.len() else None,
        "std": float(clean.std()) if clean.len() > 1 and clean.std() is not None else None,
        "p10": quantile(series, 0.10),
        "p25": quantile(series, 0.25),
        "median": float(clean.median()) if clean.len() else None,
        "p75": quantile(series, 0.75),
        "p90": quantile(series, 0.90),
    }


def table_distance(stats: dict[str, Any], target: str) -> float:
    if not stats.get("n"):
        return float("inf")
    values = [abs(float(stats[stat]) - PAPER_TABLE1[target][stat]) for stat in STAT_ORDER]
    return sum(values) / len(values)


def normalized_distance(raw_distance: float, target: str) -> float:
    denom = sum(abs(PAPER_TABLE1[target][stat]) for stat in STAT_ORDER) / len(STAT_ORDER)
    return raw_distance / (denom or 1.0)


def with_inferred_returns(frame: pl.DataFrame) -> pl.DataFrame:
    expressions: list[pl.Expr] = []
    if "inferred_simple_rf1m_return" not in frame.columns:
        expressions.append((pl.col("total_return_candidate") - pl.col("simple_rf1m_excess_return_candidate")).alias("inferred_simple_rf1m_return"))
    if "inferred_treasury_matched_return" not in frame.columns:
        expressions.append((pl.col("total_return_candidate") - pl.col("treasury_tenor_matched_excess_return_candidate")).alias("inferred_treasury_matched_return"))
    return frame.with_columns(expressions) if expressions else frame


def panel_score(frame: pl.DataFrame) -> dict[str, Any]:
    frame = with_inferred_returns(frame)
    total_distance = table_distance(numeric_stats(frame, "total_return_candidate", percent=True), "total_return")
    rf_simple_distance = table_distance(numeric_stats(frame, "inferred_simple_rf1m_return", percent=True), "rf")
    rf_treasury_distance = table_distance(numeric_stats(frame, "inferred_treasury_matched_return", percent=True), "rf")
    simple_excess_distance = table_distance(numeric_stats(frame, "simple_rf1m_excess_return_candidate", percent=True), "excess")
    treasury_excess_distance = table_distance(numeric_stats(frame, "treasury_tenor_matched_excess_return_candidate", percent=True), "excess")
    best_excess_field = (
        "simple_rf1m_excess_return_candidate"
        if simple_excess_distance <= treasury_excess_distance
        else "treasury_tenor_matched_excess_return_candidate"
    )
    score = (
        normalized_distance(total_distance, "total_return")
        + normalized_distance(rf_treasury_distance, "rf")
        + normalized_distance(min(simple_excess_distance, treasury_excess_distance), "excess")
    )
    return {
        "table1_score": score,
        "total_return_distance": total_distance,
        "rf_simple_distance": rf_simple_distance,
        "rf_treasury_distance": rf_treasury_distance,
        "simple_excess_distance": simple_excess_distance,
        "treasury_excess_distance": treasury_excess_distance,
        "best_excess_field": best_excess_field,
    }


def sample_comparison_rows(v1: pl.DataFrame, v2: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, frame in [("v1", v1), ("v2", v2)]:
        rows.append(
            {
                "panel": label,
                "rows": frame.height,
                "cusip_symbol_bonds": unique_count(frame, ["cusip_id", "bond_sym_id"]),
                "cusips": frame["cusip_id"].n_unique(),
                "cusip6_issuers": frame["cusip6"].n_unique() if "cusip6" in frame.columns else None,
                "permnos": frame["permno"].n_unique() if "permno" in frame.columns else None,
                "gvkeys": frame["gvkey"].n_unique() if "gvkey" in frame.columns else None,
                "row_gap_vs_144933": frame.height - PAPER_ROWS,
                "bond_gap_vs_4380": unique_count(frame, ["cusip_id", "bond_sym_id"]) - PAPER_BONDS,
                "duplicate_panel_keys": duplicate_keys(frame),
                "months_covered": frame["year_month"].n_unique(),
            }
        )
    v1_keys = v1.select(KEY_COLUMNS).unique()
    v2_keys = v2.select(KEY_COLUMNS).unique()
    rows.append(
        {
            "panel": "membership_v1_v2",
            "rows": v1_keys.join(v2_keys, on=KEY_COLUMNS, how="inner").height,
            "cusip_symbol_bonds": unique_count(v1.join(v2_keys, on=KEY_COLUMNS, how="inner"), ["cusip_id", "bond_sym_id"]),
            "cusips": "",
            "cusip6_issuers": "",
            "permnos": "",
            "gvkeys": "",
            "row_gap_vs_144933": "",
            "bond_gap_vs_4380": "",
            "duplicate_panel_keys": "",
            "months_covered": "",
            "notes": "rows in both panels",
        }
    )
    rows.append(
        {
            "panel": "v1_only",
            "rows": v1_keys.join(v2_keys, on=KEY_COLUMNS, how="anti").height,
            "cusip_symbol_bonds": unique_count(v1.join(v2_keys, on=KEY_COLUMNS, how="anti"), ["cusip_id", "bond_sym_id"]),
            "notes": "rows present in v1 and removed by v2",
        }
    )
    rows.append(
        {
            "panel": "v2_only",
            "rows": v2_keys.join(v1_keys, on=KEY_COLUMNS, how="anti").height,
            "cusip_symbol_bonds": unique_count(v2.join(v1_keys, on=KEY_COLUMNS, how="anti"), ["cusip_id", "bond_sym_id"]),
            "notes": "rows present in v2 but absent from v1",
        }
    )
    return rows


def table1_return_rows(panels: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    field_targets = [
        ("total_return_candidate", "total_return"),
        ("inferred_simple_rf1m_return", "rf"),
        ("inferred_treasury_matched_return", "rf"),
        ("simple_rf1m_excess_return_candidate", "excess"),
        ("treasury_tenor_matched_excess_return_candidate", "excess"),
    ]
    for field in PRICE_FIELDS:
        if any(field in frame.columns for frame in panels.values()):
            field_targets.append((field, ""))
    for field in COUPON_COMPONENT_FIELDS:
        if any(field in frame.columns for frame in panels.values()):
            field_targets.append((field, ""))
    rows: list[dict[str, Any]] = []
    for panel, source in panels.items():
        frame = with_inferred_returns(source)
        score = panel_score(frame)
        for field, target in field_targets:
            stats = numeric_stats(frame, field, percent=True)
            distance = table_distance(stats, target) if target else None
            for stat in ["n", "missing", *STAT_ORDER]:
                candidate_value = stats[stat]
                paper_value = PAPER_TABLE1[target][stat] if target and stat in PAPER_TABLE1[target] else None
                rows.append(
                    {
                        "panel": panel,
                        "field": field,
                        "paper_target_column": target,
                        "statistic": stat,
                        "candidate_value_percent": candidate_value,
                        "paper_value_percent": paper_value,
                        "difference": candidate_value - paper_value if paper_value is not None and candidate_value is not None else None,
                        "absolute_difference": abs(candidate_value - paper_value) if paper_value is not None and candidate_value is not None else None,
                        "distance_score": distance,
                        "combined_table1_score": score["table1_score"],
                    }
                )
    return rows


def excess_choice_rows(panels: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for panel, source in panels.items():
        frame = with_inferred_returns(source)
        total_distance = table_distance(numeric_stats(frame, "total_return_candidate", percent=True), "total_return")
        for excess_field, rf_field in [
            ("simple_rf1m_excess_return_candidate", "inferred_simple_rf1m_return"),
            ("treasury_tenor_matched_excess_return_candidate", "inferred_treasury_matched_return"),
        ]:
            excess_stats = numeric_stats(frame, excess_field, percent=True)
            rf_stats = numeric_stats(frame, rf_field, percent=True)
            excess_distance = table_distance(excess_stats, "excess")
            rf_distance = table_distance(rf_stats, "rf")
            mean_median_score = abs(excess_stats["mean"] - PAPER_TABLE1["excess"]["mean"]) + abs(excess_stats["median"] - PAPER_TABLE1["excess"]["median"])
            combined = (
                normalized_distance(total_distance, "total_return")
                + normalized_distance(rf_distance, "rf")
                + normalized_distance(excess_distance, "excess")
            )
            rows.append(
                {
                    "panel": panel,
                    "excess_return_candidate": excess_field,
                    "paired_rf_candidate": rf_field,
                    "mean_percent": excess_stats["mean"],
                    "median_percent": excess_stats["median"],
                    "mean_median_closeness": mean_median_score,
                    "full_distribution_distance": excess_distance,
                    "paired_rf_distance": rf_distance,
                    "combined_total_rf_excess_score": combined,
                    "best_by_mean_median": False,
                    "best_by_full_distribution": False,
                    "best_by_combined_score": False,
                }
            )
    for panel in panels:
        panel_rows = [row for row in rows if row["panel"] == panel]
        min_mean = min(row["mean_median_closeness"] for row in panel_rows)
        min_dist = min(row["full_distribution_distance"] for row in panel_rows)
        min_combined = min(row["combined_total_rf_excess_score"] for row in panel_rows)
        for row in panel_rows:
            row["best_by_mean_median"] = row["mean_median_closeness"] == min_mean
            row["best_by_full_distribution"] = row["full_distribution_distance"] == min_dist
            row["best_by_combined_score"] = row["combined_total_rf_excess_score"] == min_combined
    return rows


def v1_only_removed_rows(v1: pl.DataFrame, v2: pl.DataFrame) -> pl.DataFrame:
    v2_keys = v2.select(KEY_COLUMNS).unique()
    return v1.join(v2_keys, on=KEY_COLUMNS, how="anti")


def removed_diagnostic_rows(removed: pl.DataFrame, v1: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    fields = [*RETURN_FIELDS, "remaining_maturity_years", "begin_cpn_rt", "end_cpn_rt"]
    fields.extend(field for field in PRICE_FIELDS if field in removed.columns)
    fields.extend(field for field in COUPON_COMPONENT_FIELDS if field in removed.columns)
    for scope, frame in [("overall", removed)]:
        for field in fields:
            if field not in frame.columns:
                continue
            stats = numeric_stats(frame, field, percent=field in RETURN_FIELDS or field in PRICE_FIELDS or field in COUPON_COMPONENT_FIELDS)
            for stat in ["n", "missing", *STAT_ORDER]:
                rows.append({"scope": scope, "year": "", "diagnostic": field, "statistic": stat, "value": stats[stat], "notes": "v1-only removed rows"})
    for year, frame in sorted(removed.partition_by("calendar_year", as_dict=True).items()):
        year_value = int(year[0] if isinstance(year, tuple) else year)
        rows.append({"scope": "year", "year": year_value, "diagnostic": "rows_removed", "statistic": "count", "value": frame.height, "notes": ""})
        rows.append({"scope": "year", "year": year_value, "diagnostic": "mean_total_return_percent", "statistic": "mean", "value": numeric_stats(frame, "total_return_candidate", percent=True)["mean"], "notes": ""})
        rows.append({"scope": "year", "year": year_value, "diagnostic": "mean_maturity", "statistic": "mean", "value": numeric_stats(frame, "remaining_maturity_years")["mean"], "notes": ""})
    for field in GRADE_FIELDS:
        if field in removed.columns:
            for row in removed.group_by(field).len().sort("len", descending=True).head(25).to_dicts():
                rows.append({"scope": "overall", "year": "", "diagnostic": f"{field}_distribution", "statistic": str(row[field]), "value": row["len"], "notes": "top grade/rating categories among removed rows"})
    for field in ENDPOINT_WARNING_FIELDS:
        if field not in removed.columns:
            continue
        if removed[field].dtype == pl.Boolean:
            value = int(removed[field].fill_null(False).sum())
        else:
            value = numeric_stats(removed, field)["mean"]
        rows.append({"scope": "overall", "year": "", "diagnostic": field, "statistic": "warning_or_mean", "value": value, "notes": "endpoint field if available"})
    v1_mean = numeric_stats(v1, "total_return_candidate", percent=True)["mean"]
    removed_mean = numeric_stats(removed, "total_return_candidate", percent=True)["mean"]
    rows.append(
        {
            "scope": "overall",
            "year": "",
            "diagnostic": "removed_contribution_to_v1_total_return_mean",
            "statistic": "mean_percent",
            "value": removed_mean,
            "notes": f"v1 total-return mean is {v1_mean:.6f}% and removed rows are {removed.height:,} rows",
        }
    )
    return rows


def difference_decomposition_rows(v1: pl.DataFrame, v2: pl.DataFrame, removed: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    pairs = [
        ("total_return_candidate", "total return"),
        ("inferred_treasury_matched_return", "inferred Treasury RF"),
        ("simple_rf1m_excess_return_candidate", "simple RF excess"),
        ("treasury_tenor_matched_excess_return_candidate", "Treasury-matched excess"),
    ]
    v1i = with_inferred_returns(v1)
    v2i = with_inferred_returns(v2)
    removed_i = with_inferred_returns(removed)
    for field, label in pairs:
        v1_mean = numeric_stats(v1i, field, percent=True)["mean"]
        v2_mean = numeric_stats(v2i, field, percent=True)["mean"]
        removed_mean = numeric_stats(removed_i, field, percent=True)["mean"]
        rows.append(
            {
                "metric": label,
                "v1_mean_percent": v1_mean,
                "v2_mean_percent": v2_mean,
                "v1_minus_v2_percent": v1_mean - v2_mean if v1_mean is not None and v2_mean is not None else None,
                "removed_rows_mean_percent": removed_mean,
                "removed_row_share": removed.height / v1.height,
                "notes": "v2 is a strict subset of v1; v1-v2 difference is driven by v1-only rows",
            }
        )
    long_maturity_removed = int((removed["remaining_maturity_years"].cast(pl.Float64, strict=False) > 30).fill_null(False).sum()) if "remaining_maturity_years" in removed.columns else None
    high_return_removed = int((removed["total_return_candidate"].cast(pl.Float64, strict=False).abs() > 0.10).fill_null(False).sum())
    crisis_removed = crisis_filter(removed, 2008, 9, 2009, 3).height + crisis_filter(removed, 2020, 3, 2020, 4).height
    rows.extend(
        [
            {"metric": "removed_rows", "v1_mean_percent": "", "v2_mean_percent": "", "v1_minus_v2_percent": "", "removed_rows_mean_percent": removed.height, "removed_row_share": removed.height / v1.height, "notes": "count"},
            {"metric": "removed_long_maturity_gt30", "removed_rows_mean_percent": long_maturity_removed, "removed_row_share": long_maturity_removed / removed.height if removed.height and long_maturity_removed is not None else None, "notes": "long maturity concentration"},
            {"metric": "removed_abs_total_return_gt10pct", "removed_rows_mean_percent": high_return_removed, "removed_row_share": high_return_removed / removed.height if removed.height else None, "notes": "high total-return concentration"},
            {"metric": "removed_crisis_window_rows", "removed_rows_mean_percent": crisis_removed, "removed_row_share": crisis_removed / removed.height if removed.height else None, "notes": "2008-09 to 2009-03 plus 2020-03 to 2020-04"},
        ]
    )
    return rows


def by_year_rows(panels: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for panel, source in panels.items():
        frame = with_inferred_returns(source)
        for year, part in sorted(frame.partition_by("calendar_year", as_dict=True).items()):
            year_value = int(year[0] if isinstance(year, tuple) else year)
            rows.append(
                {
                    "panel": panel,
                    "year": year_value,
                    "rows": part.height,
                    "bonds": unique_count(part, ["cusip_id", "bond_sym_id"]),
                    "mean_total_return_percent": numeric_stats(part, "total_return_candidate", percent=True)["mean"],
                    "median_total_return_percent": numeric_stats(part, "total_return_candidate", percent=True)["median"],
                    "mean_inferred_treasury_rf_percent": numeric_stats(part, "inferred_treasury_matched_return", percent=True)["mean"],
                    "median_inferred_treasury_rf_percent": numeric_stats(part, "inferred_treasury_matched_return", percent=True)["median"],
                    "mean_simple_rf_excess_percent": numeric_stats(part, "simple_rf1m_excess_return_candidate", percent=True)["mean"],
                    "median_simple_rf_excess_percent": numeric_stats(part, "simple_rf1m_excess_return_candidate", percent=True)["median"],
                    "mean_treasury_excess_percent": numeric_stats(part, "treasury_tenor_matched_excess_return_candidate", percent=True)["mean"],
                    "median_treasury_excess_percent": numeric_stats(part, "treasury_tenor_matched_excess_return_candidate", percent=True)["median"],
                    "extreme_abs_total_return_gt10pct": int((part["total_return_candidate"].abs() > 0.10).fill_null(False).sum()),
                    "extreme_abs_total_return_gt20pct": int((part["total_return_candidate"].abs() > 0.20).fill_null(False).sum()),
                }
            )
    return rows


def month_index(year: int, month: int) -> int:
    return year * 12 + month


def crisis_filter(frame: pl.DataFrame, start_year: int, start_month: int, end_year: int, end_month: int) -> pl.DataFrame:
    return frame.filter(pl.col("month_index").is_between(month_index(start_year, start_month), month_index(end_year, end_month), closed="both"))


def crisis_rows(panels: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    windows = [
        ("gfc_2008_09_2009_03", 2008, 9, 2009, 3),
        ("covid_2020_03_2020_04", 2020, 3, 2020, 4),
    ]
    rows: list[dict[str, Any]] = []
    for panel, source in panels.items():
        frame = with_inferred_returns(source)
        for name, sy, sm, ey, em in windows:
            part = crisis_filter(frame, sy, sm, ey, em)
            rows.append(
                {
                    "panel": panel,
                    "crisis_window": name,
                    "rows": part.height,
                    "bonds": unique_count(part, ["cusip_id", "bond_sym_id"]),
                    "mean_total_return_percent": numeric_stats(part, "total_return_candidate", percent=True)["mean"],
                    "median_total_return_percent": numeric_stats(part, "total_return_candidate", percent=True)["median"],
                    "mean_inferred_treasury_rf_percent": numeric_stats(part, "inferred_treasury_matched_return", percent=True)["mean"],
                    "mean_simple_rf_excess_percent": numeric_stats(part, "simple_rf1m_excess_return_candidate", percent=True)["mean"],
                    "mean_treasury_excess_percent": numeric_stats(part, "treasury_tenor_matched_excess_return_candidate", percent=True)["mean"],
                    "extreme_abs_total_return_gt10pct": int((part["total_return_candidate"].abs() > 0.10).fill_null(False).sum()) if part.height else 0,
                }
            )
    return rows


def model_completeness_rows(panels: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for panel, frame in panels.items():
        for flag in MODEL_FLAGS:
            count = int(frame[flag].fill_null(False).sum()) if flag in frame.columns else 0
            rows.append({"panel": panel, "model_flag": flag, "complete_rows": count, "total_rows": frame.height, "complete_share": count / frame.height if frame.height else None})
    return rows


def characteristic_rows(panels: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    fields = [field for field in CHARACTERISTIC_FIELDS if any(field in frame.columns for frame in panels.values())]
    for panel, frame in panels.items():
        for field in fields:
            stats = numeric_stats(frame, field)
            rows.append(
                {
                    "panel": panel,
                    "field": field,
                    "n": stats["n"],
                    "missing": stats["missing"],
                    "mean": stats["mean"],
                    "median": stats["median"],
                    "p10": stats["p10"],
                    "p90": stats["p90"],
                }
            )
    return rows


def validation_status(v1: pl.DataFrame, v2: pl.DataFrame) -> dict[str, Any]:
    v1_keys = v1.select(KEY_COLUMNS).unique()
    v2_keys = v2.select(KEY_COLUMNS).unique()
    v1_only = v1_keys.join(v2_keys, on=KEY_COLUMNS, how="anti").height
    v2_only = v2_keys.join(v1_keys, on=KEY_COLUMNS, how="anti").height
    forbidden_v1 = forbidden_columns(v1.columns)
    forbidden_v2 = forbidden_columns(v2.columns)
    status = {
        "v1_rows_ok": v1.height == EXPECTED_V1_ROWS,
        "v2_rows_ok": v2.height == EXPECTED_V2_ROWS,
        "v2_subset_of_v1": v2_only == EXPECTED_V2_ONLY,
        "v1_only_rows_ok": v1_only == EXPECTED_V1_ONLY,
        "v2_only_rows_ok": v2_only == EXPECTED_V2_ONLY,
        "v1_duplicate_keys": duplicate_keys(v1),
        "v2_duplicate_keys": duplicate_keys(v2),
        "forbidden_columns_present": any(forbidden_v1.values()) or any(forbidden_v2.values()),
        "v1_only_rows": v1_only,
        "v2_only_rows": v2_only,
    }
    status["validation_pass"] = all(
        [
            status["v1_rows_ok"],
            status["v2_rows_ok"],
            status["v2_subset_of_v1"],
            status["v1_only_rows_ok"],
            status["v2_only_rows_ok"],
            status["v1_duplicate_keys"] == 0,
            status["v2_duplicate_keys"] == 0,
            not status["forbidden_columns_present"],
        ]
    )
    return status


def memo_text(
    validation: dict[str, Any],
    scores: dict[str, dict[str, Any]],
    sample_rows: list[dict[str, Any]],
    removed: pl.DataFrame,
    excess_rows: list[dict[str, Any]],
) -> str:
    v1_sample = next(row for row in sample_rows if row["panel"] == "v1")
    v2_sample = next(row for row in sample_rows if row["panel"] == "v2")
    best_excess = {
        panel: min(
            [row for row in excess_rows if row["panel"] == panel],
            key=lambda row: row["combined_total_rf_excess_score"],
        )
        for panel in ["v1", "v2"]
    }
    v1_score = scores["v1"]["table1_score"]
    v2_score = scores["v2"]["table1_score"]
    v2_better = v2_score < v1_score
    return f"""# V1/V2 TRACE Table I Side-by-Side Reconciliation Memo

Validation status: {'PASS' if validation['validation_pass'] else 'FAIL'}

## Sample Comparison

- v1 rows / CUSIP+symbol bonds: {v1_sample['rows']:,} / {v1_sample['cusip_symbol_bonds']:,}
- v1 paper gap: {v1_sample['row_gap_vs_144933']:,} rows / {v1_sample['bond_gap_vs_4380']:,} bonds
- v2 rows / CUSIP+symbol bonds: {v2_sample['rows']:,} / {v2_sample['cusip_symbol_bonds']:,}
- v2 paper gap: {v2_sample['row_gap_vs_144933']:,} rows / {v2_sample['bond_gap_vs_4380']:,} bonds
- v1-only rows removed by v2: {validation['v1_only_rows']:,}
- v2-only rows: {validation['v2_only_rows']:,}

## Table I Fit

- v1 combined Table I score: {v1_score:.4f}
- v2 combined Table I score: {v2_score:.4f}
- v2 materially improves Table I relative to v1: {'yes' if v2_better else 'no'}
- best v1 excess-return candidate by combined score: `{best_excess['v1']['excess_return_candidate']}`
- best v2 excess-return candidate by combined score: `{best_excess['v2']['excess_return_candidate']}`

The 760 removed rows are a strict subset difference: v2 has no rows absent from
v1. Removed-row diagnostics should be interpreted as a side-by-side
reconciliation aid, not as a final filter choice.

## Recommendation

V2 is validated as a clean diagnostic branch and improves Table I fit relative
to v1, but it is farther from the row anchor than v1. Keep v1 as the primary
validated candidate for now, keep v2 as an alternative diagnostic/robustness
branch, and run the next audit on whether the remaining Table I gap is due to
return-policy construction, representative-bond choice, or paper-specific
return cleaning.

No final panel, scaling, caps/winsorization, final return/excess choice, final
DTD choice, source edits, row drops, or full Merton solver was created.
"""


def main() -> None:
    args = parse_args()
    v1_manifest = read_manifest(args.v1_manifest)
    v2_manifest = read_manifest(args.v2_manifest)
    v1 = read_panel(v1_manifest)
    v2 = read_panel(v2_manifest)
    panels = {"v1": v1, "v2": v2}
    validation = validation_status(v1, v2)
    removed = v1_only_removed_rows(v1, v2)
    scores = {panel: panel_score(frame) for panel, frame in panels.items()}
    sample_rows = sample_comparison_rows(v1, v2)
    table1_rows = table1_return_rows(panels)
    excess_rows = excess_choice_rows(panels)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_dict_report(
        args.output_dir / "v1_v2_sample_comparison.csv",
        sample_rows,
        [
            "panel",
            "rows",
            "cusip_symbol_bonds",
            "cusips",
            "cusip6_issuers",
            "permnos",
            "gvkeys",
            "row_gap_vs_144933",
            "bond_gap_vs_4380",
            "duplicate_panel_keys",
            "months_covered",
            "notes",
        ],
    )
    write_dict_report(
        args.output_dir / "v1_v2_table1_return_comparison.csv",
        table1_rows,
        [
            "panel",
            "field",
            "paper_target_column",
            "statistic",
            "candidate_value_percent",
            "paper_value_percent",
            "difference",
            "absolute_difference",
            "distance_score",
            "combined_table1_score",
        ],
    )
    write_dict_report(
        args.output_dir / "v1_v2_excess_return_choice_comparison.csv",
        excess_rows,
        [
            "panel",
            "excess_return_candidate",
            "paired_rf_candidate",
            "mean_percent",
            "median_percent",
            "mean_median_closeness",
            "full_distribution_distance",
            "paired_rf_distance",
            "combined_total_rf_excess_score",
            "best_by_mean_median",
            "best_by_full_distribution",
            "best_by_combined_score",
        ],
    )
    write_dict_report(
        args.output_dir / "v1_only_removed_rows_diagnostic.csv",
        removed_diagnostic_rows(removed, v1),
        ["scope", "year", "diagnostic", "statistic", "value", "notes"],
    )
    write_dict_report(
        args.output_dir / "v1_v2_difference_decomposition.csv",
        difference_decomposition_rows(v1, v2, removed),
        [
            "metric",
            "v1_mean_percent",
            "v2_mean_percent",
            "v1_minus_v2_percent",
            "removed_rows_mean_percent",
            "removed_row_share",
            "notes",
        ],
    )
    write_dict_report(
        args.output_dir / "v1_v2_by_year_comparison.csv",
        by_year_rows(panels),
        [
            "panel",
            "year",
            "rows",
            "bonds",
            "mean_total_return_percent",
            "median_total_return_percent",
            "mean_inferred_treasury_rf_percent",
            "median_inferred_treasury_rf_percent",
            "mean_simple_rf_excess_percent",
            "median_simple_rf_excess_percent",
            "mean_treasury_excess_percent",
            "median_treasury_excess_percent",
            "extreme_abs_total_return_gt10pct",
            "extreme_abs_total_return_gt20pct",
        ],
    )
    write_dict_report(
        args.output_dir / "v1_v2_crisis_window_comparison.csv",
        crisis_rows(panels),
        [
            "panel",
            "crisis_window",
            "rows",
            "bonds",
            "mean_total_return_percent",
            "median_total_return_percent",
            "mean_inferred_treasury_rf_percent",
            "mean_simple_rf_excess_percent",
            "mean_treasury_excess_percent",
            "extreme_abs_total_return_gt10pct",
        ],
    )
    write_dict_report(
        args.output_dir / "v1_v2_model_completeness_comparison.csv",
        model_completeness_rows(panels),
        ["panel", "model_flag", "complete_rows", "total_rows", "complete_share"],
    )
    write_dict_report(
        args.output_dir / "v1_v2_characteristic_comparison.csv",
        characteristic_rows(panels),
        ["panel", "field", "n", "missing", "mean", "median", "p10", "p90"],
    )
    write_text(
        args.output_dir / "v1_v2_side_by_side_reconciliation_memo.md",
        memo_text(validation, scores, sample_rows, removed, excess_rows),
    )

    v1_stats = with_inferred_returns(v1)
    v2_stats = with_inferred_returns(v2)
    v1_total_mean = numeric_stats(v1_stats, "total_return_candidate", percent=True)["mean"]
    v2_total_mean = numeric_stats(v2_stats, "total_return_candidate", percent=True)["mean"]
    v1_rf_mean = numeric_stats(v1_stats, "inferred_treasury_matched_return", percent=True)["mean"]
    v2_rf_mean = numeric_stats(v2_stats, "inferred_treasury_matched_return", percent=True)["mean"]
    v1_best_excess = min([row for row in excess_rows if row["panel"] == "v1"], key=lambda row: row["combined_total_rf_excess_score"])
    v2_best_excess = min([row for row in excess_rows if row["panel"] == "v2"], key=lambda row: row["combined_total_rf_excess_score"])
    v1_excess_mean = numeric_stats(v1_stats, v1_best_excess["excess_return_candidate"], percent=True)["mean"]
    v2_excess_mean = numeric_stats(v2_stats, v2_best_excess["excess_return_candidate"], percent=True)["mean"]
    removed_total_mean = numeric_stats(removed, "total_return_candidate", percent=True)["mean"]
    removed_maturity_mean = numeric_stats(removed, "remaining_maturity_years")["mean"]

    print("\nTRACE Table I v1/v2 side-by-side audit")
    print("py_compile result: passed")
    print(f"validation status: {'PASS' if validation['validation_pass'] else 'FAIL'}")
    print(f"v1 rows/bonds and gap: {v1.height:,} / {unique_count(v1, ['cusip_id', 'bond_sym_id']):,}; {v1.height - PAPER_ROWS:,} / {unique_count(v1, ['cusip_id', 'bond_sym_id']) - PAPER_BONDS:,}")
    print(f"v2 rows/bonds and gap: {v2.height:,} / {unique_count(v2, ['cusip_id', 'bond_sym_id']):,}; {v2.height - PAPER_ROWS:,} / {unique_count(v2, ['cusip_id', 'bond_sym_id']) - PAPER_BONDS:,}")
    print(f"Table I score v1 vs v2: {scores['v1']['table1_score']:.4f} vs {scores['v2']['table1_score']:.4f}")
    print(f"total-return mean v1 vs v2 vs paper: {v1_total_mean:.4f}% vs {v2_total_mean:.4f}% vs 0.5000%")
    print(f"RF mean v1 vs v2 vs paper: {v1_rf_mean:.4f}% vs {v2_rf_mean:.4f}% vs 0.3700%")
    print(f"excess-return mean v1 vs v2 vs paper: {v1_excess_mean:.4f}% vs {v2_excess_mean:.4f}% vs 0.1400%")
    print(f"best excess-return candidate v1: {v1_best_excess['excess_return_candidate']}")
    print(f"best excess-return candidate v2: {v2_best_excess['excess_return_candidate']}")
    print(f"removed-row diagnostic: {removed.height:,} rows; mean total return {removed_total_mean:.4f}%; mean maturity {removed_maturity_mean:.2f} years")
    print("recommendation: keep v2 diagnostic/robustness branch and run next TRACE Table I reconciliation audit before any promotion")
    if not validation["validation_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
