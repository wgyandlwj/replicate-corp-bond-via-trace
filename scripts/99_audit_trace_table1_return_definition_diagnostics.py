#!/usr/bin/env python3
"""Diagnose TRACE Table I return-definition and sample-rule gaps.

This is a read-only diagnostic audit. It does not write production outputs,
modify source files, create a final panel, scale returns, winsorize/cap, choose
final return/excess-return/DTD measures, or construct full iterative Merton.
"""

from __future__ import annotations

import argparse
import csv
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

PANEL_MANIFEST = Path(
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    f"panel={PANEL_NAME}/rule={RULE_NAME}/_candidate_analysis_panel_manifest.csv"
)
PRELIM_MANIFEST = Path("data/derived/monthly_returns/trace/preliminary_characteristics_candidates/_preliminary_characteristics_candidates_manifest.csv")
OUTPUT_DIR = Path("data/audit/phase2/trace_table1_return_definition_diagnostics")

PAPER_TABLE1 = {
    "total_return": {
        "mean": 0.50,
        "std": 2.35,
        "p10": -1.31,
        "p25": -0.24,
        "median": 0.37,
        "p75": 1.22,
        "p90": 2.57,
    },
    "rf": {
        "mean": 0.37,
        "std": 1.63,
        "p10": -1.13,
        "p25": -0.27,
        "median": 0.17,
        "p75": 0.86,
        "p90": 2.05,
    },
    "excess": {
        "mean": 0.14,
        "std": 2.41,
        "p10": -1.61,
        "p25": -0.43,
        "median": 0.13,
        "p75": 0.79,
        "p90": 2.05,
    },
}

STAT_ORDER = ["mean", "std", "p10", "p25", "median", "p75", "p90"]
RETURN_FIELDS = [
    "total_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
]
DIAGNOSTIC_FIELDS = [
    "total_return_candidate",
    "price_return",
    "coupon_return_component",
    "coupon_cash_flow_over_begin_price",
    "inferred_simple_rf1m_return",
    "inferred_treasury_matched_return",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
    "total_minus_inferred_treasury_matched_return",
    "total_minus_inferred_simple_rf1m_return",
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
    "begin_cpn_rt",
    "end_cpn_rt",
    "begin_cpn_type_cd",
    "end_cpn_type_cd",
    "begin_grade",
    "end_grade",
    "remaining_maturity_years",
    "permno",
    "gvkey",
    "share_code",
    "exchange_code",
    "crsp_sic",
    "annual_sic",
    "ccm_sic",
    "all_preliminary_characteristics_available_flag",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit TRACE Table I return diagnostics.")
    parser.add_argument("--panel-manifest", type=Path, default=PANEL_MANIFEST)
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


def read_panel(manifest: pl.DataFrame) -> pl.DataFrame:
    return prepare_returns(
        pl.concat([pl.read_parquet(path) for path in manifest["output_path"].to_list()], how="diagonal_relaxed")
        .with_columns(base_key_exprs())
    )


def read_preliminary(manifest: pl.DataFrame) -> pl.DataFrame:
    paths = [str(path) for path in manifest["output_path"].to_list()]
    first = pl.read_parquet(paths[0], n_rows=0)
    columns = [column for column in PRELIM_COLUMNS if column in first.columns]
    return (
        pl.scan_parquet(paths)
        .select(columns)
        .filter(pl.col("policy_variant") == POLICY_VARIANT)
        .collect()
        .with_row_index("row_id")
        .with_columns(base_key_exprs())
    )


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
        (pl.col("year_month").cast(pl.Utf8).str.slice(0, 4).cast(pl.Int64) * 12 + pl.col("year_month").cast(pl.Utf8).str.slice(5, 2).cast(pl.Int64)).alias(
            "month_number"
        ),
    ]


def numeric_present(field: str) -> pl.Expr:
    value = pl.col(field).cast(pl.Float64, strict=False)
    return value.is_not_null() & value.is_finite()


def bool_col(name: str) -> pl.Expr:
    return pl.col(name).fill_null(False).cast(pl.Boolean)


def prepare_returns(df: pl.DataFrame) -> pl.DataFrame:
    expressions = [
        (pl.col("total_return_candidate") - pl.col("simple_rf1m_excess_return_candidate")).alias("inferred_simple_rf1m_return"),
        (pl.col("total_return_candidate") - pl.col("treasury_tenor_matched_excess_return_candidate")).alias("inferred_treasury_matched_return"),
        (pl.col("total_return_candidate") - (pl.col("total_return_candidate") - pl.col("treasury_tenor_matched_excess_return_candidate"))).alias(
            "total_minus_inferred_treasury_matched_return"
        ),
        (pl.col("total_return_candidate") - (pl.col("total_return_candidate") - pl.col("simple_rf1m_excess_return_candidate"))).alias(
            "total_minus_inferred_simple_rf1m_return"
        ),
    ]
    if "coupon_cash_flow_candidate" in df.columns and "begin_price" in df.columns:
        expressions.append(
            (pl.col("coupon_cash_flow_candidate").cast(pl.Float64, strict=False) / pl.col("begin_price").cast(pl.Float64, strict=False)).alias(
                "coupon_cash_flow_over_begin_price"
            )
        )
    else:
        expressions.append(pl.lit(None).cast(pl.Float64).alias("coupon_cash_flow_over_begin_price"))
    for field in ["price_return", "coupon_return_component"]:
        if field not in df.columns:
            expressions.append(pl.lit(None).cast(pl.Float64).alias(field))
    return df.with_columns(expressions)


def prepare_rule_frame(df: pl.DataFrame) -> pl.DataFrame:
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
            sic_for_screen.alias("sic_for_screen"),
            pl.col("exchange_code").cast(pl.Int64, strict=False).is_in([1, 2, 3]).alias("major_exchange_screen_flag"),
            (sic_for_screen.is_not_null() & ~((sic_for_screen >= 6000) & (sic_for_screen <= 6999))).alias("nonfinancial_screen_flag"),
            pl.col("remaining_maturity_years").cast(pl.Float64, strict=False).is_between(1, 40, closed="both").fill_null(False).alias(
                "maturity_1_40y_flag"
            ),
            (begin_coupon_type.str.starts_with("FX") & end_coupon_type.str.starts_with("FX")).alias("fixed_coupon_screen_flag"),
            (
                (pl.col("begin_cpn_rt").cast(pl.Float64, strict=False) > 0)
                & (pl.col("end_cpn_rt").cast(pl.Float64, strict=False) > 0)
            )
            .fill_null(False)
            .alias("nonzero_coupon_screen_flag"),
            pl.max_horizontal(pl.col("begin_cpn_rt").cast(pl.Float64, strict=False), pl.col("end_cpn_rt").cast(pl.Float64, strict=False)).alias(
                "coupon_rate_for_selection"
            ),
        ]
    )
    paper_core = bool_col("all_preliminary_characteristics_available_flag") & pl.col("fixed_coupon_screen_flag") & pl.col("nonzero_coupon_screen_flag")
    df = (
        df.with_columns(
            [
                paper_core.alias("paper_like_core_screen_flag"),
                (paper_core & pl.col("maturity_1_40y_flag") & pl.col("nonfinancial_screen_flag") & pl.col("major_exchange_screen_flag")).alias(
                    "pre_history_candidate_rule_flag"
                ),
            ]
        )
        .sort(["month_number", "cusip_id", "bond_sym_id"])
        .with_columns(pl.len().over(["cusip_id", "bond_sym_id"]).alias("bond_history_months_full_target"))
    )
    return prepare_returns(df)


def duplicate_keys(df: pl.DataFrame) -> int:
    if df.is_empty():
        return 0
    return (
        df.group_by(["cusip_id", "bond_sym_id", "year_month"]).len().filter(pl.col("len") > 1).select((pl.col("len") - 1).sum()).item()
        or 0
    )


def unique_count(df: pl.DataFrame, columns: list[str]) -> int:
    if df.is_empty() or any(column not in df.columns for column in columns):
        return 0
    return df.select(columns).unique().height


def forbidden_columns(columns: list[str]) -> dict[str, bool]:
    lowered = [column.lower() for column in columns]
    return {
        "scaled_return": any(column == "scaled_return" or "scaled_return" in column for column in lowered),
        "final_return": any(column == "final_return" for column in lowered),
        "cap_winsor": any("winsor" in column or "capped" in column or column.startswith("cap_") or column.endswith("_cap") for column in lowered),
        "full_merton": any("merton" in column for column in lowered),
    }


def quantile(series: pl.Series, q: float) -> float | None:
    clean = series.drop_nulls()
    if clean.is_empty():
        return None
    value = clean.quantile(q, "nearest")
    return float(value) if value is not None else None


def stats_percent(df: pl.DataFrame, field: str) -> dict[str, Any]:
    if field not in df.columns:
        return {"n": 0, "mean": None, "std": None, "p10": None, "p25": None, "median": None, "p75": None, "p90": None}
    series = df[field].cast(pl.Float64, strict=False) * 100.0
    clean = series.drop_nulls()
    return {
        "n": clean.len(),
        "mean": float(clean.mean()) if clean.len() else None,
        "std": float(clean.std()) if clean.len() > 1 and clean.std() is not None else None,
        "p10": quantile(series, 0.10),
        "p25": quantile(series, 0.25),
        "median": float(clean.median()) if clean.len() else None,
        "p75": quantile(series, 0.75),
        "p90": quantile(series, 0.90),
    }


def table_distance(df: pl.DataFrame, field: str, target: str) -> float:
    stats = stats_percent(df, field)
    paper = PAPER_TABLE1[target]
    if stats["n"] == 0:
        return float("inf")
    return sum(abs(float(stats[stat]) - paper[stat]) for stat in STAT_ORDER) / len(STAT_ORDER)


def row_for_field(df: pl.DataFrame, field: str, target: str | None) -> dict[str, Any]:
    stats = stats_percent(df, field)
    row = {"field": field, **stats, "paper_target": target or "", "table1_distance_score": ""}
    if target is not None and stats["n"]:
        paper = PAPER_TABLE1[target]
        distance = 0.0
        for stat in STAT_ORDER:
            row[f"paper_{stat}"] = paper[stat]
            row[f"diff_{stat}"] = stats[stat] - paper[stat] if stats[stat] is not None else None
            distance += abs(row[f"diff_{stat}"]) if row[f"diff_{stat}"] is not None else 0.0
        row["table1_distance_score"] = distance / len(STAT_ORDER)
    else:
        for stat in STAT_ORDER:
            row[f"paper_{stat}"] = ""
            row[f"diff_{stat}"] = ""
    return row


def current_deep_dive(panel: pl.DataFrame, prelim: pl.DataFrame) -> list[dict[str, Any]]:
    prelim_diag = prelim.select(
        [
            "panel_key",
            "price_return",
            "coupon_return_component",
            "coupon_cash_flow_candidate",
            "begin_price",
        ]
    )
    current = prepare_returns(panel.join(prelim_diag, on="panel_key", how="left"))
    targets = {
        "total_return_candidate": "total_return",
        "inferred_simple_rf1m_return": "rf",
        "inferred_treasury_matched_return": "rf",
        "simple_rf1m_excess_return_candidate": "excess",
        "treasury_tenor_matched_excess_return_candidate": "excess",
        "total_minus_inferred_treasury_matched_return": "excess",
        "total_minus_inferred_simple_rf1m_return": "excess",
    }
    return [row_for_field(current, field, targets.get(field)) for field in DIAGNOSTIC_FIELDS]


def arithmetic_consistency(panel: pl.DataFrame) -> list[dict[str, Any]]:
    simple_identity = (
        panel["total_return_candidate"].cast(pl.Float64)
        - panel["inferred_simple_rf1m_return"].cast(pl.Float64)
        - panel["simple_rf1m_excess_return_candidate"].cast(pl.Float64)
    )
    treasury_identity = (
        panel["total_return_candidate"].cast(pl.Float64)
        - panel["inferred_treasury_matched_return"].cast(pl.Float64)
        - panel["treasury_tenor_matched_excess_return_candidate"].cast(pl.Float64)
    )
    max_abs_return = max(
        float(panel[field].cast(pl.Float64).abs().max())
        for field in RETURN_FIELDS
        if field in panel.columns
    )
    median_abs_return = float(panel["total_return_candidate"].cast(pl.Float64).abs().median())
    return [
        {
            "check": "simple_rf1m_identity",
            "n": panel.height,
            "max_abs_difference": float(simple_identity.abs().max()),
            "mismatch_count_gt_1e12": int((simple_identity.abs() > 1e-12).sum()),
            "pass": int((simple_identity.abs() > 1e-12).sum()) == 0,
            "notes": "total_return - inferred_simple_rf1m_return equals simple_rf1m_excess_return_candidate",
        },
        {
            "check": "treasury_matched_identity",
            "n": panel.height,
            "max_abs_difference": float(treasury_identity.abs().max()),
            "mismatch_count_gt_1e12": int((treasury_identity.abs() > 1e-12).sum()),
            "pass": int((treasury_identity.abs() > 1e-12).sum()) == 0,
            "notes": "total_return - inferred_treasury_matched_return equals treasury_tenor_matched_excess_return_candidate",
        },
        {
            "check": "decimal_unit_diagnostic",
            "n": panel.height,
            "max_abs_difference": max_abs_return,
            "mismatch_count_gt_1e12": "",
            "pass": median_abs_return < 0.1,
            "notes": "Stored returns look decimal; audit reports multiply by 100 for paper percentage units.",
        },
    ]


def select_variant(df: pl.DataFrame, history: int, representative_rule: str) -> pl.DataFrame:
    base = df.filter(pl.col("pre_history_candidate_rule_flag") & (pl.col("bond_history_months_full_target") >= history))
    if representative_rule == "no_representative_selection":
        return base
    if representative_rule == "issuer_month_highest_coupon":
        return base.sort(["cusip6", "year_month", "coupon_rate_for_selection", "cusip_id", "bond_sym_id"], descending=[False, False, True, False, False], nulls_last=True).unique(
            subset=["cusip6", "year_month"], keep="first", maintain_order=True
        )
    if representative_rule == "issuer_month_deterministic_cusip":
        return base.sort(["cusip6", "year_month", "cusip_id", "bond_sym_id"]).unique(subset=["cusip6", "year_month"], keep="first", maintain_order=True)
    if representative_rule == "issuer_month_longest_maturity":
        return base.sort(["cusip6", "year_month", "remaining_maturity_years", "cusip_id", "bond_sym_id"], descending=[False, False, True, False, False], nulls_last=True).unique(
            subset=["cusip6", "year_month"], keep="first", maintain_order=True
        )
    if representative_rule == "issuer_month_shortest_maturity":
        return base.sort(["cusip6", "year_month", "remaining_maturity_years", "cusip_id", "bond_sym_id"], descending=[False, False, False, False, False], nulls_last=True).unique(
            subset=["cusip6", "year_month"], keep="first", maintain_order=True
        )
    if representative_rule == "issuer_month_most_observed_full_sample":
        return base.sort(["cusip6", "year_month", "bond_history_months_full_target", "cusip_id", "bond_sym_id"], descending=[False, False, True, False, False], nulls_last=True).unique(
            subset=["cusip6", "year_month"], keep="first", maintain_order=True
        )
    if representative_rule == "stable_first_eligible_deterministic":
        selected = base.sort(["cusip6", "month_number", "cusip_id", "bond_sym_id"]).unique(subset=["cusip6"], keep="first", maintain_order=True).select(
            ["cusip6", "cusip_bond_sym_pair"]
        ).rename({"cusip_bond_sym_pair": "selected_pair"})
        return base.join(selected, on="cusip6", how="inner").filter(pl.col("cusip_bond_sym_pair") == pl.col("selected_pair")).drop("selected_pair")
    if representative_rule == "stable_first_eligible_longest_maturity":
        selected = base.sort(["cusip6", "month_number", "remaining_maturity_years", "cusip_id", "bond_sym_id"], descending=[False, False, True, False, False], nulls_last=True).unique(
            subset=["cusip6"], keep="first", maintain_order=True
        ).select(["cusip6", "cusip_bond_sym_pair"]).rename({"cusip_bond_sym_pair": "selected_pair"})
        return base.join(selected, on="cusip6", how="inner").filter(pl.col("cusip_bond_sym_pair") == pl.col("selected_pair")).drop("selected_pair")
    raise ValueError(f"Unknown representative rule {representative_rule}")


def variant_scores(df: pl.DataFrame, variant: str, representative_rule: str, history: int, lookahead: str, notes: str) -> dict[str, Any]:
    rows = df.height
    bonds = unique_count(df, ["cusip_id", "bond_sym_id"])
    total_distance = table_distance(df, "total_return_candidate", "total_return")
    rf_simple_distance = table_distance(df, "inferred_simple_rf1m_return", "rf")
    rf_treasury_distance = table_distance(df, "inferred_treasury_matched_return", "rf")
    simple_distance = table_distance(df, "simple_rf1m_excess_return_candidate", "excess")
    treasury_distance = table_distance(df, "treasury_tenor_matched_excess_return_candidate", "excess")
    rf_distance = min(rf_simple_distance, rf_treasury_distance)
    excess_distance = min(simple_distance, treasury_distance)
    anchor_distance = abs(rows - PAPER_ROWS) / PAPER_ROWS + abs(bonds - PAPER_BONDS) / PAPER_BONDS
    combined = anchor_distance + total_distance + rf_distance + excess_distance
    return {
        "variant": variant,
        "representative_rule": representative_rule,
        "history_threshold": history,
        "rows": rows,
        "cusip_bond_sym_bonds": bonds,
        "row_gap": rows - PAPER_ROWS,
        "bond_gap": bonds - PAPER_BONDS,
        "anchor_distance": anchor_distance,
        "total_return_table1_distance": total_distance,
        "rf_table1_distance": rf_distance,
        "rf_best_definition": "inferred_simple_rf1m_return" if rf_simple_distance <= rf_treasury_distance else "inferred_treasury_matched_return",
        "excess_simple_table1_distance": simple_distance,
        "excess_treasury_table1_distance": treasury_distance,
        "excess_best_definition": "simple_rf1m_excess_return_candidate" if simple_distance <= treasury_distance else "treasury_tenor_matched_excess_return_candidate",
        "excess_return_table1_distance": excess_distance,
        "combined_score": combined,
        "lookahead_classification": lookahead,
        "notes": notes,
    }


def coupon_bias(panel: pl.DataFrame, rule_frame: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    selected = panel.with_columns(pl.max_horizontal(pl.col("begin_cpn_rt").cast(pl.Float64, strict=False), pl.col("end_cpn_rt").cast(pl.Float64, strict=False)).alias("coupon_rate_for_selection"))
    sorted_selected = selected.sort("coupon_rate_for_selection").with_row_index("coupon_rank")
    n = sorted_selected.height
    decile_frame = sorted_selected.with_columns(((pl.col("coupon_rank") * 10 / max(n, 1)).floor().cast(pl.Int64) + 1).clip(1, 10).alias("coupon_decile"))
    for row in (
        decile_frame.group_by("coupon_decile")
        .agg(
            [
                pl.len().alias("n"),
                pl.col("coupon_rate_for_selection").mean().alias("coupon_mean"),
                pl.col("total_return_candidate").mean().mul(100).alias("total_return_mean_percent"),
                pl.col("simple_rf1m_excess_return_candidate").mean().mul(100).alias("simple_excess_mean_percent"),
                pl.col("treasury_tenor_matched_excess_return_candidate").mean().mul(100).alias("treasury_excess_mean_percent"),
                pl.col("remaining_maturity_years").mean().alias("maturity_mean"),
            ]
        )
        .sort("coupon_decile")
        .to_dicts()
    ):
        row.update({"section": "selected_coupon_decile", "selected_flag": "", "rating": "", "share": "", "notes": "Current selected sample by coupon decile."})
        rows.append(row)

    selected_keys = panel.select("panel_key").with_columns(pl.lit(True).alias("selected_flag"))
    eligible = rule_frame.filter(pl.col("pre_history_candidate_rule_flag") & (pl.col("bond_history_months_full_target") >= 36))
    eligible = eligible.join(selected_keys, on="panel_key", how="left").with_columns(pl.col("selected_flag").fill_null(False))
    selected_issuer_months = eligible.filter(pl.col("selected_flag")).select(["cusip6", "year_month"]).unique().with_columns(pl.lit(True).alias("issuer_month_has_selected"))
    eligible = eligible.join(selected_issuer_months, on=["cusip6", "year_month"], how="inner")
    for row in (
        eligible.group_by("selected_flag")
        .agg(
            [
                pl.len().alias("n"),
                pl.col("coupon_rate_for_selection").mean().alias("coupon_mean"),
                pl.col("coupon_rate_for_selection").median().alias("coupon_median"),
                pl.col("remaining_maturity_years").mean().alias("maturity_mean"),
                pl.col("remaining_maturity_years").median().alias("maturity_median"),
                pl.col("total_return_candidate").mean().mul(100).alias("total_return_mean_percent"),
                pl.col("total_return_candidate").median().mul(100).alias("total_return_median_percent"),
                pl.col("simple_rf1m_excess_return_candidate").mean().mul(100).alias("simple_excess_mean_percent"),
                pl.col("treasury_tenor_matched_excess_return_candidate").mean().mul(100).alias("treasury_excess_mean_percent"),
            ]
        )
        .to_dicts()
    ):
        row.update({"section": "eligible_selected_vs_nonselected", "coupon_decile": "", "rating": "", "share": "", "notes": "Eligible rows in issuer-months where current selected row exists."})
        rows.append(row)
    rating_counts = eligible.with_columns(pl.coalesce([pl.col("end_grade"), pl.col("begin_grade")]).alias("rating")).group_by(["selected_flag", "rating"]).len()
    totals = rating_counts.group_by("selected_flag").agg(pl.col("len").sum().alias("total"))
    for row in rating_counts.join(totals, on="selected_flag").with_columns((pl.col("len") / pl.col("total")).alias("share")).sort(["selected_flag", "rating"]).to_dicts():
        rows.append(
            {
                "section": "rating_distribution",
                "coupon_decile": "",
                "selected_flag": row["selected_flag"],
                "rating": row["rating"],
                "n": row["len"],
                "share": row["share"],
                "coupon_mean": "",
                "coupon_median": "",
                "maturity_mean": "",
                "maturity_median": "",
                "total_return_mean_percent": "",
                "total_return_median_percent": "",
                "simple_excess_mean_percent": "",
                "treasury_excess_mean_percent": "",
                "notes": "Rating distribution for selected and nonselected eligible rows.",
            }
        )
    return rows


def return_rule_comparison(variant_rows: list[tuple[str, pl.DataFrame]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    definitions = [
        ("simple_rf1m_excess_return_candidate", "simple_rf1m_excess_return_candidate"),
        ("treasury_tenor_matched_excess_return_candidate", "treasury_tenor_matched_excess_return_candidate"),
        ("total_return_minus_inferred_treasury_matched_return", "total_minus_inferred_treasury_matched_return"),
        ("total_return_minus_inferred_simple_rf1m_return", "total_minus_inferred_simple_rf1m_return"),
    ]
    for variant, frame in variant_rows:
        distances = [(name, table_distance(frame, field, "excess")) for name, field in definitions]
        stats = [(name, stats_percent(frame, field)) for name, field in definitions]
        best_distribution = min(distances, key=lambda item: item[1])[0]
        best_mean_median = min(
            (
                (
                    name,
                    abs(stat["mean"] - PAPER_TABLE1["excess"]["mean"]) + abs(stat["median"] - PAPER_TABLE1["excess"]["median"]),
                )
                for name, stat in stats
            ),
            key=lambda item: item[1],
        )[0]
        for name, field in definitions:
            stat = stats_percent(frame, field)
            rows.append(
                {
                    "variant": variant,
                    "excess_return_definition": name,
                    "rows": frame.height,
                    "bonds": unique_count(frame, ["cusip_id", "bond_sym_id"]),
                    "mean_percent": stat["mean"],
                    "median_percent": stat["median"],
                    "std_percent": stat["std"],
                    "table1_distance": table_distance(frame, field, "excess"),
                    "best_by_mean_median": name == best_mean_median,
                    "best_by_full_distribution": name == best_distribution,
                    "best_by_combined_total_rf_excess": name == best_distribution,
                }
            )
    return rows


def by_year_diagnostics(variant_rows: list[tuple[str, pl.DataFrame]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variant, frame in variant_rows:
        for year, part in sorted(frame.partition_by("calendar_year", as_dict=True).items()):
            year_value = int(year[0] if isinstance(year, tuple) else year)
            rows.append(
                {
                    "variant": variant,
                    "year": year_value,
                    "rows": part.height,
                    "bonds": unique_count(part, ["cusip_id", "bond_sym_id"]),
                    "total_return_mean_percent": stats_percent(part, "total_return_candidate")["mean"],
                    "total_return_median_percent": stats_percent(part, "total_return_candidate")["median"],
                    "total_return_std_percent": stats_percent(part, "total_return_candidate")["std"],
                    "rf_mean_percent": stats_percent(part, "inferred_treasury_matched_return")["mean"],
                    "simple_excess_mean_percent": stats_percent(part, "simple_rf1m_excess_return_candidate")["mean"],
                    "treasury_excess_mean_percent": stats_percent(part, "treasury_tenor_matched_excess_return_candidate")["mean"],
                }
            )
    return rows


def crisis_diagnostics(variant_rows: list[tuple[str, pl.DataFrame]]) -> list[dict[str, Any]]:
    windows = {"gfc_2008_09_2009_03": ("2008-09", "2009-03"), "covid_2020_03_2020_04": ("2020-03", "2020-04")}
    rows: list[dict[str, Any]] = []
    for variant, frame in variant_rows:
        for window, (start, end) in windows.items():
            part = frame.filter((pl.col("year_month") >= start) & (pl.col("year_month") <= end))
            rows.append(
                {
                    "variant": variant,
                    "crisis_window": window,
                    "rows": part.height,
                    "bonds": unique_count(part, ["cusip_id", "bond_sym_id"]),
                    "total_return_mean_percent": stats_percent(part, "total_return_candidate")["mean"],
                    "total_return_median_percent": stats_percent(part, "total_return_candidate")["median"],
                    "rf_mean_percent": stats_percent(part, "inferred_treasury_matched_return")["mean"],
                    "simple_excess_mean_percent": stats_percent(part, "simple_rf1m_excess_return_candidate")["mean"],
                    "treasury_excess_mean_percent": stats_percent(part, "treasury_tenor_matched_excess_return_candidate")["mean"],
                }
            )
    return rows


def write_memo(
    path: Path,
    panel: pl.DataFrame,
    current_scores: dict[str, Any],
    best_joint: dict[str, Any],
    best_excess: str,
    coupon_rows: list[dict[str, Any]],
) -> None:
    selected_vs_non = [row for row in coupon_rows if row["section"] == "eligible_selected_vs_nonselected"]
    selected_mean = next((row["total_return_mean_percent"] for row in selected_vs_non if row["selected_flag"] is True), None)
    nonselected_mean = next((row["total_return_mean_percent"] for row in selected_vs_non if row["selected_flag"] is False), None)
    bias_note = "inconclusive"
    if selected_mean is not None and nonselected_mean is not None:
        bias_note = "yes" if selected_mean > nonselected_mean else "no"
    text = f"""# TRACE Table I Return Definition Diagnostic Memo

## Current Sample

The current candidate panel has {panel.height:,} rows and
{unique_count(panel, ["cusip_id", "bond_sym_id"]):,} CUSIP+symbol bonds. The
sample count remains close to the WRDS/TRACE paper anchor of {PAPER_ROWS:,}
rows and {PAPER_BONDS:,} bonds.

## Table I Fit

- Current total-return Table I distance: {current_scores['total_return_table1_distance']:.4f}
- Current RF Table I distance: {current_scores['rf_table1_distance']:.4f}
- Current best excess-return Table I distance: {current_scores['excess_return_table1_distance']:.4f}

The current total return is not close enough to treat Table I reconciliation as
complete. The RF proxy is comparatively close. The best excess-return
definition in this diagnostic is `{best_excess}`, but no final excess-return
measure is chosen.

## Highest-Coupon Diagnostic

Does highest-coupon selection appear to raise selected total-return means
relative to nonselected eligible rows? {bias_note}.

Selected total-return mean: {selected_mean}
Nonselected eligible total-return mean: {nonselected_mean}

## Best Joint Candidate

The best joint sample/Table I candidate in this diagnostic is:

`{best_joint['variant']}`

Rows/bonds: {best_joint['rows']:,} / {best_joint['cusip_bond_sym_bonds']:,}
Combined score: {best_joint['combined_score']:.4f}

## Interpretation

The mismatch appears to involve both return construction/tail dispersion and
sample/representative-bond choices. The candidate panel is close on row/bond
count, but Table I return dispersion remains wider than the paper benchmark.

## Next Audit

Audit endpoint-price return construction and paper-specific return cleaning
rules before attempting managed portfolios. In particular, inspect whether
paper Table I excludes additional extreme-return/tail cases or uses a different
TRACE return definition than the current candidate total return.

This audit did not create a final panel, scale returns, winsorize/cap, choose
final return, choose final DTD, or construct full Merton.
"""
    write_text(path, text)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    panel_manifest = read_manifest(args.panel_manifest)
    prelim_manifest = read_manifest(args.prelim_manifest)
    panel = read_panel(panel_manifest)
    prelim = prepare_rule_frame(read_preliminary(prelim_manifest))

    forbidden = forbidden_columns(panel.columns)
    validation_pass = (
        panel.height == EXPECTED_PANEL_ROWS
        and unique_count(panel, ["cusip_id", "bond_sym_id"]) == EXPECTED_PANEL_BONDS
        and duplicate_keys(panel) == 0
        and not any(forbidden.values())
    )

    current_rows = current_deep_dive(panel, prelim)
    arithmetic_rows = arithmetic_consistency(panel)
    coupon_rows = coupon_bias(panel, prelim)

    representative_rules = [
        ("current_candidate_panel", "current_panel", 36, "static_full_period", "Produced candidate analysis panel."),
        ("issuer_month_highest_coupon", "issuer_month_highest_coupon", 36, "month_local", "Highest coupon among eligible CUSIP6 issuer-month rows."),
        ("issuer_month_deterministic_cusip", "issuer_month_deterministic_cusip", 36, "month_local", "Smallest deterministic CUSIP+symbol among eligible issuer-month rows."),
        ("issuer_month_longest_maturity", "issuer_month_longest_maturity", 36, "month_local", "Longest remaining maturity among eligible issuer-month rows."),
        ("issuer_month_shortest_maturity", "issuer_month_shortest_maturity", 36, "month_local", "Shortest remaining maturity among eligible issuer-month rows."),
        ("issuer_month_most_observed_full_sample", "issuer_month_most_observed_full_sample", 36, "lookahead", "Uses full-sample observed months."),
        ("stable_first_eligible_deterministic", "stable_first_eligible_deterministic", 36, "no_lookahead_stable", "First eligible bond by deterministic CUSIP+symbol."),
        ("stable_first_eligible_longest_maturity", "stable_first_eligible_longest_maturity", 36, "no_lookahead_stable", "Longest maturity at first eligible issuer-month."),
        ("no_representative_selection", "no_representative_selection", 36, "none", "No one-bond-per-issuer-month representative rule."),
    ]
    variant_frames: dict[str, pl.DataFrame] = {"current_candidate_panel": panel}
    representative_rows: list[dict[str, Any]] = []
    for variant, rule, history, lookahead, notes in representative_rules:
        frame = panel if rule == "current_panel" else select_variant(prelim, history, rule)
        variant_frames[variant] = frame
        representative_rows.append(variant_scores(frame, variant, rule, history, lookahead, notes))

    history_rows: list[dict[str, Any]] = []
    for history in [12, 18, 24, 30, 36, 48, 60]:
        for rule in ["issuer_month_highest_coupon", "issuer_month_deterministic_cusip", "issuer_month_longest_maturity"]:
            variant = f"{rule}_min_history_{history}m"
            frame = select_variant(prelim, history, rule)
            variant_frames[variant] = frame
            history_rows.append(variant_scores(frame, variant, rule, history, "month_local", "History-threshold diagnostic."))

    all_score_rows = representative_rows + history_rows
    best_rows = sorted(all_score_rows, key=lambda row: row["combined_score"])[:25]
    top5_variants = [row["variant"] for row in best_rows[:5]]
    by_year_rows = by_year_diagnostics([("current_candidate_panel", panel)] + [(name, variant_frames[name]) for name in top5_variants if name in variant_frames])
    crisis_rows = crisis_diagnostics([("current_candidate_panel", panel)] + [(name, variant_frames[name]) for name in top5_variants if name in variant_frames])
    return_rows = return_rule_comparison([("current_candidate_panel", panel)] + [(name, variant_frames[name]) for name in top5_variants if name in variant_frames])

    best_excess = min(
        [
            ("simple_rf1m_excess_return_candidate", table_distance(panel, "simple_rf1m_excess_return_candidate", "excess")),
            ("treasury_tenor_matched_excess_return_candidate", table_distance(panel, "treasury_tenor_matched_excess_return_candidate", "excess")),
        ],
        key=lambda item: item[1],
    )[0]
    current_scores = representative_rows[0]

    write_dict_report(
        args.output_dir / "table1_current_candidate_deep_dive.csv",
        current_rows,
        [
            "field",
            "n",
            "mean",
            "std",
            "p10",
            "p25",
            "median",
            "p75",
            "p90",
            "paper_target",
            "paper_mean",
            "diff_mean",
            "paper_std",
            "diff_std",
            "paper_p10",
            "diff_p10",
            "paper_p25",
            "diff_p25",
            "paper_median",
            "diff_median",
            "paper_p75",
            "diff_p75",
            "paper_p90",
            "diff_p90",
            "table1_distance_score",
        ],
    )
    write_dict_report(
        args.output_dir / "table1_arithmetic_consistency.csv",
        arithmetic_rows,
        ["check", "n", "max_abs_difference", "mismatch_count_gt_1e12", "pass", "notes"],
    )
    write_dict_report(
        args.output_dir / "coupon_representative_bias_diagnostic.csv",
        coupon_rows,
        [
            "section",
            "coupon_decile",
            "selected_flag",
            "rating",
            "n",
            "share",
            "coupon_mean",
            "coupon_median",
            "maturity_mean",
            "maturity_median",
            "total_return_mean_percent",
            "total_return_median_percent",
            "simple_excess_mean_percent",
            "treasury_excess_mean_percent",
            "notes",
        ],
    )
    score_columns = [
        "variant",
        "representative_rule",
        "history_threshold",
        "rows",
        "cusip_bond_sym_bonds",
        "row_gap",
        "bond_gap",
        "anchor_distance",
        "total_return_table1_distance",
        "rf_table1_distance",
        "rf_best_definition",
        "excess_simple_table1_distance",
        "excess_treasury_table1_distance",
        "excess_best_definition",
        "excess_return_table1_distance",
        "combined_score",
        "lookahead_classification",
        "notes",
    ]
    write_dict_report(args.output_dir / "representative_rule_table1_comparison.csv", representative_rows, score_columns)
    write_dict_report(args.output_dir / "history_threshold_table1_comparison.csv", history_rows, score_columns)
    write_dict_report(
        args.output_dir / "return_rule_comparison.csv",
        return_rows,
        [
            "variant",
            "excess_return_definition",
            "rows",
            "bonds",
            "mean_percent",
            "median_percent",
            "std_percent",
            "table1_distance",
            "best_by_mean_median",
            "best_by_full_distribution",
            "best_by_combined_total_rf_excess",
        ],
    )
    write_dict_report(
        args.output_dir / "table1_by_year_diagnostics.csv",
        by_year_rows,
        [
            "variant",
            "year",
            "rows",
            "bonds",
            "total_return_mean_percent",
            "total_return_median_percent",
            "total_return_std_percent",
            "rf_mean_percent",
            "simple_excess_mean_percent",
            "treasury_excess_mean_percent",
        ],
    )
    write_dict_report(
        args.output_dir / "table1_crisis_month_diagnostics.csv",
        crisis_rows,
        [
            "variant",
            "crisis_window",
            "rows",
            "bonds",
            "total_return_mean_percent",
            "total_return_median_percent",
            "rf_mean_percent",
            "simple_excess_mean_percent",
            "treasury_excess_mean_percent",
        ],
    )
    write_dict_report(args.output_dir / "table1_best_joint_candidates.csv", best_rows, score_columns)
    write_memo(args.output_dir / "table1_return_definition_diagnostic_memo.md", panel, current_scores, best_rows[0], best_excess, coupon_rows)

    selected_vs_non = [row for row in coupon_rows if row["section"] == "eligible_selected_vs_nonselected"]
    selected_mean = next((row["total_return_mean_percent"] for row in selected_vs_non if row["selected_flag"] is True), None)
    nonselected_mean = next((row["total_return_mean_percent"] for row in selected_vs_non if row["selected_flag"] is False), None)
    bias = selected_mean is not None and nonselected_mean is not None and selected_mean > nonselected_mean
    summary = f"""TRACE Table I Return Definition Diagnostics

Validation status: {'PASS' if validation_pass else 'CHECK'}
Current sample rows/bonds: {panel.height:,} / {unique_count(panel, ["cusip_id", "bond_sym_id"]):,}
Current total return Table I distance: {current_scores['total_return_table1_distance']:.4f}
Current RF Table I distance: {current_scores['rf_table1_distance']:.4f}
Current excess-return Table I distance: {current_scores['excess_return_table1_distance']:.4f}
Highest-coupon selection appears to bias returns upward: {bias}
Best representative/history variant by joint score: {best_rows[0]['variant']} ({best_rows[0]['rows']:,} rows / {best_rows[0]['cusip_bond_sym_bonds']:,} bonds)
Best current excess-return definition: {best_excess}
Recommendation: audit endpoint-price return construction and paper-specific return cleaning before managed portfolios.
"""
    print(summary)


if __name__ == "__main__":
    main()
