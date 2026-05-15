#!/usr/bin/env python3
"""Audit reconciliation to the WRDS/TRACE paper tables.

Target paper: ssrn-4069478, "Reconciling TRACE bond returns".

This is a read-only paper-table reconciliation audit. It does not create a
final panel, scale stored returns, winsorize/cap, choose a final return or DTD
measure, solve full iterative Merton, or modify production data.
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
PAPER_ID = "ssrn-4069478"
PAPER_TITLE = "Reconciling TRACE bond returns"
TARGET_PERIOD = "2003-08 through 2020-09"
PAPER_ROWS = 144_933
PAPER_BONDS = 4_380
EXPECTED_ROWS = 144_641
EXPECTED_BONDS = 4_362

PANEL_ROOT = Path("data/derived/monthly_returns/trace/candidate_analysis_panels") / f"panel={PANEL_NAME}" / f"rule={RULE_NAME}"
PANEL_MANIFEST = PANEL_ROOT / "_candidate_analysis_panel_manifest.csv"
HANDOFF_DIR = Path("data/audit/phase2/candidate_analysis_panel_handoff")
VALIDATION_DIR = Path("data/audit/phase2/candidate_analysis_panel_validation")
OUTPUT_DIR = Path("data/audit/phase2/trace_paper_reconciliation")

RETURN_FIELDS = [
    "total_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
]

PAPER_TABLE1 = {
    "TRACE r_tot": {
        "mean": 0.50,
        "std": 2.35,
        "p10": -1.31,
        "p25": -0.24,
        "median": 0.37,
        "p75": 1.22,
        "p90": 2.57,
    },
    "TRACE rf": {
        "mean": 0.37,
        "std": 1.63,
        "p10": -1.13,
        "p25": -0.27,
        "median": 0.17,
        "p75": 0.86,
        "p90": 2.05,
    },
    "TRACE excess return": {
        "mean": 0.14,
        "std": 2.41,
        "p10": -1.61,
        "p25": -0.43,
        "median": 0.13,
        "p75": 0.79,
        "p90": 2.05,
    },
}

FIELD_TO_PAPER = {
    "total_return_candidate": ("TRACE r_tot", "Primary total return candidate versus paper r_tot."),
    "inferred_simple_rf1m_return": ("TRACE rf", "Inferred as total return minus simple RF1M excess return."),
    "inferred_treasury_matched_return": ("TRACE rf", "Robustness RF proxy inferred from Treasury-matched excess return."),
    "simple_rf1m_excess_return_candidate": ("TRACE excess return", "Simple RF1M excess return candidate."),
    "treasury_tenor_matched_excess_return_candidate": ("TRACE excess return", "Treasury-matched excess return candidate robustness."),
}

PAPER_CHARACTERISTICS = [
    ("Bond age", [], "missing", "Bond age is not in candidate_analysis_panel_v1."),
    ("Coupon", ["end_cpn_rt", "begin_cpn_rt"], "exact_or_close", "Coupon rate fields are carried from TRACE attributes."),
    ("Face value", [], "missing", "Face value/amount outstanding is not in candidate_analysis_panel_v1."),
    ("Book-to-price", ["annual_book_to_market_candidate"], "proxy", "Book-to-market candidate is the closest available proxy."),
    ("Debt-to-EBITDA", ["annual_debt_to_ebitda_candidate"], "exact_or_close", "Annual debt-to-EBITDA candidate is available."),
    ("Duration", ["matched_treasury_tenor", "remaining_maturity_years"], "proxy", "Duration is not directly constructed; tenor/maturity are proxies."),
    ("Momentum 6m equity", ["daily_equity_momentum_12_2_candidate"], "proxy", "Daily 12-2 equity momentum is available, not exact 6m."),
    ("Earnings-to-price", [], "missing", "Earnings-to-price is not constructed in this panel."),
    ("Equity market cap", ["daily_market_equity_asof_candidate"], "exact_or_close", "Daily market equity as-of candidate is available."),
    ("Equity volatility", ["daily_equity_volatility_252d_candidate"], "exact_or_close", "252d daily equity volatility candidate is available."),
    ("Firm total debt", [], "not_constructed_yet", "Debt proxy inputs were used for DTD but total debt is not carried in analysis panel."),
    ("Momentum 6m", [], "missing", "Bond momentum 6m is not constructed."),
    ("Momentum 6m industry", [], "missing", "Industry bond momentum 6m is not constructed."),
    ("Momentum 6m x ratings", [], "missing", "Interaction of momentum and ratings is not constructed."),
    ("Book leverage", ["annual_leverage_candidate"], "proxy", "Annual leverage candidate is available."),
    ("Market leverage", ["annual_leverage_candidate"], "proxy", "Market leverage is not directly constructed; annual leverage is closest proxy."),
    ("Turnover volatility", [], "missing", "Bond turnover volatility is not constructed."),
    ("Spread", [], "missing", "Bond spread is not carried in candidate_analysis_panel_v1."),
    ("Operating leverage", [], "missing", "Operating leverage is not constructed."),
    ("Profitability", ["annual_profitability_candidate", "quarterly_profitability_candidate"], "exact_or_close", "Annual and quarterly profitability candidates are available."),
    ("Profitability change", [], "missing", "Profitability change is not constructed."),
    ("Rating", ["end_grade", "begin_grade"], "exact_or_close", "TRACE grade/rating fields are carried."),
    ("Distance-to-default", ["annual_naive_dtd_candidate", "quarterly_naive_dtd_candidate"], "proxy", "Naive DTD candidates are available; full Merton is not constructed."),
    ("Bond skewness", [], "missing", "Bond return skewness is not constructed."),
    ("Momentum 6m log(Spread)", [], "missing", "Spread momentum is not constructed."),
    ("Spread-to-D2D", [], "missing", "Spread-to-DTD is not constructed because spread is missing."),
    ("Bond volatility", [], "missing", "Bond volatility is not constructed."),
    ("VIX beta", ["vix_beta_252d_candidate", "twofactor_vix_beta_252d_candidate"], "exact_or_close", "VIX beta candidates are available."),
    ("Value-at-risk", [], "not_constructed_yet", "Value-at-risk is not constructed."),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit TRACE paper table reconciliation.")
    parser.add_argument("--manifest", type=Path, default=PANEL_MANIFEST)
    parser.add_argument("--panel-root", type=Path, default=PANEL_ROOT)
    parser.add_argument("--handoff-dir", type=Path, default=HANDOFF_DIR)
    parser.add_argument("--validation-dir", type=Path, default=VALIDATION_DIR)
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
    frames = [pl.read_parquet(path) for path in manifest["output_path"].to_list()]
    return pl.concat(frames, how="diagonal_relaxed").with_columns(
        [
            (
                pl.col("cusip_id").cast(pl.Utf8).fill_null("")
                + pl.lit("|")
                + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")
            ).alias("cusip_bond_sym_pair"),
            (
                pl.col("cusip_id").cast(pl.Utf8).fill_null("")
                + pl.lit("|")
                + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")
                + pl.lit("|")
                + pl.col("year_month").cast(pl.Utf8).fill_null("")
            ).alias("panel_key"),
            pl.col("year_month").cast(pl.Utf8).str.slice(0, 4).cast(pl.Int64).alias("calendar_year"),
        ]
    )


def duplicate_keys(df: pl.DataFrame) -> int:
    return (
        df.group_by(["cusip_id", "bond_sym_id", "year_month"])
        .len()
        .filter(pl.col("len") > 1)
        .select((pl.col("len") - 1).sum())
        .item()
        or 0
    )


def forbidden_columns(columns: list[str]) -> dict[str, bool]:
    lowered = [column.lower() for column in columns]
    return {
        "scaled_return": any(column == "scaled_return" or "scaled_return" in column for column in lowered),
        "final_return": any(column == "final_return" for column in lowered),
        "cap_winsor": any("winsor" in column or "capped" in column or column.startswith("cap_") or column.endswith("_cap") for column in lowered),
        "full_merton": any("merton" in column for column in lowered),
    }


def unique_count(df: pl.DataFrame, columns: list[str]) -> int:
    if any(column not in df.columns for column in columns):
        return 0
    return df.select(columns).unique().height


def quantile(series: pl.Series, q: float) -> float | None:
    clean = series.drop_nulls()
    if clean.is_empty():
        return None
    value = clean.quantile(q, "nearest")
    return float(value) if value is not None else None


def numeric_stats(df: pl.DataFrame, field: str, percent: bool = False) -> dict[str, Any]:
    if field not in df.columns:
        return {
            "n": 0,
            "missing": df.height,
            "mean": None,
            "std": None,
            "p10": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p90": None,
        }
    series = df[field].cast(pl.Float64, strict=False)
    if percent:
        series = series * 100.0
    clean = series.drop_nulls()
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
    }


def sample_reconciliation(df: pl.DataFrame) -> list[dict[str, Any]]:
    rows = [
        {
            "section": "overall",
            "year": "",
            "candidate_rows": df.height,
            "candidate_cusip_bond_sym_bonds": unique_count(df, ["cusip_id", "bond_sym_id"]),
            "candidate_cusips": df["cusip_id"].n_unique(),
            "candidate_bond_sym_id_count": df["bond_sym_id"].n_unique(),
            "candidate_cusip6_issuers": df["cusip6"].n_unique(),
            "candidate_permnos": df["permno"].n_unique(),
            "candidate_gvkeys": df["gvkey"].n_unique(),
            "paper_rows": PAPER_ROWS,
            "paper_bonds": PAPER_BONDS,
            "row_gap": df.height - PAPER_ROWS,
            "bond_gap": unique_count(df, ["cusip_id", "bond_sym_id"]) - PAPER_BONDS,
            "row_percent_gap": (df.height - PAPER_ROWS) / PAPER_ROWS,
            "bond_percent_gap": (unique_count(df, ["cusip_id", "bond_sym_id"]) - PAPER_BONDS) / PAPER_BONDS,
            "months_covered": df["year_month"].n_unique(),
            "notes": "Candidate panel versus WRDS/TRACE paper anchor.",
        }
    ]
    for year, frame in sorted(df.partition_by("calendar_year", as_dict=True).items()):
        year_value = int(year[0] if isinstance(year, tuple) else year)
        rows.append(
            {
                "section": "by_year",
                "year": year_value,
                "candidate_rows": frame.height,
                "candidate_cusip_bond_sym_bonds": unique_count(frame, ["cusip_id", "bond_sym_id"]),
                "candidate_cusips": frame["cusip_id"].n_unique(),
                "candidate_bond_sym_id_count": frame["bond_sym_id"].n_unique(),
                "candidate_cusip6_issuers": frame["cusip6"].n_unique(),
                "candidate_permnos": frame["permno"].n_unique(),
                "candidate_gvkeys": frame["gvkey"].n_unique(),
                "paper_rows": "",
                "paper_bonds": "",
                "row_gap": "",
                "bond_gap": "",
                "row_percent_gap": "",
                "bond_percent_gap": "",
                "months_covered": frame["year_month"].n_unique(),
                "notes": "By-year candidate sample count.",
            }
        )
    return rows


def add_inferred_returns(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        [
            (pl.col("total_return_candidate") - pl.col("simple_rf1m_excess_return_candidate")).alias("inferred_simple_rf1m_return"),
            (pl.col("total_return_candidate") - pl.col("treasury_tenor_matched_excess_return_candidate")).alias(
                "inferred_treasury_matched_return"
            ),
        ]
    )


def table1_reconciliation(df: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    stats_by_field = {field: numeric_stats(df, field, percent=True) for field in FIELD_TO_PAPER}
    for field, (paper_column, note) in FIELD_TO_PAPER.items():
        paper_stats = PAPER_TABLE1[paper_column]
        candidate = stats_by_field[field]
        for stat in ["mean", "std", "p10", "p25", "median", "p75", "p90"]:
            candidate_value = candidate[stat]
            paper_value = paper_stats[stat]
            diff = candidate_value - paper_value if candidate_value is not None else None
            rows.append(
                {
                    "field": field,
                    "paper_target_column": paper_column,
                    "statistic": stat,
                    "candidate_value_percent": candidate_value,
                    "paper_value_percent": paper_value,
                    "difference": diff,
                    "absolute_difference": abs(diff) if diff is not None else None,
                    "notes": note,
                }
            )
    return rows


def return_distribution(df: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for field in FIELD_TO_PAPER:
        stats = numeric_stats(df, field, percent=True)
        series = df[field].cast(pl.Float64, strict=False) * 100.0
        rows.append(
            {
                "field": field,
                "units": "percent",
                **stats,
                "n_abs_gt_10pct": int((series.abs() > 10).sum()),
                "n_abs_gt_20pct": int((series.abs() > 20).sum()),
                "n_abs_gt_50pct": int((series.abs() > 50).sum()),
                "n_abs_gt_100pct": int((series.abs() > 100).sum()),
            }
        )
    return rows


def return_by_year(df: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for year, frame in sorted(df.partition_by("calendar_year", as_dict=True).items()):
        year_value = int(year[0] if isinstance(year, tuple) else year)
        for field in FIELD_TO_PAPER:
            stats = numeric_stats(frame, field, percent=True)
            series = frame[field].cast(pl.Float64, strict=False) * 100.0
            rows.append(
                {
                    "year": year_value,
                    "field": field,
                    **stats,
                    "n_abs_gt_20pct": int((series.abs() > 20).sum()),
                    "n_abs_gt_50pct": int((series.abs() > 50).sum()),
                }
            )
    return rows


def excess_return_comparison(df: pl.DataFrame) -> list[dict[str, Any]]:
    simple = df["simple_rf1m_excess_return_candidate"].cast(pl.Float64, strict=False) * 100
    treasury = df["treasury_tenor_matched_excess_return_candidate"].cast(pl.Float64, strict=False) * 100
    diff = simple - treasury
    corr_frame = pl.DataFrame({"simple": simple, "treasury": treasury}).select(pl.corr("simple", "treasury").alias("corr"))
    correlation = corr_frame.item(0, "corr")
    return [
        {
            "comparison": "simple_rf1m_excess_minus_treasury_matched_excess",
            "n": diff.drop_nulls().len(),
            "correlation": float(correlation) if correlation is not None else None,
            "mean_difference_percent": float(diff.mean()),
            "median_difference_percent": float(diff.median()),
            "p10_difference_percent": quantile(diff, 0.10),
            "p90_difference_percent": quantile(diff, 0.90),
            "mean_absolute_difference_percent": float(diff.abs().mean()),
            "p90_absolute_difference_percent": quantile(diff.abs(), 0.90),
            "notes": "Positive values mean simple RF1M excess is higher than Treasury-matched excess.",
        }
    ]


def characteristic_inventory(df: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for characteristic, fields, classification, note in PAPER_CHARACTERISTICS:
        present_fields = [field for field in fields if field in df.columns]
        if present_fields:
            present_expr: pl.Expr | None = None
            for field in present_fields:
                expr = pl.col(field).is_not_null()
                present_expr = expr if present_expr is None else (present_expr | expr)
            nonmissing = int(df.select(present_expr.sum()).item()) if present_expr is not None else 0
        else:
            nonmissing = 0
        rows.append(
            {
                "paper_characteristic": characteristic,
                "candidate_column": ";".join(present_fields),
                "classification": classification,
                "nonmissing_count": nonmissing,
                "missing_count": df.height - nonmissing,
                "missing_share": (df.height - nonmissing) / df.height if df.height else None,
                "notes": note,
            }
        )
    return rows


def missing_characteristics(inventory: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in inventory
        if row["classification"] in {"missing", "not_constructed_yet", "proxy"}
    ]


def best_match(table_rows: list[dict[str, Any]], paper_column: str, fields: list[str]) -> tuple[str, float]:
    scores: dict[str, float] = {}
    for row in table_rows:
        if row["paper_target_column"] == paper_column and row["field"] in fields:
            scores[row["field"]] = scores.get(row["field"], 0.0) + float(row["absolute_difference"])
    best = min(scores, key=scores.get)
    return best, scores[best]


def crisis_rows(df: pl.DataFrame) -> list[dict[str, Any]]:
    windows = {
        "global_financial_crisis": ("2008-09", "2009-03"),
        "covid_crisis": ("2020-03", "2020-04"),
    }
    rows: list[dict[str, Any]] = []
    for name, (start, end) in windows.items():
        frame = df.filter((pl.col("year_month") >= start) & (pl.col("year_month") <= end))
        for field in FIELD_TO_PAPER:
            stats = numeric_stats(frame, field, percent=True)
            rows.append({"year": name, "field": field, **stats, "n_abs_gt_20pct": "", "n_abs_gt_50pct": ""})
    return rows


def write_memo(
    path: Path,
    df: pl.DataFrame,
    table_rows: list[dict[str, Any]],
    inventory: list[dict[str, Any]],
    best_excess: str,
    best_rf: str,
) -> None:
    exact_count = sum(1 for row in inventory if row["classification"] == "exact_or_close")
    proxy_count = sum(1 for row in inventory if row["classification"] == "proxy")
    missing_count = sum(1 for row in inventory if row["classification"] in {"missing", "not_constructed_yet"})
    total_return_mean = next(
        row for row in table_rows if row["field"] == "total_return_candidate" and row["statistic"] == "mean"
    )
    best_excess_mean = next(row for row in table_rows if row["field"] == best_excess and row["statistic"] == "mean")
    best_rf_mean = next(row for row in table_rows if row["field"] == best_rf and row["statistic"] == "mean")
    text = f"""# TRACE Paper Reconciliation Memo

Target paper: `{PAPER_ID}`, "{PAPER_TITLE}".

This audit targets only the WRDS/TRACE paper sample and tables. It does not
target the original ICE paper sample.

## Sample Reconciliation

- Candidate rows / CUSIP+symbol bonds: {df.height:,} / {unique_count(df, ["cusip_id", "bond_sym_id"]):,}
- Paper anchor: {PAPER_ROWS:,} rows / {PAPER_BONDS:,} bonds
- Gap: {df.height - PAPER_ROWS:,} rows / {unique_count(df, ["cusip_id", "bond_sym_id"]) - PAPER_BONDS:,} bonds

The candidate panel is very close to the TRACE paper anchor, with a row gap of
{(df.height - PAPER_ROWS) / PAPER_ROWS:.2%} and a bond gap of
{(unique_count(df, ["cusip_id", "bond_sym_id"]) - PAPER_BONDS) / PAPER_BONDS:.2%}.

## Table I Return Alignment

Candidate returns are stored as decimals and compared to the paper after
multiplying by 100 into percentage units. The total-return mean is
{total_return_mean['candidate_value_percent']:.3f}% versus the paper value of
{total_return_mean['paper_value_percent']:.3f}%.

The best matching risk-free proxy by the audited Table I statistics is
`{best_rf}`. Its mean is {best_rf_mean['candidate_value_percent']:.3f}% versus
the paper RF mean of {best_rf_mean['paper_value_percent']:.3f}%.

The best matching excess-return candidate by the audited Table I statistics is
`{best_excess}`. Its mean is {best_excess_mean['candidate_value_percent']:.3f}%
versus the paper excess-return mean of {best_excess_mean['paper_value_percent']:.3f}%.

No final return or excess-return measure is chosen here.

## Table II Characteristic Inventory

- Exact or close candidate mappings: {exact_count}
- Proxy mappings: {proxy_count}
- Missing or not constructed: {missing_count}

Several paper characteristics remain unavailable in the candidate analysis
panel, especially bond microstructure/spread-style variables and managed
portfolio ingredients such as bond skewness, bond volatility, spread, turnover
volatility, and value-at-risk.

## Next Step

Before attempting Table III or managed-portfolio results, reconcile the paper
text for the final outcome definition, decide whether Table I uses simple RF or
Treasury-matched excess returns, and decide whether missing Table II variables
must be constructed or whether the analysis will proceed with a documented
candidate subset.

This audit did not create a final panel, scale returns, winsorize/cap, choose a
final return, choose a final DTD, or construct full Merton.
"""
    write_text(path, text)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(args.manifest)
    df = add_inferred_returns(read_panel(manifest))
    forbidden = forbidden_columns(df.columns)
    validation_pass = (
        df.height == EXPECTED_ROWS
        and unique_count(df, ["cusip_id", "bond_sym_id"]) == EXPECTED_BONDS
        and duplicate_keys(df) == 0
        and not any(forbidden.values())
    )

    sample_rows = sample_reconciliation(df)
    table_rows = table1_reconciliation(df)
    distribution_rows = return_distribution(df)
    by_year_rows = return_by_year(df) + crisis_rows(df)
    excess_rows = excess_return_comparison(df)
    inventory_rows = characteristic_inventory(df)
    missing_rows = missing_characteristics(inventory_rows)
    best_excess, best_excess_score = best_match(
        table_rows,
        "TRACE excess return",
        ["simple_rf1m_excess_return_candidate", "treasury_tenor_matched_excess_return_candidate"],
    )
    best_rf, best_rf_score = best_match(
        table_rows,
        "TRACE rf",
        ["inferred_simple_rf1m_return", "inferred_treasury_matched_return"],
    )

    write_dict_report(
        args.output_dir / "trace_paper_sample_reconciliation.csv",
        sample_rows,
        [
            "section",
            "year",
            "candidate_rows",
            "candidate_cusip_bond_sym_bonds",
            "candidate_cusips",
            "candidate_bond_sym_id_count",
            "candidate_cusip6_issuers",
            "candidate_permnos",
            "candidate_gvkeys",
            "paper_rows",
            "paper_bonds",
            "row_gap",
            "bond_gap",
            "row_percent_gap",
            "bond_percent_gap",
            "months_covered",
            "notes",
        ],
    )
    write_dict_report(
        args.output_dir / "trace_paper_table1_return_reconciliation.csv",
        table_rows,
        [
            "field",
            "paper_target_column",
            "statistic",
            "candidate_value_percent",
            "paper_value_percent",
            "difference",
            "absolute_difference",
            "notes",
        ],
    )
    write_dict_report(
        args.output_dir / "trace_paper_return_distribution_candidate.csv",
        distribution_rows,
        [
            "field",
            "units",
            "n",
            "missing",
            "mean",
            "std",
            "p10",
            "p25",
            "median",
            "p75",
            "p90",
            "n_abs_gt_10pct",
            "n_abs_gt_20pct",
            "n_abs_gt_50pct",
            "n_abs_gt_100pct",
        ],
    )
    write_dict_report(
        args.output_dir / "trace_paper_return_by_year.csv",
        by_year_rows,
        ["year", "field", "n", "missing", "mean", "std", "p10", "p25", "median", "p75", "p90", "n_abs_gt_20pct", "n_abs_gt_50pct"],
    )
    write_dict_report(
        args.output_dir / "trace_paper_excess_return_comparison.csv",
        excess_rows,
        [
            "comparison",
            "n",
            "correlation",
            "mean_difference_percent",
            "median_difference_percent",
            "p10_difference_percent",
            "p90_difference_percent",
            "mean_absolute_difference_percent",
            "p90_absolute_difference_percent",
            "notes",
        ],
    )
    write_dict_report(
        args.output_dir / "trace_paper_characteristic_inventory.csv",
        inventory_rows,
        [
            "paper_characteristic",
            "candidate_column",
            "classification",
            "nonmissing_count",
            "missing_count",
            "missing_share",
            "notes",
        ],
    )
    write_dict_report(
        args.output_dir / "trace_paper_missing_characteristics.csv",
        missing_rows,
        [
            "paper_characteristic",
            "candidate_column",
            "classification",
            "nonmissing_count",
            "missing_count",
            "missing_share",
            "notes",
        ],
    )
    write_memo(args.output_dir / "trace_paper_reconciliation_memo.md", df, table_rows, inventory_rows, best_excess, best_rf)

    total_mean = next(row for row in table_rows if row["field"] == "total_return_candidate" and row["statistic"] == "mean")
    rf_mean = next(row for row in table_rows if row["field"] == best_rf and row["statistic"] == "mean")
    excess_mean = next(row for row in table_rows if row["field"] == best_excess and row["statistic"] == "mean")
    exact_count = sum(1 for row in inventory_rows if row["classification"] == "exact_or_close")
    proxy_count = sum(1 for row in inventory_rows if row["classification"] == "proxy")
    missing_count = sum(1 for row in inventory_rows if row["classification"] in {"missing", "not_constructed_yet"})
    summary = f"""TRACE Paper Reconciliation Audit Summary

Validation status: {'PASS' if validation_pass else 'CHECK'}
Rows/bonds: {df.height:,} / {unique_count(df, ["cusip_id", "bond_sym_id"]):,}
Paper gap: {df.height - PAPER_ROWS:,} rows / {unique_count(df, ["cusip_id", "bond_sym_id"]) - PAPER_BONDS:,} bonds
Table I total return mean: candidate {total_mean['candidate_value_percent']:.3f}% vs paper {total_mean['paper_value_percent']:.3f}%
Table I RF best proxy: {best_rf}, mean {rf_mean['candidate_value_percent']:.3f}% vs paper {rf_mean['paper_value_percent']:.3f}%
Table I excess best candidate: {best_excess}, mean {excess_mean['candidate_value_percent']:.3f}% vs paper {excess_mean['paper_value_percent']:.3f}%
Characteristic inventory: exact/close={exact_count}, proxy={proxy_count}, missing/not constructed={missing_count}
Recommendation: reconcile exact paper definitions for RF/excess returns and missing Table II characteristics before any final panel or Table III replication.
"""
    print(summary)


if __name__ == "__main__":
    main()
