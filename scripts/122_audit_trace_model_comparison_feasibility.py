#!/usr/bin/env python3
"""Audit feasibility for TRACE model-comparison diagnostics.

This lean audit reads existing v1/v2 candidate panels and audit outputs, then
writes feasibility reports only. It does not estimate final models, create
production managed portfolios, create final panels, scale, cap, winsorize, drop
rows, choose final outcomes/factors/DTD/directions, promote v2, or modify source
files.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import polars as pl


OUTPUT_DIR = Path("data/audit/phase2/trace_model_comparison_feasibility")

V1_PANEL = "candidate_analysis_panel_v1"
V1_RULE = "paper_like_static36_high_coupon_v1"
V2_PANEL = "candidate_analysis_panel_v2_diagnostic"
V2_RULE = "paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic"
PANELS = [V1_PANEL, V2_PANEL]

EXPECTED_ROWS = {V1_PANEL: 144_641, V2_PANEL: 143_881}
EXPECTED_MONTHS = 206

OUTCOME_FIELDS = [
    "treasury_tenor_matched_excess_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "total_return_candidate",
]
IPCA_CHARACTERISTICS = [
    "begin_cpn_rt",
    "end_cpn_rt",
    "remaining_maturity_years",
    "daily_market_equity_asof_candidate",
    "daily_equity_volatility_252d_candidate",
    "daily_equity_momentum_12_2_candidate",
    "market_beta_252d_candidate",
    "vix_beta_252d_candidate",
    "twofactor_vix_beta_252d_candidate",
    "idiosyncratic_volatility_252d_candidate",
    "annual_book_to_market_candidate",
    "annual_leverage_candidate",
    "annual_debt_to_ebitda_candidate",
    "annual_profitability_candidate",
    "quarterly_leverage_candidate",
    "quarterly_profitability_candidate",
    "annual_naive_dtd_candidate",
    "quarterly_naive_dtd_candidate",
]

CRSP_MARKET_INPUTS = [
    Path("data/derived/monthly_returns/inputs/crsp_index/crsp_monthly_market_index_validated.parquet"),
    Path("data/derived/monthly_returns/inputs/crsp_index/crsp_daily_market_index_validated.parquet"),
    Path("data/inputs/crsp_index/crsp_monthly_stock_market_indexes_2001_2020.csv"),
    Path("data/inputs/crsp_index/crsp_daily_stock_market_indexes_2001_2020.csv"),
]
FF_PATTERNS = ["F-F", "Fama", "French", "smb", "hml", "rmw", "cma", "mktrf", "mkt_rf"]
BBW_PATTERNS = ["bbw", "bai", "bali", "wen", "bond_factor", "bond factors"]


def panel_rule(panel_name: str) -> str:
    if panel_name == V1_PANEL:
        return V1_RULE
    if panel_name == V2_PANEL:
        return V2_RULE
    raise ValueError(panel_name)


def panel_file(panel_name: str, year: int, month: int) -> Path:
    rule = panel_rule(panel_name)
    return Path(
        "data/derived/monthly_returns/trace/candidate_analysis_panels/"
        f"panel={panel_name}/rule={rule}/year={year}/month={month:02d}/"
        f"{panel_name}_{year}_{month:02d}_{rule}.parquet"
    )


def month_sequence() -> list[tuple[int, int]]:
    months: list[tuple[int, int]] = []
    year, month = 2003, 8
    while (year, month) <= (2020, 9):
        months.append((year, month))
        month += 1
        if month == 13:
            year += 1
            month = 1
    return months


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})
    print(f"Wrote {path}")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"Wrote {path}")


def load_panel(panel_name: str) -> pl.DataFrame:
    frames = [pl.read_parquet(panel_file(panel_name, year, month)) for year, month in month_sequence()]
    frame = pl.concat(frames, how="vertical_relaxed")
    expected = EXPECTED_ROWS[panel_name]
    if frame.height != expected:
        raise RuntimeError(f"{panel_name} rows {frame.height} != {expected}")
    return frame


def unique_count(frame: pl.DataFrame, columns: list[str]) -> int:
    if any(column not in frame.columns for column in columns):
        return 0
    return frame.select(columns).unique().height


def duplicate_key_count(frame: pl.DataFrame) -> int:
    return int(
        frame.group_by(["cusip_id", "bond_sym_id", "year_month"])
        .len()
        .filter(pl.col("len") > 1)
        .select((pl.col("len") - 1).sum())
        .item()
        or 0
    )


def available(frame: pl.DataFrame, fields: list[str]) -> list[str]:
    return [field for field in fields if field in frame.columns]


def missing(frame: pl.DataFrame, fields: list[str]) -> list[str]:
    return [field for field in fields if field not in frame.columns]


def nonmissing(frame: pl.DataFrame, field: str) -> int:
    if field not in frame.columns:
        return 0
    return int(frame.select(pl.col(field).is_not_null().sum()).item() or 0)


def month_coverage(frame: pl.DataFrame) -> int:
    return frame["year_month"].n_unique()


def find_matching_files(patterns: list[str]) -> list[str]:
    roots = [Path("data"), Path("references")]
    matches: list[str] = []
    lowered_patterns = [pattern.lower() for pattern in patterns]
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            text = str(path).lower()
            if any(pattern in text for pattern in lowered_patterns):
                matches.append(str(path))
    return sorted(set(matches))


def test_asset_rows(panels: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sweep_file = Path("data/audit/phase2/trace_managed_portfolio_model_sweep/managed_portfolio_model_sweep_all_results.csv")
    paper_tables = Path("data/audit/phase2/trace_managed_portfolio_model_sweep/paper_style_tables")
    for panel_name, frame in panels.items():
        base = {
            "panel_name": panel_name,
            "rows": frame.height,
            "months": month_coverage(frame),
            "bonds": unique_count(frame, ["cusip_id", "bond_sym_id"]),
        }
        rows.append(
            {
                **base,
                "test_asset_set": "individual_bonds",
                "feasible": "yes",
                "required_fields": "bond identifiers; year_month; candidate return outcomes",
                "available_fields": "; ".join(["cusip_id", "bond_sym_id", "year_month", *available(frame, OUTCOME_FIELDS)]),
                "missing_fields": "; ".join(missing(frame, ["cusip_id", "bond_sym_id", "year_month", *OUTCOME_FIELDS])),
                "coverage": f"{frame.height} rows / {month_coverage(frame)} months",
                "notes": "Ready for diagnostic model-comparison baselines; unbalanced panel handling remains a design choice.",
            }
        )
        rows.append(
            {
                **base,
                "test_asset_set": "characteristic_managed_portfolios",
                "feasible": "yes_audit_only",
                "required_fields": "existing audit portfolio-sort diagnostics or approved portfolio construction",
                "available_fields": str(sweep_file) if sweep_file.exists() else "",
                "missing_fields": "" if sweep_file.exists() and paper_tables.exists() else "approved production-style portfolio return table",
                "coverage": "206 months in approved audit sweep",
                "notes": "Audit outputs exist; production-style test-asset returns are not final and should remain audit-only until approved.",
            }
        )
        size_maturity_required = ["daily_market_equity_asof_candidate", "remaining_maturity_years", *OUTCOME_FIELDS]
        rows.append(
            {
                **base,
                "test_asset_set": "size_maturity_portfolios",
                "feasible": "yes_audit_design_needed" if not missing(frame, size_maturity_required) else "no",
                "required_fields": "; ".join(size_maturity_required),
                "available_fields": "; ".join(available(frame, size_maturity_required)),
                "missing_fields": "; ".join(missing(frame, size_maturity_required)),
                "coverage": f"market equity nonmissing={nonmissing(frame, 'daily_market_equity_asof_candidate')}; maturity nonmissing={nonmissing(frame, 'remaining_maturity_years')}",
                "notes": "Feasible as audit-only sorts; exact paper breakpoints and direction need human approval.",
            }
        )
        industry_fields = [field for field in frame.columns if "sic" in field.lower() or "naics" in field.lower() or "industry" in field.lower()]
        rows.append(
            {
                **base,
                "test_asset_set": "industry_portfolios",
                "feasible": "no_current_panel",
                "required_fields": "SIC/NAICS/FF industry or equivalent industry classifier; year_month; returns",
                "available_fields": "; ".join(industry_fields),
                "missing_fields": "industry classification field in v1/v2 panels",
                "coverage": "not available in current candidate panels",
                "notes": "Could be added later through gvkey/permno linkage, but not from current v1/v2 files alone.",
            }
        )
    return rows


def factor_inventory() -> list[dict[str, Any]]:
    crsp_present = [str(path) for path in CRSP_MARKET_INPUTS if path.exists()]
    ff_files = find_matching_files(FF_PATTERNS)
    bbw_files = find_matching_files(BBW_PATTERNS)
    return [
        {
            "model": "MKT",
            "required_factor_inputs": "market return factor; risk-free/excess-return convention",
            "local_inputs_found": "; ".join(crsp_present),
            "can_estimate_now": "yes_diagnostic",
            "missing_or_gap": "exact paper MKT definition still requires confirmation; CRSP market index is local",
            "recommended_first_step": "Estimate audit-only one-factor MKT baseline on v1/v2 individual bonds and managed portfolios using documented market-index convention.",
        },
        {
            "model": "FF",
            "required_factor_inputs": "Fama-French factor returns such as MKT, SMB, HML and possibly extended factors",
            "local_inputs_found": "; ".join(ff_files),
            "can_estimate_now": "no" if not ff_files else "partial",
            "missing_or_gap": "No obvious local Fama-French factor-return file found." if not ff_files else "Need map exact paper FF specification.",
            "recommended_first_step": "Source/validate paper-specific FF factor file before estimating FF comparison.",
        },
        {
            "model": "BBW",
            "required_factor_inputs": "BBW corporate-bond factor returns as defined in paper/reference model",
            "local_inputs_found": "; ".join(bbw_files),
            "can_estimate_now": "no" if not bbw_files else "partial",
            "missing_or_gap": "No obvious local BBW factor-return file found." if not bbw_files else "Need map exact BBW factor definitions.",
            "recommended_first_step": "Identify and validate BBW factor inputs or document omission before model-comparison replication.",
        },
        {
            "model": "IPCA",
            "required_factor_inputs": "return panel plus lagged/dated characteristic matrix; K=1..5 model implementation",
            "local_inputs_found": "v1/v2 characteristic panels; managed-portfolio sweep outputs",
            "can_estimate_now": "yes_audit_implementation_needed",
            "missing_or_gap": "No final IPCA implementation or final characteristic scaling choices; final outcome unset.",
            "recommended_first_step": "Build audit-only IPCA K=1..5 preflight on characteristic-managed portfolios before individual bonds.",
        },
    ]


def metric_rows() -> list[dict[str, Any]]:
    test_assets = ["individual_bonds", "characteristic_managed_portfolios", "size_maturity_portfolios", "industry_portfolios"]
    models = ["MKT", "FF", "BBW", "IPCA"]
    metrics = [
        ("total_R2", "requires fitted values and realized returns", "yes_when_model_estimated"),
        ("time_series_R2", "requires asset-level time-series fits", "yes_when_model_estimated"),
        ("cross_sectional_R2", "requires average fitted values and average returns", "yes_when_model_estimated"),
        ("relative_pricing_error", "requires pricing-error definition and model residuals", "yes_when_model_estimated"),
        ("average_fitted_vs_average_return_scatter", "requires fitted values and average returns by test asset", "yes_when_model_estimated"),
        ("investment_strategy_sharpe_ratios", "requires strategy definition and monthly model-implied portfolio returns", "design_needed"),
    ]
    rows = []
    for model in models:
        for asset in test_assets:
            for metric, req, feasible in metrics:
                if asset == "industry_portfolios":
                    feasible_value = "blocked_until_industry_assets_exist"
                elif model in {"FF", "BBW"}:
                    feasible_value = "blocked_until_factor_inputs_exist"
                elif model == "IPCA" and asset == "individual_bonds":
                    feasible_value = "feasible_but_heavier_after_portfolio_ipca"
                else:
                    feasible_value = feasible
                rows.append(
                    {
                        "model": model,
                        "test_asset_set": asset,
                        "metric": metric,
                        "feasible": feasible_value,
                        "requirements": req,
                        "notes": "Do not compute final model results yet; final outcome/sort/DTD choices remain unset.",
                    }
                )
    return rows


def ipca_rows(panels: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    rows = []
    for panel_name, frame in panels.items():
        chars = available(frame, IPCA_CHARACTERISTICS)
        sample = frame.filter((pl.col("year_month") >= "2004-07") & (pl.col("year_month") <= "2019-12"))
        rows.append(
            {
                "panel_name": panel_name,
                "ipca_object": "characteristic_matrix",
                "feasible": "yes",
                "details": f"{len(chars)} candidate fields available",
                "rows": frame.height,
                "months": month_coverage(frame),
                "available_fields": "; ".join(chars),
                "missing_fields": "; ".join(missing(frame, IPCA_CHARACTERISTICS)),
                "notes": "Characteristics are unscaled/unwinsorized candidate fields; final transformations unset.",
            }
        )
        rows.append(
            {
                "panel_name": panel_name,
                "ipca_object": "K_1_to_5",
                "feasible": "yes_audit",
                "details": "K=1..5 feasible once audit-only IPCA implementation is added",
                "rows": frame.height,
                "months": month_coverage(frame),
                "available_fields": "candidate returns; candidate characteristics",
                "missing_fields": "implemented IPCA estimator and approved transforms",
                "notes": "No final K chosen.",
            }
        )
        rows.append(
            {
                "panel_name": panel_name,
                "ipca_object": "july_2004_to_december_2019_sample",
                "feasible": "yes",
                "details": f"{sample.height} rows / {sample['year_month'].n_unique()} months",
                "rows": sample.height,
                "months": sample["year_month"].n_unique(),
                "available_fields": "period covered by current panels",
                "missing_fields": "",
                "notes": "This is a constructible subsample; do not treat as final filter yet.",
            }
        )
        rows.append(
            {
                "panel_name": panel_name,
                "ipca_object": "managed_portfolio_test_assets",
                "feasible": "yes_audit",
                "details": "managed-portfolio sweep/paper-style tables exist under audit",
                "rows": frame.height,
                "months": month_coverage(frame),
                "available_fields": "audit-only portfolio diagnostics",
                "missing_fields": "approved production-style test-asset return matrix",
                "notes": "Recommended first IPCA test-asset route.",
            }
        )
        rows.append(
            {
                "panel_name": panel_name,
                "ipca_object": "individual_bond_test_assets",
                "feasible": "yes_but_heavier",
                "details": f"{unique_count(frame, ['cusip_id', 'bond_sym_id'])} bonds",
                "rows": frame.height,
                "months": month_coverage(frame),
                "available_fields": "bond-month returns and characteristics",
                "missing_fields": "unbalanced-panel IPCA implementation decisions",
                "notes": "Feasible after portfolio-level IPCA preflight.",
            }
        )
    return rows


def next_steps_text() -> str:
    return """# TRACE Model-Comparison Feasibility Next Steps

This is a feasibility audit only. It did not estimate MKT, FF, BBW, or IPCA
models; did not create production managed-portfolio returns; and did not choose
final outcomes, factors, DTD variants, sort directions, scaling, caps, or
winsorization.

## Feasibility Read

- Individual bond test assets are feasible for v1 and v2.
- Characteristic-managed portfolio diagnostics are available under audit, but a
  production-style test-asset matrix has not been approved.
- Size/maturity portfolios are feasible from current fields, subject to
  breakpoint design.
- Industry portfolios are not feasible from the current v1/v2 panels because no
  industry classifier is present.
- A diagnostic MKT baseline is ready using local CRSP market-index inputs,
  subject to paper-definition confirmation.
- FF and BBW need external or separately validated factor inputs.
- IPCA is feasible as an audit implementation, especially first on managed
  portfolios; individual-bond IPCA is feasible but heavier.

## Recommended Staged Path

Stage 1: implement an audit-only MKT baseline on v1/v2 individual bonds and
managed portfolios. Use the Treasury-matched excess outcome as the leading
diagnostic only, and keep simple RF excess and total return as robustness.

Stage 2: implement audit-only IPCA K=1..5 on characteristic-managed portfolios,
including the July 2004 to December 2019 subsample as a diagnostic sample.

Stage 3: add FF and BBW only after factor inputs are sourced, validated, and
mapped to the paper's definitions.

Stage 4: compare v1 primary and v2 robustness side by side. Do not promote v2
without separate approval.

Recommended next script: `scripts/123_audit_trace_mkt_baseline_preflight.py`,
an audit-only MKT baseline preflight that builds no production outputs and
estimates no final model table.
"""


def main() -> None:
    panels = {panel_name: load_panel(panel_name) for panel_name in PANELS}
    test_assets = test_asset_rows(panels)
    factors = factor_inventory()
    metrics = metric_rows()
    ipca = ipca_rows(panels)

    write_csv(
        OUTPUT_DIR / "model_comparison_test_asset_feasibility.csv",
        test_assets,
        [
            "panel_name",
            "test_asset_set",
            "feasible",
            "required_fields",
            "available_fields",
            "missing_fields",
            "rows",
            "months",
            "bonds",
            "coverage",
            "notes",
        ],
    )
    write_csv(
        OUTPUT_DIR / "model_comparison_factor_input_inventory.csv",
        factors,
        [
            "model",
            "required_factor_inputs",
            "local_inputs_found",
            "can_estimate_now",
            "missing_or_gap",
            "recommended_first_step",
        ],
    )
    write_csv(
        OUTPUT_DIR / "model_comparison_metric_feasibility.csv",
        metrics,
        ["model", "test_asset_set", "metric", "feasible", "requirements", "notes"],
    )
    write_csv(
        OUTPUT_DIR / "ipca_feasibility_summary.csv",
        ipca,
        [
            "panel_name",
            "ipca_object",
            "feasible",
            "details",
            "rows",
            "months",
            "available_fields",
            "missing_fields",
            "notes",
        ],
    )
    write_text(OUTPUT_DIR / "model_comparison_next_steps.md", next_steps_text())

    feasible_assets = sorted({row["test_asset_set"] for row in test_assets if str(row["feasible"]).startswith("yes")})
    feasible_models = [row["model"] for row in factors if str(row["can_estimate_now"]).startswith("yes")]
    missing_models = [row["model"] for row in factors if row["can_estimate_now"] == "no"]
    print("TRACE model-comparison feasibility audit complete")
    print(f"feasible_test_assets={','.join(feasible_assets)}")
    print(f"feasible_models_now={','.join(feasible_models)}")
    print(f"missing_model_inputs={','.join(missing_models)}")
    print("mkt_baseline_ready=yes_diagnostic")
    print("ipca_ready=yes_audit_implementation_needed")
    print("ff_bbw_need_external_factors=yes")
    print("recommended_next_script=scripts/123_audit_trace_mkt_baseline_preflight.py")


if __name__ == "__main__":
    main()
