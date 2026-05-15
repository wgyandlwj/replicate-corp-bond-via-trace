#!/usr/bin/env python3
"""Audit-only TRACE MKT baseline preflight.

This script estimates simple diagnostic one-factor regressions for current
candidate panels and audit-only managed-portfolio diagnostics. It does not write
production model outputs, create a final panel, scale, cap, winsorize, drop
rows, choose final outcomes/factors/models/DTD, promote v2, or modify source
files.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import polars as pl


OUTPUT_DIR = Path("data/audit/phase2/trace_mkt_baseline_preflight")

V1_PANEL = "candidate_analysis_panel_v1"
V1_RULE = "paper_like_static36_high_coupon_v1"
V2_PANEL = "candidate_analysis_panel_v2_diagnostic"
V2_RULE = "paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic"
PANELS = [V1_PANEL, V2_PANEL]
EXPECTED_ROWS = {V1_PANEL: 144_641, V2_PANEL: 143_881}

OUTCOMES = [
    "treasury_tenor_matched_excess_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "total_return_candidate",
]
MANAGED_RETURN_COLUMNS = {
    "treasury_tenor_matched_excess_return_candidate": [
        ("q5_minus_q1", "q5_minus_q1_treasury_excess"),
        ("q1_minus_q5", "q1_minus_q5_treasury_excess"),
    ],
    "total_return_candidate": [
        ("q5_minus_q1", "q5_minus_q1_total_return"),
        ("q1_minus_q5", "q1_minus_q5_total_return"),
    ],
    "simple_rf1m_excess_return_candidate": [
        ("q5_minus_q1", "q5_minus_q1_simple_rf1m_excess"),
        ("q1_minus_q5", "q1_minus_q5_simple_rf1m_excess"),
    ],
}

MONTHLY_MARKET = Path("data/derived/monthly_returns/inputs/crsp_index/crsp_monthly_market_index_validated.parquet")
DAILY_MARKET = Path("data/derived/monthly_returns/inputs/crsp_index/crsp_daily_market_index_validated.parquet")
RF_INPUT = Path("data/derived/monthly_returns/inputs/crsp_treasury/monthly_crsp_risk_free_returns_validated.csv")
TREASURY_INPUT = Path(
    "data/derived/monthly_returns/inputs/crsp_treasury/monthly_crsp_fixed_term_treasury_returns_validated.csv"
)
LONG_SHORT = Path(
    "data/audit/phase2/trace_managed_portfolio_diagnostic_run/managed_portfolio_diagnostic_long_short_by_month.csv"
)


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
            writer.writerow({column: csv_value(row.get(column, "")) for column in columns})
    print(f"Wrote {path}")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"Wrote {path}")


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value


def as_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(result) else result


def median(values: list[Any]) -> float | None:
    clean = sorted(value for value in (as_float(item) for item in values) if value is not None)
    return clean[len(clean) // 2] if clean else None


def percentile(values: list[Any], q: float) -> float | None:
    clean = sorted(value for value in (as_float(item) for item in values) if value is not None)
    if not clean:
        return None
    idx = min(len(clean) - 1, max(0, int(math.floor(q * (len(clean) - 1)))))
    return clean[idx]


def load_panel(panel_name: str) -> pl.DataFrame:
    frames = [pl.read_parquet(panel_file(panel_name, year, month)) for year, month in month_sequence()]
    frame = pl.concat(frames, how="vertical_relaxed")
    if frame.height != EXPECTED_ROWS[panel_name]:
        raise RuntimeError(f"{panel_name} rows {frame.height} != {EXPECTED_ROWS[panel_name]}")
    return frame


def ols(x_values: list[Any], y_values: list[Any]) -> dict[str, Any]:
    pairs = [
        (x, y)
        for x, y in zip((as_float(x) for x in x_values), (as_float(y) for y in y_values))
        if x is not None and y is not None
    ]
    n = len(pairs)
    if n < 3:
        return {
            "n_obs": n,
            "alpha": None,
            "beta": None,
            "r2": None,
            "residual_std": None,
            "alpha_tstat": None,
            "beta_tstat": None,
        }
    xs = [pair[0] for pair in pairs]
    ys = [pair[1] for pair in pairs]
    xbar = sum(xs) / n
    ybar = sum(ys) / n
    sxx = sum((x - xbar) ** 2 for x in xs)
    syy = sum((y - ybar) ** 2 for y in ys)
    if sxx == 0:
        return {
            "n_obs": n,
            "alpha": None,
            "beta": None,
            "r2": None,
            "residual_std": None,
            "alpha_tstat": None,
            "beta_tstat": None,
        }
    sxy = sum((x - xbar) * (y - ybar) for x, y in pairs)
    beta = sxy / sxx
    alpha = ybar - beta * xbar
    residuals = [y - alpha - beta * x for x, y in pairs]
    sse = sum(resid**2 for resid in residuals)
    r2 = 1 - sse / syy if syy != 0 else None
    sigma2 = sse / (n - 2)
    residual_std = math.sqrt(sigma2)
    se_beta = math.sqrt(sigma2 / sxx)
    se_alpha = math.sqrt(sigma2 * (1 / n + xbar**2 / sxx))
    return {
        "n_obs": n,
        "alpha": alpha,
        "beta": beta,
        "r2": r2,
        "residual_std": residual_std,
        "alpha_tstat": alpha / se_alpha if se_alpha else None,
        "beta_tstat": beta / se_beta if se_beta else None,
    }


def create_factor_data(panels: dict[str, pl.DataFrame]) -> tuple[list[dict[str, Any]], pl.DataFrame]:
    rows: list[dict[str, Any]] = []
    factor_frames: list[pl.DataFrame] = []

    v1 = panels[V1_PANEL]
    rf_proxy = (
        v1.with_columns(
            (
                pl.col("total_return_candidate").cast(pl.Float64, strict=False)
                - pl.col("simple_rf1m_excess_return_candidate").cast(pl.Float64, strict=False)
            ).alias("inferred_simple_rf_proxy")
        )
        .group_by("year_month")
        .agg(pl.col("inferred_simple_rf_proxy").mean().alias("rf_proxy"))
    )
    if MONTHLY_MARKET.exists():
        market = pl.read_parquet(MONTHLY_MARKET).select(
            pl.col("year_month"),
            pl.col("vwretd_monthly").cast(pl.Float64, strict=False).alias("vwretd_monthly"),
        )
        crsp = (
            market.join(rf_proxy, on="year_month", how="inner")
            .with_columns((pl.col("vwretd_monthly") - pl.col("rf_proxy")).alias("factor_return"))
            .select("year_month", "factor_return")
            .with_columns(pl.lit("crsp_equity_market_excess").alias("factor_name"))
        )
        factor_frames.append(crsp)
        rows.append(
            {
                "factor_name": "crsp_equity_market_excess",
                "available": True,
                "source": str(MONTHLY_MARKET),
                "rf_proxy": "candidate v1 monthly mean(total_return_candidate - simple_rf1m_excess_return_candidate)",
                "n_months": crsp.height,
                "mean": float(crsp["factor_return"].mean()),
                "std": float(crsp["factor_return"].std()),
                "notes": "Diagnostic only; not selected as final paper MKT factor.",
            }
        )
    else:
        rows.append(
            {
                "factor_name": "crsp_equity_market_excess",
                "available": False,
                "source": str(MONTHLY_MARKET),
                "rf_proxy": "",
                "n_months": 0,
                "mean": "",
                "std": "",
                "notes": "CRSP monthly market input unavailable.",
            }
        )

    for panel_name, frame in panels.items():
        factor_name = (
            "trace_equal_weight_bond_market_excess_v1"
            if panel_name == V1_PANEL
            else "trace_equal_weight_bond_market_excess_v2"
        )
        factor = (
            frame.group_by("year_month")
            .agg(pl.col("treasury_tenor_matched_excess_return_candidate").cast(pl.Float64, strict=False).mean().alias("factor_return"))
            .with_columns(pl.lit(factor_name).alias("factor_name"))
            .select("year_month", "factor_return", "factor_name")
        )
        factor_frames.append(factor)
        rows.append(
            {
                "factor_name": factor_name,
                "available": True,
                "source": f"equal-weighted monthly mean from {panel_name}",
                "rf_proxy": "not needed; uses Treasury-matched excess candidate",
                "n_months": factor.height,
                "mean": float(factor["factor_return"].mean()),
                "std": float(factor["factor_return"].std()),
                "notes": "Diagnostic TRACE bond-market factor; not final.",
            }
        )

    rows.append(
        {
            "factor_name": "trace_value_weight_proxy_bond_market_excess_v1",
            "available": False,
            "source": "",
            "rf_proxy": "",
            "n_months": 0,
            "mean": "",
            "std": "",
            "notes": "Skipped: no safe bond-value weight exists in v1; equity market cap is not treated as a bond value weight.",
        }
    )

    factor_df = pl.concat(factor_frames, how="vertical_relaxed").select("factor_name", "year_month", "factor_return")
    return rows, factor_df


def individual_panel_diagnostics(panels: dict[str, pl.DataFrame], factors: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for panel_name, frame in panels.items():
        base = frame.select("year_month", *OUTCOMES)
        for factor_name, factor in factors.partition_by("factor_name", as_dict=True).items():
            fname = factor_name[0] if isinstance(factor_name, tuple) else factor_name
            joined = base.join(factor.select("year_month", "factor_return"), on="year_month", how="inner")
            for outcome in OUTCOMES:
                reg = ols(joined["factor_return"].to_list(), joined[outcome].to_list())
                rows.append(
                    {
                        "panel_name": panel_name,
                        "outcome": outcome,
                        "factor_name": fname,
                        **reg,
                        "standard_error_type": "simple_ols_diagnostic",
                        "notes": "Pooled bond-month diagnostic regression; no final model choice.",
                    }
                )
    return rows


def bond_timeseries_r2(panels: dict[str, pl.DataFrame], factors: pl.DataFrame, min_months: int = 24) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for panel_name, frame in panels.items():
        base = frame.select("cusip_id", "bond_sym_id", "year_month", *OUTCOMES)
        total_bonds = base.select("cusip_id", "bond_sym_id").unique().height
        for factor_name, factor in factors.partition_by("factor_name", as_dict=True).items():
            fname = factor_name[0] if isinstance(factor_name, tuple) else factor_name
            joined = base.join(factor.select("year_month", "factor_return"), on="year_month", how="inner")
            groups = joined.partition_by(["cusip_id", "bond_sym_id"], as_dict=True)
            for outcome in OUTCOMES:
                r2s: list[float] = []
                nobs: list[int] = []
                for _, group in groups.items():
                    if group.height < min_months:
                        continue
                    reg = ols(group["factor_return"].to_list(), group[outcome].to_list())
                    if reg["r2"] is not None:
                        r2s.append(reg["r2"])
                        nobs.append(reg["n_obs"])
                rows.append(
                    {
                        "panel_name": panel_name,
                        "outcome": outcome,
                        "factor_name": fname,
                        "min_months_required": min_months,
                        "n_bonds_total": total_bonds,
                        "n_bonds_estimated": len(r2s),
                        "coverage_share": len(r2s) / total_bonds if total_bonds else None,
                        "median_time_series_r2": median(r2s),
                        "p10_time_series_r2": percentile(r2s, 0.10),
                        "p90_time_series_r2": percentile(r2s, 0.90),
                        "median_months_per_bond": median(nobs),
                        "notes": "Per-bond diagnostic time-series R2; no final model choice.",
                    }
                )
    return rows


def managed_portfolio_regressions(factors: pl.DataFrame) -> list[dict[str, Any]]:
    long_short = pl.read_csv(LONG_SHORT, infer_schema_length=10_000).filter(pl.col("feasible_flag") == True)
    rows: list[dict[str, Any]] = []
    for factor_name, factor in factors.partition_by("factor_name", as_dict=True).items():
        fname = factor_name[0] if isinstance(factor_name, tuple) else factor_name
        joined = long_short.join(factor.select("year_month", "factor_return"), on="year_month", how="inner")
        for outcome, directions in MANAGED_RETURN_COLUMNS.items():
            for direction, column in directions:
                grouped = joined.partition_by(["panel_name", "characteristic_name", "candidate_field"], as_dict=True)
                for key, group in grouped.items():
                    panel_name, characteristic, field = key
                    reg = ols(group["factor_return"].to_list(), group[column].to_list())
                    rows.append(
                        {
                            "panel_name": panel_name,
                            "characteristic_name": characteristic,
                            "candidate_field": field,
                            "outcome": outcome,
                            "direction": direction,
                            "factor_name": fname,
                            **reg,
                            "standard_error_type": "simple_ols_diagnostic",
                            "notes": "Audit-only managed-portfolio long-short regression; no final direction/outcome/model choice.",
                        }
                    )
    return rows


def assign_tercile(frame: pl.DataFrame, field: str, bucket_name: str) -> pl.DataFrame:
    work = frame.sort([field, "cusip_id", "bond_sym_id", "year_month"]).with_row_index("_rank")
    n = work.height
    return work.with_columns(((pl.col("_rank") * 3 / pl.lit(n)).floor().cast(pl.Int64) + 1).clip(1, 3).alias(bucket_name)).drop("_rank")


def size_maturity_preflight(panels: dict[str, pl.DataFrame], factors: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for panel_name, frame in panels.items():
        monthly_portfolio_rows: list[dict[str, Any]] = []
        for key, month_frame in frame.partition_by("year_month", as_dict=True).items():
            year_month = key[0] if isinstance(key, tuple) else key
            work = month_frame.select(
                "year_month",
                "cusip_id",
                "bond_sym_id",
                "daily_market_equity_asof_candidate",
                "remaining_maturity_years",
                *OUTCOMES,
            ).filter(
                pl.col("daily_market_equity_asof_candidate").is_not_null()
                & pl.col("remaining_maturity_years").is_not_null()
                & pl.all_horizontal([pl.col(outcome).is_not_null() for outcome in OUTCOMES])
            )
            if work.height < 9:
                continue
            work = assign_tercile(work, "daily_market_equity_asof_candidate", "size_bucket")
            bucketed = []
            for _, size_group in work.partition_by("size_bucket", as_dict=True).items():
                bucketed.append(assign_tercile(size_group, "remaining_maturity_years", "maturity_bucket"))
            work = pl.concat(bucketed, how="vertical_relaxed")
            means = work.group_by("size_bucket", "maturity_bucket").agg(
                *[pl.col(outcome).mean().alias(outcome) for outcome in OUTCOMES],
                pl.len().alias("n_rows"),
            )
            for row in means.to_dicts():
                monthly_portfolio_rows.append({"panel_name": panel_name, "year_month": year_month, **row})
        if not monthly_portfolio_rows:
            rows.append(
                {
                    "panel_name": panel_name,
                    "size_bucket": "",
                    "maturity_bucket": "",
                    "outcome": "",
                    "factor_name": "",
                    "status": "deferred_no_rows",
                    "n_months": 0,
                    "alpha": "",
                    "beta": "",
                    "r2": "",
                    "notes": "No size/maturity rows formed.",
                }
            )
            continue
        portfolios = pl.DataFrame(monthly_portfolio_rows)
        for factor_name, factor in factors.partition_by("factor_name", as_dict=True).items():
            fname = factor_name[0] if isinstance(factor_name, tuple) else factor_name
            joined = portfolios.join(factor.select("year_month", "factor_return"), on="year_month", how="inner")
            grouped = joined.partition_by(["size_bucket", "maturity_bucket"], as_dict=True)
            for (size_bucket, maturity_bucket), group in grouped.items():
                for outcome in OUTCOMES:
                    reg = ols(group["factor_return"].to_list(), group[outcome].to_list())
                    rows.append(
                        {
                            "panel_name": panel_name,
                            "size_bucket": size_bucket,
                            "maturity_bucket": maturity_bucket,
                            "outcome": outcome,
                            "factor_name": fname,
                            "status": "estimated_audit_only",
                            "n_months": reg["n_obs"],
                            "alpha": reg["alpha"],
                            "beta": reg["beta"],
                            "r2": reg["r2"],
                            "residual_std": reg["residual_std"],
                            "alpha_tstat": reg["alpha_tstat"],
                            "beta_tstat": reg["beta_tstat"],
                            "notes": "Audit-only 3x3 size/maturity tercile portfolio regression; no production output.",
                        }
                    )
    return rows


def memo_text(
    factor_inventory: list[dict[str, Any]],
    individual: list[dict[str, Any]],
    managed: list[dict[str, Any]],
    size_maturity: list[dict[str, Any]],
) -> str:
    available_factors = [row["factor_name"] for row in factor_inventory if row["available"] is True]
    crsp_available = any(row["factor_name"] == "crsp_equity_market_excess" and row["available"] is True for row in factor_inventory)
    managed_top = sorted(managed, key=lambda row: row["r2"] if row.get("r2") is not None else -1, reverse=True)[:5]
    individual_top = sorted(individual, key=lambda row: row["r2"] if row.get("r2") is not None else -1, reverse=True)[:5]
    best_factor = managed_top[0]["factor_name"] if managed_top else ""
    size_ready = any(row.get("status") == "estimated_audit_only" for row in size_maturity)
    return f"""# TRACE MKT Baseline Preflight Memo

This is an audit-only MKT baseline preflight. It does not create production
model outputs, production managed-portfolio returns, a final panel, row drops,
scaling, caps, winsorization, final model choices, final MKT-factor choices,
final return/excess choices, final DTD choices, v2 promotion, or full Merton
outputs.

## Factor Availability

Available diagnostic MKT factor definitions: {', '.join(available_factors)}.
CRSP equity MKT is available using the CRSP monthly value-weighted market return
minus a candidate-inferred v1 simple RF proxy. TRACE equal-weight bond-market
factors are available for v1 and v2. A value-weighted TRACE bond-market proxy is
not used because no safe bond-value weight exists in the panel.

## Diagnostic Fit

Best diagnostic factor by managed-portfolio R2 in this preflight:
`{best_factor}`. This is not a final MKT-factor choice.

Top individual-bond pooled diagnostics by R2:
{chr(10).join(f"- {row['panel_name']} {row['outcome']} on {row['factor_name']}: R2={row['r2']:.4f}, beta={row['beta']:.4f}" for row in individual_top if row.get('r2') is not None)}

Top managed-portfolio diagnostics by R2:
{chr(10).join(f"- {row['panel_name']} {row['characteristic_name']} {row['direction']} {row['outcome']} on {row['factor_name']}: R2={row['r2']:.4f}, alpha={row['alpha']:.6f}" for row in managed_top if row.get('r2') is not None)}

## Feasibility

Individual-bond MKT diagnostics are feasible for v1 and v2. Managed portfolios
are ready for audit-only MKT regressions using existing long-short diagnostic
returns. Size/maturity MKT preflight is {'ready and estimated under audit' if size_ready else 'feasible but deferred'}.

## Recommendation

Next step should be a fuller audit-only MKT diagnostic model table before IPCA,
because MKT inputs and test assets are already available. IPCA should follow as
the next model-family preflight. No final model choice was made.
"""


def main() -> None:
    panels = {panel_name: load_panel(panel_name) for panel_name in PANELS}
    factor_inventory, factor_df = create_factor_data(panels)
    individual = individual_panel_diagnostics(panels, factor_df)
    bond_r2 = bond_timeseries_r2(panels, factor_df)
    managed = managed_portfolio_regressions(factor_df)
    size_maturity = size_maturity_preflight(panels, factor_df)

    write_csv(
        OUTPUT_DIR / "mkt_factor_inventory.csv",
        factor_inventory,
        ["factor_name", "available", "source", "rf_proxy", "n_months", "mean", "std", "notes"],
    )
    write_csv(
        OUTPUT_DIR / "mkt_factor_time_series.csv",
        factor_df.to_dicts(),
        ["factor_name", "year_month", "factor_return"],
    )
    reg_cols = [
        "panel_name",
        "outcome",
        "factor_name",
        "n_obs",
        "alpha",
        "beta",
        "r2",
        "residual_std",
        "alpha_tstat",
        "beta_tstat",
        "standard_error_type",
        "notes",
    ]
    write_csv(OUTPUT_DIR / "mkt_individual_bond_panel_diagnostics.csv", individual, reg_cols)
    write_csv(
        OUTPUT_DIR / "mkt_bond_timeseries_r2_summary.csv",
        bond_r2,
        [
            "panel_name",
            "outcome",
            "factor_name",
            "min_months_required",
            "n_bonds_total",
            "n_bonds_estimated",
            "coverage_share",
            "median_time_series_r2",
            "p10_time_series_r2",
            "p90_time_series_r2",
            "median_months_per_bond",
            "notes",
        ],
    )
    write_csv(
        OUTPUT_DIR / "mkt_managed_portfolio_regressions.csv",
        managed,
        [
            "panel_name",
            "characteristic_name",
            "candidate_field",
            "outcome",
            "direction",
            "factor_name",
            "n_obs",
            "alpha",
            "beta",
            "r2",
            "residual_std",
            "alpha_tstat",
            "beta_tstat",
            "standard_error_type",
            "notes",
        ],
    )
    write_csv(
        OUTPUT_DIR / "mkt_size_maturity_preflight.csv",
        size_maturity,
        [
            "panel_name",
            "size_bucket",
            "maturity_bucket",
            "outcome",
            "factor_name",
            "status",
            "n_months",
            "alpha",
            "beta",
            "r2",
            "residual_std",
            "alpha_tstat",
            "beta_tstat",
            "notes",
        ],
    )
    write_text(OUTPUT_DIR / "mkt_baseline_preflight_memo.md", memo_text(factor_inventory, individual, managed, size_maturity))

    available_factors = [row["factor_name"] for row in factor_inventory if row["available"] is True]
    best_managed = max(managed, key=lambda row: row["r2"] if row.get("r2") is not None else -1)
    top_managed = sorted(managed, key=lambda row: row["r2"] if row.get("r2") is not None else -1, reverse=True)[:3]
    size_ready = any(row.get("status") == "estimated_audit_only" for row in size_maturity)
    print("TRACE MKT baseline preflight complete")
    print(f"mkt_factors_available={','.join(available_factors)}")
    print("individual_bond_mkt_feasibility=yes")
    print("managed_portfolio_mkt_feasibility=yes")
    print(f"best_diagnostic_mkt_factor={best_managed['factor_name']}")
    print(
        "top_managed_portfolio_alpha_r2="
        + "; ".join(
            f"{row['panel_name']}:{row['characteristic_name']}:{row['direction']}:{row['factor_name']}:alpha={row['alpha']:.6f},R2={row['r2']:.4f}"
            for row in top_managed
        )
    )
    print(f"size_maturity_mkt_ready={'yes' if size_ready else 'deferred'}")
    print("recommended_next_step=fuller audit-only MKT diagnostic model table before IPCA preflight")


if __name__ == "__main__":
    main()
