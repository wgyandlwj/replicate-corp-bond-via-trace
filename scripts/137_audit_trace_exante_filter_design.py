#!/usr/bin/env python3
"""Audit ex-ante feasibility for a TRACE candidate panel branch.

This script is documentation/audit only.  It classifies the existing
candidate-panel ingredients by whether they can be used in an ex-ante
formation rule, and recommends an upstream source for a diagnostic branch.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import polars as pl


ROOT = Path(__file__).resolve().parents[1]

V1_ROOT = ROOT / (
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    "panel=candidate_analysis_panel_v1/rule=paper_like_static36_high_coupon_v1"
)
V2_ROOT = ROOT / (
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    "panel=candidate_analysis_panel_v2_diagnostic/"
    "rule=paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic"
)
PRELIM_ROOT = ROOT / "data/derived/monthly_returns/trace/preliminary_characteristics_candidates"
OUT_DIR = ROOT / "data/audit/phase2/trace_exante_filter_design"

POLICY_VARIANT = "baseline_median_w5_10_200"
TARGET_MONTH = (2003, 8)


def prelim_path(year: int, month: int) -> Path:
    return (
        PRELIM_ROOT
        / f"year={year}"
        / f"month={month:02d}"
        / f"policy_variant={POLICY_VARIANT}"
        / f"trace_preliminary_characteristics_candidates_{year}_{month:02d}_{POLICY_VARIANT}.parquet"
    )


def first_panel_file(root: Path) -> Path | None:
    manifest = root / "_candidate_analysis_panel_manifest.csv"
    if manifest.exists():
        try:
            df = pl.read_csv(manifest)
            if "output_path" in df.columns and df.height:
                p = Path(str(df.select("output_path").drop_nulls().item(0, 0)))
                if p.exists():
                    return p
        except Exception:
            pass
    files = sorted(root.glob("year=*/month=*/*.parquet"))
    return files[0] if files else None


def schema_columns(path: Path | None) -> set[str]:
    if not path or not path.exists():
        return set()
    try:
        return set(pl.read_parquet(path, n_rows=1).columns)
    except Exception:
        return set()


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def field_status(columns: set[str], field: str, role: str, exante_status: str, notes: str) -> dict[str, object]:
    return {
        "field": field,
        "role": role,
        "available_in_preliminary": field in columns,
        "exante_status": exante_status,
        "notes": notes,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sample_prelim = prelim_path(*TARGET_MONTH)
    prelim_cols = schema_columns(sample_prelim)
    v1_cols = schema_columns(first_panel_file(V1_ROOT))
    v2_cols = schema_columns(first_panel_file(V2_ROOT))

    filter_rows = [
        {
            "component": "bond identifier known at month t",
            "current_source": "cusip_id, bond_sym_id",
            "classification": "ex_ante_safe",
            "recommended_exante_v0_use": "use",
            "notes": "Stable identifiers are available in the preliminary layer.",
        },
        {
            "component": "CUSIP6 issuer-month representative grouping",
            "current_source": "cusip_id first six characters",
            "classification": "ex_ante_safe",
            "recommended_exante_v0_use": "use",
            "notes": "Issuer grouping uses current identifiers only; economic issuer mapping caveat remains.",
        },
        {
            "component": "highest-coupon representative bond",
            "current_source": "begin_cpn_rt/end_cpn_rt",
            "classification": "ambiguous",
            "recommended_exante_v0_use": "use_with_caveat",
            "notes": "Coupon is contractual and should be known at formation, but begin/end coupon fields should be documented as as-of proxies.",
        },
        {
            "component": "deterministic tie-breaker",
            "current_source": "cusip_id, bond_sym_id, year_month",
            "classification": "ex_ante_safe",
            "recommended_exante_v0_use": "use",
            "notes": "Stable ordering rule does not use realized returns.",
        },
        {
            "component": "maturity screen",
            "current_source": "remaining_maturity_years",
            "classification": "ambiguous",
            "recommended_exante_v0_use": "use_with_caveat",
            "notes": "Maturity date is contractual; remaining maturity depends on month dating convention.",
        },
        {
            "component": "rating or grade screen",
            "current_source": "begin_grade/end_grade if used",
            "classification": "ambiguous",
            "recommended_exante_v0_use": "report_only",
            "notes": "Begin-grade is more plausibly formation-time than end-grade. Ex-ante v0 does not need a new grade screen unless required later.",
        },
        {
            "component": "major exchange screen",
            "current_source": "exchange_code",
            "classification": "ambiguous",
            "recommended_exante_v0_use": "use_with_caveat",
            "notes": "CRSP exchange fields are as-of candidates, but exact availability lag should be documented.",
        },
        {
            "component": "exclude financial issuers",
            "current_source": "crsp_sic/annual_sic/ccm_sic",
            "classification": "ambiguous",
            "recommended_exante_v0_use": "use_with_caveat",
            "notes": "SIC is observable but source timing varies; keep as a paper-style screen with caveat.",
        },
        {
            "component": "all preliminary characteristics available",
            "current_source": "all_preliminary_characteristics_available_flag",
            "classification": "reconciliation_engineering",
            "recommended_exante_v0_use": "use_with_caveat",
            "notes": "This reproduces the model-ready layer rather than a pure tradability rule; using the preliminary layer keeps characteristics available for diagnostics.",
        },
        {
            "component": "static full-target-period min_history_36m",
            "current_source": "candidate_analysis_panel_v1 rule",
            "classification": "ex_post_or_lookahead",
            "recommended_exante_v0_use": "replace",
            "notes": "Replace with rolling prior-history count using observations strictly before current year_month.",
        },
        {
            "component": "rolling prior return history",
            "current_source": "preliminary monthly rows before current month",
            "classification": "ex_ante_safe",
            "recommended_exante_v0_use": "use",
            "notes": "Compute prior counts from past rows only; report 12/18/24/36 threshold impact.",
        },
        {
            "component": "v2 non-extreme return-policy membership",
            "current_source": "baseline_median_w5_10_200_non_extreme keys",
            "classification": "ex_post_or_lookahead",
            "recommended_exante_v0_use": "do_not_use",
            "notes": "Approved only as v2 diagnostic, not as ex-ante tradability filter.",
        },
        {
            "component": "realized total return availability/value",
            "current_source": "total_return_candidate",
            "classification": "ex_post_or_lookahead",
            "recommended_exante_v0_use": "do_not_filter_on_value",
            "notes": "Return is carried for evaluation but its value must not decide formation inclusion.",
        },
        {
            "component": "future endpoint price/date",
            "current_source": "end_price/end_endpoint_trade_date",
            "classification": "ex_post_or_lookahead",
            "recommended_exante_v0_use": "do_not_use_for_inclusion",
            "notes": "End-of-period information is realized after formation.",
        },
        {
            "component": "beginning endpoint price/date",
            "current_source": "begin_price/begin_endpoint_trade_date",
            "classification": "ambiguous",
            "recommended_exante_v0_use": "report_only",
            "notes": "Potential formation-date tradability proxy; not required for v0 filter unless later approved.",
        },
        {
            "component": "return caps or winsorization",
            "current_source": "none approved",
            "classification": "ex_post_or_lookahead",
            "recommended_exante_v0_use": "do_not_use",
            "notes": "No new tail cleaning in ex-ante branch.",
        },
    ]

    field_rows = [
        field_status(prelim_cols, "cusip_id", "bond identifier", "ex_ante_safe", "Required key."),
        field_status(prelim_cols, "bond_sym_id", "bond identifier", "ex_ante_safe", "Required key."),
        field_status(prelim_cols, "year_month", "month key", "ambiguous", "Used as return month and diagnostic formation proxy."),
        field_status(prelim_cols, "total_return_candidate", "outcome", "ex_post_or_lookahead", "Carry for evaluation; do not filter on realized value."),
        field_status(prelim_cols, "simple_rf1m_excess_return_candidate", "outcome", "ex_post_or_lookahead", "Carry for evaluation only."),
        field_status(prelim_cols, "treasury_tenor_matched_excess_return_candidate", "outcome", "ex_post_or_lookahead", "Carry for evaluation only."),
        field_status(prelim_cols, "begin_price", "formation price proxy", "ambiguous", "Possible formation-date information; report only in v0."),
        field_status(prelim_cols, "end_price", "future endpoint price", "ex_post_or_lookahead", "Do not use for inclusion."),
        field_status(prelim_cols, "begin_cpn_rt", "coupon", "ex_ante_safe", "Contractual coupon proxy."),
        field_status(prelim_cols, "end_cpn_rt", "coupon", "ambiguous", "May be current-month endpoint field; use as fallback with caveat."),
        field_status(prelim_cols, "remaining_maturity_years", "maturity", "ambiguous", "Use with date-alignment caveat."),
        field_status(prelim_cols, "begin_grade", "rating/grade", "ambiguous", "Prefer begin over end if grade used."),
        field_status(prelim_cols, "end_grade", "rating/grade", "ambiguous", "Report only unless as-of timing is confirmed."),
        field_status(prelim_cols, "exchange_code", "equity screen", "ambiguous", "As-of CRSP field; caveat required."),
        field_status(prelim_cols, "crsp_sic", "industry screen", "ambiguous", "As-of source timing varies."),
        field_status(prelim_cols, "annual_sic", "industry screen", "ambiguous", "Compustat annual lag may be as-of; caveat required."),
        field_status(prelim_cols, "all_preliminary_characteristics_available_flag", "model-ready screen", "reconciliation_engineering", "Maintains characteristic-ready candidate layer."),
        field_status(prelim_cols, "full_iterative_merton_solver_constructed_flag", "forbidden final-model marker", "do_not_output", "Drop from ex-ante branch output."),
    ]

    date_rows = [
        {
            "item": "year_month convention",
            "finding": "ambiguous_return_month_and_formation_proxy",
            "evidence": "Preliminary rows contain begin/end endpoint prices and return candidates in the same year_month.",
            "exante_rule": "Treat year_month as the return/evaluation month and require inclusion filters to avoid end endpoint or realized return values.",
        },
        {
            "item": "rolling history alignment",
            "finding": "feasible",
            "evidence": "Monthly preliminary files have cusip_id, bond_sym_id, year_month, and return candidate fields.",
            "exante_rule": "Count prior monthly return observations with year_month strictly less than current month.",
        },
        {
            "item": "representative rule alignment",
            "finding": "feasible_with_coupon_timing_caveat",
            "evidence": "Coupon fields and identifiers are available in preliminary files.",
            "exante_rule": "Select month-local highest coupon within CUSIP6 after ex-ante screens and prior-history test.",
        },
        {
            "item": "upstream source choice",
            "finding": "preliminary_characteristics_candidates_recommended",
            "evidence": "This layer precedes v1 static history and v2 non-extreme membership and retains modeling fields.",
            "exante_rule": "Construct ex-ante v0 from baseline_median_w5_10_200 preliminary-characteristics files.",
        },
    ]

    write_csv(
        OUT_DIR / "exante_filter_classification.csv",
        filter_rows,
        ["component", "current_source", "classification", "recommended_exante_v0_use", "notes"],
    )
    write_csv(
        OUT_DIR / "exante_field_availability.csv",
        field_rows,
        ["field", "role", "available_in_preliminary", "exante_status", "notes"],
    )
    write_csv(
        OUT_DIR / "exante_date_alignment_review.csv",
        date_rows,
        ["item", "finding", "evidence", "exante_rule"],
    )

    feasible = bool(prelim_cols) and {"cusip_id", "bond_sym_id", "year_month"}.issubset(prelim_cols)
    rolling_feasible = feasible and "total_return_candidate" in prelim_cols
    highest_coupon_feasible = feasible and ("begin_cpn_rt" in prelim_cols or "end_cpn_rt" in prelim_cols)

    memo = f"""# TRACE Ex-Ante Filter Design Audit

Status: {'FEASIBLE' if feasible and rolling_feasible and highest_coupon_feasible else 'NEEDS_REVIEW'}

Recommended upstream source: `data/derived/monthly_returns/trace/preliminary_characteristics_candidates/` with policy variant `{POLICY_VARIANT}`.

The recommended ex-ante v0 branch should be constructed from the preliminary-characteristics layer rather than v1 or v2.  This avoids the v1 static full-target-period history screen and avoids the v2 non-extreme return-policy membership filter.  Return candidates are carried for evaluation, but realized return values, future endpoint prices, and future sample availability should not determine month-t inclusion.

Recommended v0 rule:

1. Start from the baseline preliminary-characteristics candidate layer.
2. Keep the paper-style/model-ready core screens with timing caveats: fixed/nonzero coupon, maturity, nonfinancial issuer, major exchange, and preliminary-characteristics availability.
3. Replace static 36-month history with a rolling prior-history count computed strictly before current `year_month`.
4. Select one CUSIP6 issuer-month representative using highest coupon and deterministic stable-id tie-breakers.
5. Do not use non-extreme return-policy membership, realized return filters, caps, winsorization, scaled returns, final return labels, or full-Merton fields.

Date-alignment note: existing monthly files combine return candidates with beginning and ending endpoint fields for the same `year_month`.  For this audit branch, `year_month` is treated as the return/evaluation month, and inclusion screens must rely on fields that are plausibly known at or before formation.  End endpoint fields and realized return values are carried only for diagnostics.

Rolling 36-month history feasible: {rolling_feasible}

Highest-coupon representative feasible: {highest_coupon_feasible}

V1 columns inspected: {len(v1_cols)}

V2 columns inspected: {len(v2_cols)}

Preliminary columns inspected: {len(prelim_cols)}
"""
    (OUT_DIR / "exante_branch_design_memo.md").write_text(memo)

    safe_components = [r["component"] for r in filter_rows if r["classification"] == "ex_ante_safe"]
    bad_components = [
        r["component"]
        for r in filter_rows
        if r["classification"] in {"ex_post_or_lookahead", "ambiguous"}
    ]

    print("ex-ante design feasibility:", "FEASIBLE" if feasible and rolling_feasible and highest_coupon_feasible else "NEEDS_REVIEW")
    print("recommended upstream source: preliminary_characteristics_candidates / baseline_median_w5_10_200")
    print("ex-ante-safe filters:", ", ".join(safe_components))
    print("ex-post/ambiguous filters:", ", ".join(bad_components))
    print("rolling 36m history feasible:", rolling_feasible)
    print("recommended ex-ante v0 rule: rolling36 prior history + month-local highest-coupon CUSIP6 representative")


if __name__ == "__main__":
    main()
