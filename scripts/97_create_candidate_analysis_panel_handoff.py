#!/usr/bin/env python3
"""Create handoff documentation for candidate_analysis_panel_v1.

This script is read-only with respect to produced data layers. It creates
documentation and audit artifacts under the handoff audit directory. It does
not create a final analysis-ready panel, construct scaled returns, apply caps
or winsorization, choose final return/DTD measures, solve full iterative
Merton, or apply additional filters or row drops.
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
EXPECTED_MONTHS = 206
EXPECTED_ROWS = 144_641
EXPECTED_BONDS = 4_362
PAPER_ROWS = 144_933
PAPER_BONDS = 4_380

PANEL_ROOT = Path("data/derived/monthly_returns/trace/candidate_analysis_panels") / f"panel={PANEL_NAME}" / f"rule={RULE_NAME}"
PANEL_MANIFEST = PANEL_ROOT / "_candidate_analysis_panel_manifest.csv"
VALIDATION_DIR = Path("data/audit/phase2/candidate_analysis_panel_validation")
MODEL_READINESS_DIR = Path("data/audit/phase2/candidate_final_sample_model_readiness")
RULE_RECON_DIR = Path("data/audit/phase2/candidate_final_sample_rule_reconstruction")
NO_LOOKAHEAD_DIR = Path("data/audit/phase2/no_lookahead_sample_rule_candidates")
TOP_CANDIDATE_DIR = Path("data/audit/phase2/top_sample_candidate_defensibility")
BRACKETING_DIR = Path("data/audit/phase2/paper_anchor_bracketing_sample")
OUTPUT_DIR = Path("data/audit/phase2/candidate_analysis_panel_handoff")

RETURN_FIELDS = [
    "total_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
]

MODEL_SETS = {
    "monthly_equity_model": [
        *RETURN_FIELDS,
        "daily_market_equity_asof_candidate",
        "daily_equity_volatility_252d_candidate",
        "daily_equity_momentum_12_2_candidate",
        "market_beta_252d_candidate",
        "vix_beta_252d_candidate",
        "idiosyncratic_volatility_252d_candidate",
    ],
    "accounting_model": [
        *RETURN_FIELDS,
        "annual_book_to_market_candidate",
        "annual_leverage_candidate",
        "annual_debt_to_ebitda_candidate",
        "annual_profitability_candidate",
    ],
    "annual_DTD_model": [
        *RETURN_FIELDS,
        "annual_naive_dtd_candidate",
        "market_beta_252d_candidate",
        "vix_beta_252d_candidate",
    ],
    "quarterly_DTD_model": [
        *RETURN_FIELDS,
        "quarterly_naive_dtd_candidate",
        "market_beta_252d_candidate",
        "vix_beta_252d_candidate",
    ],
    "broad_no_DTD_model": [
        *RETURN_FIELDS,
        "daily_market_equity_asof_candidate",
        "daily_equity_volatility_252d_candidate",
        "daily_equity_momentum_12_2_candidate",
        "market_beta_252d_candidate",
        "vix_beta_252d_candidate",
        "idiosyncratic_volatility_252d_candidate",
        "annual_book_to_market_candidate",
        "annual_leverage_candidate",
        "annual_profitability_candidate",
    ],
    "broad_with_annual_DTD_model": [
        *RETURN_FIELDS,
        "daily_market_equity_asof_candidate",
        "daily_equity_volatility_252d_candidate",
        "daily_equity_momentum_12_2_candidate",
        "market_beta_252d_candidate",
        "vix_beta_252d_candidate",
        "idiosyncratic_volatility_252d_candidate",
        "annual_book_to_market_candidate",
        "annual_leverage_candidate",
        "annual_profitability_candidate",
        "annual_naive_dtd_candidate",
    ],
    "broad_with_quarterly_DTD_model": [
        *RETURN_FIELDS,
        "daily_market_equity_asof_candidate",
        "daily_equity_volatility_252d_candidate",
        "daily_equity_momentum_12_2_candidate",
        "market_beta_252d_candidate",
        "vix_beta_252d_candidate",
        "idiosyncratic_volatility_252d_candidate",
        "annual_book_to_market_candidate",
        "annual_leverage_candidate",
        "annual_profitability_candidate",
        "quarterly_naive_dtd_candidate",
    ],
}

MODEL_FLAG_BY_SET = {
    "monthly_equity_model": "monthly_equity_model_complete_flag",
    "accounting_model": "accounting_model_complete_flag",
    "annual_DTD_model": "dtd_model_annual_complete_flag",
    "quarterly_DTD_model": "dtd_model_quarterly_complete_flag",
    "broad_no_DTD_model": "broad_model_no_dtd_complete_flag",
    "broad_with_annual_DTD_model": "broad_model_with_annual_dtd_complete_flag",
    "broad_with_quarterly_DTD_model": "broad_model_with_quarterly_dtd_complete_flag",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create candidate analysis-panel handoff artifacts.")
    parser.add_argument("--manifest", type=Path, default=PANEL_MANIFEST)
    parser.add_argument("--panel-root", type=Path, default=PANEL_ROOT)
    parser.add_argument("--validation-dir", type=Path, default=VALIDATION_DIR)
    parser.add_argument("--model-readiness-dir", type=Path, default=MODEL_READINESS_DIR)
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


def read_csv(path: Path) -> pl.DataFrame:
    if not path.exists():
        return pl.DataFrame()
    return pl.read_csv(path)


def read_panel(manifest: pl.DataFrame) -> pl.DataFrame:
    paths = [str(path) for path in manifest["output_path"].to_list()]
    return pl.concat([pl.read_parquet(path) for path in paths], how="diagonal_relaxed")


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
        "final_panel_marker": any("analysis_ready" in column or "final_panel" in column for column in lowered),
    }


def unique_count(df: pl.DataFrame, columns: list[str]) -> int:
    if any(column not in df.columns for column in columns):
        return 0
    return df.select(columns).unique().height


def bool_sum(df: pl.DataFrame, field: str) -> int:
    if field not in df.columns:
        return 0
    return int(df[field].fill_null(False).sum())


def nonmissing_count(df: pl.DataFrame, field: str) -> int:
    if field not in df.columns:
        return 0
    return int(df[field].is_not_null().sum())


def variable_group(column: str) -> str:
    if column in {"year_month", "cusip_id", "bond_sym_id", "cusip6", "permno", "permco", "gvkey", "rule_name", "panel_name"}:
        return "identifier"
    if column in RETURN_FIELDS or column.startswith("y_"):
        return "return_candidate"
    if column in {"remaining_maturity_years", "matched_treasury_tenor"} or "cpn" in column or "grade" in column or "144a" in column.lower() or "maturity" in column:
        return "bond_characteristic"
    if column.startswith("daily_") or "beta" in column or "idiosyncratic" in column:
        return "equity_characteristic"
    if column.startswith("annual_") or column.startswith("quarterly_"):
        if "dtd" in column:
            return "dtd_candidate"
        return "accounting_characteristic"
    if column.endswith("_flag") or column.endswith("_name") or "caveat" in column:
        return "caveat/provenance" if "history" in column or "representative" in column or "caveat" in column else "model_flag"
    return "diagnostic"


def source_layer(column: str) -> str:
    group = variable_group(column)
    if group == "identifier":
        return "candidate filtered sample / linkage"
    if group == "return_candidate":
        return "TRACE return/excess-return candidate layer"
    if group == "bond_characteristic":
        return "TRACE bond attributes / Treasury matching"
    if group == "equity_characteristic":
        return "monthly daily-equity feature candidate layer"
    if group == "accounting_characteristic":
        return "Compustat annual/quarterly candidate layer"
    if group == "dtd_candidate":
        return "naive DTD candidate construction"
    if group == "model_flag":
        return "candidate analysis-panel diagnostic"
    if group == "caveat/provenance":
        return "sample-rule provenance"
    return "candidate analysis panel"


def describe_column(column: str) -> str:
    explicit = {
        "year_month": "Calendar month of the bond return observation.",
        "cusip_id": "TRACE CUSIP identifier.",
        "bond_sym_id": "TRACE bond symbol identifier.",
        "cusip6": "Six-character issuer CUSIP prefix.",
        "permno": "Linked CRSP PERMNO.",
        "permco": "Linked CRSP PERMCO.",
        "gvkey": "Linked Compustat GVKEY.",
        "rule_name": "Candidate sample rule used to construct the panel.",
        "panel_name": "Candidate analysis-panel version name.",
        "total_return_candidate": "Unscaled total bond return candidate.",
        "simple_rf1m_excess_return_candidate": "Unscaled simple RF1M excess return candidate.",
        "treasury_tenor_matched_excess_return_candidate": "Unscaled Treasury tenor-matched excess return candidate.",
        "y_total_return_candidate": "Convenience alias for total_return_candidate; not final.",
        "y_simple_rf1m_excess_candidate": "Convenience alias for simple_rf1m_excess_return_candidate; not final.",
        "y_treasury_excess_candidate": "Convenience alias for treasury_tenor_matched_excess_return_candidate; not final.",
        "static_history_screen_flag": "True because the candidate rule uses a static history screen.",
        "static_history_screen_name": "Name of the static history screen.",
        "representative_rule_name": "Name of the CUSIP6 issuer-month representative-bond rule.",
        "sample_rule_caveat": "Plain-language caveat for the sample rule.",
    }
    if column in explicit:
        return explicit[column]
    if column.endswith("_complete_flag"):
        return "Diagnostic completeness flag for a candidate model variable set."
    if column.endswith("_available_flag"):
        return "Diagnostic availability flag for candidate field coverage."
    if "dtd" in column:
        return "Naive distance-to-default candidate or diagnostic; no final DTD choice made."
    if "beta" in column:
        return "Equity beta/VIX beta candidate derived from validated daily features."
    if "volatility" in column:
        return "Equity volatility candidate derived from validated daily features."
    if "leverage" in column or "profitability" in column or "book_to_market" in column or "debt_to_ebitda" in column:
        return "Accounting characteristic candidate."
    if "coupon" in column or "cpn" in column:
        return "Bond coupon field carried for diagnostics/model design."
    return "Candidate analysis-panel field carried from approved source layers."


def candidate_only(column: str) -> bool:
    group = variable_group(column)
    return group in {"return_candidate", "bond_characteristic", "equity_characteristic", "accounting_characteristic", "dtd_candidate"}


def variable_dictionary(df: pl.DataFrame, validation_inventory: pl.DataFrame) -> list[dict[str, Any]]:
    inventory_by_column: dict[str, dict[str, Any]] = {}
    if not validation_inventory.is_empty():
        inventory_by_column = {row["column_name"]: row for row in validation_inventory.to_dicts()}
    rows: list[dict[str, Any]] = []
    for column, dtype in zip(df.columns, df.dtypes):
        inv = inventory_by_column.get(column, {})
        nonmissing = inv.get("nonmissing_count", nonmissing_count(df, column))
        missing = inv.get("missing_count", df.height - nonmissing_count(df, column))
        rows.append(
            {
                "column_name": column,
                "dtype": inv.get("dtype", str(dtype)),
                "nonmissing_count": nonmissing,
                "missing_count": missing,
                "variable_group": inv.get("variable_group", variable_group(column)),
                "description": describe_column(column),
                "candidate_only": candidate_only(column),
                "final": False,
                "source_layer": source_layer(column),
                "notes": "Candidate field only; final modeling choices remain unset.",
            }
        )
    return rows


def remaining_decisions() -> list[dict[str, Any]]:
    return [
        {
            "decision": "final_return_measure",
            "current_status": "unset; total, RF1M excess, and Treasury-matched excess are all preserved as candidates",
            "options": "total_return_candidate; simple_rf1m_excess_return_candidate; treasury_tenor_matched_excess_return_candidate",
            "recommended_audit_before_finalizing": "Compare model sensitivity and paper text against all three candidate outcomes.",
            "risk_caveat": "Choosing one return measure changes interpretation and comparability.",
            "final_choice_has_been_made": False,
        },
        {
            "decision": "final_DTD_measure",
            "current_status": "unset; annual and quarterly naive DTD candidates are both carried",
            "options": "annual_naive_dtd_candidate; quarterly_naive_dtd_candidate; future full Merton DTD",
            "recommended_audit_before_finalizing": "Compare annual/quarterly DTD coverage, timing, and model sensitivity.",
            "risk_caveat": "Naive DTD is not a full iterative Merton solution.",
            "final_choice_has_been_made": False,
        },
        {
            "decision": "scaling",
            "current_status": "unset; no variables scaled",
            "options": "no scaling; standardization; paper-specific scaling; within-year scaling",
            "recommended_audit_before_finalizing": "Specify scaling after model formula and paper target variables are fixed.",
            "risk_caveat": "Scaling choices affect coefficient interpretation.",
            "final_choice_has_been_made": False,
        },
        {
            "decision": "winsorization_or_caps",
            "current_status": "unset; no caps or winsorization applied",
            "options": "none; 1/99; 0.5/99.5; paper-specific caps",
            "recommended_audit_before_finalizing": "Review tail audit and paper text before modifying distributions.",
            "risk_caveat": "Caps/winsorization alter observed returns and characteristics.",
            "final_choice_has_been_made": False,
        },
        {
            "decision": "static_history_screen",
            "current_status": "candidate uses min_history_36m full-target-period static availability",
            "options": "keep static 36m; prior-history 36m; current-history 36m; no history screen",
            "recommended_audit_before_finalizing": "Decide whether analysis is static replication-style or online forecasting-style.",
            "risk_caveat": "Static full-period history has ex-post sample-availability provenance.",
            "final_choice_has_been_made": False,
        },
        {
            "decision": "representative_bond_rule",
            "current_status": "CUSIP6 issuer-month highest-coupon representative rule",
            "options": "highest coupon; deterministic CUSIP; longest maturity; no representative rule",
            "recommended_audit_before_finalizing": "Confirm rule against paper text and economics of bond selection.",
            "risk_caveat": "Representative bond choice changes issuer-month composition.",
            "final_choice_has_been_made": False,
        },
        {
            "decision": "paper_text_alignment",
            "current_status": "near-anchor candidate rule audited; exact paper text not encoded as final rule",
            "options": "retain candidate rule; revise after exact text; compare alternative screens",
            "recommended_audit_before_finalizing": "Map each sample restriction to the paper's exact wording.",
            "risk_caveat": "Anchor matching can be mechanical without textual confirmation.",
            "final_choice_has_been_made": False,
        },
        {
            "decision": "full_Merton_solver",
            "current_status": "not constructed",
            "options": "defer; implement separate audited solver; continue using naive DTD candidates",
            "recommended_audit_before_finalizing": "Approve a separate solver design and validate against naive DTD.",
            "risk_caveat": "Full Merton adds numerical/model-design complexity.",
            "final_choice_has_been_made": False,
        },
    ]


def script_status_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number in range(35, 98):
        matches = sorted(Path("scripts").glob(f"{number}_*.py"))
        rows.append(
            {
                "artifact_type": "script",
                "artifact_name": f"script_{number}",
                "path": ";".join(str(path) for path in matches),
                "exists": bool(matches),
                "row_count": "",
                "status": "present" if matches else "missing",
                "notes": "Script inventory for reproducibility handoff.",
            }
        )
    return rows


def artifact_rows(manifest: pl.DataFrame, df: pl.DataFrame, validation_pass: bool) -> list[dict[str, Any]]:
    artifacts = [
        ("panel_manifest", PANEL_MANIFEST, manifest.height, "PASS" if validation_pass else "CHECK", "Candidate analysis-panel production manifest."),
        ("panel_root", PANEL_ROOT, df.height, "PASS" if validation_pass else "CHECK", "Produced candidate analysis-panel files."),
        ("validation_checkpoint", VALIDATION_DIR / "candidate_analysis_panel_validated_checkpoint.md", "", "PASS", "Approved validation checkpoint."),
        ("produced_checkpoint", VALIDATION_DIR / "candidate_analysis_panel_produced_checkpoint.md", "", "PASS", "Approved production checkpoint."),
        ("model_readiness_checkpoint", MODEL_READINESS_DIR / "candidate_final_sample_model_readiness_approved_checkpoint.md", "", "PASS", "Approved model-readiness checkpoint."),
        ("sample_rule_reconstruction", RULE_RECON_DIR, "", "PASS", "Candidate sample-rule reconstruction audit folder."),
        ("no_lookahead_audit", NO_LOOKAHEAD_DIR, "", "PASS", "No-lookahead sample-rule audit folder."),
        ("top_candidate_defensibility", TOP_CANDIDATE_DIR, "", "PASS", "Top sample-candidate defensibility audit folder."),
        ("paper_anchor_bracketing", BRACKETING_DIR, "", "PASS", "Paper-anchor bracketing audit folder."),
    ]
    rows = script_status_rows()
    for name, path, row_count, status, notes in artifacts:
        rows.append(
            {
                "artifact_type": "path",
                "artifact_name": name,
                "path": str(path),
                "exists": path.exists(),
                "row_count": row_count,
                "status": status if path.exists() else "missing",
                "notes": notes,
            }
        )
    return rows


def model_set_rows(df: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, fields in MODEL_SETS.items():
        flag = MODEL_FLAG_BY_SET[name]
        complete = df.filter(pl.col(flag).fill_null(False))
        rows.append(
            {
                "model_set": name,
                "required_fields": ";".join(fields),
                "complete_row_count": complete.height,
                "complete_bond_count": unique_count(complete, ["cusip_id", "bond_sym_id"]),
                "missing_row_count": df.height - complete.height,
                "candidate_status": "candidate only; not final",
            }
        )
    return rows


def write_summary(path: Path, df: pl.DataFrame, validation_pass: bool, forbidden: dict[str, bool], model_rows: list[dict[str, Any]]) -> None:
    text = f"""Candidate Analysis Panel Handoff Summary

Validated panel path:
{PANEL_ROOT}

Panel name: {PANEL_NAME}
Rule name: {RULE_NAME}

Row count: {df.height:,}
CUSIP+symbol bond count: {unique_count(df, ["cusip_id", "bond_sym_id"]):,}
Paper anchor: {PAPER_ROWS:,} rows / {PAPER_BONDS:,} bonds
Paper gap: {df.height - PAPER_ROWS:,} rows / {unique_count(df, ["cusip_id", "bond_sym_id"]) - PAPER_BONDS:,} bonds

Validation status: {'PASS' if validation_pass else 'CHECK'}
Duplicate panel keys: {duplicate_keys(df):,}
Forbidden columns absent: scaled={not forbidden['scaled_return']}, final={not forbidden['final_return']}, cap/winsor={not forbidden['cap_winsor']}, full-Merton={not forbidden['full_merton']}

Model completeness counts:
{chr(10).join(f"- {row['model_set']}: {row['complete_row_count']:,} rows / {row['complete_bond_count']:,} bonds" for row in model_rows)}

Caveats:
- The highest-coupon representative rule is month-local.
- The `min_history_36m` screen is static/full-target-period and has ex-post sample-availability provenance.
- This is a candidate analysis-panel layer, not a final analysis-ready panel.

Remaining final decisions:
- Final return measure
- Final DTD variant
- Scaling rules
- Winsorization/cap rules
- Whether to keep the static 36-month history rule
- Whether to compare against exact paper text before finalizing
- Whether to construct full Merton DTD later
"""
    write_text(path, text)


def write_sample_rule_spec(path: Path) -> None:
    text = f"""# Candidate Sample Rule Specification

Rule name: `{RULE_NAME}`

This rule is a candidate static replication-style rule. It is not a final
sample rule and does not create a final analysis-ready panel.

## Components

- Start from the validated preliminary-characteristics candidate layer.
- Apply the paper-like core screens audited in the sample-definition scripts.
- Require original preliminary characteristics, not extended DTD-based completeness.
- Exclude DTD as a hard sample requirement.
- Require remaining maturity between 1 and 40 years.
- Require `min_history_36m` using the static full-target-period sample-availability definition.
- Exclude financial firms.
- Do not require valid book equity as an additional hard screen.
- Do not require a common-stock screen as an additional hard screen.
- Require major exchange.
- Select one representative bond per CUSIP6 issuer-month using the highest coupon.
- Break ties deterministically by CUSIP+symbol.

## Why Candidate Static Replication-Style

The highest-coupon representative rule is month-local, but the 36-month
history screen is computed using full target-period sample availability. This
makes the candidate useful for static replication-style analysis and paper
anchor matching, but not a pure online forecasting sample unless the history
rule is changed.

## Caveats And Alternatives Tested

Prior audits tested no-lookahead, bracketing, representative-bond, and
top-candidate defensibility variants. The chosen candidate layer is close to
the paper anchor, but final use should still be checked against exact paper
text and the intended research design.
"""
    write_text(path, text)


def write_model_sets_spec(path: Path, model_rows: list[dict[str, Any]]) -> None:
    sections = ["# Candidate Model Sets Specification\n"]
    for row in model_rows:
        sections.append(
            f"""## {row['model_set']}

Required fields:
{chr(10).join(f"- `{field}`" for field in row['required_fields'].split(';'))}

Complete rows: {row['complete_row_count']:,}
Complete CUSIP+symbol bonds: {row['complete_bond_count']:,}
Missing rows: {row['missing_row_count']:,}

Status: {row['candidate_status']}
"""
        )
    write_text(path, "\n".join(sections))


def write_export_readme(path: Path) -> None:
    text = f"""# Candidate Analysis Panel Export README

## What This Is

`{PANEL_NAME}` is a validated candidate analysis-panel layer derived from the
validated candidate filtered sample for rule `{RULE_NAME}`.

Files live under:

`{PANEL_ROOT}`

The production manifest is:

`{PANEL_MANIFEST}`

## What This Is Not

This is not a final analysis-ready panel. It does not contain a final chosen
return measure, final DTD measure, scaled variables, capped/winsorized
variables, or a full iterative Merton DTD.

## How To Read The Manifest

The manifest has one row per year-month and includes input/output row counts,
model-set completeness counts, return-field integrity diagnostics, and the
monthly parquet output path.

## Candidate Outcomes

- `total_return_candidate`
- `simple_rf1m_excess_return_candidate`
- `treasury_tenor_matched_excess_return_candidate`
- `y_total_return_candidate`
- `y_simple_rf1m_excess_candidate`
- `y_treasury_excess_candidate`

The `y_*` columns are aliases for convenience only. They are not final outcomes.

## Candidate Characteristics

The panel carries bond, equity, accounting, and naive DTD candidate variables.
All remain candidate variables until a final design explicitly chooses
outcomes, controls, transformations, scaling, and tail handling.

## Do Not Do Without Final Design Approval

- Do not treat any return as `final_return`.
- Do not scale variables.
- Do not cap or winsorize variables.
- Do not choose annual versus quarterly DTD as final.
- Do not treat the static 36-month screen as online/no-lookahead.
- Do not create a final analysis-ready panel.
"""
    write_text(path, text)


def write_handoff_memo(path: Path, df: pl.DataFrame, validation_pass: bool) -> None:
    text = f"""# Candidate Analysis Panel Handoff Memo

## Pipeline Summary

The pipeline has progressed from validated TRACE return/excess-return
candidates through CRSP, CCM, Compustat, daily equity, VIX, market beta, naive
DTD, sample-rule audits, candidate filtered sample construction, and candidate
analysis-panel construction.

## Current Validated Endpoint

The current endpoint is `{PANEL_NAME}` under rule `{RULE_NAME}`:

- Rows: {df.height:,}
- CUSIP+symbol bonds: {unique_count(df, ["cusip_id", "bond_sym_id"]):,}
- Validation status: {'PASS' if validation_pass else 'CHECK'}

## Paper Anchor Comparison

- Paper anchor: {PAPER_ROWS:,} rows / {PAPER_BONDS:,} bonds
- Candidate panel: {df.height:,} rows / {unique_count(df, ["cusip_id", "bond_sym_id"]):,} bonds
- Gap: {df.height - PAPER_ROWS:,} rows / {unique_count(df, ["cusip_id", "bond_sym_id"]) - PAPER_BONDS:,} bonds

## Main Caveat

`{RULE_NAME}` uses a month-local highest-coupon representative rule, but
`min_history_36m` is static/full-target-period. This should be documented as an
ex-post sample-availability screen.

## Recommended Next Step

Draft a final analysis-panel design document that explicitly chooses the return
outcome, DTD variant, scaling policy, winsorization/cap policy, and whether to
retain the static history screen. Only after that design is approved should a
final analysis-ready panel be constructed.

No final analysis-ready panel has been created.
"""
    write_text(path, text)


def validation_state(manifest: pl.DataFrame, df: pl.DataFrame) -> tuple[bool, dict[str, bool]]:
    duplicate_manifest = manifest.height - manifest.select(["year", "month", "rule_name", "panel_name"]).unique().height
    forbidden = forbidden_columns(df.columns)
    valid = (
        manifest.height == EXPECTED_MONTHS
        and int(manifest["planned_output_rows"].sum()) == EXPECTED_ROWS
        and df.height == EXPECTED_ROWS
        and unique_count(df, ["cusip_id", "bond_sym_id"]) == EXPECTED_BONDS
        and duplicate_keys(df) == 0
        and duplicate_manifest == 0
        and not any(forbidden.values())
    )
    return valid, forbidden


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_csv(args.manifest)
    if manifest.is_empty():
        raise FileNotFoundError(args.manifest)
    df = read_panel(manifest).with_columns([key_expr(), pair_expr()])
    validation_inventory = read_csv(args.validation_dir / "candidate_analysis_panel_variable_inventory.csv")
    validation_pass, forbidden = validation_state(manifest, df)
    model_rows = model_set_rows(df)

    write_summary(args.output_dir / "candidate_analysis_panel_handoff_summary.txt", df, validation_pass, forbidden, model_rows)
    write_dict_report(
        args.output_dir / "candidate_analysis_panel_variable_dictionary.csv",
        variable_dictionary(df, validation_inventory),
        [
            "column_name",
            "dtype",
            "nonmissing_count",
            "missing_count",
            "variable_group",
            "description",
            "candidate_only",
            "final",
            "source_layer",
            "notes",
        ],
    )
    write_dict_report(
        args.output_dir / "candidate_analysis_panel_remaining_decisions.csv",
        remaining_decisions(),
        [
            "decision",
            "current_status",
            "options",
            "recommended_audit_before_finalizing",
            "risk_caveat",
            "final_choice_has_been_made",
        ],
    )
    write_dict_report(
        args.output_dir / "candidate_analysis_panel_reproducibility_manifest.csv",
        artifact_rows(manifest, df, validation_pass),
        ["artifact_type", "artifact_name", "path", "exists", "row_count", "status", "notes"],
    )
    write_sample_rule_spec(args.output_dir / "candidate_analysis_panel_sample_rule_spec.md")
    write_model_sets_spec(args.output_dir / "candidate_analysis_panel_model_sets_spec.md", model_rows)
    write_export_readme(args.output_dir / "candidate_analysis_panel_export_readme.md")
    write_handoff_memo(args.output_dir / "candidate_analysis_panel_handoff_memo.md", df, validation_pass)

    remaining = [row["decision"] for row in remaining_decisions()]
    summary = f"""Candidate Analysis Panel Handoff Summary

Handoff status: {'PASS' if validation_pass else 'CHECK'}
Panel/rule: {PANEL_NAME} / {RULE_NAME}
Panel rows/bonds: {df.height:,} / {unique_count(df, ["cusip_id", "bond_sym_id"]):,}
Key caveat: highest-coupon representative rule is month-local; min_history_36m is static/full-target-period.
Remaining decisions: {', '.join(remaining)}
Recommendation: prepare a final analysis-panel design specification before creating any final panel.
"""
    print(summary)


if __name__ == "__main__":
    main()
