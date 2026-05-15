#!/usr/bin/env python3
"""Create a read-only TRACE managed-portfolio design-choice package.

The package summarizes the validated audit-only dry run and proposes candidate
diagnostic design choices for future review. It does not create production
managed-portfolio returns, choose final outcomes, choose final directions,
scale, cap, winsorize, create a final panel, promote v2, apply filters, or
modify source/panel files.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import polars as pl


DRY_RUN_DIR = Path("data/audit/phase2/trace_managed_portfolio_dry_run")
VALIDATION_DIR = Path("data/audit/phase2/trace_managed_portfolio_dry_run_validation")
DESIGN_DIR = Path("data/audit/phase2/trace_managed_portfolio_design_spec")
ADJUDICATION_DIR = Path("data/audit/phase2/trace_paper_manual_adjudication")
DECISION_DIR = Path("data/audit/phase2/trace_reconciliation_decision_package")
TABLE1_DIR = Path("data/audit/phase2/trace_table1_v1_v2_side_by_side")
PREFLIGHT_DIR = Path("data/audit/phase2/trace_managed_portfolio_preflight")
OUTPUT_DIR = Path("data/audit/phase2/trace_managed_portfolio_design_choice_package")

V1_MANIFEST = Path(
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    "panel=candidate_analysis_panel_v1/rule=paper_like_static36_high_coupon_v1/"
    "_candidate_analysis_panel_manifest.csv"
)
V2_MANIFEST = Path(
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    "panel=candidate_analysis_panel_v2_diagnostic/"
    "rule=paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic/"
    "_candidate_analysis_panel_manifest.csv"
)

V1_PANEL = "candidate_analysis_panel_v1"
V2_PANEL = "candidate_analysis_panel_v2_diagnostic"
LEADING_OUTCOME = "treasury_tenor_matched_excess_return_candidate"
NEXT_DESIGN = "minimal_quintile_treasury_excess_v1_primary_v2_robustness_diagnostic"

EXPECTED_V1_ROWS = 144_641
EXPECTED_V2_ROWS = 143_881
EXPECTED_BUCKET_ROWS = 32_960
EXPECTED_LONG_SHORT_ROWS = 6_592
EXPECTED_CHARACTERISTICS = 16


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
        raise FileNotFoundError(path)
    return pl.read_csv(path, infer_schema_length=10_000)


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


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def records(frame: pl.DataFrame) -> list[dict[str, Any]]:
    return [dict(row) for row in frame.to_dicts()]


def manifest_row_count(manifest: pl.DataFrame, panel: str) -> int:
    if panel == V1_PANEL:
        return int(manifest["planned_output_rows"].sum())
    return int(manifest["selected_v2_rows"].sum())


def key_lookup(rows: list[dict[str, Any]], *keys: str) -> dict[tuple[Any, ...], dict[str, Any]]:
    return {tuple(row.get(key) for key in keys): row for row in rows}


def load_inputs() -> dict[str, pl.DataFrame]:
    return {
        "manifest": read_csv(DRY_RUN_DIR / "managed_portfolio_dry_run_manifest.csv"),
        "chars_used": read_csv(DRY_RUN_DIR / "managed_portfolio_dry_run_characteristics_used.csv"),
        "validation_summary": read_csv(VALIDATION_DIR / "managed_portfolio_dry_run_validation_summary.csv"),
        "char_review": read_csv(VALIDATION_DIR / "managed_portfolio_dry_run_characteristic_list_review.csv"),
        "long_short_review": read_csv(VALIDATION_DIR / "managed_portfolio_dry_run_long_short_review.csv"),
        "robustness": read_csv(VALIDATION_DIR / "managed_portfolio_dry_run_v1_v2_robustness.csv"),
        "outcome_sensitivity": read_csv(VALIDATION_DIR / "managed_portfolio_dry_run_outcome_sensitivity.csv"),
        "outcome_design": read_csv(DESIGN_DIR / "managed_portfolio_outcome_design.csv"),
        "design_catalog": read_csv(DESIGN_DIR / "managed_portfolio_characteristic_design_catalog.csv"),
        "dtd_readiness": read_csv(PREFLIGHT_DIR / "managed_portfolio_dtd_readiness.csv"),
        "table1_excess": read_csv(TABLE1_DIR / "v1_v2_excess_return_choice_comparison.csv"),
        "decision_summary": read_csv(DECISION_DIR / "trace_reconciliation_decision_summary.csv"),
        "v1_manifest": read_csv(V1_MANIFEST),
        "v2_manifest": read_csv(V2_MANIFEST),
    }


def validate_inputs(data: dict[str, pl.DataFrame]) -> None:
    failures: list[str] = []
    v1_rows = manifest_row_count(data["v1_manifest"], V1_PANEL)
    v2_rows = manifest_row_count(data["v2_manifest"], V2_PANEL)
    manifest = data["manifest"]
    bucket_returns = read_csv(DRY_RUN_DIR / "managed_portfolio_dry_run_bucket_returns.csv")
    long_short = read_csv(DRY_RUN_DIR / "managed_portfolio_dry_run_long_short_by_month.csv")
    if v1_rows != EXPECTED_V1_ROWS:
        failures.append(f"v1 rows {v1_rows} != {EXPECTED_V1_ROWS}")
    if v2_rows != EXPECTED_V2_ROWS:
        failures.append(f"v2 rows {v2_rows} != {EXPECTED_V2_ROWS}")
    if bucket_returns.height != EXPECTED_BUCKET_ROWS:
        failures.append(f"bucket rows {bucket_returns.height} != {EXPECTED_BUCKET_ROWS}")
    if long_short.height != EXPECTED_LONG_SHORT_ROWS:
        failures.append(f"long-short rows {long_short.height} != {EXPECTED_LONG_SHORT_ROWS}")
    if int(manifest["duplicate_input_keys"].sum()) != 0:
        failures.append("duplicate input keys in dry-run manifest")
    if any(str(value).lower() != "success" for value in manifest["status"].to_list()):
        failures.append("non-success status in dry-run manifest")
    if failures:
        raise RuntimeError("; ".join(failures))


def summary_items(data: dict[str, pl.DataFrame]) -> dict[str, Any]:
    manifest = data["manifest"]
    validation = {row["item"]: row for row in records(data["validation_summary"])}
    v1_rows = manifest_row_count(data["v1_manifest"], V1_PANEL)
    v2_rows = manifest_row_count(data["v2_manifest"], V2_PANEL)
    panels = sorted(set(manifest["panel_name"].to_list()))
    months = manifest.select(["year", "month"]).unique().height
    attempted = int(manifest["n_characteristics_attempted"].max())
    feasible = int(manifest["n_characteristics_feasible"].max())
    infeasible = int(validation["infeasible_cases"]["observed"])
    return {
        "status": "PASS",
        "panels_evaluated": "; ".join(panels),
        "months": months,
        "characteristics_included": attempted,
        "characteristics_feasible": feasible,
        "infeasible_cases": infeasible,
        "diagnostic_bucket_rows": int(validation["bucket_return_rows"]["observed"]),
        "diagnostic_long_short_rows": int(validation["long_short_rows"]["observed"]),
        "v1_rows": v1_rows,
        "v2_rows": v2_rows,
        "production_outputs_created": False,
        "final_choices_made": False,
    }


def characteristic_decision_rows(data: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    char_review = [
        row for row in records(data["char_review"])
        if as_bool(row.get("included_flag"))
    ]
    v1_lookup = key_lookup(
        [row for row in records(data["long_short_review"]) if row["panel_name"] == V1_PANEL],
        "characteristic_name",
        "candidate_field",
    )
    v2_lookup = key_lookup(
        [row for row in records(data["long_short_review"]) if row["panel_name"] == V2_PANEL],
        "characteristic_name",
        "candidate_field",
    )
    robustness_lookup = key_lookup(records(data["robustness"]), "characteristic_name", "candidate_field")
    sensitivity_lookup = key_lookup(records(data["outcome_sensitivity"]), "panel_name", "characteristic_name", "candidate_field")
    rows: list[dict[str, Any]] = []
    for item in char_review:
        key = (item["characteristic_name"], item["candidate_field"])
        v1 = v1_lookup.get(key, {})
        v2 = v2_lookup.get(key, {})
        robust = robustness_lookup.get(key, {})
        sens_v1 = sensitivity_lookup.get((V1_PANEL, *key), {})
        sens_v2 = sensitivity_lookup.get((V2_PANEL, *key), {})
        outcome_sensitive = as_bool(sens_v1.get("outcome_sensitive_flag")) or as_bool(sens_v2.get("outcome_sensitive_flag"))
        v1_mean = as_float(v1.get("mean_q5_minus_q1_treasury_excess"))
        direction, rationale = candidate_direction(v1_mean, robust.get("robustness_classification"), outcome_sensitive)
        status = recommended_characteristic_status(robust.get("robustness_classification"), outcome_sensitive)
        rows.append(
            {
                "characteristic_name": item["characteristic_name"],
                "candidate_field": item["candidate_field"],
                "mapping_class": item["mapping_class"],
                "v1_mean_q5_minus_q1_treasury_excess": v1_mean,
                "v1_tstat": as_float(v1.get("tstat_q5_minus_q1_treasury_excess")),
                "v2_mean_q5_minus_q1_treasury_excess": as_float(v2.get("mean_q5_minus_q1_treasury_excess")),
                "v2_tstat": as_float(v2.get("tstat_q5_minus_q1_treasury_excess")),
                "v1_v2_robustness_class": robust.get("robustness_classification", ""),
                "sign_stability": "same_sign" if as_bool(robust.get("same_sign_flag")) else "sign_flip_or_ambiguous",
                "outcome_sensitivity_flag": outcome_sensitive,
                "candidate_sort_direction": direction,
                "direction_rationale": rationale,
                "recommended_status": status,
                "final_direction_choice_made": False,
                "notes": "candidate diagnostic recommendation only; no final direction chosen",
            }
        )
    return rows


def candidate_direction(v1_mean: float | None, robustness_class: Any, outcome_sensitive: bool) -> tuple[str, str]:
    if v1_mean is None or outcome_sensitive or robustness_class == "weak_both":
        return "ambiguous", "ambiguous"
    if v1_mean > 0:
        return "q5_minus_q1", "empirical_diagnostic_sign"
    if v1_mean < 0:
        return "q1_minus_q5", "empirical_diagnostic_sign"
    return "ambiguous", "ambiguous"


def recommended_characteristic_status(robustness_class: Any, outcome_sensitive: bool) -> str:
    if outcome_sensitive:
        return "hold_for_design_review"
    if robustness_class == "stable_same_sign":
        return "include_in_first_production_diagnostic"
    if robustness_class in {"v1_only_strong", "v2_only_strong"}:
        return "include_as_robustness"
    return "hold_for_design_review"


def outcome_decision_rows(data: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    outcome_design = records(data["outcome_design"])
    excess = records(data["table1_excess"])
    excess_lookup = key_lookup(excess, "panel", "excess_return_candidate")
    rows: list[dict[str, Any]] = []
    for outcome in [
        "total_return_candidate",
        "simple_rf1m_excess_return_candidate",
        "treasury_tenor_matched_excess_return_candidate",
    ]:
        v1 = next(row for row in outcome_design if row["panel"] == "v1" and row["outcome_field"] == outcome)
        v2 = next(row for row in outcome_design if row["panel"] == "v2" and row["outcome_field"] == outcome)
        table1 = table1_summary(outcome, excess_lookup)
        role = "leading_diagnostic" if outcome == LEADING_OUTCOME else ("robustness" if "excess" in outcome or outcome == "total_return_candidate" else "not_primary")
        rows.append(
            {
                "outcome_field": outcome,
                "table1_fit_summary": table1,
                "v1_nonmissing": v1["nonmissing_count"],
                "v2_nonmissing": v2["nonmissing_count"],
                "v1_mean": v1["mean"],
                "v2_mean": v2["mean"],
                "role": role,
                "final_choice_made": False,
                "notes": "candidate outcome only; no final outcome/excess choice",
            }
        )
    return rows


def table1_summary(outcome: str, excess_lookup: dict[tuple[Any, ...], dict[str, Any]]) -> str:
    if outcome == "treasury_tenor_matched_excess_return_candidate":
        v1 = excess_lookup.get(("v1", outcome), {})
        v2 = excess_lookup.get(("v2", outcome), {})
        return f"leading paired combined score; v1={v1.get('combined_total_rf_excess_score')}; v2={v2.get('combined_total_rf_excess_score')}"
    if outcome == "simple_rf1m_excess_return_candidate":
        v1 = excess_lookup.get(("v1", outcome), {})
        v2 = excess_lookup.get(("v2", outcome), {})
        return f"best full excess distribution, not best paired score; v1={v1.get('full_distribution_distance')}; v2={v2.get('full_distribution_distance')}"
    if outcome == "total_return_candidate":
        return "Table I total-return candidate retained as robustness outcome; not final"
    return "not available"


def dtd_decision_rows(data: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    readiness = records(data["dtd_readiness"])
    rows: list[dict[str, Any]] = []
    for field in ["annual_naive_dtd_candidate", "quarterly_naive_dtd_candidate"]:
        v1 = next(row for row in readiness if row["panel"] == "v1" and row["dtd_field"] == field)
        v2 = next(row for row in readiness if row["panel"] == "v2" and row["dtd_field"] == field)
        rows.append(
            {
                "dtd_field": field,
                "v1_availability": v1["nonmissing_count"],
                "v2_availability": v2["nonmissing_count"],
                "excluded_from_minimal_dry_run": True,
                "why_excluded": "minimal design intentionally excludes DTD; DTD remains candidate-only and final DTD choice is unset",
                "recommended_status": "include in broad_proxy_design robustness; not in minimal first diagnostic",
                "final_DTD_choice_made": False,
                "notes": "no full iterative Merton solver constructed",
            }
        )
    return rows


def next_design_rows(char_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    characteristics = "; ".join(f"{row['characteristic_name']}[{row['candidate_field']}]" for row in char_rows)
    return [
        {
            "design_name": NEXT_DESIGN,
            "primary_panel": V1_PANEL,
            "robustness_panel": V2_PANEL,
            "diagnostic_outcome": LEADING_OUTCOME,
            "bucket_scheme": "quintile",
            "sorting": "monthly rank",
            "characteristics": characteristics,
            "n_characteristics": len(char_rows),
            "sort_direction_plan": "report both q5-q1 and q1-q5 unless a direction is explicitly approved later",
            "scaling": "none",
            "winsorization_or_caps": "none",
            "final_return_choice_made": False,
            "final_excess_choice_made": False,
            "final_DTD_choice_made": False,
            "audit_diagnostic_status_only": True,
            "decisions_still_needed": (
                "whether to compute both directions; whether to include total/simple RF outcomes; "
                "whether to include annual/quarterly DTD in broad robustness; whether to use v1 only or v1+v2; "
                "whether to require paper-text direction support"
            ),
        }
    ]


def risk_rows() -> list[dict[str, Any]]:
    return [
        caveat("sample_panel_stance", "v1 sample closer to paper anchor, v2 Table I fit better", "document v1 primary and v2 robustness; do not promote v2 without approval"),
        caveat("static_history_screen", "min_history_36m is static/full-target-period", "document ex-post sample-availability provenance"),
        caveat("representative_bond_rule", "highest-coupon representative rule remains month-local but not explicitly paper-stated", "retain caveat and compare robustness if needed"),
        caveat("table1_gap", "remaining Table I return gap is documented", "avoid final portfolio claims until return-definition gap is reviewed"),
        caveat("missing_characteristics", "some paper characteristics are missing/not constructed", "document omissions or build separate audited features later"),
        caveat("proxy_characteristics", "several paper variables use proxies", "label proxy variables in any diagnostic table"),
        caveat("outcome_choice", "no final return/excess choice", "keep Treasury-matched excess diagnostic only until approved"),
        caveat("sort_direction", "no final sort directions", "report both q5-q1 and q1-q5 or approve directions explicitly"),
        caveat("scaling_winsorization", "no scaling/winsorization/cap decision", "do not apply transformations without separate approval"),
    ]


def caveat(name: str, risk: str, recommendation: str) -> dict[str, Any]:
    return {
        "risk_or_caveat": name,
        "description": risk,
        "severity": "design_review_required",
        "recommendation": recommendation,
        "final_choice_made": False,
    }


def summary_text(summary: dict[str, Any], robustness_counts: dict[str, int]) -> str:
    return f"""package_status=PASS
recommended_diagnostic_design={NEXT_DESIGN}
included_characteristics={summary['characteristics_included']}
leading_outcome_diagnostic={LEADING_OUTCOME}
v1_v2_robustness_summary={robustness_counts}
unresolved_design_choices=outcome; excess return; sort direction; scaling; winsorization/caps; DTD; v1/v2 production scope; paper-text direction support
production_outputs_written=False
final_choices_made=False
recommendation=use this package for human approval before any production managed-portfolio diagnostic run
"""


def memo_text(
    summary: dict[str, Any],
    char_rows: list[dict[str, Any]],
    outcome_rows: list[dict[str, Any]],
    dtd_rows: list[dict[str, Any]],
    robustness_counts: dict[str, int],
) -> str:
    strongest = sorted(char_rows, key=lambda row: abs(as_float(row["v1_mean_q5_minus_q1_treasury_excess"]) or 0), reverse=True)[:5]
    robust = [row for row in char_rows if row["v1_v2_robustness_class"] == "stable_same_sign"]
    sensitive = [row for row in char_rows if as_bool(row["outcome_sensitivity_flag"])]
    return f"""# TRACE Managed-Portfolio Design-Choice Memo

## Status

The audit-only managed-portfolio dry run is validated. Bucket-return rows
reconciled to {summary['diagnostic_bucket_rows']:,}; long-short rows reconciled
to {summary['diagnostic_long_short_rows']:,}; infeasible cases were
{summary['infeasible_cases']}. V1 remains primary and V2 remains robustness.

No production managed-portfolio returns were created. No final analysis-ready
panel, scaling, caps/winsorization, final return choice, final excess-return
choice, final sort direction, final DTD choice, row drops, source edits, v2
promotion, or full Merton solver was created.

## Strongest Diagnostics

Strongest v1 diagnostic long-short summaries by absolute q5-minus-q1 Treasury
excess:
{chr(10).join(f"- {row['characteristic_name']} / {row['candidate_field']}: {row['v1_mean_q5_minus_q1_treasury_excess']:.6f}" for row in strongest)}

Stable same-sign v1/v2 diagnostics: {len(robust)}. Robustness summary:
{robustness_counts}. Outcome-sensitive rows: {len(sensitive)}.

## Candidate Design

Recommended next diagnostic design: `{NEXT_DESIGN}`.

- v1 primary
- v2 robustness
- outcome: `{LEADING_OUTCOME}` as diagnostic only
- bucket scheme: quintile
- sorting: monthly rank
- characteristics: the 16 validated minimal design characteristic-field diagnostics
- sort direction: report both q5-q1 and q1-q5 unless explicitly approved later
- no scaling
- no winsorization/caps
- no final return or DTD choice

## Why This Is Not Final

The proposed design is still a diagnostic. It leaves final outcome selection,
final excess-return selection, final sort directions, transformations,
scaling, caps/winsorization, DTD inclusion, missing/proxy characteristic
handling, and paper-text direction support unresolved.
"""


def count_by(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        key = str(row.get(field, ""))
        counts[key] = counts.get(key, 0) + 1
    return counts


def main() -> None:
    data = load_inputs()
    validate_inputs(data)

    summary = summary_items(data)
    char_rows = characteristic_decision_rows(data)
    outcome_rows = outcome_decision_rows(data)
    dtd_rows = dtd_decision_rows(data)
    next_design = next_design_rows(char_rows)
    risks = risk_rows()
    robustness_counts = count_by(char_rows, "v1_v2_robustness_class")

    write_text(OUTPUT_DIR / "managed_portfolio_design_choice_summary.txt", summary_text(summary, robustness_counts))
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_characteristic_decision_table.csv",
        char_rows,
        [
            "characteristic_name",
            "candidate_field",
            "mapping_class",
            "v1_mean_q5_minus_q1_treasury_excess",
            "v1_tstat",
            "v2_mean_q5_minus_q1_treasury_excess",
            "v2_tstat",
            "v1_v2_robustness_class",
            "sign_stability",
            "outcome_sensitivity_flag",
            "candidate_sort_direction",
            "direction_rationale",
            "recommended_status",
            "final_direction_choice_made",
            "notes",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_outcome_decision_table.csv",
        outcome_rows,
        [
            "outcome_field",
            "table1_fit_summary",
            "v1_nonmissing",
            "v2_nonmissing",
            "v1_mean",
            "v2_mean",
            "role",
            "final_choice_made",
            "notes",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_dtd_decision_table.csv",
        dtd_rows,
        [
            "dtd_field",
            "v1_availability",
            "v2_availability",
            "excluded_from_minimal_dry_run",
            "why_excluded",
            "recommended_status",
            "final_DTD_choice_made",
            "notes",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_next_diagnostic_design.csv",
        next_design,
        [
            "design_name",
            "primary_panel",
            "robustness_panel",
            "diagnostic_outcome",
            "bucket_scheme",
            "sorting",
            "characteristics",
            "n_characteristics",
            "sort_direction_plan",
            "scaling",
            "winsorization_or_caps",
            "final_return_choice_made",
            "final_excess_choice_made",
            "final_DTD_choice_made",
            "audit_diagnostic_status_only",
            "decisions_still_needed",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_risk_caveat_register.csv",
        risks,
        ["risk_or_caveat", "description", "severity", "recommendation", "final_choice_made"],
    )
    write_text(
        OUTPUT_DIR / "managed_portfolio_design_choice_memo.md",
        memo_text(summary, char_rows, outcome_rows, dtd_rows, robustness_counts),
    )

    unresolved = "outcome, excess return, sort direction, scaling, winsorization/caps, DTD, v1/v2 scope"
    print("TRACE managed-portfolio design-choice package complete")
    print("package_status=PASS")
    print(f"recommended_diagnostic_design={NEXT_DESIGN}")
    print(f"included_characteristics={len(char_rows)}")
    print(f"leading_outcome_diagnostic={LEADING_OUTCOME}")
    print(f"v1_v2_robustness_summary={robustness_counts}")
    print(f"unresolved_design_choices={unresolved}")
    print("recommendation=use this package for human approval before any production managed-portfolio diagnostic run")


if __name__ == "__main__":
    main()
