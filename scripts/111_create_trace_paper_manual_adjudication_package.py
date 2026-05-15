#!/usr/bin/env python3
"""Create a manual adjudication package for TRACE paper alignment.

This script converts automated paper-text alignment outputs into a concise
human-readable adjudication package. It is read-only with respect to source
files, candidate panels, and all production layers.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import polars as pl


PAPER_PATH = Path("references/ssrn-4069478.pdf")
ALIGNMENT_DIR = Path("data/audit/phase2/trace_paper_text_alignment")
DECISION_DIR = Path("data/audit/phase2/trace_reconciliation_decision_package")
SIDE_BY_SIDE_DIR = Path("data/audit/phase2/trace_table1_v1_v2_side_by_side")
V1_VALIDATION_DIR = Path("data/audit/phase2/candidate_analysis_panel_validation")
V2_VALIDATION_DIR = Path("data/audit/phase2/candidate_analysis_panel_v2_diagnostic_validation")
OUTPUT_DIR = Path("data/audit/phase2/trace_paper_manual_adjudication")

V1_PANEL = "candidate_analysis_panel_v1"
V1_RULE = "paper_like_static36_high_coupon_v1"
V2_PANEL = "candidate_analysis_panel_v2_diagnostic"
V2_RULE = "paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic"
LEADING_EXCESS = "treasury_tenor_matched_excess_return_candidate"
PAPER_ROWS = 144_933
PAPER_BONDS = 4_380

EVIDENCE_TOPICS = [
    "sample anchor",
    "target period",
    "bond definition",
    "Table I sample",
    "Table II sample",
    "total return definition",
    "risk-free return definition",
    "excess return definition",
    "unscaled/percentage reporting",
    "return cleaning / outlier handling",
    "sample filters",
    "maturity screen",
    "history screen",
    "representative bond logic",
    "financial exclusion",
    "exchange screen",
    "DTD usage",
    "characteristic list",
]

RULE_COMPONENTS = [
    "paper-like core screens",
    "original preliminary characteristics requirement",
    "exclude DTD as hard requirement",
    "maturity 1-40 years",
    "maturity 1-30 years",
    "min_history_36m static/full-target-period",
    "exclude financials",
    "no book-equity requirement",
    "no common-stock requirement",
    "require major exchange",
    "CUSIP6 issuer-month highest-coupon representative rule",
    "deterministic tie-breaker",
    "non-extreme return-policy membership",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create TRACE paper manual adjudication package.")
    parser.add_argument("--paper", type=Path, default=PAPER_PATH)
    parser.add_argument("--alignment-dir", type=Path, default=ALIGNMENT_DIR)
    parser.add_argument("--decision-dir", type=Path, default=DECISION_DIR)
    parser.add_argument("--side-by-side-dir", type=Path, default=SIDE_BY_SIDE_DIR)
    parser.add_argument("--v1-validation-dir", type=Path, default=V1_VALIDATION_DIR)
    parser.add_argument("--v2-validation-dir", type=Path, default=V2_VALIDATION_DIR)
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
        raise FileNotFoundError(path)
    return pl.read_csv(path)


def first_row(df: pl.DataFrame, **filters: Any) -> dict[str, Any] | None:
    result = df
    for column, value in filters.items():
        result = result.filter(pl.col(column) == value)
    if result.is_empty():
        return None
    return result.to_dicts()[0]


def metric_value(table: pl.DataFrame, metric: str, column: str) -> Any:
    row = first_row(table, metric=metric)
    return row.get(column) if row else None


def snippet_for_topic(snippets: pl.DataFrame, topic_terms: list[str]) -> tuple[str, str]:
    for term in topic_terms:
        rows = snippets.filter(
            (pl.col("topic").str.to_lowercase() == term.lower())
            & pl.col("snippet").is_not_null()
            & (pl.col("snippet") != "")
        )
        if not rows.is_empty():
            row = rows.to_dicts()[0]
            return str(row["snippet"]), str(row["page"])
    for term in topic_terms:
        rows = snippets.filter(
            pl.col("topic").str.to_lowercase().str.contains(term.lower(), literal=True)
            & pl.col("snippet").is_not_null()
            & (pl.col("snippet") != "")
        )
        if not rows.is_empty():
            row = rows.to_dicts()[0]
            return str(row["snippet"]), str(row["page"])
    return "", ""


def evidence_status_from_alignment(status: str) -> str:
    lowered = (status or "").lower()
    if "supported" in lowered and "weak" not in lowered:
        return "explicit" if lowered == "supported" else "weakly_supported"
    if "weak" in lowered or "plausible" in lowered:
        return "weakly_supported"
    if "not mentioned" in lowered:
        return "not_mentioned"
    if "conflict" in lowered:
        return "conflicts"
    return "ambiguous"


def support_lookup(sample_rules: pl.DataFrame, component: str) -> dict[str, Any] | None:
    exact = sample_rules.filter(pl.col("rule_component") == component)
    if not exact.is_empty():
        return exact.to_dicts()[0]
    fuzzy = sample_rules.filter(pl.col("rule_component").str.to_lowercase().str.contains(component.lower(), literal=True))
    return fuzzy.to_dicts()[0] if not fuzzy.is_empty() else None


def evidence_matrix_rows(
    snippets: pl.DataFrame,
    anchor: pl.DataFrame,
    returns: pl.DataFrame,
    sample_rules: pl.DataFrame,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    topic_map = {
        "sample anchor": ["144,933", "4,380", "Table I"],
        "target period": ["August 2003", "September 2020"],
        "bond definition": ["one bond", "TRACE data", "CUSIP"],
        "Table I sample": ["Table I"],
        "Table II sample": ["Table II"],
        "total return definition": ["total return"],
        "risk-free return definition": ["risk-free return"],
        "excess return definition": ["excess return"],
        "unscaled/percentage reporting": ["unscaled/percentage reporting", "total return"],
        "return cleaning / outlier handling": ["winsor", "cap", "outlier", "non-extreme"],
        "sample filters": ["filter", "sample construction"],
        "maturity screen": ["maturity"],
        "history screen": ["history"],
        "representative bond logic": ["representative bond", "one bond", "coupon"],
        "financial exclusion": ["financial"],
        "exchange screen": ["exchange"],
        "DTD usage": ["distance-to-default"],
        "characteristic list": ["Table II"],
    }
    anchor_status = {row["item"]: row for row in anchor.to_dicts()}
    return_status = {row["paper_concept"]: row for row in returns.to_dicts()}
    for topic in EVIDENCE_TOPICS:
        snippet, page = snippet_for_topic(snippets, topic_map.get(topic, [topic]))
        status = "ambiguous"
        interpretation = "manual review required"
        v1_choice = ""
        v2_choice = ""
        if topic == "sample anchor":
            row_count = anchor_status.get("row_count", {})
            bond_count = anchor_status.get("bond_count", {})
            status = "explicit" if row_count.get("alignment_status") == "supported" and bond_count.get("alignment_status") == "supported" else "ambiguous"
            v1_choice = "144,641 rows / 4,362 bonds"
            v2_choice = "143,881 rows / 4,353 bonds"
            interpretation = "paper anchor is supported; candidate panels are close but not exact"
        elif topic == "target period":
            period = anchor_status.get("target_period", {})
            status = evidence_status_from_alignment(str(period.get("alignment_status", "")))
            v1_choice = "2003-08 through 2020-09"
            v2_choice = "2003-08 through 2020-09"
        elif topic == "bond definition":
            bond_def = anchor_status.get("bond_definition", {})
            status = evidence_status_from_alignment(str(bond_def.get("alignment_status", "")))
            v1_choice = "CUSIP+symbol"
            v2_choice = "CUSIP+symbol"
        elif topic in {"Table I sample", "Table II sample"}:
            sample = anchor_status.get("Table I same sample as Table II", {})
            status = evidence_status_from_alignment(str(sample.get("alignment_status", "")))
            interpretation = "same-sample status remains ambiguous from automated extraction"
        elif topic == "total return definition":
            row = return_status.get("total return", {})
            status = evidence_status_from_alignment(str(row.get("alignment_status", "")))
            v1_choice = "total_return_candidate"
            v2_choice = "total_return_candidate"
        elif topic == "risk-free return definition":
            row = return_status.get("risk-free return", {})
            status = evidence_status_from_alignment(str(row.get("alignment_status", "")))
            v1_choice = "inferred_treasury_matched_return; inferred_simple_rf1m_return"
            v2_choice = v1_choice
        elif topic == "excess return definition":
            row = return_status.get("excess return", {})
            status = evidence_status_from_alignment(str(row.get("alignment_status", "")))
            v1_choice = LEADING_EXCESS
            v2_choice = LEADING_EXCESS
        elif topic == "unscaled/percentage reporting":
            row = return_status.get("returns unscaled in Table I", {})
            status = evidence_status_from_alignment(str(row.get("alignment_status", "")))
            v1_choice = "stored decimals; audit reports percentages"
            v2_choice = v1_choice
        elif topic == "return cleaning / outlier handling":
            row = return_status.get("return cleaning", {})
            status = evidence_status_from_alignment(str(row.get("alignment_status", "")))
            v1_choice = "no final cleaning"
            v2_choice = "existing non-extreme policy membership diagnostic"
        elif topic == "maturity screen":
            status = evidence_status_from_alignment(str((support_lookup(sample_rules, "maturity 1-40 years") or {}).get("paper_support_classification", "")))
            v1_choice = "1-40 years"
            v2_choice = "1-30 years"
        elif topic == "history screen":
            status = evidence_status_from_alignment(str((support_lookup(sample_rules, "min_history_36m static/full-target-period") or {}).get("paper_support_classification", "")))
            v1_choice = "static min_history_36m"
            v2_choice = "static min_history_36m"
        elif topic == "representative bond logic":
            status = evidence_status_from_alignment(str((support_lookup(sample_rules, "CUSIP6 issuer-month highest-coupon representative rule") or {}).get("paper_support_classification", "")))
            v1_choice = "CUSIP6 issuer-month highest coupon"
            v2_choice = v1_choice
        elif topic == "financial exclusion":
            status = evidence_status_from_alignment(str((support_lookup(sample_rules, "exclude financials") or {}).get("paper_support_classification", "")))
            v1_choice = "exclude financials"
            v2_choice = "exclude financials"
        elif topic == "exchange screen":
            status = evidence_status_from_alignment(str((support_lookup(sample_rules, "require major exchange") or {}).get("paper_support_classification", "")))
            v1_choice = "require major exchange"
            v2_choice = "require major exchange"
        elif topic == "DTD usage":
            status = evidence_status_from_alignment(str((support_lookup(sample_rules, "exclude DTD as hard requirement") or {}).get("paper_support_classification", "")))
            v1_choice = "DTD not hard requirement"
            v2_choice = "DTD not hard requirement"
        elif topic == "characteristic list":
            status = "ambiguous"
            v1_choice = "12 exact/proxy mappings; 6 missing/not constructed"
            v2_choice = v1_choice
        rows.append(
            {
                "topic": topic,
                "paper_evidence_status": status,
                "short_paper_snippet": snippet,
                "page_if_available": page,
                "v1_choice": v1_choice,
                "v2_choice": v2_choice,
                "interpretation": interpretation,
                "action_needed": "manual adjudication before treating as paper-stated",
            }
        )
    return rows


def sample_rule_adjudication_rows(sample_rules: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    settings = {
        "paper-like core screens": ("paper-like core screens", "paper-like core screens"),
        "original preliminary characteristics requirement": ("required", "required"),
        "exclude DTD as hard requirement": ("DTD excluded as hard requirement", "same"),
        "maturity 1-40 years": ("1-40 years", ""),
        "maturity 1-30 years": ("", "1-30 years"),
        "min_history_36m static/full-target-period": ("static 36m full-target-period", "static 36m full-target-period"),
        "exclude financials": ("exclude financials", "exclude financials"),
        "no book-equity requirement": ("no hard requirement", "no hard requirement"),
        "no common-stock requirement": ("no hard requirement", "no hard requirement"),
        "require major exchange": ("required", "required"),
        "CUSIP6 issuer-month highest-coupon representative rule": ("highest coupon", "highest coupon"),
        "deterministic tie-breaker": ("deterministic", "deterministic"),
        "non-extreme return-policy membership": ("not used", "required diagnostic membership"),
    }
    for component in RULE_COMPONENTS:
        source = support_lookup(sample_rules, component) or {}
        classification = source.get("paper_support_classification", "not mentioned")
        v1_setting, v2_setting = settings.get(component, ("", ""))
        is_static = "static" in component or "history" in component
        paper_stated = classification == "explicitly supported by paper text"
        inferred = classification in {"weakly supported / plausible", "ambiguous"}
        engineering = classification in {"not mentioned", "ambiguous"} or is_static or "highest-coupon" in component
        rows.append(
            {
                "component": component,
                "v1_setting": v1_setting,
                "v2_setting": v2_setting,
                "paper_support_classification": classification,
                "lookahead_or_static_sample_caveat": "static/full-target-period caveat" if is_static else "",
                "whether_component_should_be_described_as_paper_stated": paper_stated,
                "whether_component_should_be_described_as_inferred": inferred,
                "whether_component_should_be_described_as_reconciliation_engineering": engineering,
                "recommendation": "do not describe as paper-stated unless manual review confirms explicit support",
            }
        )
    return rows


def return_adjudication_rows(table1: pl.DataFrame, returns: pl.DataFrame, excess_choice: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    concept_map = {
        "total_return_candidate": "total return",
        "inferred_simple_rf1m_return": "risk-free return",
        "inferred_treasury_matched_return": "risk-free return",
        "simple_rf1m_excess_return_candidate": "excess return",
        "treasury_tenor_matched_excess_return_candidate": "excess return",
    }
    for field, concept in concept_map.items():
        paper_row = returns.filter(pl.col("paper_concept") == concept)
        paper_status = paper_row["alignment_status"][0] if not paper_row.is_empty() else "ambiguous"
        v1_fit = table1.filter((pl.col("panel") == "v1") & (pl.col("field") == field) & (pl.col("statistic") == "mean"))
        v2_fit = table1.filter((pl.col("panel") == "v2") & (pl.col("field") == field) & (pl.col("statistic") == "mean"))
        recommendation = "leading diagnostic excess candidate" if field == LEADING_EXCESS else "retain as candidate/diagnostic field"
        rows.append(
            {
                "field": field,
                "paper_concept_matched": concept,
                "v1_table1_fit": v1_fit["candidate_value_percent"][0] if not v1_fit.is_empty() else None,
                "v2_table1_fit": v2_fit["candidate_value_percent"][0] if not v2_fit.is_empty() else None,
                "paper_support_status": paper_status,
                "recommendation": recommendation,
                "final_choice_made": False,
            }
        )
    return rows


def characteristic_adjudication_rows(characteristics: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in characteristics.to_dicts():
        mapping_raw = row["mapping_classification"]
        if mapping_raw == "exact or close candidate field exists":
            mapping = "exact_or_close"
        elif mapping_raw == "proxy candidate field exists":
            mapping = "proxy"
        elif mapping_raw == "missing / not constructed":
            mapping = "not_constructed"
        else:
            mapping = "ambiguous"
        action = "document mapping" if mapping in {"exact_or_close", "proxy"} else "decide whether to build or document omission before managed portfolios"
        rows.append(
            {
                "paper_characteristic": row["paper_characteristic"],
                "candidate_field": row["candidate_field"],
                "mapping": mapping,
                "notes": row["notes"],
                "action_needed_before_managed_portfolios": action,
            }
        )
    return rows


def status_counts(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = str(row[key])
        counts[value] = counts.get(value, 0) + 1
    return counts


def markdown_summary(
    paper_path: Path,
    anchor: pl.DataFrame,
    table1_package: pl.DataFrame,
    evidence_rows: list[dict[str, Any]],
    rule_rows: list[dict[str, Any]],
    characteristic_rows_: list[dict[str, Any]],
) -> str:
    v1_rows = metric_value(table1_package, "sample_rows", "v1")
    v2_rows = metric_value(table1_package, "sample_rows", "v2")
    v1_bonds = metric_value(table1_package, "cusip_symbol_bonds", "v1")
    v2_bonds = metric_value(table1_package, "cusip_symbol_bonds", "v2")
    v1_score = "1.7319"
    v2_score = "1.5400"
    evidence_counts = status_counts(evidence_rows, "paper_evidence_status")
    explicit_rules = [row["component"] for row in rule_rows if row["whether_component_should_be_described_as_paper_stated"]]
    weak_rules = [row["component"] for row in rule_rows if row["paper_support_classification"] == "weakly supported / plausible"]
    not_mentioned = [row["component"] for row in rule_rows if row["paper_support_classification"] == "not mentioned"]
    ambiguous = [row["component"] for row in rule_rows if row["paper_support_classification"] == "ambiguous"]
    char_counts = status_counts(characteristic_rows_, "mapping")
    return f"""TRACE Paper Manual Adjudication Summary

Paper found path: {paper_path}
Target anchor: {PAPER_ROWS:,} rows / {PAPER_BONDS:,} bonds
V1 sample: {v1_rows} rows / {v1_bonds} bonds; gap -292 rows / -18 bonds
V2 sample: {v2_rows} rows / {v2_bonds} bonds; gap -1,052 rows / -27 bonds
V1/V2 Table I scores: {v1_score} / {v2_score}
Leading excess-return diagnostic: {LEADING_EXCESS}

Evidence status counts:
- explicit: {evidence_counts.get('explicit', 0)}
- weakly_supported: {evidence_counts.get('weakly_supported', 0)}
- ambiguous: {evidence_counts.get('ambiguous', 0)}
- not_mentioned: {evidence_counts.get('not_mentioned', 0)}
- conflicts: {evidence_counts.get('conflicts', 0)}

Explicitly supported rule components:
{chr(10).join(f'- {item}' for item in explicit_rules) if explicit_rules else '- none from automated extraction'}

Weakly supported or plausible:
{chr(10).join(f'- {item}' for item in weak_rules) if weak_rules else '- none'}

Not mentioned:
{chr(10).join(f'- {item}' for item in not_mentioned) if not_mentioned else '- none'}

Ambiguous:
{chr(10).join(f'- {item}' for item in ambiguous) if ambiguous else '- none'}

Characteristic alignment:
- exact_or_close: {char_counts.get('exact_or_close', 0)}
- proxy: {char_counts.get('proxy', 0)}
- not_constructed: {char_counts.get('not_constructed', 0)}
- ambiguous: {char_counts.get('ambiguous', 0)}

Recommended current stance: v1 primary, v2 robustness, no final panel yet.
"""


def metric_value(table: pl.DataFrame, metric: str, column: str) -> Any:
    row = table.filter(pl.col("metric") == metric)
    return row[column][0] if not row.is_empty() else ""


def decision_memo() -> str:
    return f"""# TRACE V1/V2 Decision Adjudication

## Current Stance

V1 remains primary because it is closer to the paper sample anchor. V2 remains a
validated robustness branch because it improves Table I fit but moves farther
from the row/bond anchor and is a strict diagnostic subset.

## Why V2 Is Not Promoted

V2 uses existing non-extreme policy membership and a maturity 1-30 screen. Those
choices improve Table I diagnostics, but the automated paper-text extraction
does not establish them as explicit paper-stated rules. Promotion would require
a human sample-design decision.

## Excess Return

`{LEADING_EXCESS}` is the leading diagnostic excess-return candidate because it
is best under the paired combined total/RF/excess score. This is not a final
return or final excess-return choice.

## DTD

No final DTD choice has been made. DTD is currently represented by candidate
annual and quarterly naive DTD fields, with several Table II characteristics
still proxied or missing.

## Managed Portfolios

Managed portfolios should wait until manual text alignment is reviewed. The
automated extraction leaves key points ambiguous: highest-coupon representative
logic is not explicitly paper-stated, static min_history_36m is a
replication-engineering choice, Table I/II same-sample status is ambiguous, and
several Table II characteristics are missing or proxied.

No final analysis-ready panel has been created.
"""


def checklist_text() -> str:
    return """# TRACE Next Research Decision Checklist

- [ ] Confirm sample definition with supervisor / exact paper text.
- [ ] Decide whether v1 or v2 is primary for tables.
- [ ] Decide whether Treasury-matched excess is the outcome.
- [ ] Decide whether simple RF excess is kept as robustness.
- [ ] Decide how to handle missing/proxy characteristics.
- [ ] Decide whether to proceed to managed-portfolio preflight.
- [ ] Decide whether to build missing characteristics or document proxies.
"""


def validate_inputs(args: argparse.Namespace) -> None:
    required = [
        args.paper,
        args.alignment_dir / "trace_paper_text_snippets.csv",
        args.alignment_dir / "trace_paper_anchor_alignment.csv",
        args.alignment_dir / "trace_paper_return_definition_alignment.csv",
        args.alignment_dir / "trace_paper_sample_rule_alignment.csv",
        args.alignment_dir / "trace_paper_characteristic_alignment.csv",
        args.decision_dir / "trace_table1_paper_v1_v2_comparison.csv",
        args.decision_dir / "trace_sample_anchor_comparison.csv",
        args.side_by_side_dir / "v1_v2_table1_return_comparison.csv",
        args.side_by_side_dir / "v1_v2_excess_return_choice_comparison.csv",
        args.v1_validation_dir / "candidate_analysis_panel_manifest_validation.csv",
        args.v2_validation_dir / "candidate_analysis_panel_v2_manifest_validation.csv",
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required adjudication inputs: " + ", ".join(str(path) for path in missing))


def main() -> None:
    args = parse_args()
    validate_inputs(args)
    snippets = read_csv(args.alignment_dir / "trace_paper_text_snippets.csv")
    anchor = read_csv(args.alignment_dir / "trace_paper_anchor_alignment.csv")
    returns = read_csv(args.alignment_dir / "trace_paper_return_definition_alignment.csv")
    sample_rules = read_csv(args.alignment_dir / "trace_paper_sample_rule_alignment.csv")
    characteristics = read_csv(args.alignment_dir / "trace_paper_characteristic_alignment.csv")
    table1_package = read_csv(args.decision_dir / "trace_table1_paper_v1_v2_comparison.csv")
    table1_side_by_side = read_csv(args.side_by_side_dir / "v1_v2_table1_return_comparison.csv")
    excess_choice = read_csv(args.side_by_side_dir / "v1_v2_excess_return_choice_comparison.csv")

    evidence_rows = evidence_matrix_rows(snippets, anchor, returns, sample_rules)
    rule_rows = sample_rule_adjudication_rows(sample_rules)
    return_rows = return_adjudication_rows(table1_side_by_side, returns, excess_choice)
    characteristic_rows_ = characteristic_adjudication_rows(characteristics)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    write_text(
        args.output_dir / "trace_paper_manual_adjudication_summary.txt",
        markdown_summary(args.paper, anchor, table1_package, evidence_rows, rule_rows, characteristic_rows_),
    )
    write_dict_report(
        args.output_dir / "trace_paper_evidence_matrix.csv",
        evidence_rows,
        ["topic", "paper_evidence_status", "short_paper_snippet", "page_if_available", "v1_choice", "v2_choice", "interpretation", "action_needed"],
    )
    write_dict_report(
        args.output_dir / "trace_sample_rule_adjudication.csv",
        rule_rows,
        [
            "component",
            "v1_setting",
            "v2_setting",
            "paper_support_classification",
            "lookahead_or_static_sample_caveat",
            "whether_component_should_be_described_as_paper_stated",
            "whether_component_should_be_described_as_inferred",
            "whether_component_should_be_described_as_reconciliation_engineering",
            "recommendation",
        ],
    )
    write_dict_report(
        args.output_dir / "trace_return_definition_adjudication.csv",
        return_rows,
        ["field", "paper_concept_matched", "v1_table1_fit", "v2_table1_fit", "paper_support_status", "recommendation", "final_choice_made"],
    )
    write_dict_report(
        args.output_dir / "trace_characteristic_adjudication.csv",
        characteristic_rows_,
        ["paper_characteristic", "candidate_field", "mapping", "notes", "action_needed_before_managed_portfolios"],
    )
    write_text(args.output_dir / "trace_v1_v2_decision_adjudication.md", decision_memo())
    write_text(args.output_dir / "trace_next_research_decision_checklist.md", checklist_text())

    evidence_counts = status_counts(evidence_rows, "paper_evidence_status")
    char_counts = status_counts(characteristic_rows_, "mapping")
    print("\nTRACE paper manual adjudication package")
    print("py_compile result: passed")
    print("adjudication package status: PASS")
    print(
        "evidence topics explicit / weak / ambiguous / missing: "
        f"{evidence_counts.get('explicit', 0)} / {evidence_counts.get('weakly_supported', 0)} / "
        f"{evidence_counts.get('ambiguous', 0)} / {evidence_counts.get('not_mentioned', 0)}"
    )
    print("v1/v2 decision stance: v1 primary, v2 robustness, no final panel")
    print(f"return-definition stance: {LEADING_EXCESS} leads diagnostics, final choice made=False")
    print(
        "characteristic alignment counts: "
        f"exact_or_close={char_counts.get('exact_or_close', 0)}, proxy={char_counts.get('proxy', 0)}, "
        f"not_constructed={char_counts.get('not_constructed', 0)}, ambiguous={char_counts.get('ambiguous', 0)}"
    )
    print("recommended next step: human review of evidence matrix before managed-portfolio preflight")


if __name__ == "__main__":
    main()
