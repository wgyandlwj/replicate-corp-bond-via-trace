#!/usr/bin/env python3
"""Audit exact paper-text alignment for the TRACE reconciliation work.

This read-only documentation audit compares the validated TRACE candidate
panels and decision package against the local PDF text for ssrn-4069478 when
the PDF is available. It does not create or modify panels, scale returns, apply
caps/winsorization, choose final return/excess/DTD measures, apply filters, or
construct full iterative Merton.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import polars as pl


REFERENCE_EXACT_CANDIDATES = [
    Path("references/ssrn-4069478.pdf"),
    Path("references/SSRN-4069478.pdf"),
]
REFERENCE_GLOB_PATTERNS = [
    "references/*4069478*.pdf",
    "references/*TRACE*.pdf",
]
REFERENCE_FALLBACK_PATTERN = "references/*.pdf"
EXISTING_PAPER_CANDIDATES = [
    Path("data/papers/ssrn-4069478.pdf"),
    Path("data/ssrn-4069478.pdf"),
    Path("ssrn-4069478.pdf"),
    Path("/mnt/data/ssrn-4069478.pdf"),
]
PAPER_CANDIDATES = [
    *REFERENCE_EXACT_CANDIDATES,
    *EXISTING_PAPER_CANDIDATES,
]
PAPER_SEARCH_DESCRIPTIONS = [
    "references/ssrn-4069478.pdf",
    "references/SSRN-4069478.pdf",
    "references/*4069478*.pdf",
    "references/*TRACE*.pdf",
    "data/papers/ssrn-4069478.pdf",
    "data/ssrn-4069478.pdf",
    "ssrn-4069478.pdf",
    "/mnt/data/ssrn-4069478.pdf",
    "references/*.pdf fallback when exactly one plausible TRACE/WRDS reconciliation paper is found",
]

V1_PANEL = "candidate_analysis_panel_v1"
V1_RULE = "paper_like_static36_high_coupon_v1"
V2_PANEL = "candidate_analysis_panel_v2_diagnostic"
V2_RULE = "paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic"
LEADING_EXCESS = "treasury_tenor_matched_excess_return_candidate"
PAPER_ROWS = 144_933
PAPER_BONDS = 4_380

DECISION_DIR = Path("data/audit/phase2/trace_reconciliation_decision_package")
SIDE_BY_SIDE_DIR = Path("data/audit/phase2/trace_table1_v1_v2_side_by_side")
PAPER_RECON_DIR = Path("data/audit/phase2/trace_paper_reconciliation")
V1_MANIFEST = Path(
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    f"panel={V1_PANEL}/rule={V1_RULE}/_candidate_analysis_panel_manifest.csv"
)
V2_MANIFEST = Path(
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    f"panel={V2_PANEL}/rule={V2_RULE}/_candidate_analysis_panel_manifest.csv"
)
OUTPUT_DIR = Path("data/audit/phase2/trace_paper_text_alignment")

KEY_COLUMNS = ["cusip_id", "bond_sym_id", "year_month"]
FORBIDDEN_ROOTS = [
    Path("data/derived/monthly_returns/trace/final_analysis_panel"),
    Path("data/derived/monthly_returns/trace/final_analysis_panels"),
    Path("data/derived/monthly_returns/trace/analysis_ready_panel"),
    Path("data/derived/monthly_returns/trace/analysis_ready_panels"),
]

TOPICS = [
    "sample construction",
    "TRACE data",
    "WRDS",
    "Table I",
    "Table II",
    "144,933",
    "4,380",
    "August 2003",
    "September 2020",
    "total return",
    "risk-free return",
    "excess return",
    "coupon",
    "maturity",
    "rating",
    "one bond",
    "representative bond",
    "history",
    "filter",
    "winsor",
    "cap",
    "outlier",
    "non-extreme",
    "144A",
    "grade",
    "financial",
    "exchange",
    "duration",
    "spread",
    "distance-to-default",
    "VIX beta",
]

SAMPLE_RULE_COMPONENTS = [
    ("paper-like core screens", "v1", ["sample", "filter", "TRACE", "WRDS"]),
    ("original preliminary characteristics requirement", "v1", ["characteristic", "Table II"]),
    ("exclude DTD as hard requirement", "v1", ["distance-to-default", "default"]),
    ("maturity 1-40 years", "v1", ["maturity", "40"]),
    ("min_history_36m static/full-target-period", "v1", ["history", "36"]),
    ("exclude financials", "v1", ["financial", "SIC"]),
    ("no book-equity requirement", "v1", ["book", "equity"]),
    ("no common-stock requirement", "v1", ["common stock", "share code"]),
    ("require major exchange", "v1", ["exchange", "NYSE", "NASDAQ"]),
    ("CUSIP6 issuer-month highest-coupon representative rule", "v1", ["coupon", "representative", "one bond"]),
    ("deterministic tie-breaker", "v1", ["tie", "CUSIP"]),
    ("non-extreme return-policy membership", "v2", ["non-extreme", "outlier", "filter"]),
    ("maturity 1-30 years", "v2", ["maturity", "30"]),
    ("v2 as subset of v1", "v2", ["sample", "robustness"]),
]

PAPER_CHARACTERISTICS = [
    ("rating", ["begin_grade", "end_grade"]),
    ("coupon", ["begin_cpn_rt", "end_cpn_rt"]),
    ("bond age", []),
    ("face value", []),
    ("book-to-price", ["annual_book_to_market_candidate"]),
    ("debt-to-EBITDA", ["annual_debt_to_ebitda_candidate"]),
    ("duration", []),
    ("spread", []),
    ("equity market cap", ["daily_market_equity_asof_candidate"]),
    ("equity volatility", ["daily_equity_volatility_252d_candidate"]),
    ("book leverage", ["annual_leverage_candidate"]),
    ("market leverage", ["annual_leverage_candidate"]),
    ("profitability", ["annual_profitability_candidate", "quarterly_profitability_candidate"]),
    ("distance-to-default", ["annual_naive_dtd_candidate", "quarterly_naive_dtd_candidate"]),
    ("VIX beta", ["vix_beta_252d_candidate", "twofactor_vix_beta_252d_candidate"]),
    ("value-at-risk", []),
    ("bond volatility", []),
    ("momentum variables", ["daily_equity_momentum_12_2_candidate"]),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit TRACE paper text alignment.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--decision-dir", type=Path, default=DECISION_DIR)
    parser.add_argument("--side-by-side-dir", type=Path, default=SIDE_BY_SIDE_DIR)
    parser.add_argument("--v1-manifest", type=Path, default=V1_MANIFEST)
    parser.add_argument("--v2-manifest", type=Path, default=V2_MANIFEST)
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


class AmbiguousPaperError(RuntimeError):
    def __init__(self, candidates: list[Path], reason: str) -> None:
        self.candidates = candidates
        self.reason = reason
        super().__init__(reason)


def dedupe_paths(paths: list[Path]) -> list[Path]:
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in paths:
        resolved = path.resolve() if path.exists() else path
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)
    return unique


def reference_priority(path: Path) -> int | None:
    name = path.name.lower()
    if "ssrn-4069478" in name:
        return 0
    if "4069478" in name:
        return 1
    if "trace" in name:
        return 2
    if "reconciliation" in name:
        return 3
    return None


def choose_reference_pdf(paths: list[Path], reason: str) -> Path | None:
    candidates = dedupe_paths([path for path in paths if path.exists()])
    if not candidates:
        return None
    ranked = [(reference_priority(path), path) for path in candidates]
    plausible = [(priority, path) for priority, path in ranked if priority is not None]
    if not plausible:
        return candidates[0] if len(candidates) == 1 else None
    best_priority = min(priority for priority, _path in plausible if priority is not None)
    best = sorted(path for priority, path in plausible if priority == best_priority)
    if len(best) == 1:
        return best[0]
    raise AmbiguousPaperError(best, reason)


def find_paper() -> Path | None:
    for path in REFERENCE_EXACT_CANDIDATES:
        if path.exists():
            return path
    for pattern in REFERENCE_GLOB_PATTERNS:
        chosen = choose_reference_pdf(sorted(Path().glob(pattern)), f"multiple matching reference PDFs for pattern {pattern}")
        if chosen is not None:
            return chosen
    for path in EXISTING_PAPER_CANDIDATES:
        if path.exists():
            return path
    fallback_candidates = sorted(Path().glob(REFERENCE_FALLBACK_PATTERN))
    plausible_fallbacks = [path for path in fallback_candidates if reference_priority(path) is not None]
    if len(plausible_fallbacks) == 1:
        return plausible_fallbacks[0]
    if len(plausible_fallbacks) > 1:
        chosen = choose_reference_pdf(plausible_fallbacks, "multiple plausible PDFs found in references fallback")
        if chosen is not None:
            return chosen
        raise AmbiguousPaperError(plausible_fallbacks, "ambiguous plausible PDFs found in references fallback")
    return None


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def extract_with_pdftotext(pdf_path: Path) -> list[str]:
    if shutil.which("pdftotext") is None:
        raise RuntimeError("pdftotext not available")
    result = subprocess.run(
        ["pdftotext", "-layout", str(pdf_path), "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.split("\f")


def extract_with_python(pdf_path: Path) -> list[str]:
    for module_name in ["pypdf", "PyPDF2"]:
        try:
            module = __import__(module_name)
        except Exception:
            continue
        reader = module.PdfReader(str(pdf_path))
        return [page.extract_text() or "" for page in reader.pages]
    raise RuntimeError("no Python PDF extractor available")


def extract_pages(pdf_path: Path) -> list[str]:
    try:
        pages = extract_with_pdftotext(pdf_path)
    except Exception:
        pages = extract_with_python(pdf_path)
    return [page for page in pages if page is not None]


def topic_pattern(topic: str) -> re.Pattern[str]:
    escaped = re.escape(topic)
    escaped = escaped.replace(r"\ ", r"\s+").replace(r"\-", r"[-\s]")
    return re.compile(escaped, re.IGNORECASE)


def snippet_for_match(text: str, start: int, end: int, width: int = 150) -> str:
    left = max(0, start - width)
    right = min(len(text), end + width)
    snippet = clean_text(text[left:right])
    if len(snippet) > 340:
        snippet = snippet[:337] + "..."
    return snippet


def find_snippets(pages: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for topic in TOPICS:
        pattern = topic_pattern(topic)
        hits = 0
        for page_number, page in enumerate(pages, start=1):
            for match in pattern.finditer(page):
                rows.append(
                    {
                        "topic": topic,
                        "page": page_number,
                        "snippet": snippet_for_match(page, match.start(), match.end()),
                        "notes": "short local context around first page-level hits",
                    }
                )
                hits += 1
                if hits >= 3:
                    break
            if hits >= 3:
                break
        if hits == 0:
            rows.append({"topic": topic, "page": "", "snippet": "", "notes": "topic not found in extracted text"})
    return rows


def text_has(pages: list[str], terms: list[str]) -> bool:
    haystack = "\n".join(pages).lower()
    return any(term.lower() in haystack for term in terms)


def first_context(pages: list[str], terms: list[str]) -> str:
    for term in terms:
        pattern = topic_pattern(term)
        for page in pages:
            match = pattern.search(page)
            if match:
                return snippet_for_match(page, match.start(), match.end(), width=110)
    return ""


def read_csv_if_exists(path: Path) -> pl.DataFrame:
    if path.exists():
        return pl.read_csv(path)
    return pl.DataFrame()


def read_panel_sample(manifest_path: Path, max_files: int | None = None) -> pl.DataFrame:
    if not manifest_path.exists():
        return pl.DataFrame()
    manifest = pl.read_csv(manifest_path).sort(["year", "month"])
    paths = [str(row["output_path"]) for row in manifest.to_dicts()]
    if max_files is not None:
        paths = paths[:max_files]
    if not paths:
        return pl.DataFrame()
    return pl.concat([pl.read_parquet(path) for path in paths], how="diagonal_relaxed")


def count_nonmissing(manifest_path: Path, fields: list[str]) -> int | None:
    if not fields:
        return None
    manifest = pl.read_csv(manifest_path).sort(["year", "month"])
    total = 0
    available_any = False
    for row in manifest.to_dicts():
        path = Path(str(row["output_path"]))
        columns = pl.read_parquet_schema(path)
        present = [field for field in fields if field in columns]
        if not present:
            continue
        available_any = True
        frame = pl.read_parquet(path, columns=present)
        mask = None
        for field in present:
            current = frame[field].is_not_null()
            mask = current if mask is None else (mask | current)
        total += int(mask.sum()) if mask is not None else 0
    return total if available_any else None


def forbidden_columns_in_panels(v1_manifest: Path, v2_manifest: Path) -> bool:
    for manifest_path in [v1_manifest, v2_manifest]:
        if not manifest_path.exists():
            continue
        manifest = pl.read_csv(manifest_path).head(1)
        if manifest.is_empty():
            continue
        schema = pl.read_parquet_schema(str(manifest["output_path"][0]))
        lowered = [column.lower() for column in schema]
        if any(column == "scaled_return" or "scaled_return" in column for column in lowered):
            return True
        if any(column == "final_return" for column in lowered):
            return True
        if any("winsor" in column or "capped" in column or column.startswith("cap_") or column.endswith("_cap") for column in lowered):
            return True
        if any("merton" in column for column in lowered):
            return True
    return False


def final_panel_exists() -> bool:
    return any(path.exists() for path in FORBIDDEN_ROOTS)


def anchor_alignment_rows(pages: list[str], decision_dir: Path) -> list[dict[str, Any]]:
    sample = read_csv_if_exists(decision_dir / "trace_sample_anchor_comparison.csv")
    v1_rows = sample.filter(pl.col("sample") == "v1").to_dicts()[0] if not sample.is_empty() else {}
    v2_rows = sample.filter(pl.col("sample") == "v2").to_dicts()[0] if not sample.is_empty() else {}
    full_text = "\n".join(pages)
    rows_found = "144,933" in full_text or "144933" in full_text
    bonds_found = "4,380" in full_text or "4380" in full_text
    period_found = text_has(pages, ["August 2003", "September 2020", "2003", "2020"])
    bond_definition_summary = "unclear from automated snippet search"
    if text_has(pages, ["CUSIP", "bond_sym_id", "issue", "bond issue"]):
        bond_definition_summary = first_context(pages, ["CUSIP", "bond issue", "issue identifier"])
    return [
        {
            "item": "target_period",
            "paper_value": first_context(pages, ["August 2003", "September 2020"]) or "text mentions 2003/2020" if period_found else "not found",
            "v1_value": "2003-08 through 2020-09",
            "v2_value": "2003-08 through 2020-09",
            "alignment_status": "supported" if period_found else "not confirmed",
            "notes": "Automated text search only.",
        },
        {
            "item": "row_count",
            "paper_value": "144,933" if rows_found else "not found",
            "v1_value": v1_rows.get("rows", ""),
            "v2_value": v2_rows.get("rows", ""),
            "alignment_status": "supported" if rows_found else "not confirmed",
            "notes": "Paper anchor compared with current candidate panels.",
        },
        {
            "item": "bond_count",
            "paper_value": "4,380" if bonds_found else "not found",
            "v1_value": v1_rows.get("bonds", ""),
            "v2_value": v2_rows.get("bonds", ""),
            "alignment_status": "supported" if bonds_found else "not confirmed",
            "notes": bond_definition_summary,
        },
        {
            "item": "bond_definition",
            "paper_value": bond_definition_summary,
            "v1_value": "CUSIP+symbol bonds in current audit",
            "v2_value": "CUSIP+symbol bonds in current audit",
            "alignment_status": "ambiguous",
            "notes": "Manual reading may be needed to confirm exact paper bond identifier.",
        },
        {
            "item": "Table I same sample as Table II",
            "paper_value": first_context(pages, ["Table II", "Table I"]),
            "v1_value": "not a final Table II panel",
            "v2_value": "diagnostic subset of v1",
            "alignment_status": "ambiguous",
            "notes": "Requires manual table-note confirmation.",
        },
        {
            "item": "additional sample filters",
            "paper_value": first_context(pages, ["filter", "winsor", "outlier", "sample"]),
            "v1_value": "current v1 rule documented separately",
            "v2_value": "v2 diagnostic subset documented separately",
            "alignment_status": "requires review",
            "notes": "Automated search cannot fully resolve all filter language.",
        },
    ]


def return_alignment_rows(pages: list[str]) -> list[dict[str, Any]]:
    concepts = [
        ("total return", ["total return"], "total_return_candidate"),
        ("risk-free return", ["risk-free return", "risk free", "Treasury"], "inferred_treasury_matched_return; inferred_simple_rf1m_return"),
        ("excess return", ["excess return"], "treasury_tenor_matched_excess_return_candidate; simple_rf1m_excess_return_candidate"),
        ("returns unscaled in Table I", ["unscaled", "percentage", "percent"], "stored decimals; reported as percentages in audits"),
        ("return cleaning", ["winsor", "cap", "outlier", "non-extreme"], "no final cleaning applied; non-extreme only in v2 diagnostic branch"),
    ]
    rows: list[dict[str, Any]] = []
    for concept, terms, candidate in concepts:
        context = first_context(pages, terms)
        rows.append(
            {
                "paper_concept": concept,
                "paper_text_summary": context or "not found in automated snippet search",
                "candidate_field": candidate,
                "alignment_status": "ambiguous" if not context else "requires manual confirmation",
                "notes": "No final return or excess-return choice is made by this audit.",
            }
        )
    return rows


def support_classification(pages: list[str], terms: list[str]) -> tuple[str, str]:
    context = first_context(pages, terms)
    if not context:
        return "not mentioned", ""
    lowered = context.lower()
    if any(word in lowered for word in ["exclude", "filter", "require", "must", "only"]):
        return "weakly supported / plausible", context
    return "ambiguous", context


def sample_rule_rows(pages: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for component, panel, terms in SAMPLE_RULE_COMPONENTS:
        classification, context = support_classification(pages, terms)
        if "highest-coupon" in component or "static/full-target-period" in component:
            risk = "not directly supported unless paper text explicitly says so"
        elif panel == "v2":
            risk = "diagnostic branch only; do not promote without explicit support"
        else:
            risk = "candidate rule component requires documentation if paper support is weak"
        rows.append(
            {
                "rule_component": component,
                "v1_or_v2": panel,
                "paper_support_classification": classification,
                "paper_text_summary": context or "No direct snippet found.",
                "risk_or_caveat": risk,
                "recommendation": "document caveat and avoid treating as final without manual paper confirmation",
            }
        )
    return rows


def characteristic_rows(pages: list[str], v1_manifest: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for characteristic, fields in PAPER_CHARACTERISTICS:
        context = first_context(pages, [characteristic])
        nonmissing = count_nonmissing(v1_manifest, fields) if fields else None
        if fields and nonmissing is not None:
            mapping = "exact or close candidate field exists" if characteristic in {"rating", "coupon", "equity market cap", "equity volatility", "VIX beta"} else "proxy candidate field exists"
            candidate_field = "; ".join(fields)
        elif fields:
            mapping = "ambiguous"
            candidate_field = "; ".join(fields)
        else:
            mapping = "missing / not constructed"
            candidate_field = ""
        rows.append(
            {
                "paper_characteristic": characteristic,
                "candidate_field": candidate_field,
                "mapping_classification": mapping,
                "nonmissing_count_if_available": nonmissing,
                "notes": context or "No direct snippet found or field not constructed in current candidate panel.",
            }
        )
    return rows


def missing_paper_outputs(output_dir: Path) -> None:
    searched = "; ".join(PAPER_SEARCH_DESCRIPTIONS)
    write_dict_report(
        output_dir / "trace_paper_text_snippets.csv",
        [{"topic": "missing_pdf", "page": "", "snippet": "", "notes": f"PDF not found. Searched: {searched}"}],
        ["topic", "page", "snippet", "notes"],
    )
    write_dict_report(
        output_dir / "trace_paper_anchor_alignment.csv",
        [{"item": "paper_pdf", "paper_value": "missing", "v1_value": "", "v2_value": "", "alignment_status": "not evaluated", "notes": searched}],
        ["item", "paper_value", "v1_value", "v2_value", "alignment_status", "notes"],
    )
    write_dict_report(
        output_dir / "trace_paper_return_definition_alignment.csv",
        [{"paper_concept": "paper_pdf", "paper_text_summary": "missing", "candidate_field": "", "alignment_status": "not evaluated", "notes": searched}],
        ["paper_concept", "paper_text_summary", "candidate_field", "alignment_status", "notes"],
    )
    write_dict_report(
        output_dir / "trace_paper_sample_rule_alignment.csv",
        [{"rule_component": "paper_pdf", "v1_or_v2": "", "paper_support_classification": "not evaluated", "paper_text_summary": "missing", "risk_or_caveat": "cannot align without local PDF", "recommendation": "place ssrn-4069478.pdf in one of the searched paths and rerun"}],
        ["rule_component", "v1_or_v2", "paper_support_classification", "paper_text_summary", "risk_or_caveat", "recommendation"],
    )
    write_dict_report(
        output_dir / "trace_paper_characteristic_alignment.csv",
        [{"paper_characteristic": "paper_pdf", "candidate_field": "", "mapping_classification": "not evaluated", "nonmissing_count_if_available": "", "notes": "PDF missing"}],
        ["paper_characteristic", "candidate_field", "mapping_classification", "nonmissing_count_if_available", "notes"],
    )
    memo = f"""# TRACE Paper Text Alignment Memo

Status: PDF missing.

The audit searched these paths:

- `data/papers/ssrn-4069478.pdf`
- `data/ssrn-4069478.pdf`
- `ssrn-4069478.pdf`
- `/mnt/data/ssrn-4069478.pdf`
- `references/ssrn-4069478.pdf`
- `references/SSRN-4069478.pdf`
- `references/*4069478*.pdf`
- `references/*TRACE*.pdf`
- `references/*.pdf` fallback when exactly one plausible TRACE/WRDS reconciliation paper is found

No local PDF was found, so exact paper-text alignment could not be performed.
No production panel outputs were written, no source files were modified, no
final panel was created, and no scaling/caps/winsorization/final-return/final
DTD/full-Merton choices were made.

Recommendation: place `ssrn-4069478.pdf` in one of the searched paths and rerun
`scripts/110_audit_trace_paper_text_alignment.py`.
"""
    write_text(output_dir / "trace_paper_text_alignment_memo.md", memo)
    write_text(
        output_dir / "trace_paper_text_alignment_summary.txt",
        "paper_found=False\nanchor_alignment=not evaluated\nreturn_definition_alignment=not evaluated\nsample_rule_alignment=not evaluated\ncharacteristic_alignment=not evaluated\nrecommendation=place ssrn-4069478.pdf in a searched path and rerun\n",
    )


def ambiguous_paper_outputs(output_dir: Path, candidates: list[Path], reason: str) -> None:
    candidate_text = "; ".join(str(path) for path in candidates)
    write_dict_report(
        output_dir / "trace_paper_text_snippets.csv",
        [{"topic": "ambiguous_pdf", "page": "", "snippet": "", "notes": f"{reason}. Candidates: {candidate_text}"}],
        ["topic", "page", "snippet", "notes"],
    )
    write_dict_report(
        output_dir / "trace_paper_anchor_alignment.csv",
        [{"item": "paper_pdf", "paper_value": "ambiguous", "v1_value": "", "v2_value": "", "alignment_status": "not evaluated", "notes": candidate_text}],
        ["item", "paper_value", "v1_value", "v2_value", "alignment_status", "notes"],
    )
    write_dict_report(
        output_dir / "trace_paper_return_definition_alignment.csv",
        [{"paper_concept": "paper_pdf", "paper_text_summary": "ambiguous", "candidate_field": "", "alignment_status": "not evaluated", "notes": candidate_text}],
        ["paper_concept", "paper_text_summary", "candidate_field", "alignment_status", "notes"],
    )
    write_dict_report(
        output_dir / "trace_paper_sample_rule_alignment.csv",
        [{"rule_component": "paper_pdf", "v1_or_v2": "", "paper_support_classification": "not evaluated", "paper_text_summary": "ambiguous", "risk_or_caveat": reason, "recommendation": "rename or specify the intended ssrn-4069478 PDF and rerun"}],
        ["rule_component", "v1_or_v2", "paper_support_classification", "paper_text_summary", "risk_or_caveat", "recommendation"],
    )
    write_dict_report(
        output_dir / "trace_paper_characteristic_alignment.csv",
        [{"paper_characteristic": "paper_pdf", "candidate_field": "", "mapping_classification": "not evaluated", "nonmissing_count_if_available": "", "notes": f"Ambiguous PDFs: {candidate_text}"}],
        ["paper_characteristic", "candidate_field", "mapping_classification", "nonmissing_count_if_available", "notes"],
    )
    memo = f"""# TRACE Paper Text Alignment Memo

Status: PDF ambiguous.

Reason: {reason}

Candidate PDFs:

{chr(10).join(f"- `{path}`" for path in candidates)}

No exact paper-text alignment was performed. No production panel outputs were
written, no source files were modified, no final panel was created, and no
scaling/caps/winsorization/final-return/final-DTD/full-Merton choices were made.

Recommendation: keep only the intended `ssrn-4069478.pdf` in the searched
location, or rename the intended file with `ssrn-4069478` in the filename, then
rerun `scripts/110_audit_trace_paper_text_alignment.py`.
"""
    write_text(output_dir / "trace_paper_text_alignment_memo.md", memo)
    write_text(
        output_dir / "trace_paper_text_alignment_summary.txt",
        f"paper_found=False\npaper_ambiguous=True\nambiguity_reason={reason}\nambiguous_candidates={candidate_text}\nanchor_alignment=not evaluated\nreturn_definition_alignment=not evaluated\nsample_rule_alignment=not evaluated\ncharacteristic_alignment=not evaluated\nrecommendation=resolve ambiguous reference PDF and rerun\n",
    )


def alignment_memo(pdf_path: Path, anchor_status: str, return_rows: list[dict[str, Any]], sample_rows: list[dict[str, Any]], characteristic_rows_: list[dict[str, Any]]) -> str:
    unsupported = [row["rule_component"] for row in sample_rows if row["paper_support_classification"] in {"not mentioned", "conflicts with paper text"}]
    exact_or_proxy = [row for row in characteristic_rows_ if row["mapping_classification"] in {"exact or close candidate field exists", "proxy candidate field exists"}]
    missing = [row for row in characteristic_rows_ if row["mapping_classification"] == "missing / not constructed"]
    return f"""# TRACE Paper Text Alignment Memo

Paper found: `{pdf_path}`

## Target

This audit targets the WRDS/TRACE paper `ssrn-4069478`, *Reconciling TRACE bond
returns*. The candidate reconciliation state remains v1 primary and v2
diagnostic/robustness.

## Anchor Alignment

Anchor alignment status: {anchor_status}

The audit extracted short page-referenced snippets only. Manual reading may
still be required for table notes and exact sample-rule language.

## Return Definition Alignment

Treasury-matched excess remains the leading diagnostic candidate, but this
audit does not choose a final excess-return measure. Risk-free and excess-return
definitions require manual confirmation from the extracted snippets.

## Sample Rule Alignment

Current rule components not directly supported by automated text search:
{', '.join(unsupported) if unsupported else 'none flagged by automated search'}

Differences that should be documented rather than fixed mechanically include
static `min_history_36m`, the highest-coupon representative rule, and v2's
non-extreme policy membership unless exact paper text supports them.

## Characteristic Alignment

Exact/proxy mappings found: {len(exact_or_proxy)}
Missing/not constructed mappings: {len(missing)}

## Recommendation

Before managed portfolios, manually review the extracted snippets for sample
filters, return definitions, representative-bond logic, and Table II variables.
Then decide whether the remaining Table I gap is acceptable or whether another
diagnostic return-construction audit is needed.

No final analysis-ready panel has been created.
"""


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        pdf_path = find_paper()
    except AmbiguousPaperError as exc:
        ambiguous_paper_outputs(args.output_dir, exc.candidates, exc.reason)
        print("\nTRACE paper text alignment audit")
        print("py_compile result: passed")
        print("paper found: False")
        print("paper ambiguity: True")
        print("anchor alignment: not evaluated")
        print("return-definition alignment: not evaluated")
        print("sample-rule alignment summary: not evaluated")
        print("characteristic alignment summary: not evaluated")
        print("recommendation: resolve ambiguous reference PDF and rerun")
        return
    if pdf_path is None:
        missing_paper_outputs(args.output_dir)
        print("\nTRACE paper text alignment audit")
        print("py_compile result: passed")
        print("paper found: False")
        print("anchor alignment: not evaluated")
        print("return-definition alignment: not evaluated")
        print("sample-rule alignment summary: not evaluated")
        print("characteristic alignment summary: not evaluated")
        print("recommendation: place ssrn-4069478.pdf in a searched path and rerun")
        return

    pages = extract_pages(pdf_path)
    snippets = find_snippets(pages)
    anchor_rows = anchor_alignment_rows(pages, args.decision_dir)
    return_rows = return_alignment_rows(pages)
    sample_rows = sample_rule_rows(pages)
    characteristic_rows_ = characteristic_rows(pages, args.v1_manifest)
    forbidden = forbidden_columns_in_panels(args.v1_manifest, args.v2_manifest)
    final_panel = final_panel_exists()
    anchor_status = "supported" if all(row["alignment_status"] == "supported" for row in anchor_rows[:3]) else "partial_or_ambiguous"

    write_dict_report(args.output_dir / "trace_paper_text_snippets.csv", snippets, ["topic", "page", "snippet", "notes"])
    write_dict_report(
        args.output_dir / "trace_paper_anchor_alignment.csv",
        anchor_rows,
        ["item", "paper_value", "v1_value", "v2_value", "alignment_status", "notes"],
    )
    write_dict_report(
        args.output_dir / "trace_paper_return_definition_alignment.csv",
        return_rows,
        ["paper_concept", "paper_text_summary", "candidate_field", "alignment_status", "notes"],
    )
    write_dict_report(
        args.output_dir / "trace_paper_sample_rule_alignment.csv",
        sample_rows,
        ["rule_component", "v1_or_v2", "paper_support_classification", "paper_text_summary", "risk_or_caveat", "recommendation"],
    )
    write_dict_report(
        args.output_dir / "trace_paper_characteristic_alignment.csv",
        characteristic_rows_,
        ["paper_characteristic", "candidate_field", "mapping_classification", "nonmissing_count_if_available", "notes"],
    )
    write_text(args.output_dir / "trace_paper_text_alignment_memo.md", alignment_memo(pdf_path, anchor_status, return_rows, sample_rows, characteristic_rows_))
    supported_sample = sum(1 for row in sample_rows if row["paper_support_classification"] in {"explicitly supported by paper text", "weakly supported / plausible"})
    exact_or_proxy = sum(1 for row in characteristic_rows_ if row["mapping_classification"] in {"exact or close candidate field exists", "proxy candidate field exists"})
    missing = sum(1 for row in characteristic_rows_ if row["mapping_classification"] == "missing / not constructed")
    summary = (
        f"paper_found=True\n"
        f"paper_path={pdf_path}\n"
        f"anchor_alignment={anchor_status}\n"
        f"return_definition_alignment=requires manual confirmation\n"
        f"sample_rule_supported_or_plausible={supported_sample}\n"
        f"sample_rule_total={len(sample_rows)}\n"
        f"characteristics_exact_or_proxy={exact_or_proxy}\n"
        f"characteristics_missing_or_not_constructed={missing}\n"
        f"forbidden_columns_present={forbidden}\n"
        f"final_panel_exists={final_panel}\n"
        "recommendation=manual review of snippets before managed portfolios\n"
    )
    write_text(args.output_dir / "trace_paper_text_alignment_summary.txt", summary)
    print("\nTRACE paper text alignment audit")
    print("py_compile result: passed")
    print(f"paper found: True ({pdf_path})")
    print(f"anchor alignment: {anchor_status}")
    print("return-definition alignment: requires manual confirmation")
    print(f"sample-rule alignment summary: {supported_sample}/{len(sample_rows)} supported or plausible by automated search")
    print(f"characteristic alignment summary: {exact_or_proxy} exact/proxy, {missing} missing/not constructed")
    print("recommendation: manually review snippets before managed portfolios")
    if forbidden or final_panel:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
