#!/usr/bin/env python3
"""Prepare a GitHub-safe release audit and clean release folder.

This script inventories the repository, flags files that should not be
uploaded, writes conservative GitHub documentation, updates a marked .gitignore
block, and creates a clean release folder. It does not delete files, rewrite git
history, upload anything, or rerun analysis.
"""

from __future__ import annotations

import csv
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "data/audit/phase2/github_release_audit"
RELEASE_DIR = ROOT / "_release/github_clean"

SAFE_REPORT_DIR = ROOT / "reports/trace_reconciliation_overleaf"
SAFE_REPORT_ZIP = ROOT / "reports/trace_reconciliation_overleaf.zip"

SCAN_SKIP_DIRS = {".git", "_release"}
COPY_SKIP_DIRS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".ipynb_checkpoints"}
UNSAFE_FOLDERS = [
    "data/inputs",
    "data/derived",
    "data/audit",
    "references",
    "jofl",
    ".venv",
    ".codex",
    ".agents",
    "logs",
]
SENSITIVE_KEYWORDS = [
    "CUSIP",
    "cusip",
    "PERMNO",
    "GVKEY",
    "TRACE",
    "WRDS",
    "CRSP",
    "Compustat",
    "password",
    "token",
    "api_key",
    "secret",
    "email",
    "/home/",
]
TRACKED_EXTS = {
    ".csv",
    ".parquet",
    ".sas7bdat",
    ".xlsx",
    ".xls",
    ".mat",
    ".pdf",
    ".zip",
    ".log",
    ".py",
    ".tex",
    ".bib",
}
RAW_DATA_EXTS = {".parquet", ".sas7bdat", ".dta", ".rds", ".mat", ".xlsx", ".xls", ".csv", ".gz", ".7z", ".tar"}

INVENTORY_FIELDS = ["record_type", "path_or_extension", "file_count", "total_size_bytes", "total_size_mb", "notes"]
SENSITIVE_FIELDS = ["path", "size_bytes", "match_scope", "matched_keywords", "recommended_action", "notes"]
RECOMMEND_FIELDS = ["path", "recommended_status", "reason", "size_bytes", "notes"]
LARGE_FIELDS = ["path", "size_bytes", "size_mb", "over_10mb", "over_50mb", "recommended_action"]

GITIGNORE_BLOCK_START = "# BEGIN TRACE GITHUB RELEASE AUDIT IGNORE"
GITIGNORE_BLOCK_END = "# END TRACE GITHUB RELEASE AUDIT IGNORE"
GITIGNORE_BLOCK = f"""{GITIGNORE_BLOCK_START}
# Local environments and caches
.venv/
__pycache__/
*.pyc
.ipynb_checkpoints/
.codex/
.agents/
logs/
*.log

# Release staging is for manual upload as a separate clean tree.
_release/

# Licensed/restricted data and generated audit/model outputs
!data/
data/*
!data/README.md
data/inputs/
data/raw/
data/derived/
data/audit/
references/
jofl/

# Large/proprietary data formats
*.parquet
*.sas7bdat
*.dta
*.rds
*.mat
*.xlsx
*.xls
*.zip
*.gz
*.7z
*.tar
*.csv

# Safe project assets
!docs/
!docs/**
!scripts/
!scripts/**
!reports/
!reports/trace_reconciliation_overleaf.zip
!reports/trace_reconciliation_overleaf/
!reports/trace_reconciliation_overleaf/**
{GITIGNORE_BLOCK_END}
"""


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except Exception:
        return str(path)


def write_csv_rows(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def size_mb(size: int) -> float:
    return size / (1024 * 1024)


def should_skip_inventory_dir(path: Path) -> bool:
    parts = set(path.relative_to(ROOT).parts) if path != ROOT else set()
    return bool(parts & SCAN_SKIP_DIRS)


def iter_repo_files() -> list[Path]:
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dpath = Path(dirpath)
        if should_skip_inventory_dir(dpath):
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames if d not in SCAN_SKIP_DIRS]
        for name in filenames:
            path = dpath / name
            if path.is_symlink():
                continue
            files.append(path)
    return files


def top_level(path: Path) -> str:
    rel_parts = path.relative_to(ROOT).parts
    return rel_parts[0] if rel_parts else "."


def inventory(files: list[Path]) -> tuple[list[dict], list[dict]]:
    top_counts: Counter[str] = Counter()
    top_sizes: Counter[str] = Counter()
    ext_counts: Counter[str] = Counter()
    ext_sizes: Counter[str] = Counter()
    total_size = 0
    large_rows: list[dict] = []
    for path in files:
        try:
            size = path.stat().st_size
        except OSError:
            continue
        total_size += size
        top = top_level(path)
        ext = path.suffix.lower() or "[no extension]"
        top_counts[top] += 1
        top_sizes[top] += size
        ext_counts[ext] += 1
        ext_sizes[ext] += size
        if size > 10 * 1024 * 1024:
            large_rows.append(
                {
                    "path": rel(path),
                    "size_bytes": size,
                    "size_mb": f"{size_mb(size):.3f}",
                    "over_10mb": True,
                    "over_50mb": size > 50 * 1024 * 1024,
                    "recommended_action": "exclude from GitHub unless explicitly licensed and under GitHub limits",
                }
            )
    rows = [
        {
            "record_type": "repository_total",
            "path_or_extension": ".",
            "file_count": len(files),
            "total_size_bytes": total_size,
            "total_size_mb": f"{size_mb(total_size):.3f}",
            "notes": "excludes .git and _release from inventory walk",
        }
    ]
    for top in sorted(top_counts):
        rows.append(
            {
                "record_type": "top_level_folder",
                "path_or_extension": top,
                "file_count": top_counts[top],
                "total_size_bytes": top_sizes[top],
                "total_size_mb": f"{size_mb(top_sizes[top]):.3f}",
                "notes": "top-level aggregate",
            }
        )
    for ext in sorted(set(TRACKED_EXTS) | set(ext_counts)):
        if ext in ext_counts:
            rows.append(
                {
                    "record_type": "file_type",
                    "path_or_extension": ext,
                    "file_count": ext_counts[ext],
                    "total_size_bytes": ext_sizes[ext],
                    "total_size_mb": f"{size_mb(ext_sizes[ext]):.3f}",
                    "notes": "extension aggregate",
                }
            )
    return rows, sorted(large_rows, key=lambda r: int(r["size_bytes"]), reverse=True)


def keyword_hits(text: str) -> list[str]:
    hits = []
    lower = text.lower()
    for keyword in SENSITIVE_KEYWORDS:
        if keyword.lower() in lower:
            hits.append(keyword)
    return sorted(set(hits), key=str.lower)


def scan_sensitive(files: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for path in files:
        rpath = rel(path)
        try:
            size = path.stat().st_size
        except OSError:
            continue
        filename_hits = keyword_hits(rpath)
        scopes: list[str] = []
        all_hits = set(filename_hits)
        if filename_hits:
            scopes.append("path")
        if path.suffix.lower() in {".csv", ".txt", ".md", ".tex", ".bib", ".py", ".log"} and size <= 20 * 1024 * 1024:
            try:
                with path.open("rb") as fh:
                    first = fh.read(65536).decode("utf-8", errors="ignore")
                content_hits = keyword_hits(first)
                if content_hits:
                    scopes.append("header_or_first_64kb")
                    all_hits.update(content_hits)
            except Exception:
                scopes.append("unreadable_for_content_scan")
        if all_hits:
            status, reason = recommend_path(path, size)
            rows.append(
                {
                    "path": rpath,
                    "size_bytes": size,
                    "match_scope": "; ".join(scopes),
                    "matched_keywords": "; ".join(sorted(all_hits, key=str.lower)),
                    "recommended_action": status,
                    "notes": reason,
                }
            )
    return rows


def starts_with(path: Path, prefix: str) -> bool:
    try:
        path.relative_to(ROOT / prefix)
        return True
    except ValueError:
        return False


def recommend_path(path: Path, size: int | None = None) -> tuple[str, str]:
    rpath = rel(path)
    if size is None:
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
    if rpath in {"README.md", "README_GITHUB_DRAFT.md", "requirements.txt", ".gitignore", "data/README.md"}:
        return "keep", "small repository metadata/documentation"
    if starts_with(path, "scripts"):
        return "keep", "pipeline/source code"
    if starts_with(path, "docs"):
        return "keep", "sanitized documentation"
    if starts_with(path, "reports/trace_reconciliation_overleaf"):
        return "keep", "sanitized Overleaf report files"
    if rpath == "reports/trace_reconciliation_overleaf.zip":
        return ("keep" if size < 50 * 1024 * 1024 else "keep_if_private"), "sanitized Overleaf upload archive"
    for folder in UNSAFE_FOLDERS:
        if rpath == folder or rpath.startswith(folder + "/"):
            return "exclude", f"restricted or generated folder: {folder}"
    if path.suffix.lower() in RAW_DATA_EXTS:
        return "exclude", f"raw/derived/proprietary data-like extension {path.suffix.lower()}"
    if path.suffix.lower() == ".pdf":
        return "exclude", "paper PDFs may be copyrighted or license-restricted"
    if size > 10 * 1024 * 1024:
        return "exclude", "large file; not GitHub-safe by default"
    if starts_with(path, "reports"):
        return "sanitize", "report outside approved Overleaf folder; review before upload"
    return "unsure", "manual review recommended"


def keep_drop(files: list[Path]) -> list[dict]:
    notable: dict[str, Path] = {}
    for path in files:
        rpath = rel(path)
        status, _ = recommend_path(path)
        if status != "unsure" or path.suffix.lower() in TRACKED_EXTS:
            notable[rpath] = path
    for folder in UNSAFE_FOLDERS:
        fpath = ROOT / folder
        if fpath.exists():
            notable[folder] = fpath
    rows = []
    for rpath in sorted(notable):
        path = notable[rpath]
        size = path.stat().st_size if path.is_file() else directory_size(path)
        status, reason = recommend_path(path, size)
        rows.append(
            {
                "path": rpath,
                "recommended_status": status,
                "reason": reason,
                "size_bytes": size,
                "notes": "folder aggregate" if path.is_dir() else "",
            }
        )
    return rows


def directory_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for dirpath, dirnames, filenames in os.walk(path):
        dirnames[:] = [d for d in dirnames if d not in SCAN_SKIP_DIRS]
        for name in filenames:
            fpath = Path(dirpath) / name
            if not fpath.is_symlink():
                try:
                    total += fpath.stat().st_size
                except OSError:
                    pass
    return total


def update_gitignore() -> str:
    path = ROOT / ".gitignore"
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    if GITIGNORE_BLOCK_START in existing and GITIGNORE_BLOCK_END in existing:
        before = existing.split(GITIGNORE_BLOCK_START)[0].rstrip()
        after = existing.split(GITIGNORE_BLOCK_END, 1)[1].lstrip()
        new_text = before + "\n\n" + GITIGNORE_BLOCK + ("\n" + after if after else "")
        status = "updated existing marked block"
    else:
        new_text = existing.rstrip() + "\n\n" + GITIGNORE_BLOCK
        status = "appended marked block"
    path.write_text(new_text, encoding="utf-8")
    return status


def write_docs() -> list[str]:
    docs = {}
    docs[ROOT / "data/README.md"] = """# Data Directory Placeholder

Licensed, restricted, raw, derived, and audit data are intentionally not included in the GitHub-ready release.

Expected local subfolders include `data/inputs/`, `data/derived/`, and `data/audit/`, but users must populate them from their own licensed data sources.
"""
    docs[ROOT / "docs/DATA_AVAILABILITY.md"] = """# Data Availability

This repository does not redistribute raw WRDS/TRACE, CRSP, Compustat, CBOE, Fama-French, BBW, paper PDF, or MATLAB replication-code files unless the user has a separate license permitting redistribution.

Users must obtain restricted data through their own licenses and place them in the expected local folders:

- `data/inputs/` for licensed raw inputs and factor files.
- `data/derived/` for generated intermediate panels.
- `data/audit/` for generated audit outputs.
- `references/` for locally held papers or appendices, if permitted.
- `jofl/` for the original MATLAB code, if separately obtained.

The Fama-French and BBW factor files used in the audit are not redistributed in the clean release unless their licenses permit it. The Overleaf report contains only summary tables and prose.
"""
    docs[ROOT / "docs/PIPELINE_OVERVIEW.md"] = """# Pipeline Overview

The TRACE-local replication pipeline is organized into:

1. TRACE return and endpoint-price candidate construction.
2. CRSP Treasury and risk-free input validation.
3. CRSP/Compustat/Bond-CRSP linkage and characteristic construction.
4. Candidate analysis panels:
   - v1 primary: sample-anchor focused.
   - v2 diagnostic robustness: Table-I-fit focused.
5. Paper-style managed portfolio objects:
   - `x_t = Z_t' r_t / N_t`
   - `W_t = Z_t' Z_t / N_t`
6. Diagnostic MKT, FF5, BBW4, and IPCA model comparisons.
7. Overleaf report under `reports/trace_reconciliation_overleaf/`.

All reported model comparisons are audit diagnostics, not final production model results.
"""
    docs[ROOT / "docs/RESULTS_SUMMARY.md"] = """# Sanitized Results Summary

Current diagnostic stance:

- Primary panel v1: 144,641 rows and 4,362 CUSIP+symbol bonds.
- Paper anchor: 144,933 rows and 4,380 bonds.
- v1 gap: -292 rows and -18 bonds.
- Robustness panel v2: 143,881 rows and 4,353 bonds.
- v2 gap: -1,052 rows and -27 bonds.

Aligned common-window four-model diagnostic ranking for Treasury x_t:

1. IPCA
2. BBW4
3. TRACE equal-weight MKT
4. FF5

Caveats:

- v1 is primary because it is closer to the sample anchor.
- v2 is robustness because it improves Table I fit.
- No final return, excess return, model, K, DTD, scaling, cap, or winsorization choice has been made.
- Observable-factor R2 and IPCA total reconstruction R2 are aligned diagnostics, not final paper model-comparison choices.
"""
    docs[ROOT / "docs/REPRODUCIBILITY_GUIDE.md"] = """# Reproducibility Guide

## Environment

Create a Python environment and install requirements:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Data Placement

Licensed inputs are not included. Place them under:

- `data/inputs/`
- `references/`
- `jofl/`

Generated outputs are expected under:

- `data/derived/`
- `data/audit/`

## Main Pipeline Stages

- TRACE return construction and endpoint-price candidates.
- Treasury/risk-free validation.
- CRSP/Compustat linkage and characteristic construction.
- v1/v2 candidate panel construction and validation.
- Paper-style x_t and W_t construction.
- Diagnostic MKT/FF/BBW/IPCA model audits.

The exact scripts are listed in the Overleaf report appendix. Full reproduction requires licensed WRDS/TRACE, CRSP, Compustat, and factor inputs.
"""
    docs[ROOT / "README_GITHUB_DRAFT.md"] = """# TRACE Corporate Bond Return Replication Diagnostics

This repository contains code and sanitized documentation for a TRACE-local corporate bond return reconciliation and model-diagnostic pipeline.

## Status

Current status: diagnostic replication and audit. No final analysis-ready panel, final return measure, final excess-return measure, final model, final K, final DTD choice, scaling, cap, or winsorization choice has been made.

## Data Availability Warning

Raw WRDS/TRACE, CRSP, Compustat, CBOE, Fama-French, BBW, paper PDF, and MATLAB replication-code inputs are not redistributed. Users must obtain restricted data through their own licenses.

## Quick Start

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Populate licensed inputs under `data/inputs/`, then run the relevant pipeline scripts in `scripts/`.

## Folder Structure

- `scripts/`: pipeline and audit scripts.
- `docs/`: sanitized GitHub documentation.
- `reports/trace_reconciliation_overleaf/`: Overleaf-ready report.
- `data/README.md`: placeholder only; raw and derived data are excluded.

## Sanitized Result Snapshot

- v1 primary panel: 144,641 rows / 4,362 bonds.
- v2 robustness panel: 143,881 rows / 4,353 bonds.
- Aligned diagnostic model ranking: IPCA > BBW4 > TRACE EW MKT > FF5.

## Citations

Citation metadata in `reports/trace_reconciliation_overleaf/references.bib` should be verified before final release.
"""
    written = []
    for path, text in docs.items():
        write_text(path, text)
        written.append(rel(path))
    return written


def copy_tree(src: Path, dst: Path, exclude_exts: set[str] | None = None) -> None:
    if not src.exists():
        return
    exclude_exts = exclude_exts or set()
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames[:] = [d for d in dirnames if d not in COPY_SKIP_DIRS]
        rel_dir = Path(dirpath).relative_to(src)
        target_dir = dst / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in filenames:
            spath = Path(dirpath) / name
            if spath.suffix in {".pyc"}:
                continue
            if spath.suffix.lower() in exclude_exts:
                continue
            shutil.copy2(spath, target_dir / name)


def prune_release_unsafe_files() -> list[str]:
    """Remove only unsafe files copied into the generated release staging folder."""
    removed: list[str] = []
    if not RELEASE_DIR.exists():
        return removed
    allowed_zip = RELEASE_DIR / "reports/trace_reconciliation_overleaf.zip"
    unsafe_exts = RAW_DATA_EXTS | {".pdf", ".duckdb", ".log"}
    for path in RELEASE_DIR.rglob("*"):
        if not path.is_file():
            continue
        if path == allowed_zip:
            continue
        if path.suffix.lower() in unsafe_exts:
            path.unlink()
            removed.append(rel(path))
    return removed


def create_release_folder() -> tuple[bool, list[str]]:
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    copied = []
    src_readme = ROOT / "README_GITHUB_DRAFT.md"
    if src_readme.exists():
        shutil.copy2(src_readme, RELEASE_DIR / "README.md")
        copied.append("README.md")
    for name in ["requirements.txt", ".gitignore"]:
        src = ROOT / name
        if src.exists():
            shutil.copy2(src, RELEASE_DIR / name)
            copied.append(name)
    copy_tree(ROOT / "scripts", RELEASE_DIR / "scripts")
    copied.append("scripts/")
    copy_tree(ROOT / "docs", RELEASE_DIR / "docs", exclude_exts={".csv"})
    copied.append("docs/")
    copy_tree(SAFE_REPORT_DIR, RELEASE_DIR / "reports/trace_reconciliation_overleaf")
    copied.append("reports/trace_reconciliation_overleaf/")
    if SAFE_REPORT_ZIP.exists() and SAFE_REPORT_ZIP.stat().st_size < 50 * 1024 * 1024:
        (RELEASE_DIR / "reports").mkdir(parents=True, exist_ok=True)
        shutil.copy2(SAFE_REPORT_ZIP, RELEASE_DIR / "reports/trace_reconciliation_overleaf.zip")
        copied.append("reports/trace_reconciliation_overleaf.zip")
    (RELEASE_DIR / "data").mkdir(parents=True, exist_ok=True)
    data_readme = ROOT / "data/README.md"
    if data_readme.exists():
        shutil.copy2(data_readme, RELEASE_DIR / "data/README.md")
        copied.append("data/README.md")
    removed = prune_release_unsafe_files()
    if removed:
        copied.append("pruned_generated_release_unsafe_files=" + "; ".join(removed))
    return True, copied


def write_memo(
    inventory_rows: list[dict],
    large_rows: list[dict],
    sensitive_rows: list[dict],
    gitignore_status: str,
    docs_written: list[str],
    release_created: bool,
    release_copied: list[str],
) -> None:
    total = inventory_rows[0]
    unsafe_found = [folder for folder in UNSAFE_FOLDERS if (ROOT / folder).exists()]
    memo = "\n".join(
        [
            "# GitHub Release Audit Memo",
            "",
            "This audit prepares a conservative GitHub-ready structure without deleting data, rewriting history, uploading files, or rerunning analysis.",
            "",
            "## Repository Inventory",
            f"- Total files scanned: {total['file_count']}",
            f"- Total scanned size: {total['total_size_mb']} MB",
            f"- Unsafe/restricted folders found: {', '.join(unsafe_found) if unsafe_found else 'none'}",
            f"- Files larger than 10 MB: {len(large_rows)}",
            f"- Files larger than 50 MB: {sum(1 for row in large_rows if row['over_50mb'])}",
            "",
            "## Sensitive/Restricted Scan",
            f"- Files with filename/header/content keyword hits: {len(sensitive_rows)}",
            "- Hits are reported by keyword and file path only; sensitive contents are not printed.",
            "",
            "## GitHub Controls",
            f"- .gitignore status: {gitignore_status}",
            f"- Documentation files written: {', '.join(docs_written)}",
            f"- Clean release folder created: {release_created}",
            f"- Clean release contents staged: {', '.join(release_copied)}",
            "",
            "## Recommendation",
            "Upload the clean release folder as a private GitHub repository first. Do not upload the working project root unless you have reviewed `github_release_keep_drop_recommendations.csv` and confirmed that all restricted data paths are ignored. Raw data, derived panels, audit CSVs with identifiers, PDFs, MATLAB code, logs, virtual environments, and local assistant folders should remain excluded.",
            "",
        ]
    )
    write_text(AUDIT_DIR / "github_release_memo.md", memo)


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    files = iter_repo_files()
    inventory_rows, large_rows = inventory(files)
    sensitive_rows = scan_sensitive(files)
    recommend_rows = keep_drop(files)
    gitignore_status = update_gitignore()
    docs_written = write_docs()
    release_created, release_copied = create_release_folder()

    write_csv_rows(AUDIT_DIR / "github_release_inventory.csv", inventory_rows, INVENTORY_FIELDS)
    write_csv_rows(AUDIT_DIR / "github_release_sensitive_scan.csv", sensitive_rows, SENSITIVE_FIELDS)
    write_csv_rows(AUDIT_DIR / "github_release_keep_drop_recommendations.csv", recommend_rows, RECOMMEND_FIELDS)
    write_csv_rows(AUDIT_DIR / "github_release_large_files.csv", large_rows, LARGE_FIELDS)
    write_memo(
        inventory_rows,
        large_rows,
        sensitive_rows,
        gitignore_status,
        docs_written,
        release_created,
        release_copied,
    )

    unsafe_found = [folder for folder in UNSAFE_FOLDERS if (ROOT / folder).exists()]
    total = inventory_rows[0]
    print(f"total_repo_size_mb={total['total_size_mb']}")
    print(f"unsafe_folders_found={'; '.join(unsafe_found) if unsafe_found else 'none'}")
    print(f"large_files_over_10mb={len(large_rows)}")
    print(f"large_files_over_50mb={sum(1 for row in large_rows if row['over_50mb'])}")
    print(f"sensitive_or_restricted_hits={len(sensitive_rows)}")
    print(f"gitignore_status={gitignore_status}")
    print(f"docs_created={len(docs_written)}")
    print(f"clean_release_folder_created={release_created}; path={rel(RELEASE_DIR)}")
    print("recommendation=upload _release/github_clean as a private repo first; do not upload working root without reviewing exclusions")


if __name__ == "__main__":
    main()
