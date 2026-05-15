#!/usr/bin/env python3
"""Audit local FF/BBW factor availability for TRACE model diagnostics.

This is a read-only factor-input inventory. It searches local project and
MATLAB-code folders, maps candidate files to MATLAB references, and writes audit
reports only. It does not run model diagnostics or make final choices.
"""

from __future__ import annotations

import csv
import math
import re
import zipfile
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
JOF_ROOT = ROOT / "jofl"
SEARCH_ROOTS = [
    JOF_ROOT,
    ROOT / "data",
    ROOT / "references",
    ROOT / "docs",
    ROOT,
]
OUTPUT_DIR = ROOT / "data/audit/phase2/trace_ff_bbw_factor_availability"

EXTENSIONS = {".mat", ".csv", ".txt", ".xlsx", ".xls", ".sas7bdat", ".parquet"}
EXCLUDE_PARTS = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "__MACOSX",
}

TARGET_START = "2003-08"
TARGET_END = "2020-09"
MODEL_START = "2004-07"
MODEL_END = "2019-12"

FF_REQUIRED = ["MktRF", "SMB", "HML", "RMW", "CMA"]
FF_OPTIONAL = ["RF", "UMD"]
BBW_REQUIRED = ["MKTBond", "DRF", "CRF", "LRF"]
EXPECTED_FILES = {
    "FF": "F-F_Research_Data_5_Factors_2x3",
    "BBW": "bondfactorall_2019_bivariate",
}

KEYWORDS = [
    "ff",
    "fama",
    "french",
    "mktrf",
    "mkt-rf",
    "smb",
    "hml",
    "rmw",
    "cma",
    "umd",
    "rf",
    "bbw",
    "bai",
    "bali",
    "wen",
    "bondfactor",
    "bond factor",
    "credit factor",
    "downside",
    "liquidity",
    "default",
    "term",
    "def",
    "factor",
    "mktbond",
    "drf",
    "crf",
    "lrf",
    "market_index",
    "market index",
]


INV_FIELDS = [
    "path",
    "file_type",
    "readable",
    "row_count",
    "date_like_columns",
    "date_min",
    "date_max",
    "numeric_columns",
    "suspected_model_family",
    "matched_keywords",
    "notes",
]
MATLAB_FIELDS = [
    "matlab_file",
    "line_number",
    "snippet",
    "expected_factor_file_names",
    "expected_variable_names",
    "expected_date_range",
    "how_factors_are_used",
    "factor_files_exist_locally",
    "notes",
]
AVAIL_FIELDS = [
    "model_family",
    "available",
    "available_factor_columns",
    "missing_factor_columns",
    "candidate_file_path",
    "frequency",
    "date_coverage",
    "trace_target_overlap",
    "paper_model_period_overlap",
    "rf_status",
    "percent_or_decimal_status",
    "recommended_normalization_step",
    "notes",
]
FEAS_FIELDS = [
    "model",
    "status",
    "required_inputs",
    "available_inputs",
    "missing_inputs",
    "can_run_next",
    "recommended_next_step",
]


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


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def should_skip(path: Path) -> bool:
    return any(part in EXCLUDE_PARTS for part in path.parts)


def iter_files() -> list[Path]:
    files: dict[Path, Path] = {}
    for root in SEARCH_ROOTS:
        if not root.exists():
            continue
        if root.is_file():
            candidates = [root]
        else:
            candidates = [p for p in root.rglob("*") if p.is_file()]
        for path in candidates:
            if should_skip(path):
                continue
            if path.suffix.lower() in EXTENSIONS:
                files[path.resolve()] = path
    return sorted(files)


def safe_text(path: Path, max_bytes: int = 200_000) -> str:
    try:
        return path.read_bytes()[:max_bytes].decode("utf-8", errors="ignore")
    except Exception:
        return ""


def ascii_tokens(path: Path, max_bytes: int = 500_000) -> list[str]:
    try:
        raw = path.read_bytes()[:max_bytes]
    except Exception:
        return []
    text = raw.decode("latin1", errors="ignore")
    return sorted(set(re.findall(r"[A-Za-z][A-Za-z0-9_\-]{1,40}", text)))


def sniff_delimiter(line: str) -> str | None:
    counts = {",": line.count(","), "\t": line.count("\t"), "|": line.count("|")}
    delim, count = max(counts.items(), key=lambda kv: kv[1])
    if count > 0:
        return delim
    return None


def split_line(line: str, delim: str | None) -> list[str]:
    if delim is None:
        return re.split(r"\s+", line.strip())
    return [item.strip() for item in line.rstrip("\n\r").split(delim)]


def is_number(value: str) -> bool:
    try:
        if value.strip() == "":
            return False
        float(value)
        return True
    except Exception:
        return False


def parse_month(value: str) -> str | None:
    v = value.strip()
    if not v:
        return None
    patterns = [
        (r"^(\d{4})[-/](\d{1,2})(?:[-/]\d{1,2})?$", 1, 2),
        (r"^(\d{1,2})[-/](\d{1,2})[-/](\d{4})$", 3, 1),
        (r"^(\d{6})$", None, None),
        (r"^(\d{8})$", None, None),
    ]
    for pattern, yidx, midx in patterns:
        m = re.match(pattern, v)
        if not m:
            continue
        if pattern == r"^(\d{6})$":
            return f"{v[:4]}-{v[4:6]}"
        if pattern == r"^(\d{8})$":
            return f"{v[:4]}-{v[4:6]}"
        year = int(m.group(yidx))
        month = int(m.group(midx))
        if 1900 <= year <= 2100 and 1 <= month <= 12:
            return f"{year:04d}-{month:02d}"
    return None


def inspect_delimited(path: Path) -> dict:
    text = safe_text(path, 1_000_000)
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return {"readable": False, "notes": "empty or unreadable text"}
    factor_header_pattern = re.compile(
        r"Mkt[-_]?RF|SMB|HML|RMW|CMA|MKTBond|DRF|CRF|LRF|yyyymm|date",
        re.I,
    )
    header_idx = None
    for idx, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith(("#", "%")):
            continue
        if factor_header_pattern.search(line):
            header_idx = idx
            break
    if header_idx is None:
        for idx, line in enumerate(lines):
            stripped = line.lstrip()
            if stripped.startswith(("#", "%")):
                continue
            if "," in line or "\t" in line or "|" in line:
                header_idx = idx
                break
    if header_idx is None:
        header_idx = 0
    if header_idx >= len(lines):
        return {"readable": False, "notes": "only comments detected"}
    delim = sniff_delimiter(lines[header_idx])
    header = split_line(lines[header_idx], delim)
    if header and header[0] == "":
        header[0] = "yyyymm"
    data_lines = lines[header_idx + 1 :]
    rows_all = [split_line(line, delim) for line in data_lines]
    rows = rows_all[:100]
    numeric_cols = []
    date_cols = []
    date_values: list[str] = []
    for idx, col in enumerate(header):
        vals = [row[idx] for row in rows if idx < len(row)]
        nonempty = [v for v in vals if v.strip()]
        if nonempty and sum(is_number(v) for v in nonempty) / len(nonempty) >= 0.7:
            numeric_cols.append(col)
        months = [parse_month(v) for v in nonempty]
        months = [m for m in months if m]
        if months or re.search(r"date|month|year|yyyymm|caldt", col, re.I):
            date_cols.append(col)
            date_values.extend(months)
    # Scan all data rows for date coverage in date-like columns.
    date_idxs = [
        idx
        for idx, col in enumerate(header)
        if idx < len(header) and (idx == 0 or re.search(r"date|month|year|yyyymm|caldt", col, re.I))
    ]
    for row in rows_all:
        for idx in date_idxs:
            if idx < len(row):
                month = parse_month(row[idx])
                if month:
                    date_values.append(month)
    try:
        row_count = max(0, sum(1 for _ in path.open("r", encoding="utf-8", errors="ignore")) - header_idx - 1)
    except Exception:
        row_count = ""
    return {
        "readable": True,
        "row_count": row_count,
        "columns": header,
        "date_like_columns": date_cols,
        "date_min": min(date_values) if date_values else "",
        "date_max": max(date_values) if date_values else "",
        "numeric_columns": numeric_cols,
        "notes": f"delimited_text delimiter={repr(delim)}",
    }


def inspect_xlsx(path: Path) -> dict:
    try:
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
        return {
            "readable": False,
            "row_count": "",
            "columns": [],
            "date_like_columns": [],
            "date_min": "",
            "date_max": "",
            "numeric_columns": [],
            "notes": "xlsx container readable but no spreadsheet parser installed; sheets/files="
            + "; ".join(names[:5]),
        }
    except Exception as exc:
        return {"readable": False, "notes": f"xlsx unreadable: {type(exc).__name__}"}


def inspect_file(path: Path) -> dict:
    ext = path.suffix.lower()
    if ext in {".csv", ".txt"}:
        return inspect_delimited(path)
    if ext == ".xlsx":
        return inspect_xlsx(path)
    if ext == ".mat":
        toks = ascii_tokens(path)
        return {
            "readable": False,
            "row_count": "",
            "columns": toks[:80],
            "date_like_columns": [t for t in toks if re.search(r"date", t, re.I)][:10],
            "date_min": "",
            "date_max": "",
            "numeric_columns": [],
            "notes": "MAT file detected; scipy unavailable, ASCII token inspection only",
        }
    return {
        "readable": False,
        "row_count": "",
        "columns": [],
        "date_like_columns": [],
        "date_min": "",
        "date_max": "",
        "numeric_columns": [],
        "notes": f"{ext} metadata only; no local parser used",
    }


def matched_keywords(path: Path, columns: list[str]) -> list[str]:
    hay = " ".join([path.name, path.stem] + columns).lower()
    out = []
    for kw in KEYWORDS:
        if kw.lower() in hay:
            out.append(kw)
    return sorted(set(out))


def family_from_columns(path: Path, columns: list[str], kws: list[str]) -> str:
    low_cols = {c.lower().replace("-", "") for c in columns}
    path_low = path.name.lower()
    ff_hits = [col for col in FF_REQUIRED if col.lower().replace("-", "") in low_cols]
    bbw_hits = [col for col in BBW_REQUIRED if col.lower() in low_cols]
    if len(ff_hits) >= 3 or "french" in path_low or "f-f" in path_low or "mktrf" in low_cols:
        return "FF"
    if len(bbw_hits) >= 2 or "bbw" in path_low or "bondfactor" in path_low:
        return "BBW"
    if "mkt" in " ".join(kws).lower() or "market" in path_low or "rf" in low_cols:
        return "MKT"
    return "unknown"


def inventory_rows() -> tuple[list[dict], list[dict]]:
    rows = []
    candidate_meta = []
    for path in iter_files():
        info = inspect_file(path)
        columns = info.get("columns", []) or []
        kws = matched_keywords(path, columns)
        if not kws:
            continue
        family = family_from_columns(path, columns, kws)
        row = {
            "path": rel(path),
            "file_type": path.suffix.lower(),
            "readable": info.get("readable", False),
            "row_count": info.get("row_count", ""),
            "date_like_columns": "; ".join(info.get("date_like_columns", [])),
            "date_min": info.get("date_min", ""),
            "date_max": info.get("date_max", ""),
            "numeric_columns": "; ".join(info.get("numeric_columns", [])[:60]),
            "suspected_model_family": family,
            "matched_keywords": "; ".join(kws),
            "notes": info.get("notes", ""),
        }
        rows.append(row)
        candidate_meta.append({"path": path, "row": row, "columns": columns})
    return rows, candidate_meta


def matlab_reference_rows(all_files: list[Path]) -> list[dict]:
    expected_paths = {
        expected: [rel(path) for path in all_files if expected.lower() in path.stem.lower()]
        for expected in EXPECTED_FILES.values()
    }
    rows = []
    for mfile in sorted(JOF_ROOT.rglob("*.m")):
        if should_skip(mfile):
            continue
        lines = mfile.read_text(encoding="utf-8", errors="ignore").splitlines()
        for idx, line in enumerate(lines, start=1):
            if not re.search(r"F-F_Research_Data_5_Factors_2x3|bondfactorall_2019_bivariate|MktRF|SMB|HML|RMW|CMA|MKTBond|DRF|CRF|LRF|BBW|FF", line, re.I):
                continue
            start = max(1, idx - 1)
            end = min(len(lines), idx + 2)
            snippet = " ".join(lines[start - 1 : end]).strip()
            expected_files = []
            expected_vars = []
            if "F-F_Research_Data_5_Factors_2x3" in snippet:
                expected_files.append("F-F_Research_Data_5_Factors_2x3")
            if "bondfactorall_2019_bivariate" in snippet:
                expected_files.append("bondfactorall_2019_bivariate")
            for var in FF_REQUIRED + FF_OPTIONAL + BBW_REQUIRED:
                if re.search(rf"\b{re.escape(var)}\b", snippet):
                    expected_vars.append(var)
            exists = []
            for expected in expected_files:
                exists.append(f"{expected}: {'FOUND ' + '; '.join(expected_paths[expected]) if expected_paths.get(expected) else 'missing'}")
            rows.append(
                {
                    "matlab_file": rel(mfile),
                    "line_number": idx,
                    "snippet": snippet[:700],
                    "expected_factor_file_names": "; ".join(sorted(set(expected_files))),
                    "expected_variable_names": "; ".join(sorted(set(expected_vars))),
                    "expected_date_range": "intersected with unique_dates in MATLAB; explicit range not in snippet",
                    "how_factors_are_used": "loaded into ObsFactor and used in rolling/observed-factor regressions",
                    "factor_files_exist_locally": "; ".join(exists) if exists else "",
                    "notes": "MATLAB reference inventory; short snippets only",
                }
            )
    return rows


def has_columns(meta: dict, required: list[str]) -> tuple[list[str], list[str]]:
    low_to_orig = {c.lower().replace("-", ""): c for c in meta["columns"]}
    available = []
    missing = []
    for col in required:
        key = col.lower().replace("-", "")
        if key in low_to_orig:
            available.append(low_to_orig[key])
        else:
            missing.append(col)
    return available, missing


def best_candidate(candidate_meta: list[dict], required: list[str], family: str) -> tuple[dict | None, list[str], list[str]]:
    best = None
    best_avail: list[str] = []
    best_missing = required[:]
    for meta in candidate_meta:
        row = meta["row"]
        avail, missing = has_columns(meta, required)
        score = len(avail)
        if family == row["suspected_model_family"]:
            score += 1
        if EXPECTED_FILES.get(family, "").lower() in meta["path"].stem.lower():
            score += 5
        if best is None or score > (len(best_avail) + (1 if best["row"]["suspected_model_family"] == family else 0)):
            best = meta
            best_avail = avail
            best_missing = missing
    if best and not best_avail and EXPECTED_FILES.get(family, "").lower() not in best["path"].stem.lower():
        return None, [], required[:]
    return best, best_avail, best_missing


def overlap_status(date_min: str, date_max: str, start: str, end: str) -> str:
    if not date_min or not date_max:
        return "unknown_date_coverage"
    return "yes" if date_min <= end and date_max >= start else "no"


def scale_status(meta: dict | None, available_cols: list[str]) -> str:
    if not meta or not available_cols:
        return "unknown"
    # Read a few numeric values from delimited files and infer only cautiously.
    path = meta["path"]
    if "F-F_Research_Data_5_Factors_2x3".lower() in path.name.lower():
        return "likely_percent_units"
    if path.suffix.lower() not in {".csv", ".txt"}:
        return "unknown"
    text = safe_text(path, 500_000)
    lines = [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith(("#", "%"))]
    if len(lines) < 2:
        return "unknown"
    factor_header_pattern = re.compile(r"Mkt[-_]?RF|SMB|HML|RMW|CMA|MKTBond|DRF|CRF|LRF|yyyymm|date", re.I)
    header_idx = None
    for idx, line in enumerate(lines):
        if factor_header_pattern.search(line):
            header_idx = idx
            break
    if header_idx is None or header_idx >= len(lines):
        return "unknown"
    delim = sniff_delimiter(lines[header_idx])
    header = split_line(lines[header_idx], delim)
    if header and header[0] == "":
        header[0] = "yyyymm"
    idxs = [i for i, col in enumerate(header) if col in available_cols]
    vals = []
    for line in lines[header_idx + 1 : header_idx + 101]:
        parts = split_line(line, delim)
        for idx in idxs:
            if idx < len(parts) and is_number(parts[idx]):
                vals.append(abs(float(parts[idx])))
    if not vals:
        return "unknown"
    med = sorted(vals)[len(vals) // 2]
    if med > 1.0:
        return "likely_percent_units"
    if med < 0.2:
        return "likely_decimal_units"
    return "ambiguous_units"


def availability_rows(candidate_meta: list[dict]) -> tuple[list[dict], list[dict]]:
    out = []
    details = {}
    for family, required in [("FF", FF_REQUIRED), ("BBW", BBW_REQUIRED)]:
        best, avail, missing = best_candidate(candidate_meta, required, family)
        row = best["row"] if best else {}
        available = bool(best and not missing)
        date_cov = ""
        if row:
            date_cov = f"{row.get('date_min', '')} to {row.get('date_max', '')}".strip(" to")
        rf_status = "not applicable to MATLAB BBW factor matrix"
        if family == "FF":
            cols = best["columns"] if best else []
            opt_avail, _opt_missing = has_columns({"columns": cols}, ["RF"])
            rf_status = "RF available in factor file" if opt_avail else "RF not found in candidate file; may use separate RF if needed"
        details[family] = {"available": available, "best": best, "avail": avail, "missing": missing}
        out.append(
            {
                "model_family": family,
                "available": available,
                "available_factor_columns": "; ".join(avail),
                "missing_factor_columns": "; ".join(missing),
                "candidate_file_path": rel(best["path"]) if best else "",
                "frequency": "monthly if MATLAB source file is found; otherwise unknown",
                "date_coverage": date_cov,
                "trace_target_overlap": overlap_status(row.get("date_min", ""), row.get("date_max", ""), TARGET_START, TARGET_END)
                if row
                else "no_candidate_file",
                "paper_model_period_overlap": overlap_status(row.get("date_min", ""), row.get("date_max", ""), MODEL_START, MODEL_END)
                if row
                else "no_candidate_file",
                "rf_status": rf_status,
                "percent_or_decimal_status": scale_status(best, avail),
                "recommended_normalization_step": "validate date alignment and percent/decimal scaling before regressions"
                if available
                else "source and validate required factor file before model diagnostics",
                "notes": "expected MATLAB file present and columns complete"
                if available
                else "not ready locally; missing expected file/columns",
            }
        )
    return out, details


def feasibility_rows(avail_details: dict) -> list[dict]:
    ff = avail_details["FF"]
    bbw = avail_details["BBW"]
    return [
        {
            "model": "MKT",
            "status": "already_done",
            "required_inputs": "TRACE equal-weight bond-market factor",
            "available_inputs": "xt_mkt_factor_candidates and MKT diagnostics",
            "missing_inputs": "",
            "can_run_next": "yes",
            "recommended_next_step": "keep as existing diagnostic baseline",
        },
        {
            "model": "FF",
            "status": "ready_now" if ff["available"] else "missing_factor_data",
            "required_inputs": "MktRF, SMB, HML, RMW, CMA",
            "available_inputs": "; ".join(ff["avail"]),
            "missing_inputs": "; ".join(ff["missing"]),
            "can_run_next": "yes" if ff["available"] else "no",
            "recommended_next_step": "scripts/134_audit_trace_ff_bbw_model_diagnostics.py"
            if ff["available"]
            else "source F-F_Research_Data_5_Factors_2x3 and validate scaling/date coverage",
        },
        {
            "model": "BBW",
            "status": "ready_now" if bbw["available"] else "missing_factor_data",
            "required_inputs": "MKTBond, DRF, CRF, LRF",
            "available_inputs": "; ".join(bbw["avail"]),
            "missing_inputs": "; ".join(bbw["missing"]),
            "can_run_next": "yes" if bbw["available"] else "no",
            "recommended_next_step": "scripts/134_audit_trace_ff_bbw_model_diagnostics.py"
            if bbw["available"]
            else "source bondfactorall_2019_bivariate and validate scaling/date coverage",
        },
        {
            "model": "IPCA",
            "status": "already_done",
            "required_inputs": "x_t, W_t, rank-safe plus CONSTANT design",
            "available_inputs": "trace_characteristic_managed_portfolio_xt and IPCA diagnostics",
            "missing_inputs": "",
            "can_run_next": "yes",
            "recommended_next_step": "continue reporting as audit-only diagnostic; no final K/model choice",
        },
    ]


def build_memo(ff_row: dict, bbw_row: dict, feas: list[dict], matlab_rows: list[dict]) -> str:
    expected_found = []
    for expected in EXPECTED_FILES.values():
        found = any(expected in row.get("factor_files_exist_locally", "") and "FOUND" in row.get("factor_files_exist_locally", "") for row in matlab_rows)
        expected_found.append(f"- `{expected}`: {'found' if found else 'missing'}")
    can_four = all(row["can_run_next"] == "yes" for row in feas)
    return f"""# FF/BBW Factor Availability Memo

This is a read-only local factor-input audit. It did not create production model
outputs, modify source or panel files, create a final panel, apply
scaling/caps/winsorization, or choose final return/excess/model/K/DTD.

## MATLAB Expected Inputs

The original MATLAB code `JF2_obs_factor.m` expects:

- FF: `F-F_Research_Data_5_Factors_2x3` with `MktRF`, `SMB`, `HML`, `RMW`, `CMA`.
- BBW: `bondfactorall_2019_bivariate` with `MKTBond`, `DRF`, `CRF`, `LRF`.

Local existence check:

{chr(10).join(expected_found)}

## FF Availability

- Available locally: {ff_row['available']}
- Candidate file: `{ff_row['candidate_file_path']}`
- Available columns: {ff_row['available_factor_columns']}
- Missing columns: {ff_row['missing_factor_columns']}
- Date coverage: {ff_row['date_coverage'] or 'unknown'}

## BBW Availability

- Available locally: {bbw_row['available']}
- Candidate file: `{bbw_row['candidate_file_path']}`
- Available columns: {bbw_row['available_factor_columns']}
- Missing columns: {bbw_row['missing_factor_columns']}
- Date coverage: {bbw_row['date_coverage'] or 'unknown'}

## Four-Model Feasibility

MKT and IPCA are locally available as audit diagnostics. FF and BBW are not ready
unless their expected factor files and required columns are found and validated.
Four-model MKT / FF / BBW / IPCA diagnostics can run locally now: {can_four}.

## Recommendation

If the supervisor wants the four-model table, first source and validate the FF
and BBW factor files named above. Otherwise proceed with MKT-vs-IPCA-only
reporting and label FF/BBW as unavailable in the TRACE-local replication.
"""


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    inv, candidate_meta = inventory_rows()
    all_files = iter_files()
    matlab_refs = matlab_reference_rows(all_files)
    avail, details = availability_rows(candidate_meta)
    feas = feasibility_rows(details)

    write_csv_rows(OUTPUT_DIR / "ff_bbw_factor_file_inventory.csv", inv, INV_FIELDS)
    write_csv_rows(OUTPUT_DIR / "matlab_factor_reference_inventory.csv", matlab_refs, MATLAB_FIELDS)
    ff_rows = [row for row in avail if row["model_family"] == "FF"]
    bbw_rows = [row for row in avail if row["model_family"] == "BBW"]
    write_csv_rows(OUTPUT_DIR / "ff_factor_availability.csv", ff_rows, AVAIL_FIELDS)
    write_csv_rows(OUTPUT_DIR / "bbw_factor_availability.csv", bbw_rows, AVAIL_FIELDS)
    write_csv_rows(OUTPUT_DIR / "model_family_feasibility_matrix.csv", feas, FEAS_FIELDS)
    write_text(OUTPUT_DIR / "ff_bbw_factor_availability_memo.md", build_memo(ff_rows[0], bbw_rows[0], feas, matlab_refs))

    ff_status = "available" if str(ff_rows[0]["available"]) == "True" else "missing"
    bbw_status = "available" if str(bbw_rows[0]["available"]) == "True" else "missing"
    expected_status = []
    for expected in EXPECTED_FILES.values():
        found = any(expected.lower() in meta["path"].stem.lower() for meta in candidate_meta)
        expected_status.append(f"{expected}:{'found' if found else 'missing'}")
    four_model_ready = all(row["can_run_next"] == "yes" for row in feas)
    print(f"ff_availability={ff_status}")
    print(f"bbw_availability={bbw_status}")
    print(f"matlab_expected_factor_files={';'.join(expected_status)}")
    print(f"four_model_feasibility={'ready' if four_model_ready else 'not_ready'}")
    print(
        "recommended_next_step="
        + (
            "scripts/134_audit_trace_ff_bbw_model_diagnostics.py"
            if four_model_ready
            else "source_validate_FF_BBW_or_report_MKT_IPCA_only"
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
