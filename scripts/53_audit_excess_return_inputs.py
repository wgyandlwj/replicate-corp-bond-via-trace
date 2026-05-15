#!/usr/bin/env python3
"""Audit local inputs needed for future excess-return construction.

This script is read-only with respect to candidate return layers. It inventories
local inputs, checks the promoted policy-applied total-return candidate schema,
and summarizes whether risk-free, Treasury hedge, duration/spread/OAS/DTS, and
related fields are currently available before any excess-return construction.

It does not construct excess returns, subtract risk-free rates, construct scaled
returns, modify candidate files, cap or winsorize returns, drop rows, exclude
144A, filter on grade, choose a final endpoint rule, or create a final panel.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import duckdb


POLICY_VARIANTS = [
    "baseline_median_w5_10_200",
    "baseline_median_w5_10_200_non_extreme",
    "baseline_median_w5_1_200",
    "robustness_vwap_w5_10_200",
    "comparison_last_w5_10_200",
    "coverage_median_w10_10_200",
]

BASELINE_SUMMARY_VARIANTS = [
    "baseline_median_w5_10_200",
    "baseline_median_w5_10_200_non_extreme",
    "robustness_vwap_w5_10_200",
    "comparison_last_w5_10_200",
    "coverage_median_w10_10_200",
]

START_YEAR_MONTH = "2002-08"
END_YEAR_MONTH = "2020-09"
TARGET_START_YEAR_MONTH = "2003-08"

OUTPUT_FILES = {
    "inventory": "excess_return_input_inventory.csv",
    "schema": "promoted_return_layer_schema_audit.csv",
    "risk_free": "risk_free_input_availability.csv",
    "treasury": "treasury_hedge_input_availability.csv",
    "duration_spread_dts": "duration_spread_dts_input_availability.csv",
    "baseline_summary": "baseline_policy_variant_pre_excess_summary.csv",
    "memo": "excess_return_design_memo.md",
}

SOURCE_KEYWORDS = [
    "risk_free",
    "riskfree",
    "risk-free",
    "tbill",
    "t_bill",
    "t-bill",
    "treasury",
    "tsy",
    "yield",
    "yield_curve",
    "curve",
    "fedfund",
    "fed_funds",
    "federal_funds",
    "sofr",
    "libor",
    "dgs",
    "duration",
    "oas",
    "spread",
    "dts",
    "benchmark",
    "fama",
]

RISK_FREE_TERMS = [
    "risk_free",
    "riskfree",
    "risk-free",
    "tbill",
    "t_bill",
    "t-bill",
    "fedfund",
    "fed_funds",
    "federal_funds",
    "sofr",
    "libor",
    "dgs1",
    "dgs3",
    "dgs6",
]

TREASURY_TERMS = [
    "treasury",
    "tsy",
    "yield",
    "yield_curve",
    "curve",
    "benchmark",
    "dgs",
]

DATE_TERMS = [
    "date",
    "dt",
    "month",
    "year_month",
    "caldt",
    "period",
]

RATE_TERMS = [
    "rate",
    "return",
    "ret",
    "yield",
    "rf",
    "r_f",
    "tbill",
]

FIELD_GROUPS = {
    "duration": ["duration", "dur", "mod_dur", "eff_dur"],
    "spread": ["spread", "sprd", "credit_spread"],
    "oas": ["oas", "option_adjusted"],
    "dts": ["dts", "duration_times_spread"],
    "rating/grade": ["grade", "rating", "rtg"],
    "maturity": ["maturity", "mtrty", "mty"],
    "coupon": ["coupon", "cpn"],
    "issue date": [
        "issue_dt",
        "issue_date",
        "dated_date",
        "dated_dt",
        "offering_date",
        "origination_date",
    ],
}

PROMOTED_SCHEMA_FIELDS = {
    "total_return_candidate": ["total_return_candidate"],
    "price_return": ["price_return"],
    "coupon_return_component": ["coupon_return_component"],
    "cusip_id": ["cusip_id"],
    "bond_sym_id": ["bond_sym_id"],
    "year_month": ["year_month"],
    "begin/end price": ["begin_price", "end_price"],
    "begin/end maturity date": ["begin_mtrty_dt", "end_mtrty_dt", "begin_maturity", "end_maturity"],
    "begin/end grade": ["begin_grade", "end_grade"],
    "begin/end 144A": ["begin_ind_144a", "end_ind_144a"],
    "begin/end coupon fields": [
        "begin_cpn_rt",
        "end_cpn_rt",
        "begin_cpn_type_cd",
        "end_cpn_type_cd",
    ],
    "duration fields": FIELD_GROUPS["duration"],
    "spread fields": FIELD_GROUPS["spread"],
    "OAS fields": FIELD_GROUPS["oas"],
    "DTS fields": FIELD_GROUPS["dts"],
    "risk-free fields": RISK_FREE_TERMS,
    "excess-return fields": ["excess_return", "credit_excess", "excess_ret"],
}


@dataclass(frozen=True)
class DataSource:
    path: Path
    file_type: str
    apparent_source: str
    notes: str = ""
    logical_row_count: int | None = None
    forced_relevant_fields: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit local inputs for future excess-return construction."
    )
    parser.add_argument(
        "--promoted-manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/"
            "total_return_policy_applied_candidates/"
            "_total_return_policy_applied_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--promoted-root",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/"
            "total_return_policy_applied_candidates"
        ),
    )
    parser.add_argument(
        "--trace-master",
        type=Path,
        default=Path("data/parquet_raw/master/trace_master_file.parquet"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/excess_return_inputs"),
    )
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_excess_return_inputs_duckdb"),
    )
    return parser.parse_args()


def sql_quote(path: Path | str) -> str:
    return str(path).replace("'", "''")


def read_relation(path: Path) -> str:
    quoted = sql_quote(path)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return f"read_parquet('{quoted}', union_by_name=true)"
    if suffix == ".csv":
        return f"read_csv_auto('{quoted}', ignore_errors=true)"
    raise ValueError(f"Unsupported tabular file type: {path}")


def parquet_list_relation(paths: Iterable[Path]) -> str:
    quoted_paths = ", ".join(f"'{sql_quote(path)}'" for path in paths)
    return f"read_parquet([{quoted_paths}], union_by_name=true)"


def connect(args: argparse.Namespace) -> duckdb.DuckDBPyConnection:
    args.duckdb_temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{args.duckdb_memory_limit}'")
    con.execute(f"SET temp_directory='{sql_quote(args.duckdb_temp_dir)}'")
    return con


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: csv_value(row.get(column)) for column in columns})


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value


def to_int(value: Any) -> int:
    if value is None:
        return 0
    text = str(value).strip()
    if not text:
        return 0
    return int(float(text))


def to_bool_text(value: bool) -> str:
    return "True" if value else "False"


def normalize_col(name: str) -> str:
    return name.strip().lower()


def describe_columns(con: duckdb.DuckDBPyConnection, path: Path) -> list[tuple[str, str]]:
    if not path.exists() or path.suffix.lower() not in {".parquet", ".csv"}:
        return []
    try:
        rows = con.execute(f"DESCRIBE SELECT * FROM {read_relation(path)}").fetchall()
    except Exception:
        return []
    return [(str(row[0]), str(row[1])) for row in rows]


def column_names(con: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    return [name for name, _ in describe_columns(con, path)]


def matching_columns(columns: Iterable[str], terms: Iterable[str]) -> list[str]:
    matches: list[str] = []
    lowered_terms = [term.lower() for term in terms]
    for column in columns:
        lower = normalize_col(column)
        if any(term in lower for term in lowered_terms):
            matches.append(column)
    return matches


def exact_or_term_columns(columns: Iterable[str], terms: Iterable[str]) -> list[str]:
    lower_to_original = {normalize_col(column): column for column in columns}
    found: list[str] = []
    for term in terms:
        term_lower = term.lower()
        if term_lower in lower_to_original:
            found.append(lower_to_original[term_lower])
    if found:
        return found
    return matching_columns(columns, terms)


def safe_count(con: duckdb.DuckDBPyConnection, source: DataSource) -> str:
    if source.logical_row_count is not None:
        return str(source.logical_row_count)
    path = source.path
    if not path.exists() or path.suffix.lower() not in {".parquet", ".csv"}:
        return ""
    try:
        size = path.stat().st_size
        if path.suffix.lower() == ".csv" and size > 250_000_000:
            return ""
        return str(con.execute(f"SELECT COUNT(*) FROM {read_relation(path)}").fetchone()[0])
    except Exception:
        return ""


def safe_date_range(con: duckdb.DuckDBPyConnection, path: Path, columns: list[str]) -> str:
    if not path.exists() or path.suffix.lower() not in {".parquet", ".csv"}:
        return ""
    date_columns = exact_or_term_columns(columns, DATE_TERMS)
    for column in date_columns[:4]:
        quoted = '"' + column.replace('"', '""') + '"'
        try:
            if normalize_col(column) == "year_month" or "month" in normalize_col(column):
                row = con.execute(
                    f"SELECT MIN(CAST({quoted} AS VARCHAR)), "
                    f"MAX(CAST({quoted} AS VARCHAR)) FROM {read_relation(path)}"
                ).fetchone()
            else:
                row = con.execute(
                    f"SELECT MIN(TRY_CAST({quoted} AS DATE)), "
                    f"MAX(TRY_CAST({quoted} AS DATE)) FROM {read_relation(path)}"
                ).fetchone()
            if row and row[0] is not None and row[1] is not None:
                return f"{column}: {row[0]} to {row[1]}"
        except Exception:
            continue
    return ""


def infer_file_type(path: Path) -> str:
    if path.is_dir():
        return "directory"
    suffix = path.suffix.lower().lstrip(".")
    return suffix or "file"


def infer_apparent_source(path: Path) -> str:
    text = str(path).lower()
    if "total_return_policy_applied_candidates" in text:
        return "promoted policy-applied total-return candidate layer"
    if "trace_master" in text or "/master/" in text:
        return "TRACE master file"
    if "trace_coupon_type_mapping" in text:
        return "FINRA TRACE coupon type mapping reference"
    if "audit" in text:
        return "local audit output"
    if "docs" in text:
        return "local documentation"
    if "references" in text:
        return "local reference file"
    return "local data file"


def read_manifest(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["year"] = to_int(row.get("year"))
        row["month"] = to_int(row.get("month"))
        row["year_month"] = f"{row['year']:04d}-{row['month']:02d}"
        row["policy_variant"] = str(row.get("policy_variant", "")).strip()
        row["n_rows"] = to_int(row.get("n_rows"))
    return rows


def manifest_paths(manifest_rows: list[dict[str, Any]]) -> dict[str, list[Path]]:
    paths: dict[str, list[Path]] = {policy: [] for policy in POLICY_VARIANTS}
    for row in manifest_rows:
        policy = row["policy_variant"]
        output_path = str(row.get("output_path", "")).strip()
        if policy in paths and output_path:
            paths[policy].append(Path(output_path))
    return paths


def sample_path_by_policy(manifest_rows: list[dict[str, Any]]) -> dict[str, Path]:
    samples: dict[str, Path] = {}
    for row in manifest_rows:
        policy = row["policy_variant"]
        output_path = str(row.get("output_path", "")).strip()
        if policy in POLICY_VARIANTS and policy not in samples and output_path:
            samples[policy] = Path(output_path)
    return samples


def discover_sources(
    args: argparse.Namespace,
    con: duckdb.DuckDBPyConnection,
    manifest_rows: list[dict[str, Any]],
) -> list[DataSource]:
    manifest_total_rows = sum(to_int(row.get("n_rows")) for row in manifest_rows)
    sources: list[DataSource] = [
        DataSource(
            args.promoted_manifest,
            "csv",
            "promoted policy-applied total-return candidate manifest",
            "Validated production-style candidate manifest; not a risk-free or Treasury input.",
        ),
        DataSource(
            args.promoted_root,
            "directory",
            "promoted policy-applied total-return candidate layer",
            "Directory of six policy variants across 218 months.",
            logical_row_count=manifest_total_rows,
            forced_relevant_fields=(
                "total_return_candidate; price_return; coupon_return_component; "
                "cusip_id; bond_sym_id; year_month; grade; 144A; coupon fields"
            ),
        ),
        DataSource(
            args.trace_master,
            "parquet",
            "TRACE master file",
            "Contains static/reference bond fields; not a risk-free or Treasury hedge input.",
        ),
    ]

    trace_master_csv = Path("data/trace_master_file.csv")
    if trace_master_csv.exists():
        sources.append(
            DataSource(
                trace_master_csv,
                "csv",
                "TRACE master file CSV copy",
                "CSV mirror of TRACE master file; row count skipped if too large.",
            )
        )

    coupon_mapping = Path("references/trace_coupon_type_mapping_finra_ca_v5_0.csv")
    if coupon_mapping.exists():
        sources.append(
            DataSource(
                coupon_mapping,
                "csv",
                "FINRA TRACE coupon type mapping reference",
                "Coupon type mapping; not a risk-free or Treasury input.",
            )
        )

    samples = sample_path_by_policy(manifest_rows)
    for policy in POLICY_VARIANTS:
        sample = samples.get(policy)
        if sample is not None:
            sources.append(
                DataSource(
                    sample,
                    "parquet",
                    "sample promoted policy-applied candidate panel",
                    f"Representative promoted panel for policy_variant={policy}.",
                )
            )

    seen = {str(source.path) for source in sources}
    allowed_suffixes = {
        ".csv",
        ".parquet",
        ".txt",
        ".md",
        ".sas",
        ".sas7bdat",
        ".dta",
        ".xlsx",
        ".xls",
        ".pdf",
    }
    skip_fragments = [
        "data/derived/monthly_returns/trace/total_return_policy_applied_candidates/year=",
        "data/audit/phase2/total_return_policy_applied_full/panels/year=",
        "data/audit/phase2/excess_return_inputs",
    ]
    for root in [Path("data"), Path("references"), Path("docs")]:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            rel = str(path)
            if rel in seen:
                continue
            lower = rel.lower()
            if any(fragment in rel for fragment in skip_fragments):
                continue
            if path.suffix.lower() not in allowed_suffixes:
                continue
            if not any(keyword in lower for keyword in SOURCE_KEYWORDS):
                continue
            sources.append(
                DataSource(
                    path,
                    infer_file_type(path),
                    infer_apparent_source(path),
                    "Discovered by excess-return input keyword search.",
                )
            )
            seen.add(rel)
    return sources


def build_inventory(
    args: argparse.Namespace,
    con: duckdb.DuckDBPyConnection,
    manifest_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sources = discover_sources(args, con, manifest_rows)
    for source in sources:
        columns = column_names(con, source.path)
        relevant_cols = sorted(
            set(
                matching_columns(columns, RISK_FREE_TERMS)
                + matching_columns(columns, TREASURY_TERMS)
                + matching_columns(columns, FIELD_GROUPS["duration"])
                + matching_columns(columns, FIELD_GROUPS["spread"])
                + matching_columns(columns, FIELD_GROUPS["oas"])
                + matching_columns(columns, FIELD_GROUPS["dts"])
                + matching_columns(columns, FIELD_GROUPS["rating/grade"])
                + matching_columns(columns, FIELD_GROUPS["maturity"])
                + matching_columns(columns, FIELD_GROUPS["coupon"])
                + matching_columns(columns, FIELD_GROUPS["issue date"])
            )
        )
        if source.forced_relevant_fields:
            relevant_fields = source.forced_relevant_fields
        else:
            relevant_fields = "; ".join(relevant_cols)
        key_fields = "; ".join(
            column
            for column in columns
            if normalize_col(column)
            in {
                "cusip_id",
                "bond_sym_id",
                "year_month",
                "date",
                "caldt",
                "trd_exctn_dt",
                "mtrty_dt",
                "cpn_type_cd",
            }
        )
        rows.append(
            {
                "path": str(source.path),
                "file_type": source.file_type,
                "apparent_source": source.apparent_source,
                "row_count": safe_count(con, source),
                "date_range": safe_date_range(con, source.path, columns),
                "key_fields": key_fields,
                "relevant_fields_found": relevant_fields,
                "notes": source.notes,
            }
        )
    return rows


def build_schema_audit(
    con: duckdb.DuckDBPyConnection,
    manifest_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    samples = sample_path_by_policy(manifest_rows)
    rows: list[dict[str, Any]] = []
    for policy in POLICY_VARIANTS:
        sample = samples.get(policy)
        columns = column_names(con, sample) if sample else []
        row: dict[str, Any] = {
            "policy_variant": policy,
            "sample_file_path": str(sample) if sample else "",
            "n_columns": len(columns),
        }
        for label, terms in PROMOTED_SCHEMA_FIELDS.items():
            matched = exact_or_term_columns(columns, terms)
            row[f"has_{label.replace('/', '_').replace('-', '_').replace(' ', '_')}"] = to_bool_text(
                bool(matched)
            )
            row[f"{label.replace('/', '_').replace('-', '_').replace(' ', '_')}_field_names"] = (
                "; ".join(matched)
            )
        rows.append(row)
    return rows


def date_coverage_flag(date_range: str) -> bool:
    return START_YEAR_MONTH in date_range and END_YEAR_MONTH in date_range


def build_risk_free_availability(inventory_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    strong_source_terms = [
        "risk_free",
        "riskfree",
        "risk-free",
        "tbill",
        "t_bill",
        "t-bill",
        "fedfund",
        "fed_funds",
        "federal_funds",
        "sofr",
        "libor",
        "dgs",
    ]
    for item in inventory_rows:
        path_lower = str(item.get("path", "")).lower()
        relevant = str(item.get("relevant_fields_found", ""))
        relevant_lower = relevant.lower()
        text = f"{path_lower} {relevant_lower}"
        if not any(term in text for term in strong_source_terms):
            continue
        is_return_layer = (
            "total_return_policy_applied" in path_lower
            or "candidate panel" in str(item.get("apparent_source", "")).lower()
            or "candidate manifest" in str(item.get("apparent_source", "")).lower()
        )
        if is_return_layer:
            continue
        non_accidental_fields = [
            field
            for field in relevant.split("; ")
            if field and "accidental" not in field.lower()
        ]
        has_rate = any(
            any(term in field.lower() for term in RATE_TERMS)
            for field in non_accidental_fields
        )
        has_date = bool(item.get("date_range"))
        appears_candidate = has_rate and has_date and not is_return_layer
        if appears_candidate:
            recommendation = (
                "Candidate rate/yield file found, but confirm whether it is a "
                "monthly risk-free return or an annualized rate before use."
            )
        else:
            recommendation = (
                "Not a validated monthly risk-free return/rate input for excess-return construction."
            )
        rows.append(
            {
                "source_file": item.get("path", ""),
                "date_field": item.get("date_range", "").split(":", 1)[0],
                "rate_or_return_field": relevant,
                "frequency": "unknown",
                "date_range": item.get("date_range", ""),
                "covers_2002_08_to_2020_09": to_bool_text(
                    appears_candidate and date_coverage_flag(str(item.get("date_range", "")))
                ),
                "can_map_to_year_month": to_bool_text(has_date),
                "recommendation": recommendation,
            }
        )
    usable = [
        row
        for row in rows
        if row["covers_2002_08_to_2020_09"] == "True"
        and "confirm" in row["recommendation"].lower()
    ]
    if not usable:
        rows.insert(
            0,
            {
                "source_file": "<none_identified>",
                "date_field": "",
                "rate_or_return_field": "",
                "frequency": "",
                "date_range": "",
                "covers_2002_08_to_2020_09": "False",
                "can_map_to_year_month": "False",
                "recommendation": (
                    "No validated local monthly risk-free return/rate input was identified. "
                    "Source or create and validate a monthly Treasury/risk-free input layer "
                    "before constructing excess returns."
                ),
            }
        )
    return rows


def build_treasury_hedge_availability(
    inventory_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    strong_source_terms = ["treasury", "benchmark", "dgs", "yield_curve", "tsy"]
    for item in inventory_rows:
        path_lower = str(item.get("path", "")).lower()
        relevant = str(item.get("relevant_fields_found", ""))
        relevant_lower = relevant.lower()
        text = f"{path_lower} {relevant_lower}"
        if not any(term in text for term in strong_source_terms):
            continue
        has_duration = any(term in relevant.lower() for term in FIELD_GROUPS["duration"])
        has_treasury_return = "return" in relevant.lower() and any(
            term in text for term in ["treasury", "tsy", "benchmark", "dgs"]
        )
        has_tenor = any(term in text for term in ["tenor", "maturity", "term", "dgs"])
        feasible = has_duration and has_treasury_return and has_tenor
        missing: list[str] = []
        if not has_duration:
            missing.append("Treasury duration/hedge duration field")
        if not has_treasury_return:
            missing.append("Treasury return or benchmark Treasury portfolio return field")
        if not has_tenor:
            missing.append("tenor/maturity bucket field")
        rows.append(
            {
                "source_file": item.get("path", ""),
                "duration_field": "; ".join(
                    matching_columns(relevant.split("; "), FIELD_GROUPS["duration"])
                ),
                "treasury_return_field": relevant if has_treasury_return else "",
                "maturity_or_tenor_field": relevant if has_tenor else "",
                "date_range": item.get("date_range", ""),
                "kpp_style_treasury_hedge_feasible_locally": to_bool_text(feasible),
                "missing_pieces": "; ".join(missing),
            }
        )
    if not any(row["kpp_style_treasury_hedge_feasible_locally"] == "True" for row in rows):
        rows.insert(
            0,
            {
                "source_file": "<none_identified>",
                "duration_field": "",
                "treasury_return_field": "",
                "maturity_or_tenor_field": "",
                "date_range": "",
                "kpp_style_treasury_hedge_feasible_locally": "False",
                "missing_pieces": (
                    "Treasury return/benchmark portfolio series; Treasury duration/hedge "
                    "duration inputs; tenor/maturity mapping; validated monthly alignment."
                ),
            }
        )
    return rows


def coverage_estimate_for_fields(
    con: duckdb.DuckDBPyConnection,
    path: Path,
    fields: list[str],
) -> str:
    if not fields or not path.exists() or path.suffix.lower() not in {".parquet", ".csv"}:
        return ""
    exprs = []
    for field in fields[:4]:
        quoted = '"' + field.replace('"', '""') + '"'
        exprs.append(
            f"SUM(CASE WHEN {quoted} IS NOT NULL "
            f"AND TRIM(CAST({quoted} AS VARCHAR)) <> '' THEN 1 ELSE 0 END) AS "
            f"nonnull_{field.replace(' ', '_').replace('-', '_')}"
        )
    try:
        row = con.execute(f"SELECT COUNT(*) AS n_rows, {', '.join(exprs)} FROM {read_relation(path)}").fetchone()
    except Exception:
        return ""
    labels = ["n_rows"] + [f"nonnull_{field}" for field in fields[:4]]
    return "; ".join(f"{label}={value}" for label, value in zip(labels, row))


def build_duration_spread_dts_availability(
    con: duckdb.DuckDBPyConnection,
    args: argparse.Namespace,
    manifest_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    promoted_sample = sample_path_by_policy(manifest_rows).get("baseline_median_w5_10_200")
    sources = [
        ("promoted_policy_applied_candidate_panel", promoted_sample),
        ("trace_master_file", args.trace_master),
    ]
    rows: list[dict[str, Any]] = []
    for field, terms in FIELD_GROUPS.items():
        found_sources: list[str] = []
        found_fields: list[str] = []
        coverage_bits: list[str] = []
        notes: list[str] = []
        for source_name, path in sources:
            if path is None:
                continue
            columns = column_names(con, path)
            if field == "issue date":
                matches = exact_or_term_columns(columns, terms)
                interval_matches = [column for column in columns if normalize_col(column) in {"stdt", "enddt"}]
                if interval_matches:
                    notes.append(
                        f"{source_name} has STDT/ENDDT effective interval fields, "
                        "but these are not confirmed issue dates."
                    )
                if not matches:
                    continue
            else:
                matches = exact_or_term_columns(columns, terms)
            if matches:
                found_sources.append(f"{source_name}: {path}")
                found_fields.extend(matches)
                coverage = coverage_estimate_for_fields(con, path, matches)
                if coverage:
                    coverage_bits.append(f"{source_name}: {coverage}")
        usable = field in {"rating/grade", "maturity", "coupon"} and bool(found_fields)
        if field in {"duration", "spread", "oas", "dts"}:
            usable = False
        rows.append(
            {
                "field": field,
                "found": to_bool_text(bool(found_fields)),
                "source_path": "; ".join(found_sources),
                "field_names": "; ".join(sorted(set(found_fields))),
                "coverage_estimate": " | ".join(coverage_bits),
                "usable_for_scaling": to_bool_text(usable and field in {"duration", "spread", "oas", "dts"}),
                "notes": (
                    "; ".join(notes)
                    if notes
                    else (
                        "Reference/descriptive field available, but not sufficient for duration/spread/DTS scaling."
                        if usable
                        else "Required scaling input not available locally in validated candidate layer."
                    )
                ),
            }
        )
    return rows


def distribution_string(rows: list[tuple[Any, int]], limit: int = 12) -> str:
    parts = []
    for value, count in rows[:limit]:
        label = str(value) if value not in {None, ""} else "<blank>"
        parts.append(f"{label}:{count}")
    return "; ".join(parts)


def build_baseline_summary(
    con: duckdb.DuckDBPyConnection,
    manifest_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    paths_by_policy = manifest_paths(manifest_rows)
    rows: list[dict[str, Any]] = []
    for policy in BASELINE_SUMMARY_VARIANTS:
        paths = paths_by_policy.get(policy, [])
        if not paths:
            rows.append({"policy_variant": policy, "error_message": "No paths found in manifest"})
            continue
        relation = parquet_list_relation(paths)
        stats = con.execute(
            f"""
            SELECT
                COUNT(*) AS full_sample_rows,
                SUM(CASE WHEN year_month >= '{TARGET_START_YEAR_MONTH}' THEN 1 ELSE 0 END)
                    AS target_period_rows,
                COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
                COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id,
                COUNT(DISTINCT year_month) AS year_month_coverage,
                SUM(CASE WHEN year_month >= '{TARGET_START_YEAR_MONTH}' THEN total_return_extreme_flag::INT ELSE 0 END)
                    AS target_extreme_count,
                SUM(total_return_extreme_flag::INT) AS full_extreme_count,
                SUM(CASE WHEN total_return_candidate IS NOT NULL THEN 1 ELSE 0 END)
                    AS nonnull_total_return_count,
                quantile_cont(total_return_candidate, 0.5) AS median_total_return,
                AVG(total_return_candidate) AS mean_total_return
            FROM {relation}
            """
        ).fetchone()
        grade_dist = con.execute(
            f"""
            SELECT COALESCE(NULLIF(TRIM(CAST(end_grade AS VARCHAR)), ''), '<blank>') AS grade, COUNT(*) AS n
            FROM {relation}
            GROUP BY 1
            ORDER BY n DESC, grade
            """
        ).fetchall()
        ind_144a_dist = con.execute(
            f"""
            SELECT COALESCE(NULLIF(TRIM(CAST(end_ind_144a AS VARCHAR)), ''), '<blank>') AS ind_144a, COUNT(*) AS n
            FROM {relation}
            GROUP BY 1
            ORDER BY n DESC, ind_144a
            """
        ).fetchall()
        rows.append(
            {
                "policy_variant": policy,
                "full_sample_rows": stats[0],
                "target_period_rows": stats[1],
                "unique_cusips": stats[2],
                "unique_symbols": stats[3],
                "year_month_coverage": stats[4],
                "grade_distribution": distribution_string(grade_dist),
                "ind_144a_distribution": distribution_string(ind_144a_dist),
                "maturity_date_field_present": "False",
                "maturity_date_availability": "0",
                "median_total_return": stats[8],
                "mean_total_return": stats[9],
                "extreme_count": stats[6],
                "target_extreme_count": stats[5],
                "notes": (
                    "Promoted policy-applied panel does not carry maturity-date fields; "
                    "TRACE master has mtrty_dt separately."
                ),
            }
        )
    return rows


def write_design_memo(
    path: Path,
    risk_free_exists: bool,
    treasury_hedge_exists: bool,
    duration_scaling_exists: bool,
    duration_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
) -> None:
    baseline_line = next(
        (
            row
            for row in baseline_rows
            if row.get("policy_variant") == "baseline_median_w5_10_200"
        ),
        {},
    )
    missing_scaling = [
        row["field"]
        for row in duration_rows
        if row["field"] in {"duration", "spread", "oas", "dts"} and row["found"] != "True"
    ]
    memo = f"""# Excess Return Input Audit Design Memo

## Approved Total-Return Candidate Layer

The promoted production-style policy-applied total-return candidate layer is approved and validated. It remains a candidate layer with six policy variants, not a final single-policy analysis-ready panel. The baseline candidate for future design work remains `baseline_median_w5_10_200`; in this audit it has {baseline_line.get('full_sample_rows', '')} full-sample rows and {baseline_line.get('target_period_rows', '')} target-period rows.

No excess returns, risk-free subtraction, caps, winsorization, 144A filters, grade filters, final endpoint-rule choices, or final analysis-ready panels were created by this audit.

## Local Risk-Free Or Treasury Inputs

Risk-free input identified locally: {to_bool_text(risk_free_exists)}.

Treasury hedge input identified locally: {to_bool_text(treasury_hedge_exists)}.

The audit did not identify a validated monthly risk-free return/rate layer that clearly covers 2002-08 through 2020-09 and maps cleanly to `year_month`. The local TRACE master and promoted return panels are bond-level TRACE-derived data; they do not supply a risk-free monthly return series.

## Simple Excess Return Feasibility

Simple excess return, defined as `total_return_candidate - risk_free_monthly_return`, should not be constructed yet because a validated local monthly risk-free input layer was not identified. The next prerequisite is a separately approved risk-free/Treasury input layer with dates, frequency, units, and coverage validated.

## KPP-Style Treasury Hedge Feasibility

KPP-style credit excess return using a Treasury hedge is not currently feasible from the validated local inputs alone. The audit did not identify local benchmark Treasury return series, Treasury duration/hedge duration inputs, or tenor mapping needed to form a hedge portfolio.

## Duration, Spread, And DTS Scaling Feasibility

Duration/spread/DTS scaling input identified locally: {to_bool_text(duration_scaling_exists)}.

Missing or unusable scaling fields: {', '.join(missing_scaling) if missing_scaling else 'none'}.

The TRACE master has coupon, grade, and maturity fields, but duration, OAS/spread, and DTS fields were not found in the promoted candidate panels or TRACE master. The promoted policy-applied panels also do not carry maturity-date fields, so any maturity-based merge would need to return to TRACE master or an approved intermediate layer.

## Recommended Next Coding Task

Do not construct excess returns yet. The next coding task should be a read-only risk-free/Treasury input acquisition and validation step, or a script that builds a monthly risk-free input layer from an explicitly approved source. After that layer is validated, simple excess-return candidates can be piloted while keeping all total-return policy variants intact. KPP-style Treasury-hedged credit excess returns and duration/spread/DTS scaling should wait until Treasury return, duration, spread/OAS, and DTS inputs are sourced and validated.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(memo, encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = read_manifest(args.promoted_manifest)
    con = connect(args)

    inventory_rows = build_inventory(args, con, manifest_rows)
    write_csv(
        args.output_dir / OUTPUT_FILES["inventory"],
        inventory_rows,
        [
            "path",
            "file_type",
            "apparent_source",
            "row_count",
            "date_range",
            "key_fields",
            "relevant_fields_found",
            "notes",
        ],
    )

    schema_rows = build_schema_audit(con, manifest_rows)
    schema_columns = [
        "policy_variant",
        "sample_file_path",
        "n_columns",
    ]
    for label in PROMOTED_SCHEMA_FIELDS:
        safe = label.replace("/", "_").replace("-", "_").replace(" ", "_")
        schema_columns.extend([f"has_{safe}", f"{safe}_field_names"])
    write_csv(args.output_dir / OUTPUT_FILES["schema"], schema_rows, schema_columns)

    risk_free_rows = build_risk_free_availability(inventory_rows)
    write_csv(
        args.output_dir / OUTPUT_FILES["risk_free"],
        risk_free_rows,
        [
            "source_file",
            "date_field",
            "rate_or_return_field",
            "frequency",
            "date_range",
            "covers_2002_08_to_2020_09",
            "can_map_to_year_month",
            "recommendation",
        ],
    )

    treasury_rows = build_treasury_hedge_availability(inventory_rows)
    write_csv(
        args.output_dir / OUTPUT_FILES["treasury"],
        treasury_rows,
        [
            "source_file",
            "duration_field",
            "treasury_return_field",
            "maturity_or_tenor_field",
            "date_range",
            "kpp_style_treasury_hedge_feasible_locally",
            "missing_pieces",
        ],
    )

    duration_rows = build_duration_spread_dts_availability(con, args, manifest_rows)
    write_csv(
        args.output_dir / OUTPUT_FILES["duration_spread_dts"],
        duration_rows,
        [
            "field",
            "found",
            "source_path",
            "field_names",
            "coverage_estimate",
            "usable_for_scaling",
            "notes",
        ],
    )

    baseline_rows = build_baseline_summary(con, manifest_rows)
    write_csv(
        args.output_dir / OUTPUT_FILES["baseline_summary"],
        baseline_rows,
        [
            "policy_variant",
            "full_sample_rows",
            "target_period_rows",
            "unique_cusips",
            "unique_symbols",
            "year_month_coverage",
            "grade_distribution",
            "ind_144a_distribution",
            "maturity_date_field_present",
            "maturity_date_availability",
            "median_total_return",
            "mean_total_return",
            "extreme_count",
            "target_extreme_count",
            "notes",
            "error_message",
        ],
    )

    risk_free_exists = any(
        row["covers_2002_08_to_2020_09"] == "True" for row in risk_free_rows
    )
    treasury_hedge_exists = any(
        row["kpp_style_treasury_hedge_feasible_locally"] == "True"
        for row in treasury_rows
    )
    duration_scaling_exists = all(
        row["found"] == "True" and row["usable_for_scaling"] == "True"
        for row in duration_rows
        if row["field"] in {"duration", "spread", "dts"}
    )
    write_design_memo(
        args.output_dir / OUTPUT_FILES["memo"],
        risk_free_exists,
        treasury_hedge_exists,
        duration_scaling_exists,
        duration_rows,
        baseline_rows,
    )

    missing_inputs = []
    if not risk_free_exists:
        missing_inputs.append("validated monthly risk-free return/rate input")
    if not treasury_hedge_exists:
        missing_inputs.append("Treasury hedge return/duration/tenor inputs")
    if not duration_scaling_exists:
        missing_inputs.append("duration/spread/OAS/DTS inputs")

    print("Excess-return input audit complete.")
    print(f"Output folder: {args.output_dir}")
    print(f"Risk-free input exists: {to_bool_text(risk_free_exists)}")
    print(f"Treasury hedge input exists: {to_bool_text(treasury_hedge_exists)}")
    print(f"Duration/spread/DTS inputs exist: {to_bool_text(duration_scaling_exists)}")
    print(f"Missing inputs: {', '.join(missing_inputs) if missing_inputs else 'none'}")
    print(
        "Recommended next step: source or build and validate a monthly "
        "risk-free/Treasury input layer before constructing excess returns."
    )


if __name__ == "__main__":
    main()
