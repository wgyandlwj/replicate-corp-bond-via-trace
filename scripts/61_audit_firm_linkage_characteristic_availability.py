#!/usr/bin/env python3
"""Audit firm-linkage and characteristic availability for TRACE candidates.

This read-only audit inventories local linkage/characteristic data and compares
the broad validated TRACE excess-return candidate layer to the WRDS/TRACE paper
sample anchors. It does not write a final panel, apply final sample filters,
drop production rows, cap or winsorize returns, construct scaled returns, or
modify candidate files.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Any

import duckdb


PAPER_ROWS = 144_933
PAPER_BONDS = 4_380
FOCUS_POLICY = "baseline_median_w5_10_200"
TARGET_START = "2003-08"
TARGET_END = "2020-09"
INVENTORY_ROOTS = [Path("data"), Path("references"), Path("docs")]
IDENTIFIER_FIELDS = {
    "gvkey",
    "permno",
    "lpermno",
    "lpermco",
    "permco",
    "iid",
    "ncusip",
    "cusip",
    "cusip_id",
    "cik",
    "conm",
}
CHARACTERISTIC_KEYWORDS = {
    "me",
    "mve",
    "market",
    "cap",
    "book",
    "bm",
    "btm",
    "be",
    "at",
    "lt",
    "debt",
    "dltt",
    "dlc",
    "ebitda",
    "profit",
    "roa",
    "mom",
    "momentum",
    "vol",
    "sigma",
    "ret",
    "prc",
    "shrout",
    "rating",
    "grade",
    "spread",
    "oas",
    "duration",
    "dts",
    "vix",
    "beta",
    "amount",
    "face",
}
PATH_KEYWORDS = {
    "crsp",
    "compustat",
    "ccm",
    "permno",
    "gvkey",
    "lperm",
    "ncusip",
    "stock",
    "equity",
    "fundamental",
    "rating",
    "spread",
    "duration",
    "oas",
    "dts",
    "vix",
    "treasury",
    "fixed_term",
    "trace_master",
    "trace_coupon",
    "kelly",
    "ssrn",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit firm-linkage and characteristic availability."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/excess_return_candidates/"
            "_excess_return_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/firm_linkage_characteristic_availability"),
    )
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_firm_linkage_characteristics_duckdb"),
    )
    parser.add_argument("--outlier-sample-size", type=int, default=1000)
    return parser.parse_args()


def qstr(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def to_int(value: Any) -> int:
    if value is None:
        return 0
    text = str(value).strip()
    if not text:
        return 0
    return int(float(text))


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    return value


def write_dict_report(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: csv_value(row.get(column, "")) for column in columns})
    print(f"Wrote {path}")


def write_query_report(con: duckdb.DuckDBPyConnection, path: Path, sql: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({sql}) TO {qstr(path)} (HEADER, DELIMITER ',')")
    print(f"Wrote {path}")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"Wrote {path}")


def configure_duckdb(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> None:
    args.duckdb_temp_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET memory_limit = {qstr(args.duckdb_memory_limit)}")
    con.execute(f"SET temp_directory = {qstr(args.duckdb_temp_dir)}")
    con.execute("SET preserve_insertion_order = false")


def fetch_dicts(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, Any]]:
    result = con.execute(sql)
    columns = [item[0] for item in result.description]
    return [dict(zip(columns, row)) for row in result.fetchall()]


def fetch_one(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    rows = fetch_dicts(con, sql)
    if len(rows) != 1:
        raise ValueError(f"Expected one row, got {len(rows)} rows for query:\n{sql}")
    return rows[0]


def read_manifest(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def focus_paths(manifest_rows: list[dict[str, Any]]) -> list[str]:
    paths = [
        row["output_path"]
        for row in manifest_rows
        if row.get("policy_variant") == FOCUS_POLICY
        and row.get("year_month", f"{int(row['year']):04d}-{int(row['month']):02d}") >= TARGET_START
        and row.get("year_month", f"{int(row['year']):04d}-{int(row['month']):02d}") <= TARGET_END
    ]
    if not paths:
        paths = [
            row["output_path"]
            for row in manifest_rows
            if row.get("policy_variant") == FOCUS_POLICY
            and f"{int(row['year']):04d}-{int(row['month']):02d}" >= TARGET_START
            and f"{int(row['year']):04d}-{int(row['month']):02d}" <= TARGET_END
        ]
    missing = [path for path in paths if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(f"Missing focus policy file, first missing: {missing[0]}")
    return sorted(paths)


def inspect_columns(con: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    suffix = path.suffix.lower()
    try:
        if suffix == ".parquet":
            return [
                str(row[0])
                for row in con.execute(
                    f"DESCRIBE SELECT * FROM read_parquet({qstr(path)})"
                ).fetchall()
            ]
        if suffix == ".csv":
            with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
                reader = csv.reader(handle)
                return next(reader, [])
    except Exception:
        return []
    return []


def easy_row_count(con: duckdb.DuckDBPyConnection, path: Path, file_size: int) -> str:
    suffix = path.suffix.lower()
    try:
        if suffix == ".parquet":
            return str(
                con.execute(
                    f"SELECT COUNT(*) FROM read_parquet({qstr(path)})"
                ).fetchone()[0]
            )
        if suffix == ".csv" and file_size <= 250_000_000:
            return str(
                con.execute(
                    f"SELECT COUNT(*) FROM read_csv_auto({qstr(path)}, ignore_errors=true)"
                ).fetchone()[0]
            )
    except Exception:
        return ""
    return ""


def easy_date_range(con: duckdb.DuckDBPyConnection, path: Path, columns: list[str]) -> str:
    date_cols = [
        col
        for col in columns
        if any(token in col.lower() for token in ["date", "datadate", "mcaldt", "month", "year_month"])
    ]
    if not date_cols or path.suffix.lower() not in {".csv", ".parquet"}:
        return ""
    col = date_cols[0]
    relation = (
        f"read_parquet({qstr(path)})"
        if path.suffix.lower() == ".parquet"
        else f"read_csv_auto({qstr(path)}, ignore_errors=true)"
    )
    try:
        row = con.execute(
            f"""
            SELECT
                MIN(TRY_CAST({col} AS VARCHAR)) AS first_value,
                MAX(TRY_CAST({col} AS VARCHAR)) AS last_value
            FROM {relation}
            """
        ).fetchone()
        return f"{row[0]} to {row[1]}"
    except Exception:
        return ""


def classify_inventory_row(path: Path, columns: list[str]) -> tuple[bool, str, str, str, str]:
    lower_path = str(path).lower()
    lower_cols = {col.lower() for col in columns}
    key_fields = sorted(col for col in columns if col.lower() in IDENTIFIER_FIELDS)
    characteristic_fields = sorted(
        col
        for col in columns
        if any(keyword in col.lower() for keyword in CHARACTERISTIC_KEYWORDS)
    )
    path_hit = any(keyword in lower_path for keyword in PATH_KEYWORDS)
    column_hit = bool(key_fields or characteristic_fields)
    basename = path.name.lower()
    likely_use = "reference/documentation"
    if any(token in lower_path for token in ["ccm", "linktable", "link_table"]):
        likely_use = "firm_linkage"
    elif any(token in lower_path for token in ["crsp", "stock", "equity", "permno"]):
        likely_use = "equity_returns_or_risk_free"
    elif any(token in lower_path for token in ["compustat", "fundamental", "gvkey"]):
        likely_use = "accounting_characteristics"
    elif any(token in lower_path for token in ["rating", "spread", "oas", "duration", "dts"]):
        likely_use = "bond_characteristics"
    elif "trace_master_file" in basename:
        likely_use = "trace_master_bond_fields"
    elif any(token in lower_path for token in ["treasury", "fixed_term"]):
        likely_use = "risk_free_or_treasury_inputs"
    notes = []
    if key_fields:
        notes.append("identifier fields present")
    if characteristic_fields:
        notes.append("characteristic-like fields present")
    if path_hit and not column_hit:
        notes.append("path keyword match")
    return (
        path_hit or column_hit,
        "|".join(key_fields),
        "|".join(key_fields),
        "|".join(characteristic_fields),
        likely_use + ("; " + "; ".join(notes) if notes else ""),
    )


def inventory_local_files(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for root in INVENTORY_ROOTS:
        if not root.exists():
            continue
        for dirpath, _, filenames in os.walk(root):
            if "/.git/" in dirpath:
                continue
            path_parts = set(Path(dirpath).parts)
            if root == Path("data"):
                # Keep the inventory focused on source/input/reference data.
                # Generated audit tables contain many fields that look like
                # characteristics but are outputs from earlier pipeline stages.
                if "audit" in path_parts or "cleaning_pilot" in path_parts or "cleaned" in path_parts:
                    continue
                if "derived" in path_parts and "inputs" not in path_parts:
                    continue
            for filename in filenames:
                path = Path(dirpath) / filename
                suffix = path.suffix.lower()
                if suffix not in {".csv", ".parquet", ".duckdb", ".md", ".pdf", ".txt"}:
                    continue
                columns = inspect_columns(con, path)
                include, key_fields, id_fields, char_fields, notes = classify_inventory_row(path, columns)
                if not include:
                    continue
                file_size = path.stat().st_size
                row_count = easy_row_count(con, path, file_size)
                date_range = easy_date_range(con, path, columns)
                rows.append(
                    {
                        "path": str(path),
                        "file_type": suffix.lstrip("."),
                        "row_count": row_count,
                        "date_range": date_range,
                        "key_fields_found": key_fields,
                        "candidate_identifier_fields": id_fields,
                        "characteristic_fields_found": char_fields,
                        "likely_use": notes.split("; ")[0],
                        "notes": notes,
                    }
                )
    return sorted(rows, key=lambda row: row["path"])


def create_target_view(con: duckdb.DuckDBPyConnection, paths: list[str]) -> None:
    path_list = "[" + ",".join(qstr(path) for path in paths) + "]"
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW target_baseline_raw AS
        SELECT *
        FROM read_parquet({path_list})
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW target_baseline AS
        SELECT
            *,
            SUBSTR(cusip_id, 1, 6) AS cusip6,
            SUBSTR(cusip_id, 1, 8) AS cusip8,
            SUBSTR(cusip_id, 1, 6) AS issuer_like_id,
            cusip_id || '|' || bond_sym_id AS cusip_bond_pair,
            CAST(SUBSTR(year_month, 1, 4) AS INTEGER) AS sample_year,
            begin_grade = 'I' AND end_grade = 'I' AS investment_grade_like_flag,
            begin_grade = 'H' AND end_grade = 'H' AS high_yield_like_flag,
            (
                (begin_grade = 'I' AND end_grade = 'I')
                OR (begin_grade = 'H' AND end_grade = 'H')
            ) AS known_grade_flag,
            NOT (
                (begin_grade = 'I' AND end_grade = 'I')
                OR (begin_grade = 'H' AND end_grade = 'H')
            ) AS unknown_grade_flag,
            (
                UPPER(COALESCE(begin_ind_144a, '')) = 'Y'
                OR UPPER(COALESCE(end_ind_144a, '')) = 'Y'
            ) AS any_144a_y_flag,
            (
                NULLIF(TRIM(COALESCE(CAST(begin_cpn_rt AS VARCHAR), '')), '') IS NOT NULL
                AND NULLIF(TRIM(COALESCE(CAST(end_cpn_rt AS VARCHAR), '')), '') IS NOT NULL
                AND NULLIF(TRIM(COALESCE(begin_cpn_type_cd, '')), '') IS NOT NULL
                AND NULLIF(TRIM(COALESCE(end_cpn_type_cd, '')), '') IS NOT NULL
            ) AS coupon_fields_present_flag,
            COALESCE(maturity_join_available_flag, false) AS maturity_present_flag,
            COALESCE(rf1m_available_flag, false) AS rf1m_present_flag,
            COALESCE(treasury_return_available_flag, false) AS treasury_present_flag
        FROM target_baseline_raw
        """
    )


def write_bond_identifier_audit(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    write_query_report(
        con,
        output_dir / "bond_identifier_audit.csv",
        f"""
        WITH identifier_rows AS (
            SELECT 'cusip_id' AS identifier_type, cusip_id AS identifier_value FROM target_baseline
            UNION ALL
            SELECT 'bond_sym_id', bond_sym_id FROM target_baseline
            UNION ALL
            SELECT 'cusip_id_bond_sym_id_pair', cusip_bond_pair FROM target_baseline
            UNION ALL
            SELECT 'cusip6', cusip6 FROM target_baseline
            UNION ALL
            SELECT 'cusip8', cusip8 FROM target_baseline
            UNION ALL
            SELECT 'issuer_like_id', issuer_like_id FROM target_baseline
        ),
        counts AS (
            SELECT identifier_type, identifier_value, COUNT(*) AS n_rows
            FROM identifier_rows
            WHERE identifier_value IS NOT NULL AND identifier_value <> ''
            GROUP BY 1, 2
        ),
        summary AS (
            SELECT
                identifier_type,
                COUNT(*) AS n_unique,
                SUM(n_rows) AS n_rows,
                median(n_rows) AS median_rows_per_identifier,
                quantile_cont(n_rows, 0.95) AS p95_rows_per_identifier
            FROM counts
            GROUP BY identifier_type
        ),
        issuer_bonds AS (
            SELECT cusip6 AS issuer_like_id, COUNT(DISTINCT cusip_bond_pair) AS n_bonds
            FROM target_baseline
            GROUP BY 1
        )
        SELECT
            identifier_type,
            n_unique,
            n_rows,
            median_rows_per_identifier,
            p95_rows_per_identifier,
            n_unique - {PAPER_BONDS} AS comparison_to_paper_4380_bonds,
            CASE
                WHEN identifier_type = 'issuer_like_id' THEN
                    'issuer-like CUSIP6; median bonds per issuer=' ||
                    (SELECT CAST(median(n_bonds) AS VARCHAR) FROM issuer_bonds) ||
                    '; p95 bonds per issuer=' ||
                    (SELECT CAST(quantile_cont(n_bonds, 0.95) AS VARCHAR) FROM issuer_bonds)
                ELSE 'candidate bond identifier definition'
            END AS notes
        FROM summary
        ORDER BY identifier_type
        """,
    )


def candidate_firm_sources(inventory_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = []
    for row in inventory_rows:
        lower = row["path"].lower()
        fields = set(row.get("candidate_identifier_fields", "").lower().split("|"))
        firm_like_path = any(
            token in lower
            for token in ["crsp", "compustat", "ccm", "permno", "gvkey", "stock", "equity"]
        )
        trace_or_return = any(
            token in lower
            for token in [
                "trace_enhanced",
                "trace_master",
                "excess_return",
                "total_return",
                "monthly_returns/trace",
                "audit/phase2",
            ]
        )
        useful_fields = bool(fields & {"gvkey", "permno", "lpermno", "lpermco", "ncusip", "cusip"})
        if firm_like_path and useful_fields and not trace_or_return:
            candidates.append(row)
    return candidates


def write_firm_linkage_feasibility(
    output_dir: Path,
    baseline_count: int,
    inventory_rows: list[dict[str, Any]],
) -> bool:
    candidates = candidate_firm_sources(inventory_rows)
    rows: list[dict[str, Any]] = []
    if not candidates:
        for method in [
            "issuer_cusip6_to_compustat_or_crsp_cusip",
            "cusip8_or_cusip9_to_security_cusip_or_ncusip",
            "ccm_link_table_date_aware",
            "existing_gvkey_permno_in_return_layer",
        ]:
            rows.append(
                {
                    "link_method": method,
                    "data_source": "not_found_locally",
                    "n_rows_attempted": baseline_count,
                    "n_rows_linked": 0,
                    "share_rows_linked": 0.0,
                    "n_unique_bonds_linked": 0,
                    "n_unique_issuers_linked": 0,
                    "n_unique_gvkey": 0,
                    "n_unique_permno": 0,
                    "n_multiple_link_rows": 0,
                    "multiple_link_share": 0.0,
                    "notes": "No local CRSP stock, Compustat, or CCM link table source with usable firm identifiers was found.",
                }
            )
    else:
        for candidate in candidates:
            rows.append(
                {
                    "link_method": "candidate_file_requires_dedicated_date_aware_link_audit",
                    "data_source": candidate["path"],
                    "n_rows_attempted": baseline_count,
                    "n_rows_linked": "",
                    "share_rows_linked": "",
                    "n_unique_bonds_linked": "",
                    "n_unique_issuers_linked": "",
                    "n_unique_gvkey": "",
                    "n_unique_permno": "",
                    "n_multiple_link_rows": "",
                    "multiple_link_share": "",
                    "notes": "Potential firm-linkage file detected; a dedicated date-aware linkage audit is needed before applying links.",
                }
            )
    write_dict_report(
        output_dir / "firm_linkage_feasibility.csv",
        rows,
        [
            "link_method",
            "data_source",
            "n_rows_attempted",
            "n_rows_linked",
            "share_rows_linked",
            "n_unique_bonds_linked",
            "n_unique_issuers_linked",
            "n_unique_gvkey",
            "n_unique_permno",
            "n_multiple_link_rows",
            "multiple_link_share",
            "notes",
        ],
    )
    return bool(candidates)


def write_characteristic_availability(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    baseline_count: int,
    firm_sources_available: bool,
) -> None:
    specs = [
        ("total_return_candidate", "return_candidate", "total_return_candidate IS NOT NULL", "validated return field"),
        ("simple_rf1m_excess_return_candidate", "excess_return_candidate", "simple_rf1m_excess_return_candidate IS NOT NULL", "validated simple RF excess field"),
        ("treasury_tenor_matched_excess_return_candidate", "excess_return_candidate", "treasury_tenor_matched_excess_return_candidate IS NOT NULL", "validated Treasury-matched excess field"),
        ("matched_treasury_tenor", "treasury_input", "matched_treasury_tenor IS NOT NULL", "Treasury tenor assignment"),
        ("remaining_maturity_years", "return_candidate", "remaining_maturity_years IS NOT NULL", "computed remaining maturity"),
        ("coupon rate/type", "TRACE master", "coupon_fields_present_flag", "begin/end coupon fields present"),
        ("grade", "TRACE master", "known_grade_flag", "I/H grade category known and stable"),
        ("144A", "TRACE master", "begin_ind_144a IS NOT NULL AND end_ind_144a IS NOT NULL", "144A flags carried, not filtered"),
        ("maturity", "TRACE master", "maturity_present_flag", "maturity joined from total-return candidates"),
        ("total/excess extreme flags", "return_candidate", "total_return_extreme_flag IS NOT NULL AND simple_rf1m_excess_return_extreme_flag IS NOT NULL AND treasury_tenor_matched_excess_return_extreme_flag IS NOT NULL", "diagnostic flags present"),
    ]
    rows: list[dict[str, Any]] = []
    for field, source, condition, notes in specs:
        row = fetch_one(
            con,
            f"""
            SELECT
                SUM(CASE WHEN {condition} THEN 1 ELSE 0 END) AS availability_rows,
                COUNT(DISTINCT CASE WHEN {condition} THEN cusip_id END) AS n_unique_bonds_with_field,
                COUNT(DISTINCT CASE WHEN {condition} THEN year_month END) AS n_unique_months_with_field
            FROM target_baseline
            """,
        )
        availability_rows = to_int(row["availability_rows"])
        rows.append(
            {
                "field_or_characteristic": field,
                "source": source,
                "availability_rows": availability_rows,
                "availability_share": availability_rows / baseline_count if baseline_count else 0,
                "n_unique_bonds_with_field": to_int(row["n_unique_bonds_with_field"]),
                "n_unique_months_with_field": to_int(row["n_unique_months_with_field"]),
                "notes": notes,
            }
        )
    missing_specs = [
        ("market equity", "CRSP/Compustat", "firm data missing"),
        ("book-to-market or book-to-price", "Compustat + market equity", "firm data missing"),
        ("leverage / total debt", "Compustat", "firm data missing"),
        ("debt-to-EBITDA", "Compustat", "firm data missing"),
        ("profitability", "Compustat", "firm data missing"),
        ("firm size", "CRSP/Compustat", "firm data missing"),
        ("equity return momentum", "CRSP stock returns", "firm data missing"),
        ("equity volatility", "CRSP stock daily/monthly", "firm data missing"),
        ("distance-to-default proxy", "CRSP + Compustat", "firm data missing"),
        ("bond rating", "TRACE grade only", "full rating history not found locally"),
        ("bond age", "issue date input", "issue date not present in candidate layer"),
        ("amount outstanding or face value", "bond characteristics", "not found locally"),
        ("duration/spread/OAS/DTS proxies", "bond characteristics", "not found locally beyond Treasury tenor and maturity"),
        ("VIX beta or market beta", "VIX/market index + returns", "not found locally"),
    ]
    for field, source, note in missing_specs:
        rows.append(
            {
                "field_or_characteristic": field,
                "source": source,
                "availability_rows": "" if firm_sources_available else 0,
                "availability_share": "" if firm_sources_available else 0,
                "n_unique_bonds_with_field": "" if firm_sources_available else 0,
                "n_unique_months_with_field": "" if firm_sources_available else 0,
                "notes": note if not firm_sources_available else "potential source found; dedicated linkage audit required",
            }
        )
    write_dict_report(
        output_dir / "characteristic_availability_summary.csv",
        rows,
        [
            "field_or_characteristic",
            "source",
            "availability_rows",
            "availability_share",
            "n_unique_bonds_with_field",
            "n_unique_months_with_field",
            "notes",
        ],
    )


def write_waterfall(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    firm_sources_available: bool,
) -> None:
    steps = [
        ("0_baseline_full_period", "policy_variant = 'baseline_median_w5_10_200'", "full candidate policy, all months in layer"),
        ("1_target_period_only", "1=1", "target period baseline"),
        ("2_non_extreme_total_return", "ABS(total_return_candidate) <= 0.5", "explicit audit filter only"),
        ("3_non_extreme_simple_rf1m_excess_return", "ABS(total_return_candidate) <= 0.5 AND ABS(simple_rf1m_excess_return_candidate) <= 0.5", "explicit audit filter only"),
        ("4_non_extreme_treasury_matched_excess_return", "ABS(total_return_candidate) <= 0.5 AND ABS(simple_rf1m_excess_return_candidate) <= 0.5 AND ABS(treasury_tenor_matched_excess_return_candidate) <= 0.5", "explicit audit filter only"),
        ("5_known_grade", "ABS(total_return_candidate) <= 0.5 AND ABS(simple_rf1m_excess_return_candidate) <= 0.5 AND ABS(treasury_tenor_matched_excess_return_candidate) <= 0.5 AND known_grade_flag", "TRACE I/H grade category known"),
        ("6_no_144a_audit_only", "ABS(total_return_candidate) <= 0.5 AND ABS(simple_rf1m_excess_return_candidate) <= 0.5 AND ABS(treasury_tenor_matched_excess_return_candidate) <= 0.5 AND known_grade_flag AND NOT any_144a_y_flag", "144A audit filter only, not final"),
    ]
    rows: list[dict[str, Any]] = []
    for step, condition, notes in steps:
        view = "target_baseline"
        if step == "0_baseline_full_period":
            view = "baseline_full"
        row = fetch_one(
            con,
            f"""
            SELECT
                COUNT(*) AS n_rows,
                COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
                COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id,
                COUNT(DISTINCT cusip6) AS n_unique_cusip6
            FROM {view}
            WHERE {condition}
            """,
        )
        rows.append(
            {
                "waterfall_step": step,
                "n_rows": to_int(row["n_rows"]),
                "n_unique_cusip_id": to_int(row["n_unique_cusip_id"]),
                "n_unique_bond_sym_id": to_int(row["n_unique_bond_sym_id"]),
                "n_unique_cusip6": to_int(row["n_unique_cusip6"]),
                "n_unique_gvkey": "",
                "n_unique_permno": "",
                "row_difference_vs_144933": to_int(row["n_rows"]) - PAPER_ROWS,
                "bond_difference_vs_4380": to_int(row["n_unique_cusip_id"]) - PAPER_BONDS,
                "notes": notes,
            }
        )
    for step in [
        "7_linked_to_firm_identifier",
        "8_linked_to_crsp_stock",
        "9_linked_to_compustat_fundamentals",
        "10_all_required_preliminary_characteristics_available",
    ]:
        prior = rows[-1]
        rows.append(
            {
                "waterfall_step": step,
                "n_rows": prior["n_rows"] if not firm_sources_available else "",
                "n_unique_cusip_id": prior["n_unique_cusip_id"] if not firm_sources_available else "",
                "n_unique_bond_sym_id": prior["n_unique_bond_sym_id"] if not firm_sources_available else "",
                "n_unique_cusip6": prior["n_unique_cusip6"] if not firm_sources_available else "",
                "n_unique_gvkey": "",
                "n_unique_permno": "",
                "row_difference_vs_144933": prior["row_difference_vs_144933"] if not firm_sources_available else "",
                "bond_difference_vs_4380": prior["bond_difference_vs_4380"] if not firm_sources_available else "",
                "notes": "not applied; required local firm-linkage/characteristic input is missing" if not firm_sources_available else "potential source found; dedicated linkage audit required",
            }
        )
    write_dict_report(
        output_dir / "sample_waterfall_toward_paper_anchor.csv",
        rows,
        [
            "waterfall_step",
            "n_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_unique_cusip6",
            "n_unique_gvkey",
            "n_unique_permno",
            "row_difference_vs_144933",
            "bond_difference_vs_4380",
            "notes",
        ],
    )


def write_other_reports(con: duckdb.DuckDBPyConnection, output_dir: Path, outlier_sample_size: int) -> None:
    write_query_report(
        con,
        output_dir / "target_baseline_by_year_identifier_counts.csv",
        """
        SELECT
            sample_year AS year,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
            COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id,
            COUNT(DISTINCT cusip6) AS n_unique_cusip6,
            SUM(CASE WHEN known_grade_flag THEN 1 ELSE 0 END) AS n_known_grade,
            SUM(CASE WHEN any_144a_y_flag THEN 1 ELSE 0 END) AS n_144a_y,
            SUM(CASE WHEN total_return_extreme_flag THEN 1 ELSE 0 END) AS n_total_extreme,
            SUM(CASE WHEN simple_rf1m_excess_return_extreme_flag THEN 1 ELSE 0 END) AS n_simple_rf_extreme,
            SUM(CASE WHEN treasury_tenor_matched_excess_return_extreme_flag THEN 1 ELSE 0 END) AS n_treasury_extreme,
            NULL AS n_linked_firm
        FROM target_baseline
        GROUP BY sample_year
        ORDER BY sample_year
        """,
    )
    write_query_report(
        con,
        output_dir / "firm_linkage_outlier_sample.csv",
        f"""
        WITH bond_counts AS (
            SELECT cusip_id, COUNT(*) AS rows_per_bond
            FROM target_baseline
            GROUP BY 1
        ),
        threshold AS (
            SELECT quantile_cont(rows_per_bond, 0.95) AS p95_rows_per_bond
            FROM bond_counts
        )
        SELECT
            t.cusip_id,
            t.bond_sym_id,
            t.cusip6 AS issuer_cusip6,
            t.year_month,
            t.total_return_candidate,
            t.simple_rf1m_excess_return_candidate,
            t.treasury_tenor_matched_excess_return_candidate,
            CASE
                WHEN t.known_grade_flag THEN concat_ws('/', t.begin_grade, t.end_grade)
                ELSE 'unknown_or_mixed'
            END AS grade,
            CASE WHEN t.any_144a_y_flag THEN 'Y' ELSE 'N_or_unknown' END AS "144A",
            t.remaining_maturity_years,
            t.matched_treasury_tenor,
            NULL AS linked_gvkey,
            NULL AS linked_permno,
            b.rows_per_bond
        FROM target_baseline t
        LEFT JOIN bond_counts b ON t.cusip_id = b.cusip_id
        CROSS JOIN threshold
        WHERE
            t.unknown_grade_flag
            OR t.any_144a_y_flag
            OR t.total_return_extreme_flag
            OR t.simple_rf1m_excess_return_extreme_flag
            OR t.treasury_tenor_matched_excess_return_extreme_flag
            OR b.rows_per_bond >= threshold.p95_rows_per_bond
        ORDER BY
            t.total_return_extreme_flag DESC,
            t.simple_rf1m_excess_return_extreme_flag DESC,
            t.treasury_tenor_matched_excess_return_extreme_flag DESC,
            b.rows_per_bond DESC,
            t.year_month
        LIMIT {int(outlier_sample_size)}
        """,
    )


def create_full_and_target_views(con: duckdb.DuckDBPyConnection, manifest_rows: list[dict[str, Any]]) -> None:
    full_paths = [
        row["output_path"]
        for row in manifest_rows
        if row.get("policy_variant") == FOCUS_POLICY
    ]
    full_path_list = "[" + ",".join(qstr(path) for path in sorted(full_paths)) + "]"
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW baseline_full_raw AS
        SELECT *
        FROM read_parquet({full_path_list})
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW baseline_full AS
        SELECT
            *,
            SUBSTR(cusip_id, 1, 6) AS cusip6,
            SUBSTR(cusip_id, 1, 8) AS cusip8,
            SUBSTR(cusip_id, 1, 6) AS issuer_like_id,
            cusip_id || '|' || bond_sym_id AS cusip_bond_pair,
            CAST(SUBSTR(year_month, 1, 4) AS INTEGER) AS sample_year,
            begin_grade = 'I' AND end_grade = 'I' AS investment_grade_like_flag,
            begin_grade = 'H' AND end_grade = 'H' AS high_yield_like_flag,
            (
                (begin_grade = 'I' AND end_grade = 'I')
                OR (begin_grade = 'H' AND end_grade = 'H')
            ) AS known_grade_flag,
            NOT (
                (begin_grade = 'I' AND end_grade = 'I')
                OR (begin_grade = 'H' AND end_grade = 'H')
            ) AS unknown_grade_flag,
            (
                UPPER(COALESCE(begin_ind_144a, '')) = 'Y'
                OR UPPER(COALESCE(end_ind_144a, '')) = 'Y'
            ) AS any_144a_y_flag,
            (
                NULLIF(TRIM(COALESCE(CAST(begin_cpn_rt AS VARCHAR), '')), '') IS NOT NULL
                AND NULLIF(TRIM(COALESCE(CAST(end_cpn_rt AS VARCHAR), '')), '') IS NOT NULL
                AND NULLIF(TRIM(COALESCE(begin_cpn_type_cd, '')), '') IS NOT NULL
                AND NULLIF(TRIM(COALESCE(end_cpn_type_cd, '')), '') IS NOT NULL
            ) AS coupon_fields_present_flag,
            COALESCE(maturity_join_available_flag, false) AS maturity_present_flag,
            COALESCE(rf1m_available_flag, false) AS rf1m_present_flag,
            COALESCE(treasury_return_available_flag, false) AS treasury_present_flag
        FROM baseline_full_raw
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW target_baseline AS
        SELECT *
        FROM baseline_full
        WHERE year_month BETWEEN {qstr(TARGET_START)} AND {qstr(TARGET_END)}
        """
    )


def write_design_memo(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path,
    firm_sources_available: bool,
) -> None:
    baseline = fetch_one(
        con,
        """
        SELECT
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
            COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id
        FROM target_baseline
        """,
    )
    known_grade = fetch_one(
        con,
        """
        SELECT
            SUM(CASE WHEN known_grade_flag THEN 1 ELSE 0 END) AS n_known_grade,
            SUM(CASE WHEN any_144a_y_flag THEN 1 ELSE 0 END) AS n_144a_y
        FROM target_baseline
        """,
    )
    text = f"""# Firm Linkage And Characteristic Availability Design Memo

Current target-period baseline:
- rows: {to_int(baseline['n_rows']):,}
- unique CUSIPs: {to_int(baseline['n_unique_cusip_id']):,}
- unique symbols: {to_int(baseline['n_unique_bond_sym_id']):,}

Paper anchor:
- rows: {PAPER_ROWS:,}
- unique bonds: {PAPER_BONDS:,}

Why the current return sample is much larger:
- The return construction layer keeps broad TRACE bond-month coverage.
- No firm linkage screen has been applied.
- No CRSP stock or Compustat characteristic availability screen has been applied.
- 144A and grade remain diagnostic flags, not final filters.
- Scaled returns, duration/spread/OAS/DTS characteristic screens, and factor-characteristic screens have not been constructed.

Local data status:
- Firm linkage currently feasible: {firm_sources_available}
- Known grade rows in target baseline: {to_int(known_grade['n_known_grade']):,}
- 144A-flagged rows in target baseline: {to_int(known_grade['n_144a_y']):,}
- CRSP Treasury inputs are present and already validated.
- CRSP stock, Compustat fundamentals, and CCM link table inputs were not found as usable local firm-linkage sources unless listed in the inventory report.

Missing or not-yet-audited data:
- CRSP stock monthly/daily data
- Compustat fundamentals annual/quarterly data
- CRSP/Compustat Merged link table
- richer rating, spread, duration, OAS, DTS, amount outstanding, and issue-date data or proxies
- VIX/market index data for beta-style characteristics

Recommended next step:
Acquire or point the project to CRSP stock, Compustat fundamentals, and CCM link
table inputs, then run a dedicated date-aware firm-linkage audit before any
final panel, scaled-return construction, caps, or sample filters are approved.
"""
    write_text(output_dir / "firm_linkage_characteristic_design_memo.md", text)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    configure_duckdb(con, args)
    manifest_rows = read_manifest(args.manifest)
    create_full_and_target_views(con, manifest_rows)

    inventory_rows = inventory_local_files(con)
    write_dict_report(
        args.output_dir / "firm_characteristic_input_inventory.csv",
        inventory_rows,
        [
            "path",
            "file_type",
            "row_count",
            "date_range",
            "key_fields_found",
            "candidate_identifier_fields",
            "characteristic_fields_found",
            "likely_use",
            "notes",
        ],
    )

    baseline_count = to_int(fetch_one(con, "SELECT COUNT(*) AS n FROM target_baseline")["n"])
    write_bond_identifier_audit(con, args.output_dir)
    firm_sources_available = write_firm_linkage_feasibility(
        args.output_dir, baseline_count, inventory_rows
    )
    write_characteristic_availability(
        con, args.output_dir, baseline_count, firm_sources_available
    )
    write_waterfall(con, args.output_dir, firm_sources_available)
    write_other_reports(con, args.output_dir, args.outlier_sample_size)
    write_design_memo(con, args.output_dir, firm_sources_available)

    identifier_summary = fetch_one(
        con,
        """
        SELECT
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
            COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id,
            COUNT(DISTINCT cusip6) AS n_unique_cusip6,
            COUNT(DISTINCT cusip8) AS n_unique_cusip8
        FROM target_baseline
        """,
    )
    closest = fetch_one(
        con,
        """
        SELECT
            'known_grade_nonextreme_audit' AS step,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_id) AS n_unique_cusip_id
        FROM target_baseline
        WHERE ABS(total_return_candidate) <= 0.5
          AND ABS(simple_rf1m_excess_return_candidate) <= 0.5
          AND ABS(treasury_tenor_matched_excess_return_candidate) <= 0.5
          AND known_grade_flag
        """,
    )
    existing_available = fetch_one(
        con,
        """
        SELECT
            SUM(CASE WHEN total_return_candidate IS NOT NULL THEN 1 ELSE 0 END) AS total_return_available,
            SUM(CASE WHEN simple_rf1m_excess_return_candidate IS NOT NULL THEN 1 ELSE 0 END) AS simple_excess_available,
            SUM(CASE WHEN treasury_tenor_matched_excess_return_candidate IS NOT NULL THEN 1 ELSE 0 END) AS treasury_excess_available,
            SUM(CASE WHEN known_grade_flag THEN 1 ELSE 0 END) AS known_grade,
            SUM(CASE WHEN any_144a_y_flag THEN 1 ELSE 0 END) AS n_144a_y
        FROM target_baseline
        """,
    )

    print("\nFirm linkage and characteristic availability audit complete.")
    print(
        "Target baseline rows/CUSIPs/symbols/cusip6/cusip8: "
        f"{to_int(identifier_summary['n_rows']):,} / "
        f"{to_int(identifier_summary['n_unique_cusip_id']):,} / "
        f"{to_int(identifier_summary['n_unique_bond_sym_id']):,} / "
        f"{to_int(identifier_summary['n_unique_cusip6']):,} / "
        f"{to_int(identifier_summary['n_unique_cusip8']):,}"
    )
    print(f"Firm linkage files available: {firm_sources_available}")
    print(
        "Return-side availability rows: "
        f"total={to_int(existing_available['total_return_available']):,}, "
        f"simple_excess={to_int(existing_available['simple_excess_available']):,}, "
        f"treasury_excess={to_int(existing_available['treasury_excess_available']):,}"
    )
    print(
        "Known grade / 144A rows: "
        f"{to_int(existing_available['known_grade']):,} / "
        f"{to_int(existing_available['n_144a_y']):,}"
    )
    print(
        "Closest current audit waterfall count: "
        f"{closest['step']} rows={to_int(closest['n_rows']):,}, "
        f"CUSIPs={to_int(closest['n_unique_cusip_id']):,}; "
        f"paper anchor rows={PAPER_ROWS:,}, bonds={PAPER_BONDS:,}"
    )
    print(
        "Recommended next step: acquire or wire in CRSP stock, Compustat fundamentals, "
        "and CCM link-table inputs, then run a date-aware firm-linkage audit."
    )
    print(f"Output folder: {args.output_dir}")


if __name__ == "__main__":
    main()
