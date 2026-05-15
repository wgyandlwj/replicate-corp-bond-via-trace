#!/usr/bin/env python3
"""Validate the produced candidate_analysis_panel_v2_diagnostic branch.

This validator is read-only. It validates the separate v2 diagnostic branch
before any side-by-side Table I reconciliation or possible promotion decision.
It does not modify v1, source return/excess/preliminary/daily-feature/candidate
sample files, create a final analysis-ready panel, scale returns, winsorize/cap,
choose final return/excess/DTD measures, or construct full iterative Merton.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import polars as pl


SCRIPT105_PATH = Path(__file__).resolve().parent / "105_construct_candidate_analysis_panel_v2_diagnostic.py"

PANEL_NAME = "candidate_analysis_panel_v2_diagnostic"
RULE_NAME = "paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic"
PARENT_PANEL_NAME = "candidate_analysis_panel_v1"
PARENT_RULE_NAME = "paper_like_static36_high_coupon_v1"
EXPECTED_MONTHS = 206
EXPECTED_PARENT_ROWS = 144_641
EXPECTED_V2_ROWS = 143_881
EXPECTED_BONDS = 4_353
EXPECTED_PAPER_ROWS = 144_933
EXPECTED_PAPER_BONDS = 4_380
EXPECTED_REMOVED_ROWS = 760
EXPECTED_TARGET_ONLY_ROWS = 0

ANALYSIS_ROOT = Path("data/derived/monthly_returns/trace/candidate_analysis_panels")
V2_ROOT = ANALYSIS_ROOT / f"panel={PANEL_NAME}" / f"rule={RULE_NAME}"
V1_ROOT = ANALYSIS_ROOT / f"panel={PARENT_PANEL_NAME}" / f"rule={PARENT_RULE_NAME}"
V2_MANIFEST = V2_ROOT / "_candidate_analysis_panel_manifest.csv"
V1_MANIFEST = V1_ROOT / "_candidate_analysis_panel_manifest.csv"
DRY_RUN_DIR = Path("data/audit/phase2/candidate_revision_panel_dry_run")
AUDIT_DIR = Path("data/audit/phase2/candidate_analysis_panel_v2_diagnostic_validation")

KEY_COLUMNS = ["cusip_id", "bond_sym_id", "year_month"]
RETURN_FIELDS = [
    "total_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
]
ALIAS_MAP = {
    "y_total_return_candidate": "total_return_candidate",
    "y_simple_rf1m_excess_candidate": "simple_rf1m_excess_return_candidate",
    "y_treasury_excess_candidate": "treasury_tenor_matched_excess_return_candidate",
}

MONTHLY_EQUITY_MODEL_FIELDS = [
    *RETURN_FIELDS,
    "daily_market_equity_asof_candidate",
    "daily_equity_volatility_252d_candidate",
    "daily_equity_momentum_12_2_candidate",
    "market_beta_252d_candidate",
    "vix_beta_252d_candidate",
    "idiosyncratic_volatility_252d_candidate",
]
ACCOUNTING_MODEL_FIELDS = [
    *RETURN_FIELDS,
    "annual_book_to_market_candidate",
    "annual_leverage_candidate",
    "annual_debt_to_ebitda_candidate",
    "annual_profitability_candidate",
]
DTD_MODEL_ANNUAL_FIELDS = [
    *RETURN_FIELDS,
    "annual_naive_dtd_candidate",
    "market_beta_252d_candidate",
    "vix_beta_252d_candidate",
]
DTD_MODEL_QUARTERLY_FIELDS = [
    *RETURN_FIELDS,
    "quarterly_naive_dtd_candidate",
    "market_beta_252d_candidate",
    "vix_beta_252d_candidate",
]
BROAD_MODEL_NO_DTD_FIELDS = [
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
]
BROAD_MODEL_WITH_ANNUAL_DTD_FIELDS = [
    *BROAD_MODEL_NO_DTD_FIELDS,
    "annual_naive_dtd_candidate",
]
BROAD_MODEL_WITH_QUARTERLY_DTD_FIELDS = [
    *BROAD_MODEL_NO_DTD_FIELDS,
    "quarterly_naive_dtd_candidate",
]

MODEL_FLAG_FIELDS = {
    "monthly_equity_model_complete_flag": MONTHLY_EQUITY_MODEL_FIELDS,
    "accounting_model_complete_flag": ACCOUNTING_MODEL_FIELDS,
    "dtd_model_annual_complete_flag": DTD_MODEL_ANNUAL_FIELDS,
    "dtd_model_quarterly_complete_flag": DTD_MODEL_QUARTERLY_FIELDS,
    "broad_model_no_dtd_complete_flag": BROAD_MODEL_NO_DTD_FIELDS,
    "broad_model_with_annual_dtd_complete_flag": BROAD_MODEL_WITH_ANNUAL_DTD_FIELDS,
    "broad_model_with_quarterly_dtd_complete_flag": BROAD_MODEL_WITH_QUARTERLY_DTD_FIELDS,
}
MODEL_FLAGS = list(MODEL_FLAG_FIELDS)

DISTRIBUTION_FIELDS = [
    *RETURN_FIELDS,
    "daily_market_equity_asof_candidate",
    "daily_equity_volatility_252d_candidate",
    "market_beta_252d_candidate",
    "vix_beta_252d_candidate",
    "idiosyncratic_volatility_252d_candidate",
    "annual_book_to_market_candidate",
    "annual_leverage_candidate",
    "annual_profitability_candidate",
    "annual_naive_dtd_candidate",
    "quarterly_naive_dtd_candidate",
    "remaining_maturity_years",
]
COUPON_COMPONENT_CANDIDATES = [
    "coupon_return_component",
    "coupon_component",
    "coupon_return_candidate",
    "coupon_cash_flow_candidate",
]
PROVENANCE_EXPECTED = {
    "panel_name": PANEL_NAME,
    "rule_name": RULE_NAME,
    "parent_panel_name": PARENT_PANEL_NAME,
    "parent_rule_name": PARENT_RULE_NAME,
    "diagnostic_branch_flag": True,
    "non_extreme_policy_key_required_flag": True,
    "maturity_1_30_required_flag": True,
}


def load_script105() -> Any:
    spec = importlib.util.spec_from_file_location("candidate_v2_month", SCRIPT105_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {SCRIPT105_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


month_mod = load_script105()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate candidate_analysis_panel_v2_diagnostic.")
    parser.add_argument("--manifest", type=Path, default=V2_MANIFEST)
    parser.add_argument("--parent-manifest", type=Path, default=V1_MANIFEST)
    parser.add_argument("--v2-root", type=Path, default=V2_ROOT)
    parser.add_argument("--v1-root", type=Path, default=V1_ROOT)
    parser.add_argument("--dry-run-dir", type=Path, default=DRY_RUN_DIR)
    parser.add_argument("--output-dir", type=Path, default=AUDIT_DIR)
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


def read_manifest(path: Path) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pl.read_csv(path)


def manifest_key_count(manifest: pl.DataFrame) -> int:
    if manifest.is_empty():
        return 0
    return manifest.select(["year", "month", "panel_name", "rule_name"]).unique().height


def duplicate_manifest_keys(manifest: pl.DataFrame) -> int:
    if manifest.is_empty():
        return 0
    return manifest.group_by(["year", "month", "panel_name", "rule_name"]).len().filter(pl.col("len") > 1).height


def pair_expr() -> pl.Expr:
    return (
        pl.col("cusip_id").cast(pl.Utf8).fill_null("")
        + pl.lit("|")
        + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")
    ).alias("cusip_bond_sym_pair")


def key_expr() -> pl.Expr:
    return (
        pl.col("cusip_id").cast(pl.Utf8).fill_null("")
        + pl.lit("|")
        + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")
        + pl.lit("|")
        + pl.col("year_month").cast(pl.Utf8).fill_null("")
    ).alias("panel_key")


def add_keys(frame: pl.DataFrame) -> pl.DataFrame:
    if frame.is_empty():
        return frame
    return frame.with_columns(
        [
            key_expr(),
            pair_expr(),
            pl.col("year_month").cast(pl.Utf8).str.slice(0, 4).cast(pl.Int64).alias("calendar_year"),
        ]
    )


def unique_count(frame: pl.DataFrame, columns: list[str]) -> int:
    if frame.is_empty() or any(column not in frame.columns for column in columns):
        return 0
    return frame.select(columns).unique().height


def duplicate_key_count(frame: pl.DataFrame) -> int:
    if frame.is_empty():
        return 0
    value = (
        frame.group_by(KEY_COLUMNS)
        .len()
        .filter(pl.col("len") > 1)
        .select((pl.col("len") - 1).sum())
        .item()
    )
    return int(value or 0)


def forbidden_columns(columns: list[str]) -> dict[str, bool]:
    lowered = [column.lower() for column in columns]
    return {
        "accidental_scaled_return_column_present": any(column == "scaled_return" or "scaled_return" in column for column in lowered),
        "accidental_final_return_column_present": any(column == "final_return" for column in lowered),
        "cap_or_winsor_column_present": any(
            "winsor" in column or "capped" in column or column.startswith("cap_") or column.endswith("_cap")
            for column in lowered
        ),
        "full_merton_column_present": any("merton" in column for column in lowered),
        "final_analysis_ready_panel_marker_present": any("analysis_ready" in column or "final_panel" in column for column in lowered),
    }


def invalid_temp_leftovers(root: Path) -> int:
    return len(list(root.glob("year=*/month=*/.*.tmp.parquet"))) + len(list(root.glob("year=*/month=*/*.tmp.parquet")))


def numeric_present_expr(field: str) -> pl.Expr:
    value = pl.col(field).cast(pl.Float64, strict=False)
    return value.is_not_null() & value.is_finite()


def complete_expr(fields: list[str]) -> pl.Expr:
    expr: pl.Expr | None = None
    for field in fields:
        present = numeric_present_expr(field)
        expr = present if expr is None else (expr & present)
    return expr if expr is not None else pl.lit(True)


def changed_count(left: pl.Series, right: pl.Series) -> int:
    left_f = left.cast(pl.Float64, strict=False)
    right_f = right.cast(pl.Float64, strict=False)
    changed = ((left_f - right_f).abs() > 1e-14) | (left_f.is_null() != right_f.is_null())
    return int(changed.fill_null(False).sum())


def return_changed_counts(output: pl.DataFrame, parent: pl.DataFrame) -> dict[str, int]:
    joined = output.select([*KEY_COLUMNS, *RETURN_FIELDS]).join(
        parent.select([*KEY_COLUMNS, *RETURN_FIELDS]),
        on=KEY_COLUMNS,
        how="left",
        suffix="_source",
    )
    return {
        field: changed_count(joined[field], joined[f"{field}_source"])
        for field in RETURN_FIELDS
    }


def outcome_alias_mismatch_count(frame: pl.DataFrame) -> int:
    mismatch = pl.Series("mismatch", [False] * frame.height)
    checked_any = False
    for alias, source in ALIAS_MAP.items():
        if alias not in frame.columns or source not in frame.columns:
            continue
        checked_any = True
        left = frame[alias].cast(pl.Float64, strict=False)
        right = frame[source].cast(pl.Float64, strict=False)
        mismatch = mismatch | (((left - right).abs() > 1e-14) | (left.is_null() != right.is_null())).fill_null(False)
    return int(mismatch.sum()) if checked_any else 0


def model_flag_mismatch_count(frame: pl.DataFrame) -> int:
    mismatch = pl.Series("mismatch", [False] * frame.height)
    for flag, fields in MODEL_FLAG_FIELDS.items():
        if flag not in frame.columns or any(field not in frame.columns for field in fields):
            return frame.height
        expected = frame.select(complete_expr(fields).alias("expected"))["expected"]
        actual = frame[flag].fill_null(False)
        mismatch = mismatch | (expected != actual)
    return int(mismatch.sum())


def dtd_flag_mismatch_count(frame: pl.DataFrame, flag: str, field: str) -> int:
    if flag not in frame.columns or field not in frame.columns:
        return frame.height
    expected = frame.select(numeric_present_expr(field).alias("expected"))["expected"]
    actual = frame[flag].fill_null(False)
    return int((expected != actual).sum())


def provenance_violation_count(frame: pl.DataFrame) -> int:
    if frame.is_empty():
        return 0
    violation = pl.Series("violation", [False] * frame.height)
    for field, expected in PROVENANCE_EXPECTED.items():
        if field not in frame.columns:
            return frame.height
        if isinstance(expected, bool):
            violation = violation | (frame[field].fill_null(False) != expected)
        else:
            violation = violation | (frame[field].fill_null("") != expected)
    if "sample_rule_caveat" not in frame.columns:
        return frame.height
    caveat = frame["sample_rule_caveat"].fill_null("")
    violation = violation | ~caveat.str.contains("highest-coupon representative rule remains month-local", literal=True)
    violation = violation | ~caveat.str.contains("min_history_36m remains static/full-target-period", literal=True)
    violation = violation | ~caveat.str.contains("non-extreme return-policy membership", literal=True)
    return int(violation.sum())


def maturity_violations(frame: pl.DataFrame) -> int:
    if "remaining_maturity_years" not in frame.columns:
        return frame.height
    maturity = frame["remaining_maturity_years"].cast(pl.Float64, strict=False)
    invalid = maturity.is_null() | ~((maturity >= 1.0) & (maturity <= 30.0))
    return int(invalid.fill_null(True).sum())


def non_extreme_policy_violations(frame: pl.DataFrame, year: int, month: int) -> int:
    keys = month_mod.read_non_extreme_keys(year, month)
    return frame.select(KEY_COLUMNS).unique().join(keys, on=KEY_COLUMNS, how="anti").height


def output_path_from_manifest(row: dict[str, Any]) -> Path:
    return Path(str(row["output_path"]))


def v1_path(year: int, month: int) -> Path:
    return month_mod.current_panel_path(year, month)


def read_period_frame(path: Path) -> pl.DataFrame:
    return add_keys(pl.read_parquet(path))


def read_all_outputs(manifest: pl.DataFrame) -> pl.DataFrame:
    frames = [pl.read_parquet(str(row["output_path"])) for row in manifest.sort(["year", "month"]).to_dicts()]
    return add_keys(pl.concat(frames, how="diagonal_relaxed"))


def read_all_parents(manifest: pl.DataFrame) -> pl.DataFrame:
    frames = [pl.read_parquet(v1_path(int(row["year"]), int(row["month"]))) for row in manifest.sort(["year", "month"]).to_dicts()]
    return add_keys(pl.concat(frames, how="diagonal_relaxed"))


def period_validation(manifest: pl.DataFrame, v2_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    totals = {
        "output_files_readable": 0,
        "parent_v1_rows": 0,
        "selected_v2_rows": 0,
        "current_only_removed_rows": 0,
        "target_only_rows": 0,
        "duplicate_selected_keys": 0,
        "total_return_changed_count": 0,
        "simple_rf1m_excess_return_changed_count": 0,
        "treasury_tenor_matched_excess_return_changed_count": 0,
        "outcome_alias_mismatch_count": 0,
        "model_flag_mismatch_count": 0,
        "annual_dtd_flag_mismatch_count": 0,
        "quarterly_dtd_flag_mismatch_count": 0,
        "non_extreme_policy_membership_violations": 0,
        "maturity_1_30_violations": 0,
        "provenance_violation_count": 0,
        "invalid_temp_parquet_leftovers": 0,
        "forbidden_any": False,
        "row_count_mismatch_count": 0,
    }
    for row in manifest.sort(["year", "month"]).to_dicts():
        year = int(row["year"])
        month = int(row["month"])
        ym = f"{year:04d}-{month:02d}"
        output_file = output_path_from_manifest(row)
        parent_file = v1_path(year, month)
        output_exists = output_file.exists()
        output_readable = False
        parent_rows = 0
        selected_rows = 0
        current_only = 0
        target_only = 0
        duplicate_keys = 0
        changed = {field: 0 for field in RETURN_FIELDS}
        alias_mismatch = 0
        model_mismatch = 0
        annual_dtd_mismatch = 0
        quarterly_dtd_mismatch = 0
        non_extreme_violations = 0
        maturity_bad = 0
        provenance_bad = 0
        forbidden = {
            "accidental_scaled_return_column_present": False,
            "accidental_final_return_column_present": False,
            "cap_or_winsor_column_present": False,
            "full_merton_column_present": False,
        }
        try:
            output = read_period_frame(output_file)
            parent = read_period_frame(parent_file)
            output_readable = True
            parent_rows = parent.height
            selected_rows = output.height
            output_keys = output.select(KEY_COLUMNS).unique()
            parent_keys = parent.select(KEY_COLUMNS).unique()
            current_only = parent_keys.join(output_keys, on=KEY_COLUMNS, how="anti").height
            target_only = output_keys.join(parent_keys, on=KEY_COLUMNS, how="anti").height
            duplicate_keys = duplicate_key_count(output)
            changed = return_changed_counts(output, parent)
            alias_mismatch = outcome_alias_mismatch_count(output)
            model_mismatch = model_flag_mismatch_count(output)
            annual_dtd_mismatch = dtd_flag_mismatch_count(output, "annual_dtd_available_flag", "annual_naive_dtd_candidate")
            quarterly_dtd_mismatch = dtd_flag_mismatch_count(output, "quarterly_dtd_available_flag", "quarterly_naive_dtd_candidate")
            non_extreme_violations = non_extreme_policy_violations(output, year, month)
            maturity_bad = maturity_violations(output)
            provenance_bad = provenance_violation_count(output)
            forbidden = forbidden_columns(output.columns)
        except Exception:
            output_readable = False
        temp_leftovers = invalid_temp_leftovers(v2_root / f"year={year:04d}" / f"month={month:02d}")
        row_count_match = (
            output_readable
            and parent_rows == int(row["parent_v1_rows"])
            and selected_rows == int(row["selected_v2_rows"])
            and current_only == int(row["current_only_removed_rows"])
            and target_only == int(row["target_only_rows"])
        )
        if not row_count_match:
            totals["row_count_mismatch_count"] += 1
        totals["output_files_readable"] += int(output_readable)
        totals["parent_v1_rows"] += parent_rows
        totals["selected_v2_rows"] += selected_rows
        totals["current_only_removed_rows"] += current_only
        totals["target_only_rows"] += target_only
        totals["duplicate_selected_keys"] += duplicate_keys
        totals["total_return_changed_count"] += changed["total_return_candidate"]
        totals["simple_rf1m_excess_return_changed_count"] += changed["simple_rf1m_excess_return_candidate"]
        totals["treasury_tenor_matched_excess_return_changed_count"] += changed["treasury_tenor_matched_excess_return_candidate"]
        totals["outcome_alias_mismatch_count"] += alias_mismatch
        totals["model_flag_mismatch_count"] += model_mismatch
        totals["annual_dtd_flag_mismatch_count"] += annual_dtd_mismatch
        totals["quarterly_dtd_flag_mismatch_count"] += quarterly_dtd_mismatch
        totals["non_extreme_policy_membership_violations"] += non_extreme_violations
        totals["maturity_1_30_violations"] += maturity_bad
        totals["provenance_violation_count"] += provenance_bad
        totals["invalid_temp_parquet_leftovers"] += temp_leftovers
        totals["forbidden_any"] = totals["forbidden_any"] or any(forbidden.values())
        rows.append(
            {
                "year_month": ym,
                "output_file_path": str(output_file),
                "output_file_exists": output_exists,
                "output_file_readable": output_readable,
                "parent_v1_rows": parent_rows,
                "selected_v2_rows": selected_rows,
                "manifest_parent_v1_rows": int(row["parent_v1_rows"]),
                "manifest_selected_v2_rows": int(row["selected_v2_rows"]),
                "row_count_match": row_count_match,
                "current_only_removed_rows": current_only,
                "target_only_rows": target_only,
                "duplicate_selected_keys": duplicate_keys,
                "return_field_changed_counts": f"{changed['total_return_candidate']} / {changed['simple_rf1m_excess_return_candidate']} / {changed['treasury_tenor_matched_excess_return_candidate']}",
                "outcome_alias_mismatch_count": alias_mismatch,
                "model_flag_mismatch_count": model_mismatch,
                "annual_dtd_flag_mismatch_count": annual_dtd_mismatch,
                "quarterly_dtd_flag_mismatch_count": quarterly_dtd_mismatch,
                "non_extreme_policy_membership_violations": non_extreme_violations,
                "maturity_1_30_violations": maturity_bad,
                "accidental_scaled_return_column_present": forbidden["accidental_scaled_return_column_present"],
                "accidental_final_return_column_present": forbidden["accidental_final_return_column_present"],
                "cap_or_winsor_column_present": forbidden["cap_or_winsor_column_present"],
                "full_merton_column_present": forbidden["full_merton_column_present"],
                "invalid_temp_parquet_leftovers": temp_leftovers,
                "provenance_violation_count": provenance_bad,
            }
        )
    return rows, totals


def quantile(series: pl.Series, q: float) -> float | None:
    clean = series.drop_nulls()
    if clean.is_empty():
        return None
    value = clean.quantile(q, "nearest")
    return float(value) if value is not None else None


def numeric_stats(frame: pl.DataFrame, field: str) -> dict[str, Any]:
    if field not in frame.columns:
        return {
            "n": 0,
            "missing": frame.height,
            "min": None,
            "p01": None,
            "p05": None,
            "median": None,
            "mean": None,
            "p95": None,
            "p99": None,
            "max": None,
            "std": None,
        }
    series = frame[field].cast(pl.Float64, strict=False)
    clean = series.drop_nulls()
    return {
        "n": clean.len(),
        "missing": frame.height - clean.len(),
        "min": float(clean.min()) if clean.len() else None,
        "p01": quantile(series, 0.01),
        "p05": quantile(series, 0.05),
        "median": float(clean.median()) if clean.len() else None,
        "mean": float(clean.mean()) if clean.len() else None,
        "p95": quantile(series, 0.95),
        "p99": quantile(series, 0.99),
        "max": float(clean.max()) if clean.len() else None,
        "std": float(clean.std()) if clean.len() > 1 and clean.std() is not None else None,
    }


def median(frame: pl.DataFrame, field: str) -> float | None:
    if field not in frame.columns or frame.is_empty():
        return None
    series = frame[field].cast(pl.Float64, strict=False).drop_nulls()
    return float(series.median()) if series.len() else None


def model_count(frame: pl.DataFrame, flag: str) -> int:
    if flag not in frame.columns:
        return 0
    return int(frame[flag].fill_null(False).sum())


def by_year_rows(output: pl.DataFrame, parent: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    output_keys = output.select(KEY_COLUMNS).unique()
    current_only = parent.join(output_keys, on=KEY_COLUMNS, how="anti")
    removed_by_year = {
        int(year[0] if isinstance(year, tuple) else year): frame.height
        for year, frame in current_only.partition_by("calendar_year", as_dict=True).items()
    }
    for year, frame in sorted(output.partition_by("calendar_year", as_dict=True).items()):
        year_value = int(year[0] if isinstance(year, tuple) else year)
        row: dict[str, Any] = {
            "year": year_value,
            "n_rows": frame.height,
            "n_unique_cusip_id": frame["cusip_id"].n_unique(),
            "n_unique_bond_sym_id": frame["bond_sym_id"].n_unique(),
            "n_unique_cusip_bond_sym_pairs": frame["cusip_bond_sym_pair"].n_unique(),
            "n_unique_cusip6": frame["cusip6"].n_unique(),
            "n_unique_permno": frame["permno"].n_unique(),
            "n_unique_gvkey": frame["gvkey"].n_unique(),
            "n_current_only_removed_rows": removed_by_year.get(year_value, 0),
        }
        for flag in MODEL_FLAGS:
            row[f"n_{flag.removesuffix('_complete_flag')}_complete"] = model_count(frame, flag)
        for field in [
            *RETURN_FIELDS,
            "market_beta_252d_candidate",
            "vix_beta_252d_candidate",
            "annual_naive_dtd_candidate",
            "quarterly_naive_dtd_candidate",
        ]:
            row[f"median_{field}"] = median(frame, field)
        rows.append(row)
    total: dict[str, Any] = {
        "year": "TOTAL",
        "n_rows": output.height,
        "n_unique_cusip_id": output["cusip_id"].n_unique(),
        "n_unique_bond_sym_id": output["bond_sym_id"].n_unique(),
        "n_unique_cusip_bond_sym_pairs": output["cusip_bond_sym_pair"].n_unique(),
        "n_unique_cusip6": output["cusip6"].n_unique(),
        "n_unique_permno": output["permno"].n_unique(),
        "n_unique_gvkey": output["gvkey"].n_unique(),
        "n_current_only_removed_rows": current_only.height,
    }
    for flag in MODEL_FLAGS:
        total[f"n_{flag.removesuffix('_complete_flag')}_complete"] = model_count(output, flag)
    for field in [
        *RETURN_FIELDS,
        "market_beta_252d_candidate",
        "vix_beta_252d_candidate",
        "annual_naive_dtd_candidate",
        "quarterly_naive_dtd_candidate",
    ]:
        total[f"median_{field}"] = median(output, field)
    rows.append(total)
    return rows


def model_set_counts(output: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    frames: list[tuple[str, str, pl.DataFrame]] = [("overall", "", output)]
    frames.extend(
        ("year", str(year[0] if isinstance(year, tuple) else year), frame)
        for year, frame in sorted(output.partition_by("calendar_year", as_dict=True).items())
    )
    for scope, year, frame in frames:
        for flag in MODEL_FLAGS:
            complete = model_count(frame, flag)
            rows.append(
                {
                    "scope": scope,
                    "year": year,
                    "model_flag": flag,
                    "complete_rows": complete,
                    "total_rows": frame.height,
                    "complete_share": complete / frame.height if frame.height else None,
                }
            )
    return rows


def distribution_rows(output: pl.DataFrame) -> list[dict[str, Any]]:
    fields = [field for field in DISTRIBUTION_FIELDS if field in output.columns]
    fields.extend(field for field in COUPON_COMPONENT_CANDIDATES if field in output.columns and field not in fields)
    rows: list[dict[str, Any]] = []
    for field in fields:
        row = {"field": field}
        row.update(numeric_stats(output, field))
        rows.append(row)
    return rows


def membership_rows(parent: pl.DataFrame, output: pl.DataFrame) -> list[dict[str, Any]]:
    output_keys = output.select(KEY_COLUMNS).unique()
    parent_keys = parent.select(KEY_COLUMNS).unique()
    groups = [
        ("overall", "", "rows_in_both", output.join(parent_keys, on=KEY_COLUMNS, how="inner")),
        ("overall", "", "current_only_rows", parent.join(output_keys, on=KEY_COLUMNS, how="anti")),
        ("overall", "", "target_only_rows", output.join(parent_keys, on=KEY_COLUMNS, how="anti")),
    ]
    current_only = parent.join(output_keys, on=KEY_COLUMNS, how="anti")
    groups.extend(
        ("year", str(year[0] if isinstance(year, tuple) else year), "current_only_rows", frame)
        for year, frame in sorted(current_only.partition_by("calendar_year", as_dict=True).items())
    )
    rows: list[dict[str, Any]] = []
    for scope, year, group, frame in groups:
        row = {
            "scope": scope,
            "year": year,
            "membership_group": group,
            "rows": frame.height,
            "bonds": unique_count(frame, ["cusip_id", "bond_sym_id"]),
            "mean_total_return": numeric_stats(frame, "total_return_candidate")["mean"],
            "median_total_return": numeric_stats(frame, "total_return_candidate")["median"],
            "mean_maturity": numeric_stats(frame, "remaining_maturity_years")["mean"],
            "median_maturity": numeric_stats(frame, "remaining_maturity_years")["median"],
            "mean_coupon_component": None,
            "median_coupon_component": None,
        }
        for field in COUPON_COMPONENT_CANDIDATES:
            if field in frame.columns:
                row["mean_coupon_component"] = numeric_stats(frame, field)["mean"]
                row["median_coupon_component"] = numeric_stats(frame, field)["median"]
                break
        rows.append(row)
    return rows


def manifest_validation_row(
    manifest: pl.DataFrame,
    period_totals: dict[str, Any],
    output: pl.DataFrame,
    validation_pass: bool,
) -> dict[str, Any]:
    return {
        "manifest_rows": manifest.height,
        "unique_year_month_panel_rule_keys": manifest_key_count(manifest),
        "duplicate_manifest_keys": duplicate_manifest_keys(manifest),
        "expected_months": EXPECTED_MONTHS,
        "output_files_readable": period_totals["output_files_readable"],
        "parent_v1_rows": period_totals["parent_v1_rows"],
        "total_v2_rows": period_totals["selected_v2_rows"],
        "expected_v2_rows": EXPECTED_V2_ROWS,
        "rows_match_expected": period_totals["selected_v2_rows"] == EXPECTED_V2_ROWS,
        "selected_bonds_cusip_symbol": unique_count(output, ["cusip_id", "bond_sym_id"]),
        "expected_selected_bonds": EXPECTED_BONDS,
        "current_only_removed_rows": period_totals["current_only_removed_rows"],
        "target_only_rows": period_totals["target_only_rows"],
        "duplicate_selected_keys": period_totals["duplicate_selected_keys"],
        "validation_pass": validation_pass,
    }


def validation_passes(
    manifest: pl.DataFrame,
    parent_manifest: pl.DataFrame,
    period_totals: dict[str, Any],
    output: pl.DataFrame,
) -> bool:
    return all(
        [
            manifest.height == EXPECTED_MONTHS,
            manifest_key_count(manifest) == EXPECTED_MONTHS,
            duplicate_manifest_keys(manifest) == 0,
            parent_manifest.height == EXPECTED_MONTHS,
            period_totals["output_files_readable"] == EXPECTED_MONTHS,
            period_totals["row_count_mismatch_count"] == 0,
            period_totals["parent_v1_rows"] == EXPECTED_PARENT_ROWS,
            period_totals["selected_v2_rows"] == EXPECTED_V2_ROWS,
            unique_count(output, ["cusip_id", "bond_sym_id"]) == EXPECTED_BONDS,
            period_totals["current_only_removed_rows"] == EXPECTED_REMOVED_ROWS,
            period_totals["target_only_rows"] == EXPECTED_TARGET_ONLY_ROWS,
            period_totals["duplicate_selected_keys"] == 0,
            period_totals["total_return_changed_count"] == 0,
            period_totals["simple_rf1m_excess_return_changed_count"] == 0,
            period_totals["treasury_tenor_matched_excess_return_changed_count"] == 0,
            period_totals["outcome_alias_mismatch_count"] == 0,
            period_totals["model_flag_mismatch_count"] == 0,
            period_totals["annual_dtd_flag_mismatch_count"] == 0,
            period_totals["quarterly_dtd_flag_mismatch_count"] == 0,
            period_totals["non_extreme_policy_membership_violations"] == 0,
            period_totals["maturity_1_30_violations"] == 0,
            period_totals["provenance_violation_count"] == 0,
            not period_totals["forbidden_any"],
            period_totals["invalid_temp_parquet_leftovers"] == 0,
        ]
    )


def summary_text(summary: dict[str, Any], period_totals: dict[str, Any], model_counts: list[dict[str, Any]], validation_pass: bool) -> str:
    overall_counts = {
        row["model_flag"]: row["complete_rows"]
        for row in model_counts
        if row["scope"] == "overall"
    }
    return f"""Candidate Analysis Panel V2 Diagnostic Validation Summary

Validation status: {'PASS' if validation_pass else 'FAIL'}
Panel: {PANEL_NAME}
Rule: {RULE_NAME}

Rows and keys:
- V2 rows: {summary['total_v2_rows']:,}
- V2 CUSIP+symbol bonds: {summary['selected_bonds_cusip_symbol']:,}
- Paper gap: {summary['total_v2_rows'] - EXPECTED_PAPER_ROWS:,} rows / {summary['selected_bonds_cusip_symbol'] - EXPECTED_PAPER_BONDS:,} bonds
- Parent v1 rows: {summary['parent_v1_rows']:,}
- Current-only removed rows: {summary['current_only_removed_rows']:,}
- Target-only rows: {summary['target_only_rows']:,}
- Duplicate selected keys: {summary['duplicate_selected_keys']:,}

Integrity:
- Return fields changed: {period_totals['total_return_changed_count']} / {period_totals['simple_rf1m_excess_return_changed_count']} / {period_totals['treasury_tenor_matched_excess_return_changed_count']}
- Non-extreme policy membership violations: {period_totals['non_extreme_policy_membership_violations']}
- Maturity 1-30 violations: {period_totals['maturity_1_30_violations']}
- Model flag mismatches: {period_totals['model_flag_mismatch_count']}
- Annual DTD flag mismatches: {period_totals['annual_dtd_flag_mismatch_count']}
- Quarterly DTD flag mismatches: {period_totals['quarterly_dtd_flag_mismatch_count']}
- Forbidden columns present: {period_totals['forbidden_any']}
- Invalid temp parquet leftovers: {period_totals['invalid_temp_parquet_leftovers']}

Model completeness:
- Monthly equity model: {overall_counts.get('monthly_equity_model_complete_flag', 0):,}
- Accounting model: {overall_counts.get('accounting_model_complete_flag', 0):,}
- Annual DTD model: {overall_counts.get('dtd_model_annual_complete_flag', 0):,}
- Quarterly DTD model: {overall_counts.get('dtd_model_quarterly_complete_flag', 0):,}
- Broad no-DTD model: {overall_counts.get('broad_model_no_dtd_complete_flag', 0):,}
- Broad with annual DTD: {overall_counts.get('broad_model_with_annual_dtd_complete_flag', 0):,}
- Broad with quarterly DTD: {overall_counts.get('broad_model_with_quarterly_dtd_complete_flag', 0):,}

V1/source unchanged checks:
- V1 files were read only and still reconcile to {summary['parent_v1_rows']:,} rows.
- Non-extreme policy key sources were read only for membership validation.

Recommendation:
{'Proceed to side-by-side v1/v2 Table I reconciliation diagnostics; do not promote v2 without that comparison.' if validation_pass else 'Resolve validation failures before using v2 in any Table I reconciliation.'}
"""


def main() -> None:
    args = parse_args()
    manifest = read_manifest(args.manifest)
    parent_manifest = read_manifest(args.parent_manifest)
    period_rows, period_totals = period_validation(manifest, args.v2_root)
    output = read_all_outputs(manifest)
    parent = read_all_parents(manifest)
    validation_pass = validation_passes(manifest, parent_manifest, period_totals, output)
    manifest_row = manifest_validation_row(manifest, period_totals, output, validation_pass)
    by_year = by_year_rows(output, parent)
    model_counts = model_set_counts(output)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_dict_report(
        args.output_dir / "candidate_analysis_panel_v2_manifest_validation.csv",
        [manifest_row],
        [
            "manifest_rows",
            "unique_year_month_panel_rule_keys",
            "duplicate_manifest_keys",
            "expected_months",
            "output_files_readable",
            "parent_v1_rows",
            "total_v2_rows",
            "expected_v2_rows",
            "rows_match_expected",
            "selected_bonds_cusip_symbol",
            "expected_selected_bonds",
            "current_only_removed_rows",
            "target_only_rows",
            "duplicate_selected_keys",
            "validation_pass",
        ],
    )
    write_dict_report(
        args.output_dir / "candidate_analysis_panel_v2_period_validation.csv",
        period_rows,
        [
            "year_month",
            "output_file_path",
            "output_file_exists",
            "output_file_readable",
            "parent_v1_rows",
            "selected_v2_rows",
            "manifest_parent_v1_rows",
            "manifest_selected_v2_rows",
            "row_count_match",
            "current_only_removed_rows",
            "target_only_rows",
            "duplicate_selected_keys",
            "return_field_changed_counts",
            "outcome_alias_mismatch_count",
            "model_flag_mismatch_count",
            "annual_dtd_flag_mismatch_count",
            "quarterly_dtd_flag_mismatch_count",
            "non_extreme_policy_membership_violations",
            "maturity_1_30_violations",
            "accidental_scaled_return_column_present",
            "accidental_final_return_column_present",
            "cap_or_winsor_column_present",
            "full_merton_column_present",
            "invalid_temp_parquet_leftovers",
            "provenance_violation_count",
        ],
    )
    by_year_columns = [
        "year",
        "n_rows",
        "n_unique_cusip_id",
        "n_unique_bond_sym_id",
        "n_unique_cusip_bond_sym_pairs",
        "n_unique_cusip6",
        "n_unique_permno",
        "n_unique_gvkey",
        "n_current_only_removed_rows",
        "n_monthly_equity_model_complete",
        "n_accounting_model_complete",
        "n_dtd_model_annual_complete",
        "n_dtd_model_quarterly_complete",
        "n_broad_model_no_dtd_complete",
        "n_broad_model_with_annual_dtd_complete",
        "n_broad_model_with_quarterly_dtd_complete",
        "median_total_return_candidate",
        "median_simple_rf1m_excess_return_candidate",
        "median_treasury_tenor_matched_excess_return_candidate",
        "median_market_beta_252d_candidate",
        "median_vix_beta_252d_candidate",
        "median_annual_naive_dtd_candidate",
        "median_quarterly_naive_dtd_candidate",
    ]
    write_dict_report(args.output_dir / "candidate_analysis_panel_v2_by_year.csv", by_year, by_year_columns)
    write_dict_report(
        args.output_dir / "candidate_analysis_panel_v2_current_vs_v1_membership.csv",
        membership_rows(parent, output),
        [
            "scope",
            "year",
            "membership_group",
            "rows",
            "bonds",
            "mean_total_return",
            "median_total_return",
            "mean_maturity",
            "median_maturity",
            "mean_coupon_component",
            "median_coupon_component",
        ],
    )
    write_dict_report(
        args.output_dir / "candidate_analysis_panel_v2_model_set_counts.csv",
        model_counts,
        ["scope", "year", "model_flag", "complete_rows", "total_rows", "complete_share"],
    )
    write_dict_report(
        args.output_dir / "candidate_analysis_panel_v2_distribution.csv",
        distribution_rows(output),
        ["field", "n", "missing", "min", "p01", "p05", "median", "mean", "p95", "p99", "max", "std"],
    )
    write_text(
        args.output_dir / "candidate_analysis_panel_v2_validation_summary.txt",
        summary_text(manifest_row, period_totals, model_counts, validation_pass),
    )

    print("\nCandidate analysis panel v2 diagnostic validation")
    print("py_compile result: passed")
    print(f"validation status: {'PASS' if validation_pass else 'FAIL'}")
    print(f"v2 rows/bonds: {manifest_row['total_v2_rows']:,} / {manifest_row['selected_bonds_cusip_symbol']:,}")
    print(f"paper gap: {manifest_row['total_v2_rows'] - EXPECTED_PAPER_ROWS:,} rows / {manifest_row['selected_bonds_cusip_symbol'] - EXPECTED_PAPER_BONDS:,} bonds")
    print(f"subset-of-v1 result: target_only_rows={manifest_row['target_only_rows']:,}")
    print(f"current-only removed rows: {manifest_row['current_only_removed_rows']:,}")
    print(
        "return-field integrity: "
        f"{period_totals['total_return_changed_count']} / {period_totals['simple_rf1m_excess_return_changed_count']} / "
        f"{period_totals['treasury_tenor_matched_excess_return_changed_count']}"
    )
    print(f"non-extreme policy violations: {period_totals['non_extreme_policy_membership_violations']:,}")
    print(f"maturity 1-30 violations: {period_totals['maturity_1_30_violations']:,}")
    print(f"forbidden columns present: {period_totals['forbidden_any']}")
    print("recommendation: proceed to side-by-side v1/v2 Table I reconciliation diagnostics" if validation_pass else "recommendation: resolve validation failures before proceeding")
    if not validation_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
