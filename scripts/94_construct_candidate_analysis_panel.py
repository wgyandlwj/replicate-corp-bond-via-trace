#!/usr/bin/env python3
"""Construct one month of a candidate analysis-panel version.

This creates a modeling-oriented candidate panel from the validated candidate
filtered sample. It is not a final analysis-ready panel. It does not drop rows,
apply new filters, scale variables, cap/winsorize, choose a final return,
choose a final DTD, or construct full iterative Merton DTD.
"""

from __future__ import annotations

import argparse
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import polars as pl


RULE_NAME = "paper_like_static36_high_coupon_v1"
PANEL_NAME = "candidate_analysis_panel_v1"

DEFAULT_INPUT_ROOT = Path("data/derived/monthly_returns/trace/candidate_final_sample_panels")
DEFAULT_OUTPUT_ROOT = Path("data/derived/monthly_returns/trace/candidate_analysis_panels")

RETURN_FIELDS = [
    "total_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
]

OPTIONAL_FIELDS = [
    "matched_treasury_tenor",
    "begin_cpn_rt",
    "end_cpn_rt",
    "begin_cpn_type_cd",
    "end_cpn_type_cd",
    "begin_grade",
    "end_grade",
    "begin_ind_144a",
    "end_ind_144a",
    "maturity_date_used",
    "maturity_date_source",
    "issuer_id",
    "issue_id",
]

FIRM_EQUITY_FIELDS = [
    "daily_market_equity_asof_candidate",
    "daily_equity_volatility_252d_candidate",
    "daily_equity_momentum_12_2_candidate",
    "market_beta_252d_candidate",
    "vix_beta_252d_candidate",
    "twofactor_vix_beta_252d_candidate",
    "idiosyncratic_volatility_252d_candidate",
]

ACCOUNTING_FIELDS = [
    "annual_book_to_market_candidate",
    "annual_leverage_candidate",
    "annual_debt_to_ebitda_candidate",
    "annual_profitability_candidate",
    "quarterly_leverage_candidate",
    "quarterly_profitability_candidate",
]

DTD_FIELDS = [
    "annual_naive_dtd_candidate",
    "quarterly_naive_dtd_candidate",
]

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

MANIFEST_COLUMNS = [
    "year",
    "month",
    "rule_name",
    "panel_name",
    "status",
    "input_rows",
    "planned_output_rows",
    "n_duplicate_keys",
    "n_total_return_missing",
    "n_simple_rf1m_excess_missing",
    "n_treasury_excess_missing",
    "n_monthly_equity_model_complete",
    "n_accounting_model_complete",
    "n_dtd_model_annual_complete",
    "n_dtd_model_quarterly_complete",
    "n_broad_model_no_dtd_complete",
    "n_broad_model_with_annual_dtd_complete",
    "n_broad_model_with_quarterly_dtd_complete",
    "total_return_changed_count",
    "simple_rf1m_excess_return_changed_count",
    "treasury_tenor_matched_excess_return_changed_count",
    "accidental_scaled_return_column_present",
    "accidental_final_return_column_present",
    "cap_or_winsor_column_present",
    "full_merton_column_present",
    "output_path",
    "runtime_seconds",
    "error_message",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Construct one candidate analysis-panel month.")
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--month", type=int, required=True)
    parser.add_argument("--rule-name", default=RULE_NAME)
    parser.add_argument("--panel-name", default=PANEL_NAME)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value


def year_month(year: int, month: int) -> str:
    return f"{year:04d}-{month:02d}"


def input_path(input_root: Path, rule_name: str, year: int, month: int) -> Path:
    return (
        input_root
        / f"rule={rule_name}"
        / f"year={year:04d}"
        / f"month={month:02d}"
        / f"trace_candidate_final_sample_panel_{year:04d}_{month:02d}_{rule_name}.parquet"
    )


def output_path(output_root: Path, panel_name: str, rule_name: str, year: int, month: int) -> Path:
    return (
        output_root
        / f"panel={panel_name}"
        / f"rule={rule_name}"
        / f"year={year:04d}"
        / f"month={month:02d}"
        / f"{panel_name}_{year:04d}_{month:02d}_{rule_name}.parquet"
    )


def production_manifest_path(output_root: Path, panel_name: str, rule_name: str) -> Path:
    return output_root / f"panel={panel_name}" / f"rule={rule_name}" / "_candidate_analysis_panel_manifest.csv"


def dry_run_manifest_path(output_root: Path, panel_name: str, rule_name: str) -> Path:
    return output_root / f"panel={panel_name}" / f"rule={rule_name}" / "_candidate_analysis_panel_dry_run_manifest.csv"


def validate_names(rule_name: str, panel_name: str) -> None:
    if rule_name != RULE_NAME:
        raise ValueError(f"Only rule {RULE_NAME} is supported; got {rule_name}")
    if panel_name != PANEL_NAME:
        raise ValueError(f"Only panel {PANEL_NAME} is supported; got {panel_name}")


def numeric_present_expr(field: str) -> pl.Expr:
    value = pl.col(field).cast(pl.Float64, strict=False)
    return value.is_not_null() & value.is_finite()


def complete_expr(fields: list[str]) -> pl.Expr:
    expr: pl.Expr | None = None
    for field in fields:
        present = numeric_present_expr(field)
        expr = present if expr is None else (expr & present)
    return expr if expr is not None else pl.lit(True)


def missing_count(df: pl.DataFrame, field: str) -> int:
    if field not in df.columns:
        return df.height
    return df.height - int(df.select(numeric_present_expr(field).sum()).item())


def duplicate_key_count(df: pl.DataFrame) -> int:
    if df.is_empty():
        return 0
    return (
        df.group_by(["cusip_id", "bond_sym_id", "year_month"])
        .len()
        .filter(pl.col("len") > 1)
        .select((pl.col("len") - 1).sum())
        .item()
        or 0
    )


def forbidden_output_columns(columns: list[str]) -> dict[str, bool]:
    lowered = [column.lower() for column in columns]
    return {
        "accidental_scaled_return_column_present": any(column == "scaled_return" or "scaled_return" in column for column in lowered),
        "accidental_final_return_column_present": any(column == "final_return" for column in lowered),
        "cap_or_winsor_column_present": any(
            "winsor" in column or "capped" in column or column.startswith("cap_") or column.endswith("_cap")
            for column in lowered
        ),
        "full_merton_column_present": any("merton" in column for column in lowered),
    }


def return_changed_counts(source: pl.DataFrame, output: pl.DataFrame) -> dict[str, int]:
    counts: dict[str, int] = {}
    for field in RETURN_FIELDS:
        if field not in source.columns or field not in output.columns:
            counts[field] = source.height
            continue
        left = source[field].cast(pl.Float64, strict=False)
        right = output[field].cast(pl.Float64, strict=False)
        changed = ((left - right).abs() > 1e-14) | (left.is_null() != right.is_null())
        counts[field] = int(changed.sum())
    return counts


def add_missing_columns(df: pl.DataFrame, fields: list[str]) -> pl.DataFrame:
    expressions = [pl.lit(None).alias(field) for field in fields if field not in df.columns]
    if expressions:
        df = df.with_columns(expressions)
    return df


def construct_analysis_panel(source: pl.DataFrame, rule_name: str, panel_name: str) -> pl.DataFrame:
    df = add_missing_columns(
        source,
        [
            "permco",
            "gvkey",
            "remaining_maturity_years",
            *OPTIONAL_FIELDS,
            *FIRM_EQUITY_FIELDS,
            *ACCOUNTING_FIELDS,
            *DTD_FIELDS,
        ],
    )
    if "cusip6" not in df.columns:
        df = df.with_columns(pl.col("cusip_id").cast(pl.Utf8).str.slice(0, 6).alias("cusip6"))

    df = df.with_columns(
        [
            pl.lit(rule_name).alias("rule_name"),
            pl.lit(panel_name).alias("panel_name"),
            pl.col("total_return_candidate").alias("y_total_return_candidate"),
            pl.col("simple_rf1m_excess_return_candidate").alias("y_simple_rf1m_excess_candidate"),
            pl.col("treasury_tenor_matched_excess_return_candidate").alias("y_treasury_excess_candidate"),
            numeric_present_expr("annual_naive_dtd_candidate").alias("annual_dtd_available_flag"),
            numeric_present_expr("quarterly_naive_dtd_candidate").alias("quarterly_dtd_available_flag"),
            complete_expr(MONTHLY_EQUITY_MODEL_FIELDS).alias("monthly_equity_model_complete_flag"),
            complete_expr(ACCOUNTING_MODEL_FIELDS).alias("accounting_model_complete_flag"),
            complete_expr(DTD_MODEL_ANNUAL_FIELDS).alias("dtd_model_annual_complete_flag"),
            complete_expr(DTD_MODEL_QUARTERLY_FIELDS).alias("dtd_model_quarterly_complete_flag"),
            complete_expr(BROAD_MODEL_NO_DTD_FIELDS).alias("broad_model_no_dtd_complete_flag"),
            complete_expr(BROAD_MODEL_WITH_ANNUAL_DTD_FIELDS).alias("broad_model_with_annual_dtd_complete_flag"),
            complete_expr(BROAD_MODEL_WITH_QUARTERLY_DTD_FIELDS).alias("broad_model_with_quarterly_dtd_complete_flag"),
            pl.lit(True).alias("static_history_screen_flag"),
            pl.lit("min_history_36m_full_target_period").alias("static_history_screen_name"),
            pl.lit("cusip6_issuer_month_highest_coupon").alias("representative_rule_name"),
            pl.lit(
                "highest-coupon representative rule is month-local; 36-month history screen is static/full-target-period"
            ).alias("sample_rule_caveat"),
        ]
    )

    columns = [
        "year_month",
        "cusip_id",
        "bond_sym_id",
        "cusip6",
        "permno",
        "permco",
        "gvkey",
        "rule_name",
        "panel_name",
        *RETURN_FIELDS,
        "y_total_return_candidate",
        "y_simple_rf1m_excess_candidate",
        "y_treasury_excess_candidate",
        "remaining_maturity_years",
        *[field for field in OPTIONAL_FIELDS if field in df.columns],
        *FIRM_EQUITY_FIELDS,
        *ACCOUNTING_FIELDS,
        *DTD_FIELDS,
        "monthly_equity_model_complete_flag",
        "accounting_model_complete_flag",
        "dtd_model_annual_complete_flag",
        "dtd_model_quarterly_complete_flag",
        "broad_model_no_dtd_complete_flag",
        "broad_model_with_annual_dtd_complete_flag",
        "broad_model_with_quarterly_dtd_complete_flag",
        "annual_dtd_available_flag",
        "quarterly_dtd_available_flag",
        "static_history_screen_flag",
        "static_history_screen_name",
        "representative_rule_name",
        "sample_rule_caveat",
    ]
    deduped_columns = list(dict.fromkeys(column for column in columns if column in df.columns))
    return df.select(deduped_columns)


def validate_output(source: pl.DataFrame, output: pl.DataFrame) -> dict[str, Any]:
    changed = return_changed_counts(source, output)
    forbidden = forbidden_output_columns(output.columns)
    duplicate_keys = duplicate_key_count(output)
    validation_errors: list[str] = []
    if output.height != source.height:
        validation_errors.append(f"output rows {output.height} != input rows {source.height}")
    if duplicate_keys:
        validation_errors.append(f"duplicate keys = {duplicate_keys}")
    for field, count in changed.items():
        if count:
            validation_errors.append(f"{field} changed count = {count}")
    for flag, present in forbidden.items():
        if present:
            validation_errors.append(f"{flag} = True")
    return {
        "validation_pass": not validation_errors,
        "validation_errors": "; ".join(validation_errors),
        "n_duplicate_keys": duplicate_keys,
        "total_return_changed_count": changed["total_return_candidate"],
        "simple_rf1m_excess_return_changed_count": changed["simple_rf1m_excess_return_candidate"],
        "treasury_tenor_matched_excess_return_changed_count": changed[
            "treasury_tenor_matched_excess_return_candidate"
        ],
        **forbidden,
    }


def manifest_row(
    year: int,
    month: int,
    rule_name: str,
    panel_name: str,
    status: str,
    source: pl.DataFrame | None,
    output: pl.DataFrame | None,
    out_path: Path,
    runtime_seconds: float,
    error_message: str = "",
) -> dict[str, Any]:
    frame = output if output is not None else source
    validation = validate_output(source, output) if source is not None and output is not None else {}
    if frame is None:
        frame = pl.DataFrame()
    return {
        "year": year,
        "month": month,
        "rule_name": rule_name,
        "panel_name": panel_name,
        "status": status,
        "input_rows": source.height if source is not None else 0,
        "planned_output_rows": output.height if output is not None else 0,
        "n_duplicate_keys": validation.get("n_duplicate_keys", 0),
        "n_total_return_missing": missing_count(frame, "total_return_candidate"),
        "n_simple_rf1m_excess_missing": missing_count(frame, "simple_rf1m_excess_return_candidate"),
        "n_treasury_excess_missing": missing_count(frame, "treasury_tenor_matched_excess_return_candidate"),
        "n_monthly_equity_model_complete": int(frame.select(pl.col("monthly_equity_model_complete_flag").sum()).item())
        if "monthly_equity_model_complete_flag" in frame.columns
        else 0,
        "n_accounting_model_complete": int(frame.select(pl.col("accounting_model_complete_flag").sum()).item())
        if "accounting_model_complete_flag" in frame.columns
        else 0,
        "n_dtd_model_annual_complete": int(frame.select(pl.col("dtd_model_annual_complete_flag").sum()).item())
        if "dtd_model_annual_complete_flag" in frame.columns
        else 0,
        "n_dtd_model_quarterly_complete": int(frame.select(pl.col("dtd_model_quarterly_complete_flag").sum()).item())
        if "dtd_model_quarterly_complete_flag" in frame.columns
        else 0,
        "n_broad_model_no_dtd_complete": int(frame.select(pl.col("broad_model_no_dtd_complete_flag").sum()).item())
        if "broad_model_no_dtd_complete_flag" in frame.columns
        else 0,
        "n_broad_model_with_annual_dtd_complete": int(
            frame.select(pl.col("broad_model_with_annual_dtd_complete_flag").sum()).item()
        )
        if "broad_model_with_annual_dtd_complete_flag" in frame.columns
        else 0,
        "n_broad_model_with_quarterly_dtd_complete": int(
            frame.select(pl.col("broad_model_with_quarterly_dtd_complete_flag").sum()).item()
        )
        if "broad_model_with_quarterly_dtd_complete_flag" in frame.columns
        else 0,
        "total_return_changed_count": validation.get("total_return_changed_count", 0),
        "simple_rf1m_excess_return_changed_count": validation.get("simple_rf1m_excess_return_changed_count", 0),
        "treasury_tenor_matched_excess_return_changed_count": validation.get(
            "treasury_tenor_matched_excess_return_changed_count", 0
        ),
        "accidental_scaled_return_column_present": validation.get("accidental_scaled_return_column_present", False),
        "accidental_final_return_column_present": validation.get("accidental_final_return_column_present", False),
        "cap_or_winsor_column_present": validation.get("cap_or_winsor_column_present", False),
        "full_merton_column_present": validation.get("full_merton_column_present", False),
        "output_path": str(out_path),
        "runtime_seconds": runtime_seconds,
        "error_message": error_message or validation.get("validation_errors", ""),
    }


def construct_month(
    year: int,
    month: int,
    rule_name: str = RULE_NAME,
    panel_name: str = PANEL_NAME,
    input_root: Path = DEFAULT_INPUT_ROOT,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    validate_names(rule_name, panel_name)
    start = time.time()
    in_path = input_path(input_root, rule_name, year, month)
    out_path = output_path(output_root, panel_name, rule_name, year, month)
    if not in_path.exists():
        raise FileNotFoundError(in_path)
    if out_path.exists() and not overwrite and not dry_run:
        existing = pl.read_parquet(out_path)
        source = pl.read_parquet(in_path)
        validation = validate_output(source, existing)
        if not validation["validation_pass"]:
            raise ValueError(f"Existing output failed validation: {validation['validation_errors']}")
        return manifest_row(year, month, rule_name, panel_name, "skipped_existing", source, existing, out_path, time.time() - start)

    source = pl.read_parquet(in_path)
    output = construct_analysis_panel(source, rule_name, panel_name)
    validation = validate_output(source, output)
    if not validation["validation_pass"]:
        raise ValueError(validation["validation_errors"])
    if not dry_run:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        temp_file: tempfile.NamedTemporaryFile[Any] | None = None
        temp_path: Path | None = None
        try:
            temp_file = tempfile.NamedTemporaryFile(
                prefix=f".{out_path.stem}.",
                suffix=".tmp.parquet",
                dir=out_path.parent,
                delete=False,
            )
            temp_path = Path(temp_file.name)
            temp_file.close()
            output.write_parquet(temp_path)
            temp_output = pl.read_parquet(temp_path)
            temp_validation = validate_output(source, temp_output)
            if not temp_validation["validation_pass"]:
                raise ValueError(f"Temporary output failed validation: {temp_validation['validation_errors']}")
            os.replace(temp_path, out_path)
        except Exception:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()
            raise
    return manifest_row(year, month, rule_name, panel_name, "success", source, output, out_path, time.time() - start)


def main() -> None:
    args = parse_args()
    row = construct_month(
        year=args.year,
        month=args.month,
        rule_name=args.rule_name,
        panel_name=args.panel_name,
        input_root=args.input_root,
        output_root=args.output_root,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
    )
    print(row)


if __name__ == "__main__":
    main()
