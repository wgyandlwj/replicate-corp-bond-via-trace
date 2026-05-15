#!/usr/bin/env python3
"""One-month audit-only TRACE managed-portfolio diagnostic run.

This script computes monthly-rank quintile bucket-return and long-short
diagnostics for one panel/month using the approved design-choice package. It
does not write production outputs, create a row-level bucket panel, choose final
directions/outcomes/DTD, scale, cap, winsorize, apply filters, modify sources,
or create a final analysis-ready panel.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl


V1_PANEL = "candidate_analysis_panel_v1"
V1_RULE = "paper_like_static36_high_coupon_v1"
V2_PANEL = "candidate_analysis_panel_v2_diagnostic"
V2_RULE = "paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic"

DEFAULT_DESIGN = "minimal_quintile_treasury_excess_v1_primary_v2_robustness_diagnostic"
DEFAULT_BUCKET_SCHEME = "quintile"
DEFAULT_OUTCOME = "treasury_tenor_matched_excess_return_candidate"

DESIGN_CHOICE_DIR = Path("data/audit/phase2/trace_managed_portfolio_design_choice_package")
CHARACTERISTIC_TABLE = DESIGN_CHOICE_DIR / "managed_portfolio_characteristic_decision_table.csv"
NEXT_DESIGN_TABLE = DESIGN_CHOICE_DIR / "managed_portfolio_next_diagnostic_design.csv"

KEY_COLUMNS = ["cusip_id", "bond_sym_id", "year_month"]
RETURN_FIELDS = [
    "treasury_tenor_matched_excess_return_candidate",
    "total_return_candidate",
    "simple_rf1m_excess_return_candidate",
]


@dataclass(frozen=True)
class CharacteristicSpec:
    design_name: str
    characteristic_name: str
    candidate_field: str
    mapping_class: str
    included_flag: bool
    robustness_class: str
    notes: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One-month audit-only diagnostic managed-portfolio run.")
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--month", type=int, required=True)
    parser.add_argument("--panel-name", choices=[V1_PANEL, V2_PANEL], required=True)
    parser.add_argument("--design-name", default=DEFAULT_DESIGN)
    parser.add_argument("--bucket-scheme", default=DEFAULT_BUCKET_SCHEME)
    parser.add_argument("--primary-outcome", default=DEFAULT_OUTCOME)
    return parser.parse_args()


def panel_rule(panel_name: str) -> str:
    if panel_name == V1_PANEL:
        return V1_RULE
    if panel_name == V2_PANEL:
        return V2_RULE
    raise ValueError(f"Unsupported panel: {panel_name}")


def panel_file(panel_name: str, year: int, month: int) -> Path:
    rule = panel_rule(panel_name)
    return Path(
        "data/derived/monthly_returns/trace/candidate_analysis_panels/"
        f"panel={panel_name}/rule={rule}/year={year}/month={month:02d}/"
        f"{panel_name}_{year}_{month:02d}_{rule}.parquet"
    )


def read_csv(path: Path) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pl.read_csv(path, infer_schema_length=10_000)


def bool_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def load_characteristics(design_name: str = DEFAULT_DESIGN) -> list[CharacteristicSpec]:
    next_design = read_csv(NEXT_DESIGN_TABLE)
    if next_design.filter(pl.col("design_name") == design_name).is_empty():
        raise ValueError(f"Design not found: {design_name}")
    table = read_csv(CHARACTERISTIC_TABLE)
    rows: list[CharacteristicSpec] = []
    for row in table.to_dicts():
        if not row.get("candidate_field"):
            continue
        rows.append(
            CharacteristicSpec(
                design_name=design_name,
                characteristic_name=str(row["characteristic_name"]),
                candidate_field=str(row["candidate_field"]),
                mapping_class=str(row.get("mapping_class", "")),
                included_flag=True,
                robustness_class=str(row.get("v1_v2_robustness_class", "")),
                notes=str(row.get("notes", "")),
            )
        )
    return rows


def duplicate_key_count(frame: pl.DataFrame) -> int:
    if frame.is_empty():
        return 0
    duplicates = frame.group_by(KEY_COLUMNS).len().filter(pl.col("len") > 1)
    return int(duplicates.select((pl.col("len") - 1).sum()).item() or 0)


def forbidden_column_present(columns: list[str]) -> bool:
    lowered = [column.lower() for column in columns]
    return any(
        column == "scaled_return"
        or column == "final_return"
        or "winsor" in column
        or "capped" in column
        or column.startswith("cap_")
        or "merton" in column
        or "final_panel" in column
        or "analysis_ready" in column
        for column in lowered
    )


def numeric_series(frame: pl.DataFrame, field: str) -> pl.Series:
    if field not in frame.columns:
        return pl.Series(field, [], dtype=pl.Float64)
    return frame.select(pl.col(field).cast(pl.Float64, strict=False).alias(field))[field]


def safe_mean(series: pl.Series) -> Any:
    clean = series.drop_nulls()
    return float(clean.mean()) if clean.len() else None


def safe_median(series: pl.Series) -> Any:
    clean = series.drop_nulls()
    return float(clean.median()) if clean.len() else None


def unique_count(frame: pl.DataFrame, columns: list[str]) -> int:
    if frame.is_empty() or any(column not in frame.columns for column in columns):
        return 0
    return frame.select(columns).unique().height


def assign_quintiles(frame: pl.DataFrame, spec: CharacteristicSpec, primary_outcome: str) -> tuple[pl.DataFrame, str]:
    required = [spec.candidate_field, *RETURN_FIELDS, *KEY_COLUMNS]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        return pl.DataFrame(), f"missing_columns:{';'.join(missing)}"
    if primary_outcome not in RETURN_FIELDS:
        return pl.DataFrame(), f"unsupported_primary_outcome:{primary_outcome}"

    filters = [pl.col(spec.candidate_field).cast(pl.Float64, strict=False).is_not_null()]
    filters.extend(pl.col(field).is_not_null() for field in RETURN_FIELDS)
    work = (
        frame.with_columns(pl.col(spec.candidate_field).cast(pl.Float64, strict=False).alias("_sort_value"))
        .filter(pl.all_horizontal(filters))
        .sort(["_sort_value", "cusip_id", "bond_sym_id", "year_month"])
    )
    n = work.height
    if n < 5:
        return pl.DataFrame(), "too_few_rows_for_quintiles"
    if work["_sort_value"].n_unique() < 5:
        return pl.DataFrame(), "too_few_unique_values_for_quintiles"
    work = work.with_row_index("_rank_index").with_columns(
        ((pl.col("_rank_index") * 5 / pl.lit(n)).floor().cast(pl.Int64) + 1).clip(1, 5).alias("quintile")
    )
    return work, ""


def bucket_count_row(panel_name: str, rule_name: str, year_month: str, spec: CharacteristicSpec, quintile: int, bucket: pl.DataFrame) -> dict[str, Any]:
    return {
        "panel_name": panel_name,
        "rule_name": rule_name,
        "year_month": year_month,
        "characteristic_name": spec.characteristic_name,
        "candidate_field": spec.candidate_field,
        "quintile": quintile,
        "n_rows": bucket.height,
        "n_bonds": unique_count(bucket, ["cusip_id", "bond_sym_id"]),
        "n_gvkeys": unique_count(bucket, ["gvkey"]),
        "characteristic_mean": safe_mean(bucket["_sort_value"]),
        "characteristic_median": safe_median(bucket["_sort_value"]),
    }


def bucket_return_row(panel_name: str, rule_name: str, year_month: str, spec: CharacteristicSpec, quintile: int, bucket: pl.DataFrame) -> dict[str, Any]:
    return {
        "panel_name": panel_name,
        "rule_name": rule_name,
        "year_month": year_month,
        "characteristic_name": spec.characteristic_name,
        "candidate_field": spec.candidate_field,
        "quintile": quintile,
        "n_rows": bucket.height,
        "mean_treasury_excess": safe_mean(numeric_series(bucket, "treasury_tenor_matched_excess_return_candidate")),
        "median_treasury_excess": safe_median(numeric_series(bucket, "treasury_tenor_matched_excess_return_candidate")),
        "mean_total_return": safe_mean(numeric_series(bucket, "total_return_candidate")),
        "median_total_return": safe_median(numeric_series(bucket, "total_return_candidate")),
        "mean_simple_rf1m_excess": safe_mean(numeric_series(bucket, "simple_rf1m_excess_return_candidate")),
        "median_simple_rf1m_excess": safe_median(numeric_series(bucket, "simple_rf1m_excess_return_candidate")),
    }


def empty_long_short(panel_name: str, rule_name: str, year_month: str, spec: CharacteristicSpec, reason: str) -> dict[str, Any]:
    return {
        "panel_name": panel_name,
        "rule_name": rule_name,
        "year_month": year_month,
        "characteristic_name": spec.characteristic_name,
        "candidate_field": spec.candidate_field,
        "q5_minus_q1_treasury_excess": None,
        "q1_minus_q5_treasury_excess": None,
        "q5_minus_q1_total_return": None,
        "q1_minus_q5_total_return": None,
        "q5_minus_q1_simple_rf1m_excess": None,
        "q1_minus_q5_simple_rf1m_excess": None,
        "n_q1": 0,
        "n_q5": 0,
        "feasible_flag": False,
        "infeasible_reason": reason,
    }


def long_short_row(panel_name: str, rule_name: str, year_month: str, spec: CharacteristicSpec, q1: pl.DataFrame, q5: pl.DataFrame) -> dict[str, Any]:
    values = {}
    for label, field in [
        ("treasury_excess", "treasury_tenor_matched_excess_return_candidate"),
        ("total_return", "total_return_candidate"),
        ("simple_rf1m_excess", "simple_rf1m_excess_return_candidate"),
    ]:
        q1_mean = safe_mean(numeric_series(q1, field))
        q5_mean = safe_mean(numeric_series(q5, field))
        values[f"q5_minus_q1_{label}"] = q5_mean - q1_mean if q1_mean is not None and q5_mean is not None else None
        values[f"q1_minus_q5_{label}"] = q1_mean - q5_mean if q1_mean is not None and q5_mean is not None else None
    return {
        "panel_name": panel_name,
        "rule_name": rule_name,
        "year_month": year_month,
        "characteristic_name": spec.characteristic_name,
        "candidate_field": spec.candidate_field,
        **values,
        "n_q1": q1.height,
        "n_q5": q5.height,
        "feasible_flag": True,
        "infeasible_reason": "",
    }


def construct_panel_month(
    panel_name: str,
    year: int,
    month: int,
    design_name: str = DEFAULT_DESIGN,
    bucket_scheme: str = DEFAULT_BUCKET_SCHEME,
    primary_outcome: str = DEFAULT_OUTCOME,
) -> dict[str, Any]:
    if bucket_scheme != "quintile":
        raise ValueError("Only quintile diagnostic run is approved.")
    rule_name = panel_rule(panel_name)
    path = panel_file(panel_name, year, month)
    specs = load_characteristics(design_name)
    year_month = f"{year}-{month:02d}"
    if not path.exists():
        return error_result(year, month, panel_name, rule_name, design_name, bucket_scheme, len(specs), f"missing_panel_file:{path}")

    frame = pl.read_parquet(path)
    duplicate_keys = duplicate_key_count(frame)
    forbidden = forbidden_column_present(frame.columns)
    bucket_counts: list[dict[str, Any]] = []
    bucket_returns: list[dict[str, Any]] = []
    long_short: list[dict[str, Any]] = []
    infeasible: list[dict[str, Any]] = []
    feasible = 0

    for spec in specs:
        assigned, reason = assign_quintiles(frame, spec, primary_outcome)
        if reason:
            infeasible.append(
                {
                    "panel_name": panel_name,
                    "rule_name": rule_name,
                    "year_month": year_month,
                    "characteristic_name": spec.characteristic_name,
                    "candidate_field": spec.candidate_field,
                    "infeasible_reason": reason,
                }
            )
            long_short.append(empty_long_short(panel_name, rule_name, year_month, spec, reason))
            continue
        feasible += 1
        for quintile in range(1, 6):
            bucket = assigned.filter(pl.col("quintile") == quintile)
            bucket_counts.append(bucket_count_row(panel_name, rule_name, year_month, spec, quintile, bucket))
            bucket_returns.append(bucket_return_row(panel_name, rule_name, year_month, spec, quintile, bucket))
        q1 = assigned.filter(pl.col("quintile") == 1)
        q5 = assigned.filter(pl.col("quintile") == 5)
        long_short.append(long_short_row(panel_name, rule_name, year_month, spec, q1, q5))

    status_ok = duplicate_keys == 0 and not forbidden
    return {
        "manifest": {
            "year": year,
            "month": month,
            "panel_name": panel_name,
            "rule_name": rule_name,
            "design_name": design_name,
            "bucket_scheme": bucket_scheme,
            "input_rows": frame.height,
            "n_characteristics_attempted": len(specs),
            "n_characteristics_feasible": feasible,
            "n_characteristics_infeasible": len(specs) - feasible,
            "duplicate_input_keys": duplicate_keys,
            "forbidden_column_present": forbidden,
            "status": "success" if status_ok else "error",
            "error_message": "" if status_ok else "duplicate_keys_or_forbidden_columns",
        },
        "characteristics": [
            {
                "design_name": design_name,
                "characteristic_name": spec.characteristic_name,
                "candidate_field": spec.candidate_field,
                "mapping_class": spec.mapping_class,
                "panel_name": panel_name,
                "included_flag": spec.included_flag,
                "notes": spec.notes,
            }
            for spec in specs
        ],
        "bucket_counts": bucket_counts,
        "bucket_returns": bucket_returns,
        "long_short": long_short,
        "infeasible": infeasible,
    }


def error_result(year: int, month: int, panel_name: str, rule_name: str, design_name: str, bucket_scheme: str, attempted: int, message: str) -> dict[str, Any]:
    return {
        "manifest": {
            "year": year,
            "month": month,
            "panel_name": panel_name,
            "rule_name": rule_name,
            "design_name": design_name,
            "bucket_scheme": bucket_scheme,
            "input_rows": 0,
            "n_characteristics_attempted": attempted,
            "n_characteristics_feasible": 0,
            "n_characteristics_infeasible": attempted,
            "duplicate_input_keys": 0,
            "forbidden_column_present": False,
            "status": "error",
            "error_message": message,
        },
        "characteristics": [],
        "bucket_counts": [],
        "bucket_returns": [],
        "long_short": [],
        "infeasible": [],
    }


def main() -> None:
    args = parse_args()
    result = construct_panel_month(
        panel_name=args.panel_name,
        year=args.year,
        month=args.month,
        design_name=args.design_name,
        bucket_scheme=args.bucket_scheme,
        primary_outcome=args.primary_outcome,
    )
    print(json.dumps(result["manifest"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
