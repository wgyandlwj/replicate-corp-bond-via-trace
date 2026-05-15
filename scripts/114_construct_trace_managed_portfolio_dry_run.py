#!/usr/bin/env python3
"""One-month audit-only TRACE managed-portfolio dry-run helper.

For a single candidate analysis panel and month, this script assigns
monthly-rank quintile buckets for the approved diagnostic design and computes
bucket/long-short summaries. It writes no production outputs, no row-level
bucket panel, and makes no final return, excess-return, DTD, scaling, cap, or
winsorization choices.
"""

from __future__ import annotations

import argparse
import csv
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

DEFAULT_DESIGN = "minimal_exact_proxy_design"
DEFAULT_BUCKET_SCHEME = "quintile"
DEFAULT_OUTCOME = "treasury_tenor_matched_excess_return_candidate"

DESIGN_CATALOG = Path(
    "data/audit/phase2/trace_managed_portfolio_design_spec/"
    "managed_portfolio_characteristic_design_catalog.csv"
)
DESIGN_SETS = Path(
    "data/audit/phase2/trace_managed_portfolio_design_spec/"
    "managed_portfolio_candidate_design_sets.csv"
)

RETURN_FIELDS = [
    "treasury_tenor_matched_excess_return_candidate",
    "total_return_candidate",
    "simple_rf1m_excess_return_candidate",
]
KEY_COLUMNS = ["cusip_id", "bond_sym_id", "year_month"]


@dataclass(frozen=True)
class CharacteristicSpec:
    design_name: str
    characteristic_name: str
    candidate_field: str
    mapping_class: str
    panel_v1_nonmissing: int
    panel_v2_nonmissing: int
    included_flag: bool
    exclusion_reason: str
    notes: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One-month TRACE managed-portfolio diagnostic dry run.")
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--month", type=int, required=True)
    parser.add_argument("--panel-name", choices=[V1_PANEL, V2_PANEL], required=True)
    parser.add_argument("--design-name", default=DEFAULT_DESIGN)
    parser.add_argument("--bucket-scheme", default=DEFAULT_BUCKET_SCHEME)
    parser.add_argument("--outcome", default=DEFAULT_OUTCOME)
    return parser.parse_args()


def panel_rule(panel_name: str) -> str:
    if panel_name == V1_PANEL:
        return V1_RULE
    if panel_name == V2_PANEL:
        return V2_RULE
    raise ValueError(f"Unsupported panel_name: {panel_name}")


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


def parse_list(text: Any) -> list[str]:
    if text is None:
        return []
    value = str(text).strip()
    if not value or value.lower() in {"none", "null", "nan"}:
        return []
    return [item.strip() for item in value.split(";") if item.strip()]


def design_characteristic_names(design_name: str, design_sets_path: Path = DESIGN_SETS) -> set[str]:
    design_sets = read_csv(design_sets_path)
    row = design_sets.filter(pl.col("design_name") == design_name)
    if row.is_empty():
        raise ValueError(f"Design not found in {design_sets_path}: {design_name}")
    return set(parse_list(row["characteristics"][0]))


def bool_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() == "true"


def load_characteristics(
    design_name: str = DEFAULT_DESIGN,
    bucket_scheme: str = DEFAULT_BUCKET_SCHEME,
    catalog_path: Path = DESIGN_CATALOG,
    design_sets_path: Path = DESIGN_SETS,
) -> list[CharacteristicSpec]:
    if bucket_scheme != "quintile":
        raise ValueError("Only quintile dry-run bucket assignment is approved for this script.")

    included_names = design_characteristic_names(design_name, design_sets_path)
    catalog = read_csv(catalog_path)
    specs: list[CharacteristicSpec] = []
    seen: set[tuple[str, str]] = set()
    for row in catalog.to_dicts():
        name = str(row["paper_characteristic_name"])
        fields = parse_list(row.get("candidate_field"))
        mapping = str(row.get("mapping_class", ""))
        feasible = bool_value(row.get("feasible_for_quintile"))
        base_reason = ""
        if name not in included_names:
            base_reason = "not_in_design_set"
        elif mapping not in {"exact_or_close", "proxy"}:
            base_reason = "not_exact_or_proxy"
        elif not feasible:
            base_reason = "not_feasible_for_quintile"
        elif not fields:
            base_reason = "missing_candidate_field"

        if not fields:
            specs.append(
                CharacteristicSpec(
                    design_name=design_name,
                    characteristic_name=name,
                    candidate_field="",
                    mapping_class=mapping,
                    panel_v1_nonmissing=int(row.get("v1_nonmissing_count") or 0),
                    panel_v2_nonmissing=int(row.get("v2_nonmissing_count") or 0),
                    included_flag=False,
                    exclusion_reason=base_reason or "missing_candidate_field",
                    notes=str(row.get("notes", "")),
                )
            )
            continue

        for field in fields:
            key = (name, field)
            if key in seen:
                continue
            seen.add(key)
            included = not base_reason
            specs.append(
                CharacteristicSpec(
                    design_name=design_name,
                    characteristic_name=name,
                    candidate_field=field,
                    mapping_class=mapping,
                    panel_v1_nonmissing=int(row.get("v1_nonmissing_count") or 0),
                    panel_v2_nonmissing=int(row.get("v2_nonmissing_count") or 0),
                    included_flag=included,
                    exclusion_reason="" if included else base_reason,
                    notes=str(row.get("notes", "")),
                )
            )
    return specs


def included_characteristics(
    design_name: str = DEFAULT_DESIGN,
    bucket_scheme: str = DEFAULT_BUCKET_SCHEME,
    catalog_path: Path = DESIGN_CATALOG,
    design_sets_path: Path = DESIGN_SETS,
) -> list[CharacteristicSpec]:
    return [
        spec
        for spec in load_characteristics(design_name, bucket_scheme, catalog_path, design_sets_path)
        if spec.included_flag and spec.candidate_field
    ]


def forbidden_columns(columns: list[str]) -> bool:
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


def duplicate_key_count(frame: pl.DataFrame) -> int:
    if frame.is_empty():
        return 0
    duplicates = frame.group_by(KEY_COLUMNS).len().filter(pl.col("len") > 1)
    return int(duplicates.select((pl.col("len") - 1).sum()).item() or 0)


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


def unique_pair_count(frame: pl.DataFrame, columns: list[str]) -> int:
    if frame.is_empty() or any(column not in frame.columns for column in columns):
        return 0
    return frame.select(columns).unique().height


def assign_quintiles(frame: pl.DataFrame, spec: CharacteristicSpec, outcome: str) -> tuple[pl.DataFrame, str]:
    required = [spec.candidate_field, outcome, *KEY_COLUMNS]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        return pl.DataFrame(), f"missing_columns:{';'.join(missing)}"

    work = (
        frame.with_columns(pl.col(spec.candidate_field).cast(pl.Float64, strict=False).alias("_sort_value"))
        .filter(pl.col("_sort_value").is_not_null() & pl.col(outcome).is_not_null())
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


def bucket_count_row(
    panel_name: str,
    rule_name: str,
    year_month: str,
    spec: CharacteristicSpec,
    quintile: int,
    bucket: pl.DataFrame,
) -> dict[str, Any]:
    return {
        "panel_name": panel_name,
        "rule_name": rule_name,
        "year_month": year_month,
        "characteristic_name": spec.characteristic_name,
        "candidate_field": spec.candidate_field,
        "quintile": quintile,
        "n_rows": bucket.height,
        "n_bonds": unique_pair_count(bucket, ["cusip_id", "bond_sym_id"]),
        "n_gvkeys": unique_pair_count(bucket, ["gvkey"]),
        "characteristic_mean": safe_mean(bucket["_sort_value"]),
        "characteristic_median": safe_median(bucket["_sort_value"]),
    }


def bucket_return_row(
    panel_name: str,
    rule_name: str,
    year_month: str,
    spec: CharacteristicSpec,
    quintile: int,
    bucket: pl.DataFrame,
) -> dict[str, Any]:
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
        "mean_simple_rf1m_excess": safe_mean(numeric_series(bucket, "simple_rf1m_excess_return_candidate")),
    }


def empty_long_short_row(
    panel_name: str,
    rule_name: str,
    year_month: str,
    spec: CharacteristicSpec,
    reason: str,
) -> dict[str, Any]:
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


def long_short_row(
    panel_name: str,
    rule_name: str,
    year_month: str,
    spec: CharacteristicSpec,
    q1: pl.DataFrame,
    q5: pl.DataFrame,
) -> dict[str, Any]:
    q1_treasury = safe_mean(numeric_series(q1, "treasury_tenor_matched_excess_return_candidate"))
    q5_treasury = safe_mean(numeric_series(q5, "treasury_tenor_matched_excess_return_candidate"))
    q1_total = safe_mean(numeric_series(q1, "total_return_candidate"))
    q5_total = safe_mean(numeric_series(q5, "total_return_candidate"))
    q1_simple = safe_mean(numeric_series(q1, "simple_rf1m_excess_return_candidate"))
    q5_simple = safe_mean(numeric_series(q5, "simple_rf1m_excess_return_candidate"))
    return {
        "panel_name": panel_name,
        "rule_name": rule_name,
        "year_month": year_month,
        "characteristic_name": spec.characteristic_name,
        "candidate_field": spec.candidate_field,
        "q5_minus_q1_treasury_excess": q5_treasury - q1_treasury if q1_treasury is not None and q5_treasury is not None else None,
        "q1_minus_q5_treasury_excess": q1_treasury - q5_treasury if q1_treasury is not None and q5_treasury is not None else None,
        "q5_minus_q1_total_return": q5_total - q1_total if q1_total is not None and q5_total is not None else None,
        "q1_minus_q5_total_return": q1_total - q5_total if q1_total is not None and q5_total is not None else None,
        "q5_minus_q1_simple_rf1m_excess": q5_simple - q1_simple if q1_simple is not None and q5_simple is not None else None,
        "q1_minus_q5_simple_rf1m_excess": q1_simple - q5_simple if q1_simple is not None and q5_simple is not None else None,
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
    outcome: str = DEFAULT_OUTCOME,
    catalog_path: Path = DESIGN_CATALOG,
    design_sets_path: Path = DESIGN_SETS,
) -> dict[str, Any]:
    rule_name = panel_rule(panel_name)
    path = panel_file(panel_name, year, month)
    year_month = f"{year}-{month:02d}"
    specs = included_characteristics(design_name, bucket_scheme, catalog_path, design_sets_path)
    if not path.exists():
        return {
            "manifest": {
                "year": year,
                "month": month,
                "panel_name": panel_name,
                "rule_name": rule_name,
                "design_name": design_name,
                "bucket_scheme": bucket_scheme,
                "input_rows": 0,
                "n_characteristics_attempted": len(specs),
                "n_characteristics_feasible": 0,
                "n_characteristics_infeasible": len(specs),
                "n_bucket_summaries": 0,
                "duplicate_input_keys": 0,
                "forbidden_column_present": False,
                "status": "error",
                "error_message": f"missing_panel_file:{path}",
            },
            "bucket_counts": [],
            "bucket_returns": [],
            "long_short": [],
            "infeasible": [],
        }

    frame = pl.read_parquet(path)
    duplicate_keys = duplicate_key_count(frame)
    forbidden = forbidden_columns(frame.columns)
    bucket_counts: list[dict[str, Any]] = []
    bucket_returns: list[dict[str, Any]] = []
    long_short: list[dict[str, Any]] = []
    infeasible: list[dict[str, Any]] = []
    feasible = 0

    for spec in specs:
        assigned, reason = assign_quintiles(frame, spec, outcome)
        if reason:
            infeasible_row = {
                "panel_name": panel_name,
                "rule_name": rule_name,
                "year_month": year_month,
                "characteristic_name": spec.characteristic_name,
                "candidate_field": spec.candidate_field,
                "infeasible_reason": reason,
            }
            infeasible.append(infeasible_row)
            long_short.append(empty_long_short_row(panel_name, rule_name, year_month, spec, reason))
            continue

        feasible += 1
        for quintile in range(1, 6):
            bucket = assigned.filter(pl.col("quintile") == quintile)
            bucket_counts.append(bucket_count_row(panel_name, rule_name, year_month, spec, quintile, bucket))
            bucket_returns.append(bucket_return_row(panel_name, rule_name, year_month, spec, quintile, bucket))
        q1 = assigned.filter(pl.col("quintile") == 1)
        q5 = assigned.filter(pl.col("quintile") == 5)
        long_short.append(long_short_row(panel_name, rule_name, year_month, spec, q1, q5))

    manifest = {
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
        "n_bucket_summaries": len(bucket_returns),
        "duplicate_input_keys": duplicate_keys,
        "forbidden_column_present": forbidden,
        "status": "success" if duplicate_keys == 0 and not forbidden else "error",
        "error_message": "" if duplicate_keys == 0 and not forbidden else "duplicate_keys_or_forbidden_columns",
    }
    return {
        "manifest": manifest,
        "bucket_counts": bucket_counts,
        "bucket_returns": bucket_returns,
        "long_short": long_short,
        "infeasible": infeasible,
    }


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


def main() -> None:
    args = parse_args()
    result = construct_panel_month(
        panel_name=args.panel_name,
        year=args.year,
        month=args.month,
        design_name=args.design_name,
        bucket_scheme=args.bucket_scheme,
        outcome=args.outcome,
    )
    print(json.dumps(result["manifest"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
