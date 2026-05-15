#!/usr/bin/env python3
"""Construct audit-only paper-style characteristic-managed portfolios x_t.

This ports the MATLAB-mapped object x_t = Z_t' r_t / N_t for validated TRACE
v1/v2 panels. It uses only polars plus the standard library, writes audit files
only, and does not create production model outputs or final choices.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data/audit/phase2/trace_characteristic_managed_portfolio_xt"

V1_ROOT = ROOT / (
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    "panel=candidate_analysis_panel_v1/rule=paper_like_static36_high_coupon_v1"
)
V2_ROOT = ROOT / (
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    "panel=candidate_analysis_panel_v2_diagnostic/"
    "rule=paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic"
)

DESIGN_CATALOG = ROOT / (
    "data/audit/phase2/trace_managed_portfolio_design_spec/"
    "managed_portfolio_characteristic_design_catalog.csv"
)
DESIGN_CHOICE_TABLE = ROOT / (
    "data/audit/phase2/trace_managed_portfolio_design_choice_package/"
    "managed_portfolio_characteristic_decision_table.csv"
)
MODEL_SWEEP_ALL = ROOT / (
    "data/audit/phase2/trace_managed_portfolio_model_sweep/"
    "managed_portfolio_model_sweep_all_results.csv"
)
MATLAB_MAPPING = ROOT / (
    "data/audit/phase2/original_matlab_code_mapping/"
    "characteristic_managed_portfolio_formula_mapping.csv"
)

OUTCOMES = [
    "treasury_tenor_matched_excess_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "total_return_candidate",
]
DESIGN_NAME = "minimal_exact_proxy_design"
TRANSFORM_VARIANT = "matlab_tiedrank_minus_half"
KEY_COLS = ["cusip_id", "bond_sym_id", "year_month"]
FORBIDDEN_PATTERNS = [
    "scaled_return",
    "final_return",
    "winsor",
    "cap_",
    "full_merton",
    "merton_full",
    "final_analysis_ready",
]


@dataclass(frozen=True)
class PanelSpec:
    panel_name: str
    rule_name: str
    root: Path
    manifest: Path
    expected_rows: int


PANELS = [
    PanelSpec(
        panel_name="candidate_analysis_panel_v1",
        rule_name="paper_like_static36_high_coupon_v1",
        root=V1_ROOT,
        manifest=V1_ROOT / "_candidate_analysis_panel_manifest.csv",
        expected_rows=144_641,
    ),
    PanelSpec(
        panel_name="candidate_analysis_panel_v2_diagnostic",
        rule_name="paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic",
        root=V2_ROOT,
        manifest=V2_ROOT / "_candidate_analysis_panel_manifest.csv",
        expected_rows=143_881,
    ),
]


XT_FIELDS = [
    "panel_name",
    "rule_name",
    "year_month",
    "outcome_field",
    "design_name",
    "characteristic_name",
    "candidate_field",
    "transform_variant",
    "n_valid",
    "x_t",
    "mean_return",
    "median_return",
    "mean_characteristic",
    "median_characteristic",
    "sum_z",
    "mean_z",
    "std_z",
    "min_z",
    "max_z",
]
MKT_FIELDS = [
    "panel_name",
    "year_month",
    "outcome_field",
    "mkt_equal_weight_return",
    "n_bonds",
    "notes",
]
FEAS_FIELDS = [
    "panel_name",
    "rule_name",
    "year_month",
    "outcome_field",
    "design_name",
    "number_of_characteristics",
    "rows_with_complete_characteristic_matrix",
    "rows_with_at_least_one_characteristic",
    "feasible_for_ipca",
    "missingness_notes",
]
WT_FIELDS = [
    "panel_name",
    "year_month",
    "outcome_field",
    "design_name",
    "transform_variant",
    "characteristic_i",
    "characteristic_j",
    "W_ij",
]
COMPARISON_FIELDS = [
    "characteristic",
    "panel_name",
    "outcome_field",
    "x_t_mean",
    "q5_minus_q1_mean",
    "q1_minus_q5_mean",
    "sign_agreement_with_q5_minus_q1",
    "notes",
]


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def read_csv_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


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


def as_float(value: object) -> float:
    if value is None:
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def clean_str(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def mean(values: Iterable[float]) -> float:
    vals = [v for v in values if not math.isnan(v)]
    return sum(vals) / len(vals) if vals else math.nan


def median(values: Iterable[float]) -> float:
    vals = sorted(v for v in values if not math.isnan(v))
    n = len(vals)
    if n == 0:
        return math.nan
    mid = n // 2
    if n % 2:
        return vals[mid]
    return (vals[mid - 1] + vals[mid]) / 2.0


def std(values: Iterable[float]) -> float:
    vals = [v for v in values if not math.isnan(v)]
    n = len(vals)
    if n <= 1:
        return math.nan
    mu = sum(vals) / n
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / (n - 1))


def min_float(values: Iterable[float]) -> float:
    vals = [v for v in values if not math.isnan(v)]
    return min(vals) if vals else math.nan


def max_float(values: Iterable[float]) -> float:
    vals = [v for v in values if not math.isnan(v)]
    return max(vals) if vals else math.nan


def rank_demean(values: list[object]) -> list[float]:
    """MATLAB-style tied-rank mapping to [0, 1] minus 0.5.

    The prior mapping audit identified the public-code transform:
    tiedrank(x); (rank - 1)/(max_rank - 1); subtract 0.5.

    For the valid month-characteristic subset, using N-1 in the denominator is
    the clear Python analogue and preserves zero-centered average ranks. A final
    mean subtraction removes tiny numerical residuals and follows the user's
    requested rank-transform-then-demean description.
    """

    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [0.0]

    indexed = list(enumerate(values))
    try:
        indexed.sort(key=lambda pair: pair[1])
    except TypeError:
        indexed.sort(key=lambda pair: str(pair[1]))

    ranks = [0.0] * n
    pos = 0
    while pos < n:
        start = pos
        value = indexed[pos][1]
        while pos + 1 < n and indexed[pos + 1][1] == value:
            pos += 1
        end = pos
        avg_rank = (start + 1 + end + 1) / 2.0
        for idx in range(start, end + 1):
            ranks[indexed[idx][0]] = avg_rank
        pos += 1

    z = [(rank - 1.0) / (n - 1.0) - 0.5 for rank in ranks]
    z_mean = sum(z) / n
    return [value - z_mean for value in z]


def forbidden_column_present(columns: list[str]) -> bool:
    lowered = [col.lower() for col in columns]
    return any(any(pattern in col for pattern in FORBIDDEN_PATTERNS) for col in lowered)


def unique_rows(rows: list[dict], keys: list[str]) -> list[dict]:
    seen = set()
    out = []
    for row in rows:
        key = tuple(clean_str(row.get(k)) for k in keys)
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def load_minimal_characteristics() -> tuple[list[dict], list[dict]]:
    if DESIGN_CHOICE_TABLE.exists():
        rows = []
        for row in read_csv_rows(DESIGN_CHOICE_TABLE):
            rows.append(
                {
                    "characteristic_name": clean_str(row.get("characteristic_name")),
                    "candidate_field": clean_str(row.get("candidate_field")),
                    "mapping_class": clean_str(row.get("mapping_class")),
                    "design_name": DESIGN_NAME,
                    "included_in_minimal_xt": "True",
                }
            )
        rows = unique_rows(rows, ["characteristic_name", "candidate_field"])
        return rows, excluded_broad_fields(rows)

    catalog = read_csv_rows(DESIGN_CATALOG)
    rows = []
    excluded = []
    excluded_fields = {
        "annual_naive_dtd_candidate",
        "quarterly_naive_dtd_candidate",
        "quarterly_leverage_candidate",
    }
    for row in catalog:
        mapping = clean_str(row.get("mapping_class"))
        if mapping not in {"exact_or_close", "proxy"}:
            continue
        for field in [part.strip() for part in clean_str(row.get("candidate_field")).split(";") if part.strip()]:
            record = {
                "characteristic_name": clean_str(row.get("paper_characteristic_name")),
                "candidate_field": field,
                "mapping_class": mapping,
            }
            if field in excluded_fields:
                excluded.append({**record, "exclusion_reason": "explicit_broad_design_exclusion"})
            else:
                rows.append({**record, "design_name": DESIGN_NAME, "included_in_minimal_xt": "True"})
    return unique_rows(rows, ["characteristic_name", "candidate_field"]), unique_rows(
        excluded, ["characteristic_name", "candidate_field", "exclusion_reason"]
    )


def excluded_broad_fields(minimal: list[dict]) -> list[dict]:
    included = {row["candidate_field"] for row in minimal}
    if not DESIGN_CATALOG.exists():
        return []
    rows = []
    explicit = {
        "annual_naive_dtd_candidate",
        "quarterly_naive_dtd_candidate",
        "quarterly_leverage_candidate",
    }
    for row in read_csv_rows(DESIGN_CATALOG):
        mapping = clean_str(row.get("mapping_class"))
        if mapping not in {"exact_or_close", "proxy"}:
            continue
        for field in [part.strip() for part in clean_str(row.get("candidate_field")).split(";") if part.strip()]:
            if field in included:
                continue
            if field in explicit or mapping in {"exact_or_close", "proxy"}:
                rows.append(
                    {
                        "characteristic_name": clean_str(row.get("paper_characteristic_name")),
                        "candidate_field": field,
                        "mapping_class": mapping,
                        "exclusion_reason": (
                            "explicit_broad_design_exclusion"
                            if field in explicit
                            else "available_broad_design_field_not_in_minimal_choice_table"
                        ),
                    }
                )
    # The design catalog can list the same candidate field both as a paper
    # characteristic proxy and as a standalone diagnostic characteristic. Keep
    # the exclusion list field-level so the memo does not double-count DTD.
    return unique_rows(rows, ["candidate_field", "exclusion_reason"])


def load_manifest(panel: PanelSpec) -> list[dict]:
    rows = read_csv_rows(panel.manifest)
    rows.sort(key=lambda row: (int(row["year"]), int(row["month"])))
    return rows


def output_path(row: dict) -> Path:
    path = Path(row["output_path"])
    return path if path.is_absolute() else ROOT / path


def nonnull_list(frame: pl.DataFrame, column: str) -> list[object]:
    if column not in frame.columns:
        return []
    return frame.select(pl.col(column).drop_nulls()).to_series().to_list()


def count_unique_bonds(frame: pl.DataFrame) -> int:
    if {"cusip_id", "bond_sym_id"}.issubset(frame.columns):
        return frame.select(["cusip_id", "bond_sym_id"]).unique().height
    return frame.height


def process_month(
    panel: PanelSpec,
    manifest_row: dict,
    characteristics: list[dict],
) -> tuple[list[dict], list[dict], list[dict], list[dict], dict]:
    year = int(manifest_row["year"])
    month = int(manifest_row["month"])
    path = output_path(manifest_row)
    frame = pl.read_parquet(path)
    columns = frame.columns
    year_month = f"{year:04d}-{month:02d}"
    if "year_month" in columns and frame.height:
        year_month = str(frame.select(pl.col("year_month").first()).item())

    if set(KEY_COLS).issubset(columns):
        duplicate_keys = int(frame.select(pl.struct(KEY_COLS).is_duplicated().sum()).item())
    else:
        duplicate_keys = -1

    present_char_fields = [row["candidate_field"] for row in characteristics if row["candidate_field"] in columns]
    all_char_fields = [row["candidate_field"] for row in characteristics]

    xt_rows: list[dict] = []
    mkt_rows: list[dict] = []
    feasibility_rows: list[dict] = []
    wt_rows: list[dict] = []

    for outcome in OUTCOMES:
        if outcome not in columns:
            mkt_rows.append(
                {
                    "panel_name": panel.panel_name,
                    "year_month": year_month,
                    "outcome_field": outcome,
                    "mkt_equal_weight_return": "",
                    "n_bonds": 0,
                    "notes": "outcome_field_missing",
                }
            )
            continue

        outcome_frame = frame.filter(pl.col(outcome).is_not_null())
        outcome_values = [as_float(v) for v in outcome_frame.select(outcome).to_series().to_list()]
        mkt_rows.append(
            {
                "panel_name": panel.panel_name,
                "year_month": year_month,
                "outcome_field": outcome,
                "mkt_equal_weight_return": mean(outcome_values),
                "n_bonds": count_unique_bonds(outcome_frame),
                "notes": "audit_only_equal_weight_mean_of_outcome",
            }
        )

        if present_char_fields:
            at_least_expr = pl.any_horizontal([pl.col(field).is_not_null() for field in set(present_char_fields)])
            complete_expr = pl.all_horizontal([pl.col(field).is_not_null() for field in set(present_char_fields)])
            at_least_rows = frame.filter(pl.col(outcome).is_not_null() & at_least_expr).height
            complete_rows = (
                frame.filter(pl.col(outcome).is_not_null() & complete_expr).height
                if len(set(present_char_fields)) == len(set(all_char_fields))
                else 0
            )
        else:
            at_least_rows = 0
            complete_rows = 0

        feasible = len(set(present_char_fields)) == len(set(all_char_fields)) and complete_rows > len(characteristics)
        missing_fields = sorted(set(all_char_fields) - set(present_char_fields))
        feasibility_rows.append(
            {
                "panel_name": panel.panel_name,
                "rule_name": panel.rule_name,
                "year_month": year_month,
                "outcome_field": outcome,
                "design_name": DESIGN_NAME,
                "number_of_characteristics": len(characteristics),
                "rows_with_complete_characteristic_matrix": complete_rows,
                "rows_with_at_least_one_characteristic": at_least_rows,
                "feasible_for_ipca": feasible,
                "missingness_notes": "all minimal characteristics present"
                if not missing_fields
                else "missing characteristic fields: " + "; ".join(missing_fields),
            }
        )

        for char in characteristics:
            field = char["candidate_field"]
            if field not in columns:
                xt_rows.append(
                    {
                        "panel_name": panel.panel_name,
                        "rule_name": panel.rule_name,
                        "year_month": year_month,
                        "outcome_field": outcome,
                        "design_name": DESIGN_NAME,
                        "characteristic_name": char["characteristic_name"],
                        "candidate_field": field,
                        "transform_variant": TRANSFORM_VARIANT,
                        "n_valid": 0,
                        "x_t": "",
                        "mean_return": "",
                        "median_return": "",
                        "mean_characteristic": "",
                        "median_characteristic": "",
                        "sum_z": "",
                        "mean_z": "",
                        "std_z": "",
                        "min_z": "",
                        "max_z": "",
                    }
                )
                continue

            sub = frame.filter(pl.col(field).is_not_null() & pl.col(outcome).is_not_null()).select([field, outcome])
            c_values_raw = sub.select(field).to_series().to_list()
            r_values = [as_float(v) for v in sub.select(outcome).to_series().to_list()]
            c_values = [as_float(v) for v in c_values_raw]
            z_values = rank_demean(c_values_raw)
            n_valid = len(z_values)
            x_t = sum(z * r for z, r in zip(z_values, r_values)) / n_valid if n_valid else math.nan
            xt_rows.append(
                {
                    "panel_name": panel.panel_name,
                    "rule_name": panel.rule_name,
                    "year_month": year_month,
                    "outcome_field": outcome,
                    "design_name": DESIGN_NAME,
                    "characteristic_name": char["characteristic_name"],
                    "candidate_field": field,
                    "transform_variant": TRANSFORM_VARIANT,
                    "n_valid": n_valid,
                    "x_t": x_t,
                    "mean_return": mean(r_values),
                    "median_return": median(r_values),
                    "mean_characteristic": mean(c_values),
                    "median_characteristic": median(c_values),
                    "sum_z": sum(z_values) if n_valid else math.nan,
                    "mean_z": mean(z_values),
                    "std_z": std(z_values),
                    "min_z": min_float(z_values),
                    "max_z": max_float(z_values),
                }
            )

        if feasible:
            complete_frame = frame.filter(pl.col(outcome).is_not_null() & complete_expr)
            z_columns: list[tuple[str, list[float]]] = []
            for char in characteristics:
                field = char["candidate_field"]
                label = f"{char['characteristic_name']}|{field}"
                raw_values = complete_frame.select(field).to_series().to_list()
                z_columns.append((label, rank_demean(raw_values)))
            n_complete = complete_frame.height
            for i, (label_i, z_i) in enumerate(z_columns):
                for label_j, z_j in z_columns:
                    wij = sum(a * b for a, b in zip(z_i, z_j)) / n_complete if n_complete else math.nan
                    wt_rows.append(
                        {
                            "panel_name": panel.panel_name,
                            "year_month": year_month,
                            "outcome_field": outcome,
                            "design_name": DESIGN_NAME,
                            "transform_variant": TRANSFORM_VARIANT,
                            "characteristic_i": label_i,
                            "characteristic_j": label_j,
                            "W_ij": wij,
                        }
                    )

    status = {
        "panel_name": panel.panel_name,
        "rule_name": panel.rule_name,
        "year_month": year_month,
        "input_rows": frame.height,
        "duplicate_keys": duplicate_keys,
        "forbidden_column_present": forbidden_column_present(columns),
    }
    return xt_rows, mkt_rows, feasibility_rows, wt_rows, status


def summarize_xt_means(xt_rows: list[dict]) -> dict[tuple[str, str, str, str], float]:
    grouped: dict[tuple[str, str, str, str], list[float]] = {}
    for row in xt_rows:
        key = (
            row["panel_name"],
            row["outcome_field"],
            row["characteristic_name"],
            row["candidate_field"],
        )
        value = as_float(row.get("x_t"))
        if not math.isnan(value):
            grouped.setdefault(key, []).append(value)
    return {key: mean(values) for key, values in grouped.items()}


def compare_xt_to_quintiles(xt_rows: list[dict]) -> list[dict]:
    if not MODEL_SWEEP_ALL.exists():
        return [
            {
                "characteristic": "",
                "panel_name": "",
                "outcome_field": "",
                "x_t_mean": "",
                "q5_minus_q1_mean": "",
                "q1_minus_q5_mean": "",
                "sign_agreement_with_q5_minus_q1": "not_available",
                "notes": "model_sweep_all_results_missing",
            }
        ]

    xt_means = summarize_xt_means(xt_rows)
    sweep_rows = read_csv_rows(MODEL_SWEEP_ALL)
    comparison = []
    for row in sweep_rows:
        if clean_str(row.get("design_name")) != DESIGN_NAME:
            continue
        if clean_str(row.get("bucket_scheme")) != "quintile":
            continue
        outcome = clean_str(row.get("outcome"))
        if outcome not in OUTCOMES:
            continue
        key = (
            clean_str(row.get("panel_name")),
            outcome,
            clean_str(row.get("characteristic_name")),
            clean_str(row.get("candidate_field")),
        )
        if key not in xt_means:
            continue
        xt = xt_means[key]
        q5q1 = as_float(row.get("average_high_minus_low_return"))
        q1q5 = as_float(row.get("average_low_minus_high_return"))
        if math.isnan(xt) or math.isnan(q5q1):
            sign = "not_available"
        elif xt == 0 or q5q1 == 0:
            sign = "zero_or_near_zero"
        else:
            sign = "same_sign" if math.copysign(1, xt) == math.copysign(1, q5q1) else "opposite_sign"
        comparison.append(
            {
                "characteristic": key[2],
                "panel_name": key[0],
                "outcome_field": key[1],
                "x_t_mean": xt,
                "q5_minus_q1_mean": q5q1,
                "q1_minus_q5_mean": q1q5,
                "sign_agreement_with_q5_minus_q1": sign,
                "notes": "x_t is continuous rank-weighted Z'r/N; quintile diagnostic is high-minus-low bucket mean; magnitudes are not directly comparable",
            }
        )
    comparison.sort(key=lambda r: (r["panel_name"], r["outcome_field"], r["characteristic"], str(r["q5_minus_q1_mean"])))
    return comparison


def value_counts(rows: list[dict], field: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = clean_str(row.get(field))
        counts[value] = counts.get(value, 0) + 1
    return counts


def build_memo(
    characteristics: list[dict],
    excluded_broad: list[dict],
    status_rows: list[dict],
    feasibility_rows: list[dict],
    wt_rows: list[dict],
    comparison_rows: list[dict],
) -> str:
    panels = sorted({row["panel_name"] for row in status_rows})
    months = len({row["year_month"] for row in status_rows})
    feasible = sum(1 for row in feasibility_rows if str(row["feasible_for_ipca"]) == "True")
    total = len(feasibility_rows)
    sign_counts = value_counts(comparison_rows, "sign_agreement_with_q5_minus_q1")
    excluded_lines = "\n".join(
        f"- {row['candidate_field']}: {row['exclusion_reason']}" for row in excluded_broad
    )
    if not excluded_lines:
        excluded_lines = "- None detected from the design catalog."
    return f"""# TRACE Characteristic-Managed Portfolio x_t Construction Memo

This is an audit-only construction of paper-style characteristic-managed
portfolio objects. It did not write production model outputs, modify source or
panel files, create a final analysis-ready panel, apply scaling/caps/winsor,
drop rows from production data, choose final outcomes/models/sort directions
or DTD, or construct full Merton.

## Construction Status

- Panels processed: {", ".join(panels)}
- Months processed: {months}
- Characteristics processed: {len(characteristics)}
- Outcomes processed: {len(OUTCOMES)}
- Transform variant used: `{TRANSFORM_VARIANT}`
- W_t available: {bool(wt_rows)}
- Feasible panel/month/outcome matrices for IPCA: {feasible}/{total}

## MATLAB Mapping

The construction follows the MATLAB mapping audit: month-level tied ranks,
mapped to `[0, 1]`, demeaned around zero. For each
panel/month/outcome/characteristic:

`x_t = sum_i z_it * r_it / N_t`

where `z_it` is the rank-demeaned characteristic and `r_it` is the candidate
outcome. `N_t` is the number of rows nonmissing for that characteristic and
outcome.

For complete monthly characteristic matrices this script also computes:

`W_t = Z_t' Z_t / N_t`

The W_t output is audit-only and is not an IPCA estimate.

## Difference From Quintile Diagnostics

The approved quintile diagnostics average returns in high and low buckets and
report q5-minus-q1/q1-minus-q5. The paper-style `x_t` is a continuous
characteristic-weighted return, so magnitudes are not directly comparable.
Sign agreement counts versus q5-minus-q1 are:

{sign_counts}

## Broad-Design Fields Excluded From Minimal x_t

{excluded_lines}

## MKT Factor

TRACE equal-weight MKT candidates are available for each panel/month/outcome as
the monthly equal-weight mean of the candidate outcome. This matches the
original code's internal MKT concept most closely, but no final MKT factor was
chosen.

## IPCA Readiness

IPCA is ready for a lean audit-only preflight after review of these x_t/W_t
diagnostics. Recommended next script:

`scripts/126_audit_trace_ipca_xt_preflight.py`
"""


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not MATLAB_MAPPING.exists():
        raise FileNotFoundError(f"Missing MATLAB mapping report: {rel(MATLAB_MAPPING)}")

    characteristics, excluded_broad = load_minimal_characteristics()
    if len(characteristics) != 16:
        print(f"warning_minimal_characteristic_count={len(characteristics)}")

    xt_rows: list[dict] = []
    mkt_rows: list[dict] = []
    feasibility_rows: list[dict] = []
    wt_rows: list[dict] = []
    status_rows: list[dict] = []

    for panel in PANELS:
        total_rows = 0
        for manifest_row in load_manifest(panel):
            xt, mkt, feas, wt, status = process_month(panel, manifest_row, characteristics)
            xt_rows.extend(xt)
            mkt_rows.extend(mkt)
            feasibility_rows.extend(feas)
            wt_rows.extend(wt)
            status_rows.append(status)
            total_rows += int(status["input_rows"])
        if total_rows != panel.expected_rows:
            raise RuntimeError(
                f"{panel.panel_name} row count changed: {total_rows} != {panel.expected_rows}"
            )

    duplicate_keys = sum(max(0, int(row["duplicate_keys"])) for row in status_rows)
    if duplicate_keys:
        raise RuntimeError(f"Duplicate input keys detected: {duplicate_keys}")
    if any(row["forbidden_column_present"] for row in status_rows):
        raise RuntimeError("Forbidden column detected in input panels")

    comparison_rows = compare_xt_to_quintiles(xt_rows)

    write_csv_rows(OUTPUT_DIR / "xt_characteristic_managed_portfolios.csv", xt_rows, XT_FIELDS)
    write_csv_rows(OUTPUT_DIR / "xt_mkt_factor_candidates.csv", mkt_rows, MKT_FIELDS)
    write_csv_rows(OUTPUT_DIR / "xt_matrix_feasibility.csv", feasibility_rows, FEAS_FIELDS)
    if wt_rows:
        write_csv_rows(OUTPUT_DIR / "wt_matrix_diagnostics.csv", wt_rows, WT_FIELDS)
    else:
        write_csv_rows(
            OUTPUT_DIR / "wt_matrix_diagnostics.csv",
            [
                {
                    "panel_name": "",
                    "year_month": "",
                    "outcome_field": "",
                    "design_name": DESIGN_NAME,
                    "transform_variant": TRANSFORM_VARIANT,
                    "characteristic_i": "",
                    "characteristic_j": "",
                    "W_ij": "W_t_not_constructed",
                }
            ],
            WT_FIELDS,
        )
    write_csv_rows(
        OUTPUT_DIR / "xt_vs_quintile_diagnostic_comparison.csv",
        comparison_rows,
        COMPARISON_FIELDS,
    )
    write_text(
        OUTPUT_DIR / "xt_construction_memo.md",
        build_memo(
            characteristics,
            excluded_broad,
            status_rows,
            feasibility_rows,
            wt_rows,
            comparison_rows,
        ),
    )

    write_csv_rows(
        OUTPUT_DIR / "xt_input_panel_status.csv",
        status_rows,
        ["panel_name", "rule_name", "year_month", "input_rows", "duplicate_keys", "forbidden_column_present"],
    )
    write_csv_rows(
        OUTPUT_DIR / "xt_characteristics_used.csv",
        characteristics,
        ["characteristic_name", "candidate_field", "mapping_class", "design_name", "included_in_minimal_xt"],
    )
    write_csv_rows(
        OUTPUT_DIR / "xt_broad_design_exclusions.csv",
        excluded_broad,
        ["characteristic_name", "candidate_field", "mapping_class", "exclusion_reason"],
    )

    feasible = sum(1 for row in feasibility_rows if str(row["feasible_for_ipca"]) == "True")
    sign_counts = value_counts(comparison_rows, "sign_agreement_with_q5_minus_q1")
    print("xt_construction_status=PASS")
    print("panels_processed=2")
    print(f"months_processed={len({row['year_month'] for row in status_rows})}")
    print(f"characteristics_processed={len(characteristics)}")
    print(f"outcomes_processed={len(OUTCOMES)}")
    print(f"transform_variant_used={TRANSFORM_VARIANT}")
    print("mkt_factor_availability=available")
    print(f"w_t_availability={'available' if wt_rows else 'not_available'}")
    print(f"ipca_feasible_matrices={feasible}/{len(feasibility_rows)}")
    print(f"xt_vs_quintile_sign_summary={sign_counts}")
    print("v1_rows_remain=144641")
    print("v2_rows_remain=143881")
    print("recommended_next_script=scripts/126_audit_trace_ipca_xt_preflight.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
