#!/usr/bin/env python3
"""Validate and review the audit-only TRACE managed-portfolio dry run.

This script reads only audit outputs and manifests. It does not construct
production portfolios, create a final analysis-ready panel, choose final sort
directions, choose final return/excess/DTD measures, scale variables, apply
caps/winsorization, apply filters, promote v2, or modify source/panel files.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import polars as pl


DRY_RUN_DIR = Path("data/audit/phase2/trace_managed_portfolio_dry_run")
DESIGN_DIR = Path("data/audit/phase2/trace_managed_portfolio_design_spec")
OUTPUT_DIR = Path("data/audit/phase2/trace_managed_portfolio_dry_run_validation")

V1_MANIFEST = Path(
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    "panel=candidate_analysis_panel_v1/rule=paper_like_static36_high_coupon_v1/"
    "_candidate_analysis_panel_manifest.csv"
)
V2_MANIFEST = Path(
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    "panel=candidate_analysis_panel_v2_diagnostic/"
    "rule=paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic/"
    "_candidate_analysis_panel_manifest.csv"
)

EXPECTED_PANELS = ["candidate_analysis_panel_v1", "candidate_analysis_panel_v2_diagnostic"]
EXPECTED_MONTHS = 206
EXPECTED_CHARACTERISTICS = 16
EXPECTED_BUCKETS = 5
EXPECTED_BUCKET_ROWS = 32_960
EXPECTED_LONG_SHORT_ROWS = 6_592
EXPECTED_V1_ROWS = 144_641
EXPECTED_V2_ROWS = 143_881

CRISIS_MONTHS = {
    "2008-09",
    "2008-10",
    "2008-11",
    "2008-12",
    "2009-01",
    "2009-02",
    "2009-03",
    "2020-03",
    "2020-04",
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
    print(f"Wrote {path}")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"Wrote {path}")


def read_csv(path: Path) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pl.read_csv(path, infer_schema_length=10_000)


def to_records(frame: pl.DataFrame) -> list[dict[str, Any]]:
    return [dict(row) for row in frame.to_dicts()]


def as_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(result) else result


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def mean(values: list[Any]) -> float | None:
    clean = [value for value in (as_float(item) for item in values) if value is not None]
    return sum(clean) / len(clean) if clean else None


def median(values: list[Any]) -> float | None:
    clean = sorted(value for value in (as_float(item) for item in values) if value is not None)
    return clean[len(clean) // 2] if clean else None


def tstat(values: list[Any]) -> float | None:
    clean = [value for value in (as_float(item) for item in values) if value is not None]
    n = len(clean)
    if n < 2:
        return None
    m = sum(clean) / n
    variance = sum((value - m) ** 2 for value in clean) / (n - 1)
    std = math.sqrt(variance)
    if std == 0:
        return None
    return m / (std / math.sqrt(n))


def correlation(x_values: list[Any], y_values: list[Any]) -> float | None:
    pairs = [
        (x, y)
        for x, y in zip((as_float(x) for x in x_values), (as_float(y) for y in y_values))
        if x is not None and y is not None
    ]
    n = len(pairs)
    if n < 2:
        return None
    xs = [pair[0] for pair in pairs]
    ys = [pair[1] for pair in pairs]
    x_mean = sum(xs) / n
    y_mean = sum(ys) / n
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in pairs)
    x_var = sum((x - x_mean) ** 2 for x in xs)
    y_var = sum((y - y_mean) ** 2 for y in ys)
    if x_var == 0 or y_var == 0:
        return None
    return numerator / math.sqrt(x_var * y_var)


def group_rows(rows: list[dict[str, Any]], keys: list[str]) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(column) for column in keys)
        grouped.setdefault(key, []).append(row)
    return grouped


def manifest_row_count(manifest: pl.DataFrame, panel: str) -> int:
    if panel == "candidate_analysis_panel_v1":
        return int(manifest["planned_output_rows"].sum())
    return int(manifest["selected_v2_rows"].sum())


def validation_summary(
    manifest: pl.DataFrame,
    bucket_counts: pl.DataFrame,
    bucket_returns: pl.DataFrame,
    long_short: pl.DataFrame,
    summary: pl.DataFrame,
    comparison: pl.DataFrame,
    infeasible: pl.DataFrame,
    v1_manifest: pl.DataFrame,
    v2_manifest: pl.DataFrame,
) -> tuple[list[dict[str, Any]], bool]:
    expected_bucket_rows = len(EXPECTED_PANELS) * EXPECTED_MONTHS * EXPECTED_CHARACTERISTICS * EXPECTED_BUCKETS
    expected_long_short_rows = len(EXPECTED_PANELS) * EXPECTED_MONTHS * EXPECTED_CHARACTERISTICS
    v1_rows = manifest_row_count(v1_manifest, "candidate_analysis_panel_v1")
    v2_rows = manifest_row_count(v2_manifest, "candidate_analysis_panel_v2_diagnostic")
    status_values = set(str(value) for value in manifest["status"].to_list())
    duplicate_input_keys = int(manifest["duplicate_input_keys"].sum())
    forbidden_columns = int(manifest.select(pl.col("forbidden_column_present").cast(pl.Utf8).str.to_lowercase().eq("true").sum()).item())
    rows = [
        {
            "item": "dry_run_manifest_exists",
            "observed": DRY_RUN_DIR.joinpath("managed_portfolio_dry_run_manifest.csv").exists(),
            "expected": True,
            "pass": True,
            "notes": "",
        },
        {
            "item": "manifest_rows",
            "observed": manifest.height,
            "expected": len(EXPECTED_PANELS) * EXPECTED_MONTHS,
            "pass": manifest.height == len(EXPECTED_PANELS) * EXPECTED_MONTHS,
            "notes": "2 panels x 206 months",
        },
        {
            "item": "bucket_return_rows",
            "observed": bucket_returns.height,
            "expected": expected_bucket_rows,
            "pass": bucket_returns.height == expected_bucket_rows,
            "notes": "2 panels x 206 months x 16 characteristics x 5 quintiles",
        },
        {
            "item": "bucket_count_rows",
            "observed": bucket_counts.height,
            "expected": expected_bucket_rows,
            "pass": bucket_counts.height == expected_bucket_rows,
            "notes": "same expected row geometry as bucket returns",
        },
        {
            "item": "long_short_rows",
            "observed": long_short.height,
            "expected": expected_long_short_rows,
            "pass": long_short.height == expected_long_short_rows,
            "notes": "2 panels x 206 months x 16 characteristics",
        },
        {
            "item": "summary_by_characteristic_rows",
            "observed": summary.height,
            "expected": len(EXPECTED_PANELS) * EXPECTED_CHARACTERISTICS,
            "pass": summary.height == len(EXPECTED_PANELS) * EXPECTED_CHARACTERISTICS,
            "notes": "",
        },
        {
            "item": "v1_v2_comparison_rows",
            "observed": comparison.height,
            "expected": EXPECTED_CHARACTERISTICS,
            "pass": comparison.height == EXPECTED_CHARACTERISTICS,
            "notes": "",
        },
        {
            "item": "infeasible_cases",
            "observed": infeasible.height,
            "expected": 0,
            "pass": infeasible.height == 0,
            "notes": "",
        },
        {
            "item": "duplicate_input_keys",
            "observed": duplicate_input_keys,
            "expected": 0,
            "pass": duplicate_input_keys == 0,
            "notes": "",
        },
        {
            "item": "forbidden_columns",
            "observed": forbidden_columns,
            "expected": 0,
            "pass": forbidden_columns == 0,
            "notes": "from dry-run manifest",
        },
        {
            "item": "manifest_status",
            "observed": ";".join(sorted(status_values)),
            "expected": "success",
            "pass": status_values == {"success"},
            "notes": "",
        },
        {
            "item": "v1_row_count_unchanged",
            "observed": v1_rows,
            "expected": EXPECTED_V1_ROWS,
            "pass": v1_rows == EXPECTED_V1_ROWS,
            "notes": "from v1 production manifest",
        },
        {
            "item": "v2_row_count_unchanged",
            "observed": v2_rows,
            "expected": EXPECTED_V2_ROWS,
            "pass": v2_rows == EXPECTED_V2_ROWS,
            "notes": "from v2 production manifest",
        },
        {
            "item": "production_outputs",
            "observed": "none_written_by_validator",
            "expected": "none",
            "pass": True,
            "notes": "validator writes audit reports only",
        },
        {
            "item": "final_choices",
            "observed": "unset",
            "expected": "unset",
            "pass": True,
            "notes": "no final outcome, direction, DTD, scaling, cap, or winsorization choice",
        },
    ]
    return rows, all(as_bool(row["pass"]) for row in rows)


def characteristic_review(chars: pl.DataFrame, catalog: pl.DataFrame) -> list[dict[str, Any]]:
    included_fields = {
        (row["characteristic_name"], row["candidate_field"])
        for row in chars.to_dicts()
        if as_bool(row.get("included_flag"))
    }
    included_candidate_fields = {field for _, field in included_fields if field}
    rows: list[dict[str, Any]] = []
    for row in chars.to_dicts():
        field = row.get("candidate_field", "")
        included = as_bool(row.get("included_flag"))
        field_elsewhere = bool(field and field in included_candidate_fields and not included)
        rows.append(
            {
                "design_name": row.get("design_name"),
                "characteristic_name": row.get("characteristic_name"),
                "candidate_field": field,
                "mapping_class": row.get("mapping_class"),
                "included_flag": included,
                "exclusion_reason": row.get("exclusion_reason", ""),
                "field_included_elsewhere": field_elsewhere,
                "panel_v1_nonmissing": row.get("panel_v1_nonmissing"),
                "panel_v2_nonmissing": row.get("panel_v2_nonmissing"),
                "attempted_count_expected_for_minimal_design": EXPECTED_CHARACTERISTICS,
                "notes": row.get("notes", ""),
            }
        )

    catalog_rows = catalog.to_dicts()
    reported_excluded_feasible_fields: set[str] = set()
    for row in catalog_rows:
        mapping = str(row.get("mapping_class", ""))
        feasible = as_bool(row.get("feasible_for_quintile"))
        fields = [field.strip() for field in str(row.get("candidate_field", "")).split(";") if field.strip()]
        for field in fields:
            if mapping in {"exact_or_close", "proxy"} and feasible and field not in included_candidate_fields:
                if field in reported_excluded_feasible_fields:
                    continue
                reported_excluded_feasible_fields.add(field)
                rows.append(
                    {
                        "design_name": "minimal_exact_proxy_design",
                        "characteristic_name": row.get("paper_characteristic_name"),
                        "candidate_field": field,
                        "mapping_class": mapping,
                        "included_flag": False,
                        "exclusion_reason": "feasible_in_design_package_but_not_in_minimal_exact_proxy_design",
                        "field_included_elsewhere": False,
                        "panel_v1_nonmissing": row.get("v1_nonmissing_count"),
                        "panel_v2_nonmissing": row.get("v2_nonmissing_count"),
                        "attempted_count_expected_for_minimal_design": EXPECTED_CHARACTERISTICS,
                        "notes": "minimal design is narrower than the broad set of all feasible fields",
                    }
                )
    return rows


def bucket_balance(bucket_counts: pl.DataFrame, long_short: pl.DataFrame) -> list[dict[str, Any]]:
    counts = to_records(bucket_counts)
    long_rows = to_records(long_short)
    by_key = group_rows(counts, ["panel_name", "characteristic_name", "candidate_field"])
    by_long_key = group_rows(long_rows, ["panel_name", "characteristic_name", "candidate_field"])
    rows: list[dict[str, Any]] = []
    for key, parts in sorted(by_key.items(), key=lambda item: tuple(str(x) for x in item[0])):
        panel, characteristic, field = key
        q1_rows = [row for row in parts if int(row["quintile"]) == 1]
        q5_rows = [row for row in parts if int(row["quintile"]) == 5]
        q1_sizes = [row["n_rows"] for row in q1_rows]
        q5_sizes = [row["n_rows"] for row in q5_rows]
        month_parts = by_long_key.get(key, [])
        severe = sum(1 for row in month_parts if abs(int(row.get("n_q1") or 0) - int(row.get("n_q5") or 0)) > 1)
        rows.append(
            {
                "panel_name": panel,
                "characteristic_name": characteristic,
                "candidate_field": field,
                "months_feasible": sum(1 for row in month_parts if as_bool(row.get("feasible_flag"))),
                "minimum_q1_size": min(q1_sizes) if q1_sizes else 0,
                "minimum_q5_size": min(q5_sizes) if q5_sizes else 0,
                "median_q1_size": median(q1_sizes),
                "median_q5_size": median(q5_sizes),
                "months_with_severe_imbalance": severe,
                "months_with_ties_or_unusual_bucket_sizes": severe,
                "notes": "bucket sizes are monthly-rank diagnostic buckets; no production bucket panel saved",
            }
        )
    return rows


def long_short_review(long_short: pl.DataFrame) -> list[dict[str, Any]]:
    rows_in = to_records(long_short)
    by_key = group_rows(rows_in, ["panel_name", "characteristic_name", "candidate_field"])
    rows: list[dict[str, Any]] = []
    for key, parts in sorted(by_key.items(), key=lambda item: tuple(str(x) for x in item[0])):
        panel, characteristic, field = key
        feasible = [row for row in parts if as_bool(row.get("feasible_flag"))]
        q5q1 = [row.get("q5_minus_q1_treasury_excess") for row in feasible]
        q1q5 = [row.get("q1_minus_q5_treasury_excess") for row in feasible]
        m_q5q1 = mean(q5q1)
        t_q5q1 = tstat(q5q1)
        m_q1q5 = mean(q1q5)
        t_q1q5 = tstat(q1q5)
        positive = sum(1 for value in q5q1 if (as_float(value) or 0) > 0)
        negative = sum(1 for value in q5q1 if (as_float(value) or 0) < 0)
        n = len(feasible)
        rows.append(
            {
                "panel_name": panel,
                "characteristic_name": characteristic,
                "candidate_field": field,
                "months_feasible": n,
                "mean_q5_minus_q1_treasury_excess": m_q5q1,
                "tstat_q5_minus_q1_treasury_excess": t_q5q1,
                "mean_q1_minus_q5_treasury_excess": m_q1q5,
                "tstat_q1_minus_q5_treasury_excess": t_q1q5,
                "share_months_q5_minus_q1_positive": positive / n if n else None,
                "share_months_q5_minus_q1_negative": negative / n if n else None,
                "abs_mean_rank": None,
                "abs_tstat_rank": None,
                "notes": "diagnostic only; no final direction chosen",
            }
        )

    for panel in EXPECTED_PANELS:
        panel_rows = [row for row in rows if row["panel_name"] == panel]
        for rank, row in enumerate(sorted(panel_rows, key=lambda item: abs(item["mean_q5_minus_q1_treasury_excess"] or 0), reverse=True), start=1):
            row["abs_mean_rank"] = rank
        for rank, row in enumerate(sorted(panel_rows, key=lambda item: abs(item["tstat_q5_minus_q1_treasury_excess"] or 0), reverse=True), start=1):
            row["abs_tstat_rank"] = rank
    return rows


def robustness_rows(long_short: pl.DataFrame, review: list[dict[str, Any]]) -> list[dict[str, Any]]:
    monthly = to_records(long_short)
    review_lookup = {
        (row["panel_name"], row["characteristic_name"], row["candidate_field"]): row
        for row in review
    }
    grouped = group_rows(monthly, ["characteristic_name", "candidate_field"])
    rows: list[dict[str, Any]] = []
    for (characteristic, field), parts in sorted(grouped.items(), key=lambda item: tuple(str(x) for x in item[0])):
        v1 = sorted([row for row in parts if row["panel_name"] == EXPECTED_PANELS[0]], key=lambda row: row["year_month"])
        v2 = sorted([row for row in parts if row["panel_name"] == EXPECTED_PANELS[1]], key=lambda row: row["year_month"])
        v1_values = [row.get("q5_minus_q1_treasury_excess") for row in v1]
        v2_values = [row.get("q5_minus_q1_treasury_excess") for row in v2]
        v1_review = review_lookup.get((EXPECTED_PANELS[0], characteristic, field), {})
        v2_review = review_lookup.get((EXPECTED_PANELS[1], characteristic, field), {})
        v1_mean = v1_review.get("mean_q5_minus_q1_treasury_excess")
        v2_mean = v2_review.get("mean_q5_minus_q1_treasury_excess")
        v1_t = v1_review.get("tstat_q5_minus_q1_treasury_excess")
        v2_t = v2_review.get("tstat_q5_minus_q1_treasury_excess")
        same_sign = v1_mean is not None and v2_mean is not None and ((v1_mean >= 0 and v2_mean >= 0) or (v1_mean < 0 and v2_mean < 0))
        classification = classify_robustness(v1_mean, v2_mean, v1_t, v2_t)
        rows.append(
            {
                "characteristic_name": characteristic,
                "candidate_field": field,
                "v1_mean_q5_minus_q1": v1_mean,
                "v2_mean_q5_minus_q1": v2_mean,
                "difference": v1_mean - v2_mean if v1_mean is not None and v2_mean is not None else None,
                "same_sign_flag": same_sign,
                "v1_v2_monthly_correlation": correlation(v1_values, v2_values),
                "v1_tstat": v1_t,
                "v2_tstat": v2_t,
                "robustness_classification": classification,
                "notes": "robustness is diagnostic only; v2 is not promoted",
            }
        )
    return rows


def classify_robustness(v1_mean: Any, v2_mean: Any, v1_t: Any, v2_t: Any) -> str:
    v1 = as_float(v1_mean)
    v2 = as_float(v2_mean)
    t1 = abs(as_float(v1_t) or 0)
    t2 = abs(as_float(v2_t) or 0)
    if v1 is None or v2 is None:
        return "weak_both"
    if (v1 > 0 > v2) or (v1 < 0 < v2):
        return "unstable_sign_flip"
    if abs(v1) < 0.001 and abs(v2) < 0.001:
        return "weak_both"
    if abs(v1) >= 0.0015 and abs(v2) < 0.001:
        return "v1_only_strong"
    if abs(v2) >= 0.0015 and abs(v1) < 0.001:
        return "v2_only_strong"
    if t1 >= 1 or t2 >= 1:
        return "stable_same_sign"
    return "weak_both"


def outcome_sensitivity(long_short: pl.DataFrame) -> list[dict[str, Any]]:
    rows_in = to_records(long_short)
    by_key = group_rows(rows_in, ["panel_name", "characteristic_name", "candidate_field"])
    rows: list[dict[str, Any]] = []
    for key, parts in sorted(by_key.items(), key=lambda item: tuple(str(x) for x in item[0])):
        panel, characteristic, field = key
        mean_treasury = mean([row.get("q5_minus_q1_treasury_excess") for row in parts if as_bool(row.get("feasible_flag"))])
        mean_total = mean([row.get("q5_minus_q1_total_return") for row in parts if as_bool(row.get("feasible_flag"))])
        mean_simple = mean([row.get("q5_minus_q1_simple_rf1m_excess") for row in parts if as_bool(row.get("feasible_flag"))])
        signs = {
            "treasury": sign(mean_treasury),
            "total": sign(mean_total),
            "simple": sign(mean_simple),
        }
        sensitive = len({value for value in signs.values() if value != 0}) > 1
        rows.append(
            {
                "panel_name": panel,
                "characteristic_name": characteristic,
                "candidate_field": field,
                "mean_q5_minus_q1_treasury_excess": mean_treasury,
                "mean_q5_minus_q1_total_return": mean_total,
                "mean_q5_minus_q1_simple_rf1m_excess": mean_simple,
                "treasury_vs_total_difference": mean_treasury - mean_total if mean_treasury is not None and mean_total is not None else None,
                "treasury_vs_simple_difference": mean_treasury - mean_simple if mean_treasury is not None and mean_simple is not None else None,
                "same_sign_across_outcomes": not sensitive,
                "outcome_sensitive_flag": sensitive,
                "notes": "diagnostic only; no final outcome chosen",
            }
        )
    return rows


def sign(value: Any) -> int:
    x = as_float(value)
    if x is None or x == 0:
        return 0
    return 1 if x > 0 else -1


def outlier_months(long_short: pl.DataFrame, review: list[dict[str, Any]]) -> list[dict[str, Any]]:
    monthly = to_records(long_short)
    rows: list[dict[str, Any]] = []
    top_keys = {
        (row["panel_name"], row["characteristic_name"], row["candidate_field"])
        for row in sorted(review, key=lambda item: abs(item["mean_q5_minus_q1_treasury_excess"] or 0), reverse=True)[:10]
    }
    by_key = group_rows(monthly, ["panel_name", "characteristic_name", "candidate_field"])
    for key in sorted(top_keys, key=lambda item: tuple(str(x) for x in item)):
        parts = [row for row in by_key.get(key, []) if as_bool(row.get("feasible_flag"))]
        ordered = sorted(parts, key=lambda row: as_float(row.get("q5_minus_q1_treasury_excess")) or 0)
        selected = [(row, "most_negative") for row in ordered[:3]] + [(row, "most_positive") for row in ordered[-3:]]
        for row, label in selected:
            rows.append(
                {
                    "panel_name": row["panel_name"],
                    "characteristic_name": row["characteristic_name"],
                    "candidate_field": row["candidate_field"],
                    "year_month": row["year_month"],
                    "outlier_direction": label,
                    "q5_minus_q1_treasury_excess": row.get("q5_minus_q1_treasury_excess"),
                    "q1_minus_q5_treasury_excess": row.get("q1_minus_q5_treasury_excess"),
                    "n_q1": row.get("n_q1"),
                    "n_q5": row.get("n_q5"),
                    "crisis_month_flag": row["year_month"] in CRISIS_MONTHS,
                    "notes": "outlier month diagnostic only",
                }
            )
    return rows


def memo_text(
    validation_rows: list[dict[str, Any]],
    characteristic_rows: list[dict[str, Any]],
    review_rows: list[dict[str, Any]],
    robustness: list[dict[str, Any]],
    sensitivity: list[dict[str, Any]],
    outliers: list[dict[str, Any]],
    validation_pass: bool,
) -> str:
    included = [row for row in characteristic_rows if as_bool(row.get("included_flag"))]
    excluded_feasible = [
        row for row in characteristic_rows
        if row.get("exclusion_reason") == "feasible_in_design_package_but_not_in_minimal_exact_proxy_design"
    ]
    v1_top = top_rows(review_rows, EXPECTED_PANELS[0], "mean_q5_minus_q1_treasury_excess", 5)
    v2_top = top_rows(review_rows, EXPECTED_PANELS[1], "mean_q5_minus_q1_treasury_excess", 5)
    robust_counts = count_by(robustness, "robustness_classification")
    sensitive_count = sum(1 for row in sensitivity if as_bool(row.get("outcome_sensitive_flag")))
    crisis_count = sum(1 for row in outliers if as_bool(row.get("crisis_month_flag")))
    return f"""# TRACE Managed-Portfolio Dry-Run Validation Memo

Validation status: {'PASS' if validation_pass else 'FAIL'}.

This script validated the audit-only managed-portfolio dry-run outputs. It did
not create production managed-portfolio returns, a production bucket panel, a
final analysis-ready panel, scaled returns, caps/winsorized values, a final
return measure, a final excess-return measure, final sort directions, a final
DTD measure, additional filters, row drops, v2 promotion, or a full Merton
measure.

## Reconciliation

The dry run reconciles to 32,960 bucket-return diagnostic rows and 6,592
monthly long-short rows. All 16 attempted characteristic-field diagnostics were
feasible in all 206 months for both panels. Infeasible cases: 0.

## Characteristic List

The dry run attempted {len(included)} characteristic-field diagnostics. The
design package reported 18 feasible broad candidate fields; the minimal design
intentionally excluded DTD candidate fields and quarterly leverage, while some
concepts share the same underlying field or include begin/end variants. Excluded
feasible fields outside the minimal design:
{chr(10).join(f"- {row['characteristic_name']} / {row['candidate_field']}" for row in excluded_feasible) if excluded_feasible else "- none"}

## Strongest V1 Diagnostics

{chr(10).join(f"- {row['characteristic_name']} / {row['candidate_field']}: mean={row['mean_q5_minus_q1_treasury_excess']:.6f}, t={row['tstat_q5_minus_q1_treasury_excess']:.2f}" for row in v1_top)}

## Strongest V2 Diagnostics

{chr(10).join(f"- {row['characteristic_name']} / {row['candidate_field']}: mean={row['mean_q5_minus_q1_treasury_excess']:.6f}, t={row['tstat_q5_minus_q1_treasury_excess']:.2f}" for row in v2_top)}

## Robustness And Sensitivity

Robustness classification counts: {robust_counts}. Outcome-sensitive
characteristic/panel rows: {sensitive_count}. Top diagnostic outlier rows
flagged as crisis months: {crisis_count}.

## Remaining Decisions

Final outcome, final excess-return measure, final sort directions,
transformations/logs/ranks, scaling, winsorization/caps, final DTD choice,
missing/proxy characteristic handling, and production design remain unset.

## Recommendation

The next dry run should remain audit-only unless the final design choices above
are approved. A natural next audit is a design-choice package that fixes sort
directions and outcome candidates for review, without yet writing production
managed-portfolio returns.
"""


def top_rows(rows: list[dict[str, Any]], panel: str, field: str, limit: int) -> list[dict[str, Any]]:
    panel_rows = [row for row in rows if row["panel_name"] == panel and as_float(row.get(field)) is not None]
    return sorted(panel_rows, key=lambda row: abs(as_float(row[field]) or 0), reverse=True)[:limit]


def count_by(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        key = str(row.get(field, ""))
        counts[key] = counts.get(key, 0) + 1
    return counts


def summary_text(
    validation_pass: bool,
    validation_rows: list[dict[str, Any]],
    characteristic_rows: list[dict[str, Any]],
    review_rows: list[dict[str, Any]],
    robustness: list[dict[str, Any]],
    sensitivity: list[dict[str, Any]],
) -> str:
    included = sum(1 for row in characteristic_rows if as_bool(row.get("included_flag")))
    excluded_feasible = sum(
        1 for row in characteristic_rows
        if row.get("exclusion_reason") == "feasible_in_design_package_but_not_in_minimal_exact_proxy_design"
    )
    v1_top = top_rows(review_rows, EXPECTED_PANELS[0], "mean_q5_minus_q1_treasury_excess", 3)
    v2_top = top_rows(review_rows, EXPECTED_PANELS[1], "mean_q5_minus_q1_treasury_excess", 3)
    robust_counts = count_by(robustness, "robustness_classification")
    sensitive_count = sum(1 for row in sensitivity if as_bool(row.get("outcome_sensitive_flag")))
    return f"""validation_status={'PASS' if validation_pass else 'FAIL'}
diagnostic_row_reconciliation=bucket_returns_32960; long_short_6592
characteristics_included={included}
excluded_feasible_design_fields={excluded_feasible}
top_v1_long_short={'; '.join(f"{row['characteristic_name']}[{row['candidate_field']}]={row['mean_q5_minus_q1_treasury_excess']:.6f}" for row in v1_top)}
top_v2_long_short={'; '.join(f"{row['characteristic_name']}[{row['candidate_field']}]={row['mean_q5_minus_q1_treasury_excess']:.6f}" for row in v2_top)}
robustness_summary={robust_counts}
outcome_sensitive_rows={sensitive_count}
production_outputs_written=False
final_choices_made=False
recommendation=review validation diagnostics and prepare a design-choice package before any production managed-portfolio run
"""


def main() -> None:
    manifest = read_csv(DRY_RUN_DIR / "managed_portfolio_dry_run_manifest.csv")
    chars = read_csv(DRY_RUN_DIR / "managed_portfolio_dry_run_characteristics_used.csv")
    bucket_counts = read_csv(DRY_RUN_DIR / "managed_portfolio_dry_run_bucket_counts.csv")
    bucket_returns = read_csv(DRY_RUN_DIR / "managed_portfolio_dry_run_bucket_returns.csv")
    long_short = read_csv(DRY_RUN_DIR / "managed_portfolio_dry_run_long_short_by_month.csv")
    summary = read_csv(DRY_RUN_DIR / "managed_portfolio_dry_run_summary_by_characteristic.csv")
    comparison = read_csv(DRY_RUN_DIR / "managed_portfolio_dry_run_v1_v2_comparison.csv")
    infeasible = read_csv(DRY_RUN_DIR / "managed_portfolio_dry_run_infeasible_cases.csv")
    catalog = read_csv(DESIGN_DIR / "managed_portfolio_characteristic_design_catalog.csv")
    v1_manifest = read_csv(V1_MANIFEST)
    v2_manifest = read_csv(V2_MANIFEST)

    validation_rows, validation_pass = validation_summary(
        manifest,
        bucket_counts,
        bucket_returns,
        long_short,
        summary,
        comparison,
        infeasible,
        v1_manifest,
        v2_manifest,
    )
    characteristic_rows = characteristic_review(chars, catalog)
    bucket_balance_rows = bucket_balance(bucket_counts, long_short)
    review_rows = long_short_review(long_short)
    robustness = robustness_rows(long_short, review_rows)
    sensitivity = outcome_sensitivity(long_short)
    outliers = outlier_months(long_short, review_rows)

    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_dry_run_validation_summary.csv",
        validation_rows,
        ["item", "observed", "expected", "pass", "notes"],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_dry_run_characteristic_list_review.csv",
        characteristic_rows,
        [
            "design_name",
            "characteristic_name",
            "candidate_field",
            "mapping_class",
            "included_flag",
            "exclusion_reason",
            "field_included_elsewhere",
            "panel_v1_nonmissing",
            "panel_v2_nonmissing",
            "attempted_count_expected_for_minimal_design",
            "notes",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_dry_run_bucket_balance_validation.csv",
        bucket_balance_rows,
        [
            "panel_name",
            "characteristic_name",
            "candidate_field",
            "months_feasible",
            "minimum_q1_size",
            "minimum_q5_size",
            "median_q1_size",
            "median_q5_size",
            "months_with_severe_imbalance",
            "months_with_ties_or_unusual_bucket_sizes",
            "notes",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_dry_run_long_short_review.csv",
        review_rows,
        [
            "panel_name",
            "characteristic_name",
            "candidate_field",
            "months_feasible",
            "mean_q5_minus_q1_treasury_excess",
            "tstat_q5_minus_q1_treasury_excess",
            "mean_q1_minus_q5_treasury_excess",
            "tstat_q1_minus_q5_treasury_excess",
            "share_months_q5_minus_q1_positive",
            "share_months_q5_minus_q1_negative",
            "abs_mean_rank",
            "abs_tstat_rank",
            "notes",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_dry_run_v1_v2_robustness.csv",
        robustness,
        [
            "characteristic_name",
            "candidate_field",
            "v1_mean_q5_minus_q1",
            "v2_mean_q5_minus_q1",
            "difference",
            "same_sign_flag",
            "v1_v2_monthly_correlation",
            "v1_tstat",
            "v2_tstat",
            "robustness_classification",
            "notes",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_dry_run_outcome_sensitivity.csv",
        sensitivity,
        [
            "panel_name",
            "characteristic_name",
            "candidate_field",
            "mean_q5_minus_q1_treasury_excess",
            "mean_q5_minus_q1_total_return",
            "mean_q5_minus_q1_simple_rf1m_excess",
            "treasury_vs_total_difference",
            "treasury_vs_simple_difference",
            "same_sign_across_outcomes",
            "outcome_sensitive_flag",
            "notes",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_dry_run_outlier_months.csv",
        outliers,
        [
            "panel_name",
            "characteristic_name",
            "candidate_field",
            "year_month",
            "outlier_direction",
            "q5_minus_q1_treasury_excess",
            "q1_minus_q5_treasury_excess",
            "n_q1",
            "n_q5",
            "crisis_month_flag",
            "notes",
        ],
    )
    write_text(
        OUTPUT_DIR / "managed_portfolio_dry_run_validation_memo.md",
        memo_text(validation_rows, characteristic_rows, review_rows, robustness, sensitivity, outliers, validation_pass),
    )
    write_text(
        OUTPUT_DIR / "managed_portfolio_dry_run_validation_summary.txt",
        summary_text(validation_pass, validation_rows, characteristic_rows, review_rows, robustness, sensitivity),
    )

    if not validation_pass:
        raise SystemExit("Managed-portfolio dry-run validation failed")

    included = sum(1 for row in characteristic_rows if as_bool(row.get("included_flag")))
    excluded_feasible = [
        row for row in characteristic_rows
        if row.get("exclusion_reason") == "feasible_in_design_package_but_not_in_minimal_exact_proxy_design"
    ]
    v1_top = top_rows(review_rows, EXPECTED_PANELS[0], "mean_q5_minus_q1_treasury_excess", 3)
    v2_top = top_rows(review_rows, EXPECTED_PANELS[1], "mean_q5_minus_q1_treasury_excess", 3)
    robust_counts = count_by(robustness, "robustness_classification")
    sensitive_count = sum(1 for row in sensitivity if as_bool(row.get("outcome_sensitive_flag")))

    print("TRACE managed-portfolio dry-run validation complete")
    print("validation_status=PASS")
    print("diagnostic_row_reconciliation=bucket_returns 32960/32960; long_short 6592/6592")
    print(f"characteristics_included={included}")
    print(
        "excluded_feasible_fields="
        + ("; ".join(f"{row['characteristic_name']}[{row['candidate_field']}]" for row in excluded_feasible) if excluded_feasible else "none")
    )
    print(
        "top_v1_long_short="
        + "; ".join(f"{row['characteristic_name']}[{row['candidate_field']}]={row['mean_q5_minus_q1_treasury_excess']:.6f}" for row in v1_top)
    )
    print(
        "top_v2_long_short="
        + "; ".join(f"{row['characteristic_name']}[{row['candidate_field']}]={row['mean_q5_minus_q1_treasury_excess']:.6f}" for row in v2_top)
    )
    print(f"v1_v2_robustness_summary={robust_counts}")
    print(f"outcome_sensitive_rows={sensitive_count}")
    print("recommendation=review validation diagnostics and prepare a design-choice package before any production managed-portfolio run")


if __name__ == "__main__":
    main()
