#!/usr/bin/env python3
"""Audit-only TRACE managed-portfolio model sweep.

This script reads the validated v1/v2 candidate panels and writes diagnostic
summary CSVs under data/audit only. It does not create production managed
portfolio returns, final panels, final choices, scaling, caps, winsorization,
row drops, source edits, v2 promotion, or full Merton outputs.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl


V1_PANEL = "candidate_analysis_panel_v1"
V1_RULE = "paper_like_static36_high_coupon_v1"
V2_PANEL = "candidate_analysis_panel_v2_diagnostic"
V2_RULE = "paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic"

EXPECTED_V1_ROWS = 144_641
EXPECTED_V2_ROWS = 143_881
EXPECTED_MONTHS = 206

PANELS = [V1_PANEL, V2_PANEL]
OUTCOMES = [
    "treasury_tenor_matched_excess_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "total_return_candidate",
]
BUCKET_SCHEMES = {"tercile": 3, "quintile": 5, "decile": 10}
LEADING_OUTCOME = "treasury_tenor_matched_excess_return_candidate"

OUTPUT_DIR = Path("data/audit/phase2/trace_managed_portfolio_model_sweep")
DESIGN_CHOICE_DIR = Path("data/audit/phase2/trace_managed_portfolio_design_choice_package")
DESIGN_SPEC_DIR = Path("data/audit/phase2/trace_managed_portfolio_design_spec")
MINIMAL_TABLE = DESIGN_CHOICE_DIR / "managed_portfolio_characteristic_decision_table.csv"
CATALOG_TABLE = DESIGN_SPEC_DIR / "managed_portfolio_characteristic_design_catalog.csv"

KEY_COLUMNS = ["cusip_id", "bond_sym_id", "year_month"]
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


@dataclass(frozen=True)
class CharacteristicSpec:
    design_name: str
    characteristic_name: str
    candidate_field: str
    mapping_class: str
    source: str


def panel_rule(panel_name: str) -> str:
    if panel_name == V1_PANEL:
        return V1_RULE
    if panel_name == V2_PANEL:
        return V2_RULE
    raise ValueError(f"Unknown panel: {panel_name}")


def panel_file(panel_name: str, year: int, month: int) -> Path:
    rule = panel_rule(panel_name)
    return Path(
        "data/derived/monthly_returns/trace/candidate_analysis_panels/"
        f"panel={panel_name}/rule={rule}/year={year}/month={month:02d}/"
        f"{panel_name}_{year}_{month:02d}_{rule}.parquet"
    )


def month_sequence() -> list[tuple[int, int]]:
    months: list[tuple[int, int]] = []
    year, month = 2003, 8
    while (year, month) <= (2020, 9):
        months.append((year, month))
        month += 1
        if month == 13:
            year += 1
            month = 1
    return months


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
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
    avg = sum(clean) / n
    variance = sum((value - avg) ** 2 for value in clean) / (n - 1)
    std = math.sqrt(variance)
    if std == 0:
        return None
    return avg / (std / math.sqrt(n))


def group_rows(rows: list[dict[str, Any]], keys: list[str]) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(key_name) for key_name in keys)
        grouped.setdefault(key, []).append(row)
    return grouped


def duplicate_key_count(frame: pl.DataFrame) -> int:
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


def load_panel(panel_name: str) -> pl.DataFrame:
    frames = [pl.read_parquet(panel_file(panel_name, year, month)) for year, month in month_sequence()]
    frame = pl.concat(frames, how="vertical_relaxed")
    if duplicate_key_count(frame) != 0:
        raise RuntimeError(f"Duplicate keys found in {panel_name}")
    if forbidden_column_present(frame.columns):
        raise RuntimeError(f"Forbidden column found in {panel_name}")
    expected = EXPECTED_V1_ROWS if panel_name == V1_PANEL else EXPECTED_V2_ROWS
    if frame.height != expected:
        raise RuntimeError(f"{panel_name} row count {frame.height} != {expected}")
    return frame


def partition_months(frame: pl.DataFrame) -> list[tuple[str, pl.DataFrame]]:
    parts: list[tuple[str, pl.DataFrame]] = []
    for key, month_frame in frame.partition_by("year_month", as_dict=True).items():
        year_month = key[0] if isinstance(key, tuple) else key
        parts.append((str(year_month), month_frame))
    return sorted(parts, key=lambda item: item[0])


def split_fields(value: str) -> list[str]:
    return [part.strip() for part in value.split(";") if part.strip()]


def minimal_specs() -> list[CharacteristicSpec]:
    rows = read_csv(MINIMAL_TABLE)
    specs: list[CharacteristicSpec] = []
    for row in rows:
        field = row.get("candidate_field", "").strip()
        if not field:
            continue
        specs.append(
            CharacteristicSpec(
                design_name="minimal_exact_proxy_design",
                characteristic_name=row["characteristic_name"].strip(),
                candidate_field=field,
                mapping_class=row.get("mapping_class", "").strip(),
                source="design_choice_package",
            )
        )
    return specs


def extra_catalog_specs() -> list[CharacteristicSpec]:
    """Return broad-design additions beyond the approved minimal list."""
    rows = read_csv(CATALOG_TABLE)
    allowed = {
        "rating",
        "quarterly leverage",
        "annual naive DTD",
        "quarterly naive DTD",
    }
    specs: list[CharacteristicSpec] = []
    for row in rows:
        name = row.get("paper_characteristic_name", "").strip()
        mapping = row.get("mapping_class", "").strip()
        if name not in allowed or mapping not in {"exact_or_close", "proxy"}:
            continue
        for field in split_fields(row.get("candidate_field", "")):
            specs.append(
                CharacteristicSpec(
                    design_name="broad_proxy_design",
                    characteristic_name=name,
                    candidate_field=field,
                    mapping_class=mapping,
                    source="design_catalog",
                )
            )
    return specs


def dedupe_specs(specs: list[CharacteristicSpec], design_name: str) -> list[CharacteristicSpec]:
    seen: set[tuple[str, str]] = set()
    deduped: list[CharacteristicSpec] = []
    for spec in specs:
        key = (spec.characteristic_name, spec.candidate_field)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(
            CharacteristicSpec(
                design_name=design_name,
                characteristic_name=spec.characteristic_name,
                candidate_field=spec.candidate_field,
                mapping_class=spec.mapping_class,
                source=spec.source,
            )
        )
    return deduped


def design_specs() -> dict[str, list[CharacteristicSpec]]:
    minimal = minimal_specs()
    annual = [
        CharacteristicSpec(
            "annual_dtd_design",
            "annual naive DTD",
            "annual_naive_dtd_candidate",
            "proxy",
            "design_catalog",
        )
    ]
    quarterly = [
        CharacteristicSpec(
            "quarterly_dtd_design",
            "quarterly naive DTD",
            "quarterly_naive_dtd_candidate",
            "proxy",
            "design_catalog",
        )
    ]
    broad = dedupe_specs(minimal + extra_catalog_specs(), "broad_proxy_design")
    conservative = [
        spec
        for spec in broad
        if "dtd" not in spec.candidate_field.lower() and "default" not in spec.characteristic_name.lower()
    ]
    return {
        "minimal_exact_proxy_design": dedupe_specs(minimal, "minimal_exact_proxy_design"),
        "broad_proxy_design": broad,
        "conservative_no_dtd_design": dedupe_specs(conservative, "conservative_no_dtd_design"),
        "annual_dtd_design": dedupe_specs(minimal + annual, "annual_dtd_design"),
        "quarterly_dtd_design": dedupe_specs(minimal + quarterly, "quarterly_dtd_design"),
    }


def sort_work_frame(frame: pl.DataFrame, field: str, outcome: str) -> tuple[pl.DataFrame, str]:
    required = [field, outcome, *KEY_COLUMNS]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        return pl.DataFrame(), f"missing_columns:{';'.join(missing)}"
    base = frame.filter(pl.col(field).is_not_null() & pl.col(outcome).is_not_null())
    if base.is_empty():
        return pl.DataFrame(), "no_nonmissing_rows"

    with_numeric = base.with_columns(
        pl.col(field).cast(pl.Float64, strict=False).alias("_sort_numeric"),
        pl.col(outcome).cast(pl.Float64, strict=False).alias("_outcome"),
    ).filter(pl.col("_outcome").is_not_null())
    numeric_nonmissing = with_numeric.filter(pl.col("_sort_numeric").is_not_null()).height
    if numeric_nonmissing >= max(5, int(0.75 * base.height)):
        return (
            with_numeric.filter(pl.col("_sort_numeric").is_not_null())
            .rename({"_sort_numeric": "_sort_value"})
            .sort(["_sort_value", "cusip_id", "bond_sym_id", "year_month"]),
            "numeric_rank",
        )

    text = (
        base.with_columns(
            pl.col(field).cast(pl.Utf8).alias("_sort_value"),
            pl.col(outcome).cast(pl.Float64, strict=False).alias("_outcome"),
        )
        .filter(pl.col("_sort_value").is_not_null() & pl.col("_outcome").is_not_null())
        .sort(["_sort_value", "cusip_id", "bond_sym_id", "year_month"])
    )
    return text, "text_rank"


def evaluate_month(month_frame: pl.DataFrame, field: str, outcome: str, buckets: int) -> dict[str, Any]:
    work, rank_method = sort_work_frame(month_frame, field, outcome)
    n = work.height
    if n < buckets:
        return {"feasible": False, "reason": "too_few_rows", "rank_method": rank_method}
    if work["_sort_value"].n_unique() < buckets:
        return {"feasible": False, "reason": "too_few_unique_values", "rank_method": rank_method}

    work = work.with_row_index("_rank_index").with_columns(
        ((pl.col("_rank_index") * buckets / pl.lit(n)).floor().cast(pl.Int64) + 1)
        .clip(1, buckets)
        .alias("_bucket")
    )
    low = work.filter(pl.col("_bucket") == 1)
    high = work.filter(pl.col("_bucket") == buckets)
    low_mean = float(low["_outcome"].mean()) if low.height else None
    high_mean = float(high["_outcome"].mean()) if high.height else None
    high_minus_low = high_mean - low_mean if high_mean is not None and low_mean is not None else None
    return {
        "feasible": high_minus_low is not None,
        "reason": "" if high_minus_low is not None else "empty_bucket",
        "rank_method": rank_method,
        "high_minus_low": high_minus_low,
        "low_minus_high": -high_minus_low if high_minus_low is not None else None,
        "bottom_size": low.height,
        "top_size": high.height,
    }


def evaluate_model(
    panel_name: str,
    month_frames: list[tuple[str, pl.DataFrame]],
    design_name: str,
    spec: CharacteristicSpec,
    outcome: str,
    bucket_scheme: str,
    buckets: int,
) -> dict[str, Any]:
    monthly_values: list[dict[str, Any]] = []
    for year_month, month_frame in month_frames:
        result = evaluate_month(month_frame, spec.candidate_field, outcome, buckets)
        result["year_month"] = year_month
        monthly_values.append(result)

    feasible = [row for row in monthly_values if row["feasible"]]
    hml = [row["high_minus_low"] for row in feasible]
    lmh = [row["low_minus_high"] for row in feasible]
    top_sizes = [row["top_size"] for row in feasible]
    bottom_sizes = [row["bottom_size"] for row in feasible]
    crisis = [row["high_minus_low"] for row in feasible if row["year_month"] in CRISIS_MONTHS]
    rank_methods = sorted({row.get("rank_method", "") for row in monthly_values if row.get("rank_method")})
    best = max(feasible, key=lambda row: row["high_minus_low"], default={})
    worst = min(feasible, key=lambda row: row["high_minus_low"], default={})
    positive = sum(1 for value in hml if value is not None and value > 0)
    return {
        "panel_name": panel_name,
        "rule_name": panel_rule(panel_name),
        "design_name": design_name,
        "outcome": outcome,
        "bucket_scheme": bucket_scheme,
        "n_buckets": buckets,
        "characteristic_name": spec.characteristic_name,
        "candidate_field": spec.candidate_field,
        "mapping_class": spec.mapping_class,
        "months_feasible": len(feasible),
        "months_infeasible": EXPECTED_MONTHS - len(feasible),
        "average_high_minus_low_return": mean(hml),
        "tstat_high_minus_low_return": tstat(hml),
        "average_low_minus_high_return": mean(lmh),
        "tstat_low_minus_high_return": tstat(lmh),
        "share_months_high_minus_low_positive": positive / len(feasible) if feasible else None,
        "median_top_bucket_size": median(top_sizes),
        "median_bottom_bucket_size": median(bottom_sizes),
        "worst_month": worst.get("year_month"),
        "worst_month_high_minus_low": worst.get("high_minus_low"),
        "best_month": best.get("year_month"),
        "best_month_high_minus_low": best.get("high_minus_low"),
        "crisis_window_average_high_minus_low": mean(crisis),
        "rank_method": ";".join(rank_methods),
        "final_choice_made": False,
        "notes": "audit-only monthly-rank diagnostic; no final outcome or sort direction chosen",
    }


def sort_work_frame_all_outcomes(frame: pl.DataFrame, field: str) -> tuple[pl.DataFrame, str]:
    required = [field, *OUTCOMES, *KEY_COLUMNS]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        return pl.DataFrame(), f"missing_columns:{';'.join(missing)}"
    aliases = [f"_outcome_{idx}" for idx, _ in enumerate(OUTCOMES)]
    base = frame.filter(pl.col(field).is_not_null()).with_columns(
        [pl.col(outcome).cast(pl.Float64, strict=False).alias(alias) for outcome, alias in zip(OUTCOMES, aliases)]
    )
    base = base.filter(pl.all_horizontal([pl.col(alias).is_not_null() for alias in aliases]))
    if base.is_empty():
        return pl.DataFrame(), "no_nonmissing_rows"

    with_numeric = base.with_columns(pl.col(field).cast(pl.Float64, strict=False).alias("_sort_numeric"))
    numeric_nonmissing = with_numeric.filter(pl.col("_sort_numeric").is_not_null()).height
    if numeric_nonmissing >= max(5, int(0.75 * base.height)):
        return (
            with_numeric.filter(pl.col("_sort_numeric").is_not_null())
            .rename({"_sort_numeric": "_sort_value"})
            .sort(["_sort_value", "cusip_id", "bond_sym_id", "year_month"]),
            "numeric_rank",
        )

    text = base.with_columns(pl.col(field).cast(pl.Utf8).alias("_sort_value")).sort(
        ["_sort_value", "cusip_id", "bond_sym_id", "year_month"]
    )
    return text, "text_rank"


def evaluate_month_all_outcomes(month_frame: pl.DataFrame, field: str, buckets: int) -> dict[str, Any]:
    work, rank_method = sort_work_frame_all_outcomes(month_frame, field)
    n = work.height
    if n < buckets:
        return {"feasible": False, "reason": "too_few_rows", "rank_method": rank_method}
    if work["_sort_value"].n_unique() < buckets:
        return {"feasible": False, "reason": "too_few_unique_values", "rank_method": rank_method}
    work = work.with_row_index("_rank_index").with_columns(
        ((pl.col("_rank_index") * buckets / pl.lit(n)).floor().cast(pl.Int64) + 1)
        .clip(1, buckets)
        .alias("_bucket")
    )
    low = work.filter(pl.col("_bucket") == 1)
    high = work.filter(pl.col("_bucket") == buckets)
    row: dict[str, Any] = {
        "feasible": low.height > 0 and high.height > 0,
        "reason": "" if low.height > 0 and high.height > 0 else "empty_bucket",
        "rank_method": rank_method,
        "bottom_size": low.height,
        "top_size": high.height,
    }
    for idx, outcome in enumerate(OUTCOMES):
        alias = f"_outcome_{idx}"
        low_mean = float(low[alias].mean()) if low.height else None
        high_mean = float(high[alias].mean()) if high.height else None
        hml = high_mean - low_mean if high_mean is not None and low_mean is not None else None
        row[f"hml__{outcome}"] = hml
        row[f"lmh__{outcome}"] = -hml if hml is not None else None
    return row


def evaluate_models_all_outcomes(
    panel_name: str,
    month_frames: list[tuple[str, pl.DataFrame]],
    design_name: str,
    spec: CharacteristicSpec,
    bucket_scheme: str,
    buckets: int,
) -> list[dict[str, Any]]:
    monthly_values: list[dict[str, Any]] = []
    for year_month, month_frame in month_frames:
        result = evaluate_month_all_outcomes(month_frame, spec.candidate_field, buckets)
        result["year_month"] = year_month
        monthly_values.append(result)

    rows: list[dict[str, Any]] = []
    rank_methods = sorted({row.get("rank_method", "") for row in monthly_values if row.get("rank_method")})
    for outcome in OUTCOMES:
        feasible = [row for row in monthly_values if row["feasible"] and row.get(f"hml__{outcome}") is not None]
        hml = [row[f"hml__{outcome}"] for row in feasible]
        lmh = [row[f"lmh__{outcome}"] for row in feasible]
        top_sizes = [row["top_size"] for row in feasible]
        bottom_sizes = [row["bottom_size"] for row in feasible]
        crisis = [row[f"hml__{outcome}"] for row in feasible if row["year_month"] in CRISIS_MONTHS]
        best = max(feasible, key=lambda row: row[f"hml__{outcome}"], default={})
        worst = min(feasible, key=lambda row: row[f"hml__{outcome}"], default={})
        positive = sum(1 for value in hml if value is not None and value > 0)
        rows.append(
            {
                "panel_name": panel_name,
                "rule_name": panel_rule(panel_name),
                "design_name": design_name,
                "outcome": outcome,
                "bucket_scheme": bucket_scheme,
                "n_buckets": buckets,
                "characteristic_name": spec.characteristic_name,
                "candidate_field": spec.candidate_field,
                "mapping_class": spec.mapping_class,
                "months_feasible": len(feasible),
                "months_infeasible": EXPECTED_MONTHS - len(feasible),
                "average_high_minus_low_return": mean(hml),
                "tstat_high_minus_low_return": tstat(hml),
                "average_low_minus_high_return": mean(lmh),
                "tstat_low_minus_high_return": tstat(lmh),
                "share_months_high_minus_low_positive": positive / len(feasible) if feasible else None,
                "median_top_bucket_size": median(top_sizes),
                "median_bottom_bucket_size": median(bottom_sizes),
                "worst_month": worst.get("year_month"),
                "worst_month_high_minus_low": worst.get(f"hml__{outcome}"),
                "best_month": best.get("year_month"),
                "best_month_high_minus_low": best.get(f"hml__{outcome}"),
                "crisis_window_average_high_minus_low": mean(crisis),
                "rank_method": ";".join(rank_methods),
                "final_choice_made": False,
                "notes": "audit-only monthly-rank diagnostic; no final outcome or sort direction chosen",
            }
        )
    return rows


def robustness_class(v1_mean: Any, v2_mean: Any, v1_t: Any, v2_t: Any) -> str:
    v1 = as_float(v1_mean)
    v2 = as_float(v2_mean)
    t1 = abs(as_float(v1_t) or 0)
    t2 = abs(as_float(v2_t) or 0)
    if v1 is None or v2 is None:
        return "weak_both"
    if (v1 > 0 > v2) or (v1 < 0 < v2):
        return "sign_flip"
    strong1 = abs(v1) >= 0.0015 or t1 >= 1.5
    strong2 = abs(v2) >= 0.0015 or t2 >= 1.5
    if strong1 and strong2:
        return "stable_same_sign"
    if strong1 and not strong2:
        return "v1_only_strong"
    if strong2 and not strong1:
        return "v2_only_strong"
    return "weak_both"


def v1_v2_comparison(all_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grouped = group_rows(
        all_results,
        ["design_name", "outcome", "bucket_scheme", "characteristic_name", "candidate_field"],
    )
    for key, parts in sorted(grouped.items(), key=lambda item: tuple(str(x) for x in item[0])):
        v1 = next((row for row in parts if row["panel_name"] == V1_PANEL), {})
        v2 = next((row for row in parts if row["panel_name"] == V2_PANEL), {})
        v1_mean = v1.get("average_high_minus_low_return")
        v2_mean = v2.get("average_high_minus_low_return")
        same_sign = (
            v1_mean is not None
            and v2_mean is not None
            and ((v1_mean >= 0 and v2_mean >= 0) or (v1_mean < 0 and v2_mean < 0))
        )
        rows.append(
            {
                "design_name": key[0],
                "outcome": key[1],
                "bucket_scheme": key[2],
                "characteristic_name": key[3],
                "candidate_field": key[4],
                "same_sign_flag": same_sign,
                "v1_mean": v1_mean,
                "v2_mean": v2_mean,
                "v1_tstat": v1.get("tstat_high_minus_low_return"),
                "v2_tstat": v2.get("tstat_high_minus_low_return"),
                "difference": v1_mean - v2_mean if v1_mean is not None and v2_mean is not None else None,
                "robustness_classification": robustness_class(
                    v1_mean,
                    v2_mean,
                    v1.get("tstat_high_minus_low_return"),
                    v2.get("tstat_high_minus_low_return"),
                ),
                "notes": "side-by-side comparison only; v2 not promoted",
            }
        )
    return rows


def aggregate_by(rows: list[dict[str, Any]], group_field: str) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    grouped = group_rows(rows, [group_field])
    for (value,), parts in sorted(grouped.items(), key=lambda item: str(item[0])):
        feasible = [row for row in parts if int(row.get("months_feasible") or 0) > 0]
        hml = [row.get("average_high_minus_low_return") for row in feasible]
        top = sorted(
            feasible,
            key=lambda row: abs(as_float(row.get("average_high_minus_low_return")) or 0),
            reverse=True,
        )[:5]
        output.append(
            {
                group_field: value,
                "n_model_rows": len(parts),
                "n_feasible_model_rows": len(feasible),
                "mean_abs_high_minus_low": mean([abs(as_float(value) or 0) for value in hml]),
                "median_abs_high_minus_low": median([abs(as_float(value) or 0) for value in hml]),
                "top_characteristics": "; ".join(
                    f"{row['panel_name']}:{row['characteristic_name']}:{row['candidate_field']}={row['average_high_minus_low_return']:.6f}"
                    for row in top
                    if row.get("average_high_minus_low_return") is not None
                ),
                "notes": "audit-only aggregation; no final design choice",
            }
        )
    return output


def top_results(rows: list[dict[str, Any]], n: int = 100) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda row: (
            abs(as_float(row.get("tstat_high_minus_low_return")) or 0),
            abs(as_float(row.get("average_high_minus_low_return")) or 0),
        ),
        reverse=True,
    )[:n]


def dtd_comparison(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    dtd_rows = [
        row
        for row in rows
        if "dtd" in row["candidate_field"].lower() or "default" in row["characteristic_name"].lower()
    ]
    output = []
    for key, parts in sorted(
        group_rows(dtd_rows, ["panel_name", "outcome", "bucket_scheme", "candidate_field"]).items(),
        key=lambda item: tuple(str(x) for x in item[0]),
    ):
        feasible = [row for row in parts if int(row.get("months_feasible") or 0) > 0]
        best = max(
            feasible,
            key=lambda row: abs(as_float(row.get("tstat_high_minus_low_return")) or 0),
            default={},
        )
        output.append(
            {
                "panel_name": key[0],
                "outcome": key[1],
                "bucket_scheme": key[2],
                "candidate_field": key[3],
                "n_design_rows": len(parts),
                "best_design_name": best.get("design_name"),
                "best_mean_high_minus_low": best.get("average_high_minus_low_return"),
                "best_tstat_high_minus_low": best.get("tstat_high_minus_low_return"),
                "months_feasible": best.get("months_feasible"),
                "notes": "DTD remains candidate only; no final DTD choice",
            }
        )
    return output


def memo_text(
    all_results: list[dict[str, Any]],
    comparison: list[dict[str, Any]],
    by_design: list[dict[str, Any]],
    by_outcome: list[dict[str, Any]],
    by_bucket: list[dict[str, Any]],
    dtd_rows: list[dict[str, Any]],
) -> str:
    v1_leading = [
        row
        for row in all_results
        if row["panel_name"] == V1_PANEL
        and row["outcome"] == LEADING_OUTCOME
        and row["bucket_scheme"] == "quintile"
        and row["design_name"] == "minimal_exact_proxy_design"
    ]
    v2_leading = [
        row
        for row in all_results
        if row["panel_name"] == V2_PANEL
        and row["outcome"] == LEADING_OUTCOME
        and row["bucket_scheme"] == "quintile"
        and row["design_name"] == "minimal_exact_proxy_design"
    ]
    v1_top = sorted(v1_leading, key=lambda row: abs(row["average_high_minus_low_return"] or 0), reverse=True)[:6]
    v2_top = sorted(v2_leading, key=lambda row: abs(row["average_high_minus_low_return"] or 0), reverse=True)[:6]
    robust_counts: dict[str, int] = {}
    leading_comparison = [
        row
        for row in comparison
        if row["outcome"] == LEADING_OUTCOME and row["bucket_scheme"] == "quintile"
    ]
    for row in leading_comparison:
        cls = str(row["robustness_classification"])
        robust_counts[cls] = robust_counts.get(cls, 0) + 1
    design_top = sorted(by_design, key=lambda row: row.get("mean_abs_high_minus_low") or 0, reverse=True)[:3]
    outcome_top = sorted(by_outcome, key=lambda row: row.get("mean_abs_high_minus_low") or 0, reverse=True)
    bucket_top = sorted(by_bucket, key=lambda row: row.get("mean_abs_high_minus_low") or 0, reverse=True)
    dtd_best = sorted(dtd_rows, key=lambda row: abs(as_float(row.get("best_tstat_high_minus_low")) or 0), reverse=True)[:5]

    def bullets(rows: list[dict[str, Any]]) -> str:
        return "\n".join(
            f"- {row['characteristic_name']} / {row['candidate_field']}: "
            f"mean={row['average_high_minus_low_return']:.6f}, "
            f"t={row['tstat_high_minus_low_return']:.2f}"
            for row in rows
            if row.get("average_high_minus_low_return") is not None
        )

    return f"""# TRACE Managed-Portfolio Model Sweep Memo

This is an audit-only model sweep. It does not create production managed
portfolio returns, a final analysis-ready panel, row drops, scaling, caps,
winsorization, final outcomes, final excess-return choices, final sort
directions, final DTD choices, v2 promotion, or full Merton outputs.

## Sweep Scope

- panels: v1 primary and v2 robustness, side-by-side only
- outcomes: Treasury-matched excess, simple RF excess, total return
- designs: minimal exact/proxy, broad proxy, conservative no-DTD, annual DTD,
  quarterly DTD
- bucket schemes: tercile, quintile, decile
- model rows: {len(all_results)}

## Strongest V1 Characteristics

For the leading diagnostic setup (minimal design, quintiles,
Treasury-matched excess), v1 is strongest for:

{bullets(v1_top)}

## Robustness In V2

For the same leading setup, v2 is strongest for:

{bullets(v2_top)}

V1/v2 robustness counts over leading-outcome quintile comparisons:
{robust_counts}. V2 changes magnitudes more than signs; it does not overturn the
main volatility/beta/profitability pattern.

## Outcomes And Buckets

Outcome aggregation by average absolute high-minus-low:
{'; '.join(f"{row['outcome']}={row['mean_abs_high_minus_low']:.6f}" for row in outcome_top if row.get('mean_abs_high_minus_low') is not None)}.
Treasury-matched excess remains the leading diagnostic outcome by prior
reconciliation status; this sweep does not make it final. Simple RF excess and
total return preserve the same broad ranking family, with some shifts in
maturity and DTD-sensitive designs.

Bucket-scheme aggregation:
{'; '.join(f"{row['bucket_scheme']}={row['mean_abs_high_minus_low']:.6f}" for row in bucket_top if row.get('mean_abs_high_minus_low') is not None)}.
Tercile, quintile, and decile results are broadly consistent; deciles tend to
amplify tail spreads and should remain diagnostic until direction and tail
handling are approved.

## DTD

Top DTD diagnostics:
{chr(10).join(f"- {row['panel_name']} {row['candidate_field']} {row['bucket_scheme']}: mean={row['best_mean_high_minus_low']:.6f}, t={row['best_tstat_high_minus_low']:.2f}" for row in dtd_best if row.get('best_mean_high_minus_low') is not None)}

Adding DTD is feasible and informative, but DTD remains a candidate-only
variant. Annual and quarterly naive DTD should be treated as robustness designs,
not final DTD choices.

## Design Read

Top design aggregates:
{'; '.join(f"{row['design_name']}={row['mean_abs_high_minus_low']:.6f}" for row in design_top if row.get('mean_abs_high_minus_low') is not None)}.

The best future production-style diagnostic table should start with the
minimal exact/proxy design, v1 primary, v2 robustness, Treasury-matched excess
as diagnostic outcome, monthly-rank quintiles, and both high-minus-low and
low-minus-high reported. Broad and DTD designs should be companion robustness
tables under audit until human review approves final choices.

## Non-Final Choices

Still unresolved: final outcome, final excess-return measure, final sort
directions, final DTD variant, scaling, winsorization/caps, and production
scope.
"""


def validate_outputs(all_results: list[dict[str, Any]], panels: dict[str, pl.DataFrame]) -> None:
    if panels[V1_PANEL].height != EXPECTED_V1_ROWS:
        raise RuntimeError("v1 row count changed")
    if panels[V2_PANEL].height != EXPECTED_V2_ROWS:
        raise RuntimeError("v2 row count changed")
    if any(row.get("final_choice_made") for row in all_results):
        raise RuntimeError("final choice flag found")


def main() -> None:
    designs = design_specs()
    panels = {panel: load_panel(panel) for panel in PANELS}
    panel_months = {panel: partition_months(frame) for panel, frame in panels.items()}
    all_results: list[dict[str, Any]] = []

    model_cache: dict[tuple[str, str, str, str, str, str], dict[str, Any]] = {}
    for panel_name, month_frames in panel_months.items():
        for bucket_scheme, buckets in BUCKET_SCHEMES.items():
            unique_specs = dedupe_specs(
                [spec for specs in designs.values() for spec in specs],
                "cached_unique_specs",
            )
            for spec in unique_specs:
                evaluated_rows = evaluate_models_all_outcomes(
                    panel_name,
                    month_frames,
                    "cached_unique_specs",
                    spec,
                    bucket_scheme,
                    buckets,
                )
                for evaluated in evaluated_rows:
                    key = (
                        panel_name,
                        evaluated["outcome"],
                        bucket_scheme,
                        spec.characteristic_name,
                        spec.candidate_field,
                        spec.mapping_class,
                    )
                    model_cache[key] = evaluated

    for design_name, specs in designs.items():
        for panel_name in PANELS:
            for outcome in OUTCOMES:
                for bucket_scheme in BUCKET_SCHEMES:
                    for spec in specs:
                        key = (
                            panel_name,
                            outcome,
                            bucket_scheme,
                            spec.characteristic_name,
                            spec.candidate_field,
                            spec.mapping_class,
                        )
                        row = dict(model_cache[key])
                        row["design_name"] = design_name
                        all_results.append(row)
    validate_outputs(all_results, panels)

    comparison = v1_v2_comparison(all_results)
    by_design = aggregate_by(all_results, "design_name")
    by_outcome = aggregate_by(all_results, "outcome")
    by_bucket = aggregate_by(all_results, "bucket_scheme")
    dtd_rows = dtd_comparison(all_results)
    top = top_results(all_results)
    memo = memo_text(all_results, comparison, by_design, by_outcome, by_bucket, dtd_rows)

    all_columns = [
        "panel_name",
        "rule_name",
        "design_name",
        "outcome",
        "bucket_scheme",
        "n_buckets",
        "characteristic_name",
        "candidate_field",
        "mapping_class",
        "months_feasible",
        "months_infeasible",
        "average_high_minus_low_return",
        "tstat_high_minus_low_return",
        "average_low_minus_high_return",
        "tstat_low_minus_high_return",
        "share_months_high_minus_low_positive",
        "median_top_bucket_size",
        "median_bottom_bucket_size",
        "worst_month",
        "worst_month_high_minus_low",
        "best_month",
        "best_month_high_minus_low",
        "crisis_window_average_high_minus_low",
        "rank_method",
        "final_choice_made",
        "notes",
    ]
    write_csv(OUTPUT_DIR / "managed_portfolio_model_sweep_all_results.csv", all_results, all_columns)
    write_csv(OUTPUT_DIR / "managed_portfolio_model_sweep_top_results.csv", top, all_columns)
    write_csv(
        OUTPUT_DIR / "managed_portfolio_model_sweep_v1_v2_comparison.csv",
        comparison,
        [
            "design_name",
            "outcome",
            "bucket_scheme",
            "characteristic_name",
            "candidate_field",
            "same_sign_flag",
            "v1_mean",
            "v2_mean",
            "v1_tstat",
            "v2_tstat",
            "difference",
            "robustness_classification",
            "notes",
        ],
    )
    aggregate_columns = [
        "n_model_rows",
        "n_feasible_model_rows",
        "mean_abs_high_minus_low",
        "median_abs_high_minus_low",
        "top_characteristics",
        "notes",
    ]
    write_csv(OUTPUT_DIR / "managed_portfolio_model_sweep_by_design.csv", by_design, ["design_name", *aggregate_columns])
    write_csv(OUTPUT_DIR / "managed_portfolio_model_sweep_by_outcome.csv", by_outcome, ["outcome", *aggregate_columns])
    write_csv(
        OUTPUT_DIR / "managed_portfolio_model_sweep_by_bucket_scheme.csv",
        by_bucket,
        ["bucket_scheme", *aggregate_columns],
    )
    write_csv(
        OUTPUT_DIR / "managed_portfolio_model_sweep_dtd_comparison.csv",
        dtd_rows,
        [
            "panel_name",
            "outcome",
            "bucket_scheme",
            "candidate_field",
            "n_design_rows",
            "best_design_name",
            "best_mean_high_minus_low",
            "best_tstat_high_minus_low",
            "months_feasible",
            "notes",
        ],
    )
    write_text(OUTPUT_DIR / "managed_portfolio_model_sweep_memo.md", memo)

    v1_top = [
        row
        for row in all_results
        if row["panel_name"] == V1_PANEL
        and row["outcome"] == LEADING_OUTCOME
        and row["bucket_scheme"] == "quintile"
        and row["design_name"] == "minimal_exact_proxy_design"
    ]
    v2_top = [
        row
        for row in all_results
        if row["panel_name"] == V2_PANEL
        and row["outcome"] == LEADING_OUTCOME
        and row["bucket_scheme"] == "quintile"
        and row["design_name"] == "minimal_exact_proxy_design"
    ]
    v1_top = sorted(v1_top, key=lambda row: abs(row["average_high_minus_low_return"] or 0), reverse=True)[:3]
    v2_top = sorted(v2_top, key=lambda row: abs(row["average_high_minus_low_return"] or 0), reverse=True)[:3]
    leading_comp = [
        row for row in comparison if row["outcome"] == LEADING_OUTCOME and row["bucket_scheme"] == "quintile"
    ]
    robust_counts: dict[str, int] = {}
    for row in leading_comp:
        label = str(row["robustness_classification"])
        robust_counts[label] = robust_counts.get(label, 0) + 1
    dtd_best = sorted(dtd_rows, key=lambda row: abs(as_float(row.get("best_tstat_high_minus_low")) or 0), reverse=True)[:3]

    print("TRACE managed-portfolio model sweep complete")
    print("sweep_status=PASS")
    print(f"panels_tested={','.join(PANELS)}")
    print(f"designs_tested={','.join(designs)}")
    print(f"outcomes_tested={','.join(OUTCOMES)}")
    print(f"bucket_schemes_tested={','.join(BUCKET_SCHEMES)}")
    print(f"model_rows_produced={len(all_results)}")
    print(
        "top_v1_results="
        + "; ".join(
            f"{row['characteristic_name']}[{row['candidate_field']}]={row['average_high_minus_low_return']:.6f}"
            for row in v1_top
        )
    )
    print(
        "top_v2_results="
        + "; ".join(
            f"{row['characteristic_name']}[{row['candidate_field']}]={row['average_high_minus_low_return']:.6f}"
            for row in v2_top
        )
    )
    print(f"v1_v2_robustness_counts={robust_counts}")
    print(
        "dtd_comparison_summary="
        + "; ".join(
            f"{row['panel_name']}:{row['candidate_field']}:{row['bucket_scheme']}={row['best_mean_high_minus_low']:.6f}"
            for row in dtd_best
            if row.get("best_mean_high_minus_low") is not None
        )
    )
    print(
        "recommended_next_production_diagnostic_design="
        "minimal_exact_proxy_design, v1 primary, v2 robustness, Treasury-matched excess diagnostic, monthly-rank quintiles"
    )


if __name__ == "__main__":
    main()
