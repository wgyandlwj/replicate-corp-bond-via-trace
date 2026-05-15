#!/usr/bin/env python3
"""Create a read-only managed-portfolio design specification package.

This script documents possible managed-portfolio diagnostic designs for the
validated TRACE candidate panels. It does not construct portfolio returns,
create a final panel, scale variables, apply caps or winsorization, choose a
final return/excess/DTD measure, apply filters, or modify source/panel files.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import polars as pl


V1_PANEL = "candidate_analysis_panel_v1"
V1_RULE = "paper_like_static36_high_coupon_v1"
V2_PANEL = "candidate_analysis_panel_v2_diagnostic"
V2_RULE = "paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic"
LEADING_EXCESS = "treasury_tenor_matched_excess_return_candidate"

EXPECTED_V1_ROWS = 144_641
EXPECTED_V2_ROWS = 143_881
EXPECTED_MONTHS = 206

PREFLIGHT_DIR = Path("data/audit/phase2/trace_managed_portfolio_preflight")
ADJUDICATION_DIR = Path("data/audit/phase2/trace_paper_manual_adjudication")
DECISION_DIR = Path("data/audit/phase2/trace_reconciliation_decision_package")
OUTPUT_DIR = Path("data/audit/phase2/trace_managed_portfolio_design_spec")

V1_MANIFEST = Path(
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    f"panel={V1_PANEL}/rule={V1_RULE}/_candidate_analysis_panel_manifest.csv"
)
V2_MANIFEST = Path(
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    f"panel={V2_PANEL}/rule={V2_RULE}/_candidate_analysis_panel_manifest.csv"
)

KEY_COLUMNS = ["cusip_id", "bond_sym_id", "year_month"]
OUTCOME_FIELDS = [
    "total_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
    "y_total_return_candidate",
    "y_simple_rf1m_excess_candidate",
    "y_treasury_excess_candidate",
]
FORBIDDEN_MARKERS = ["scaled_return", "final_return", "winsor", "capped", "merton", "final_panel"]

ADDITIONAL_CHARACTERISTICS = [
    {
        "paper_characteristic": "maturity / remaining maturity",
        "candidate_field": "remaining_maturity_years",
        "mapping": "exact_or_close",
        "notes": "Candidate bond maturity field available in the panel.",
        "action_needed_before_managed_portfolios": "confirm sort direction and whether paper duration should be separately built",
    },
    {
        "paper_characteristic": "market beta",
        "candidate_field": "market_beta_252d_candidate",
        "mapping": "proxy",
        "notes": "Candidate equity-market beta field available for diagnostics.",
        "action_needed_before_managed_portfolios": "confirm whether this proxy matches the paper characteristic design",
    },
    {
        "paper_characteristic": "twofactor VIX beta",
        "candidate_field": "twofactor_vix_beta_252d_candidate",
        "mapping": "proxy",
        "notes": "Alternative VIX beta candidate retained as diagnostic.",
        "action_needed_before_managed_portfolios": "decide whether one-factor or two-factor VIX beta is used",
    },
    {
        "paper_characteristic": "idiosyncratic volatility",
        "candidate_field": "idiosyncratic_volatility_252d_candidate",
        "mapping": "proxy",
        "notes": "Candidate residual volatility field available for diagnostics.",
        "action_needed_before_managed_portfolios": "confirm exact paper variable definition",
    },
    {
        "paper_characteristic": "daily equity volatility",
        "candidate_field": "daily_equity_volatility_252d_candidate",
        "mapping": "exact_or_close",
        "notes": "Daily equity volatility candidate available.",
        "action_needed_before_managed_portfolios": "confirm transformation and sort direction",
    },
    {
        "paper_characteristic": "daily equity momentum",
        "candidate_field": "daily_equity_momentum_12_2_candidate",
        "mapping": "proxy",
        "notes": "Candidate equity momentum field available.",
        "action_needed_before_managed_portfolios": "confirm paper momentum horizon and direction",
    },
    {
        "paper_characteristic": "market equity",
        "candidate_field": "daily_market_equity_asof_candidate",
        "mapping": "exact_or_close",
        "notes": "Candidate market equity field available.",
        "action_needed_before_managed_portfolios": "confirm log/level/rank treatment",
    },
    {
        "paper_characteristic": "quarterly leverage",
        "candidate_field": "quarterly_leverage_candidate",
        "mapping": "proxy",
        "notes": "Quarterly accounting leverage candidate available.",
        "action_needed_before_managed_portfolios": "decide annual versus quarterly accounting variant",
    },
    {
        "paper_characteristic": "quarterly profitability",
        "candidate_field": "quarterly_profitability_candidate",
        "mapping": "proxy",
        "notes": "Quarterly profitability candidate available.",
        "action_needed_before_managed_portfolios": "decide annual versus quarterly accounting variant",
    },
    {
        "paper_characteristic": "annual naive DTD",
        "candidate_field": "annual_naive_dtd_candidate",
        "mapping": "proxy",
        "notes": "Annual naive distance-to-default candidate; not final.",
        "action_needed_before_managed_portfolios": "decide DTD variant or exclude DTD in first dry run",
    },
    {
        "paper_characteristic": "quarterly naive DTD",
        "candidate_field": "quarterly_naive_dtd_candidate",
        "mapping": "proxy",
        "notes": "Quarterly naive distance-to-default candidate; not final.",
        "action_needed_before_managed_portfolios": "decide DTD variant or exclude DTD in first dry run",
    },
]

DESIGN_HINTS = {
    "rating": ("ambiguous", "ambiguous", "raw ordered categories; monthly ranks if ordinal mapping is approved", "ambiguous", "no"),
    "coupon": ("ambiguous", "ambiguous", "raw; rank", "no", "yes"),
    "maturity / remaining maturity": ("ambiguous", "economic-inference", "raw; rank", "no", "yes"),
    "equity market cap": ("ambiguous", "economic-inference", "log; rank", "yes", "yes"),
    "market equity": ("ambiguous", "economic-inference", "log; rank", "yes", "yes"),
    "equity volatility": ("high-minus-low", "economic-inference", "raw; rank", "no", "yes"),
    "daily equity volatility": ("high-minus-low", "economic-inference", "raw; rank", "no", "yes"),
    "book-to-price": ("high-minus-low", "economic-inference", "raw; rank", "no", "yes"),
    "debt-to-EBITDA": ("high-minus-low", "economic-inference", "raw; rank", "no", "yes"),
    "book leverage": ("high-minus-low", "economic-inference", "raw; rank", "no", "yes"),
    "market leverage": ("high-minus-low", "economic-inference", "raw; rank", "no", "yes"),
    "quarterly leverage": ("high-minus-low", "economic-inference", "raw; rank", "no", "yes"),
    "profitability": ("low-minus-high", "economic-inference", "raw; rank", "no", "yes"),
    "quarterly profitability": ("low-minus-high", "economic-inference", "raw; rank", "no", "yes"),
    "distance-to-default": ("low-minus-high", "economic-inference", "raw; rank", "no", "yes"),
    "annual naive DTD": ("low-minus-high", "economic-inference", "raw; rank", "no", "yes"),
    "quarterly naive DTD": ("low-minus-high", "economic-inference", "raw; rank", "no", "yes"),
    "VIX beta": ("high-minus-low", "economic-inference", "raw; rank", "no", "yes"),
    "twofactor VIX beta": ("high-minus-low", "economic-inference", "raw; rank", "no", "yes"),
    "market beta": ("high-minus-low", "economic-inference", "raw; rank", "no", "yes"),
    "idiosyncratic volatility": ("high-minus-low", "economic-inference", "raw; rank", "no", "yes"),
    "daily equity momentum": ("high-minus-low", "economic-inference", "raw; rank", "no", "yes"),
    "momentum variables": ("high-minus-low", "economic-inference", "raw; rank", "no", "yes"),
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


def parse_fields(field_text: Any) -> list[str]:
    if field_text is None:
        return []
    text = str(field_text).strip()
    if not text or text.lower() in {"none", "null", "nan"}:
        return []
    return [field.strip() for field in text.split(";") if field.strip()]


def read_panel(manifest: pl.DataFrame) -> pl.DataFrame:
    frames = []
    for row in manifest.sort(["year", "month"]).to_dicts():
        path = Path(row["output_path"])
        if not path.exists():
            raise FileNotFoundError(path)
        frames.append(pl.read_parquet(path))
    if not frames:
        return pl.DataFrame()
    frame = pl.concat(frames, how="diagonal_relaxed")
    return frame.with_columns(pl.col("year_month").cast(pl.Utf8))


def duplicate_keys(frame: pl.DataFrame) -> int:
    if frame.is_empty():
        return 0
    duplicates = frame.group_by(KEY_COLUMNS).len().filter(pl.col("len") > 1)
    return int(duplicates.select((pl.col("len") - 1).sum()).item() or 0)


def unique_pair_count(frame: pl.DataFrame) -> int:
    if frame.is_empty():
        return 0
    return frame.select(["cusip_id", "bond_sym_id"]).unique().height


def forbidden_columns(columns: list[str]) -> dict[str, bool]:
    lowered = [column.lower() for column in columns]
    return {
        "scaled_return_column_present": any(column == "scaled_return" for column in lowered),
        "final_return_column_present": any(column == "final_return" for column in lowered),
        "cap_or_winsor_column_present": any("winsor" in column or "capped" in column or column.startswith("cap_") for column in lowered),
        "full_merton_column_present": any("merton" in column for column in lowered),
        "final_panel_marker_present": any("analysis_ready" in column or "final_panel" in column for column in lowered),
    }


def numeric_series(frame: pl.DataFrame, field: str) -> pl.Series:
    if field not in frame.columns:
        return pl.Series(field, [], dtype=pl.Float64)
    return frame.select(pl.col(field).cast(pl.Float64, strict=False).alias(field))[field]


def numeric_stats(frame: pl.DataFrame, field: str) -> dict[str, Any]:
    series = numeric_series(frame, field)
    clean = series.drop_nulls()
    n = clean.len()
    missing = frame.height - n if field in frame.columns else frame.height
    return {
        "n": n,
        "missing": missing,
        "mean": float(clean.mean()) if n else None,
        "median": float(clean.median()) if n else None,
        "std": float(clean.std()) if n > 1 and clean.std() is not None else None,
        "p01": float(series.quantile(0.01, "nearest")) if n else None,
        "p05": float(series.quantile(0.05, "nearest")) if n else None,
        "p10": float(series.quantile(0.10, "nearest")) if n else None,
        "p90": float(series.quantile(0.90, "nearest")) if n else None,
        "p95": float(series.quantile(0.95, "nearest")) if n else None,
        "p99": float(series.quantile(0.99, "nearest")) if n else None,
        "min": float(clean.min()) if n else None,
        "max": float(clean.max()) if n else None,
    }


def field_nonmissing_count(frame: pl.DataFrame, fields: list[str]) -> int:
    present = [field for field in fields if field in frame.columns]
    if not present:
        return 0
    mask = frame.select(pl.any_horizontal([pl.col(field).is_not_null() for field in present]).alias("m"))["m"]
    return int(mask.sum())


def field_month_counts(frame: pl.DataFrame, field: str) -> list[dict[str, Any]]:
    if field not in frame.columns:
        return []
    rows: list[dict[str, Any]] = []
    for key, month_frame in frame.partition_by("year_month", as_dict=True).items():
        year_month = key[0] if isinstance(key, tuple) else key
        nonmissing = month_frame.filter(pl.col(field).is_not_null())
        rows.append(
            {
                "year_month": year_month,
                "month_rows": month_frame.height,
                "nonmissing_count": nonmissing.height,
                "missing_count": month_frame.height - nonmissing.height,
                "unique_values": nonmissing[field].n_unique() if nonmissing.height else 0,
                "has_ties": nonmissing[field].n_unique() < nonmissing.height if nonmissing.height else False,
            }
        )
    return sorted(rows, key=lambda row: row["year_month"])


def bucket_sizes(n: int, buckets: int) -> list[int]:
    if n < buckets:
        return []
    base = n // buckets
    remainder = n % buckets
    return [base + (1 if idx < remainder else 0) for idx in range(buckets)]


def bucket_feasibility_for_field(
    panel_name: str,
    frame: pl.DataFrame,
    paper_characteristic: str,
    mapping: str,
    field: str,
) -> list[dict[str, Any]]:
    month_rows = field_month_counts(frame, field)
    rows: list[dict[str, Any]] = []
    for buckets, label in [(3, "tercile"), (5, "quintile"), (10, "decile")]:
        valid_months = []
        min_bucket_sizes = []
        median_bucket_sizes = []
        p10_bucket_sizes = []
        assigned = 0
        unassigned = 0
        ties_or_few = 0
        for month in month_rows:
            feasible = month["nonmissing_count"] >= buckets and month["unique_values"] >= buckets
            if not feasible:
                ties_or_few += 1
                unassigned += month["month_rows"]
                continue
            sizes = bucket_sizes(month["nonmissing_count"], buckets)
            valid_months.append(month)
            min_bucket_sizes.append(min(sizes))
            median_bucket_sizes.append(sorted(sizes)[len(sizes) // 2])
            p10_bucket_sizes.append(sorted(sizes)[max(0, int(math.floor(0.1 * (len(sizes) - 1))))])
            assigned += month["nonmissing_count"]
            unassigned += month["missing_count"]
            if month["has_ties"]:
                ties_or_few += 1
        nonmissing_counts = [month["nonmissing_count"] for month in month_rows]
        rows.append(
            {
                "panel": panel_name,
                "paper_characteristic": paper_characteristic,
                "candidate_field": field,
                "mapping_class": mapping,
                "bucket_scheme": label,
                "months_with_valid_bucket_assignment": len(valid_months),
                "minimum_nonmissing_observations_per_month": min(nonmissing_counts) if nonmissing_counts else 0,
                "median_nonmissing_observations_per_month": median(nonmissing_counts),
                "minimum_bucket_size": min(min_bucket_sizes) if min_bucket_sizes else 0,
                "median_bucket_size": median(median_bucket_sizes),
                "p10_bucket_size": percentile(p10_bucket_sizes, 0.10),
                "months_with_ties_or_too_few_unique_values": ties_or_few,
                "rows_assigned_to_buckets": assigned,
                "rows_unassigned_due_to_missing_characteristic": unassigned,
                "portfolio_returns_constructed": False,
            }
        )
    return rows


def percentile(values: list[float], q: float) -> Any:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(round(q * (len(ordered) - 1)))))
    return float(ordered[index])


def median(values: list[float]) -> Any:
    if not values:
        return None
    ordered = sorted(values)
    return float(ordered[len(ordered) // 2])


def load_characteristic_base() -> list[dict[str, Any]]:
    adjudication = read_csv(ADJUDICATION_DIR / "trace_characteristic_adjudication.csv")
    rows = [dict(row) for row in adjudication.to_dicts()]
    existing_fields = {str(row.get("candidate_field", "")) for row in rows}
    for row in ADDITIONAL_CHARACTERISTICS:
        if row["candidate_field"] not in existing_fields:
            rows.append(row.copy())
    return rows


def direction_hint(characteristic: str) -> tuple[str, str, str, str, str]:
    return DESIGN_HINTS.get(
        characteristic,
        ("ambiguous", "ambiguous", "raw; monthly rank", "ambiguous", "yes"),
    )


def table_lookup(table: pl.DataFrame, metric: str, column: str) -> Any:
    if table.is_empty() or "metric" not in table.columns or column not in table.columns:
        return None
    row = table.filter(pl.col("metric") == metric)
    return row[column][0] if not row.is_empty() else None


def outcome_design_rows(panels: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    comparison = read_csv(DECISION_DIR / "trace_table1_paper_v1_v2_comparison.csv")
    score_by_panel = {
        "v1": table_lookup(comparison, "combined Table I score", "v1"),
        "v2": table_lookup(comparison, "combined Table I score", "v2"),
    }
    rows: list[dict[str, Any]] = []
    for panel_name, frame in panels.items():
        for field in OUTCOME_FIELDS:
            if field not in frame.columns:
                continue
            stats = numeric_stats(frame, field)
            if field == LEADING_EXCESS:
                status = "leading diagnostic"
            elif field.startswith("y_"):
                status = "convenience alias; not final"
            else:
                status = "robustness"
            rows.append(
                {
                    "panel": panel_name,
                    "outcome_field": field,
                    "nonmissing_count": stats["n"],
                    "missing_count": stats["missing"],
                    "mean": stats["mean"],
                    "median": stats["median"],
                    "std": stats["std"],
                    "p10": stats["p10"],
                    "p90": stats["p90"],
                    "table1_alignment_status": f"panel Table I score recap = {score_by_panel.get(panel_name)}",
                    "recommendation_status": status,
                    "final_choice_made": False,
                }
            )
    return rows


def characteristic_catalog_rows(
    characteristics: list[dict[str, Any]],
    panels: dict[str, pl.DataFrame],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in characteristics:
        fields = parse_fields(item.get("candidate_field"))
        direction, direction_source, transform, scaling_needed, winsor_needed = direction_hint(str(item["paper_characteristic"]))
        v1_count = field_nonmissing_count(panels["v1"], fields)
        v2_count = field_nonmissing_count(panels["v2"], fields)
        sort_by_field_v1 = []
        for field in fields:
            if field in panels["v1"].columns:
                counts = field_month_counts(panels["v1"], field)
                sort_by_field_v1.append(
                    {
                        "field": field,
                        "min_nonmissing": min([row["nonmissing_count"] for row in counts]) if counts else 0,
                        "tercile": all(row["nonmissing_count"] >= 3 and row["unique_values"] >= 3 for row in counts),
                        "quintile": all(row["nonmissing_count"] >= 5 and row["unique_values"] >= 5 for row in counts),
                        "decile": all(row["nonmissing_count"] >= 10 and row["unique_values"] >= 10 for row in counts),
                    }
                )
        rows.append(
            {
                "paper_characteristic_name": item["paper_characteristic"],
                "candidate_field": "; ".join(fields),
                "mapping_class": item["mapping"],
                "v1_nonmissing_count": v1_count,
                "v1_nonmissing_share": v1_count / panels["v1"].height if panels["v1"].height else None,
                "v2_nonmissing_count": v2_count,
                "v2_nonmissing_share": v2_count / panels["v2"].height if panels["v2"].height else None,
                "monthly_minimum_nonmissing_count_v1": max([row["min_nonmissing"] for row in sort_by_field_v1], default=0),
                "feasible_for_tercile": any(row["tercile"] for row in sort_by_field_v1),
                "feasible_for_quintile": any(row["quintile"] for row in sort_by_field_v1),
                "feasible_for_decile": any(row["decile"] for row in sort_by_field_v1),
                "candidate_sort_direction_if_obvious": direction,
                "direction_source": direction_source,
                "transformation_candidates": transform,
                "transformation_required_before_returns": scaling_needed,
                "winsorization_cap_decision_needed": winsor_needed,
                "notes": item.get("notes", ""),
            }
        )
    return rows


def sort_bucket_rows(catalog: list[dict[str, Any]], panels: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in catalog:
        if item["mapping_class"] in {"missing", "not_constructed", "ambiguous"}:
            continue
        for field in parse_fields(item["candidate_field"]):
            for panel_name, frame in panels.items():
                if field in frame.columns:
                    rows.extend(
                        bucket_feasibility_for_field(
                            panel_name,
                            frame,
                            item["paper_characteristic_name"],
                            item["mapping_class"],
                            field,
                        )
                    )
    return rows


def transformation_rows(catalog: list[dict[str, Any]], panels: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in catalog:
        fields = parse_fields(item["candidate_field"])
        for field in fields:
            for panel_name, frame in panels.items():
                if field not in frame.columns:
                    continue
                series = numeric_series(frame, field)
                clean = series.drop_nulls()
                numeric = clean.len() > 0
                stats = numeric_stats(frame, field) if numeric else {}
                month_counts = field_month_counts(frame, field)
                if numeric:
                    p01 = stats["p01"]
                    p99 = stats["p99"]
                    p005 = float(series.quantile(0.005, "nearest")) if clean.len() else None
                    p995 = float(series.quantile(0.995, "nearest")) if clean.len() else None
                    affected_1_99 = int(((series < p01) | (series > p99)).sum()) if p01 is not None and p99 is not None else 0
                    affected_05_995 = int(((series < p005) | (series > p995)).sum()) if p005 is not None and p995 is not None else 0
                    positive = int((series > 0).sum())
                    zero_negative = int((series <= 0).sum())
                    finite_std_months = 0
                    for month in frame.partition_by("year_month"):
                        month_series = numeric_series(month, field).drop_nulls()
                        if month_series.len() > 1 and month_series.std() not in (None, 0):
                            finite_std_months += 1
                else:
                    p005 = p995 = None
                    affected_1_99 = affected_05_995 = 0
                    positive = zero_negative = 0
                    finite_std_months = 0
                rows.append(
                    {
                        "panel": panel_name,
                        "paper_characteristic_name": item["paper_characteristic_name"],
                        "candidate_field": field,
                        "mapping_class": item["mapping_class"],
                        "n": stats.get("n", 0),
                        "missing": frame.height - clean.len() if numeric else frame.height,
                        "min": stats.get("min"),
                        "p01": stats.get("p01"),
                        "p05": stats.get("p05"),
                        "median": stats.get("median"),
                        "mean": stats.get("mean"),
                        "p95": stats.get("p95"),
                        "p99": stats.get("p99"),
                        "max": stats.get("max"),
                        "std": stats.get("std"),
                        "log_positive_count": positive,
                        "log_zero_or_negative_count": zero_negative,
                        "rank_months_with_ties": sum(1 for row in month_counts if row["has_ties"]),
                        "rank_min_unique_values_by_month": min([row["unique_values"] for row in month_counts], default=0),
                        "zscore_months_with_finite_std": finite_std_months,
                        "hypothetical_1_99_winsor_affected_count": affected_1_99,
                        "hypothetical_0_5_99_5_winsor_affected_count": affected_05_995,
                        "beyond_common_economic_threshold_count": threshold_count(field, series) if numeric else 0,
                        "production_data_transformed": False,
                        "production_data_winsorized": False,
                    }
                )
    return rows


def threshold_count(field: str, series: pl.Series) -> int:
    name = field.lower()
    if "return" in name:
        return int((series.abs() > 1.0).sum())
    if "leverage" in name or "debt" in name:
        return int((series.abs() > 10.0).sum())
    if "beta" in name:
        return int((series.abs() > 10.0).sum())
    if "vol" in name:
        return int((series < 0).sum())
    return 0


def design_set_rows(catalog: list[dict[str, Any]], panels: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    available = [
        row for row in catalog
        if row["mapping_class"] in {"exact_or_close", "proxy"} and row["v1_nonmissing_count"] > 0
    ]
    exact_proxy_strong = [
        row for row in available
        if row["feasible_for_quintile"]
        and (
            row["mapping_class"] == "exact_or_close"
            or row["paper_characteristic_name"] in {
                "book-to-price",
                "debt-to-EBITDA",
                "book leverage",
                "market leverage",
                "profitability",
                "momentum variables",
                "market beta",
                "idiosyncratic volatility",
            }
        )
    ]
    broad = available
    no_dtd = [
        row for row in available
        if row["feasible_for_quintile"]
        and "dtd" not in row["paper_characteristic_name"].lower()
        and "distance-to-default" not in row["paper_characteristic_name"].lower()
    ]
    sets = [
        (
            "minimal_exact_proxy_design",
            exact_proxy_strong,
            "v1 primary; v2 robustness; treasury excess diagnostic; quintile; monthly ranks; winsorization undecided",
        ),
        (
            "broad_proxy_design",
            broad,
            "all exact/proxy characteristics; decile where feasible, quintile otherwise; annual and quarterly DTD separate variants",
        ),
        (
            "conservative_no_dtd_design",
            no_dtd,
            "excludes DTD variables; monthly equity and accounting characteristics; quintile; monthly ranks",
        ),
    ]
    rows = []
    for name, members, description in sets:
        rows.append(
            {
                "design_name": name,
                "primary_panel": V1_PANEL,
                "robustness_panel": V2_PANEL,
                "outcome_candidate": LEADING_EXCESS,
                "characteristics": "; ".join(row["paper_characteristic_name"] for row in members),
                "number_of_characteristics": len(members),
                "rows_available_v1": min([row["v1_nonmissing_count"] for row in members], default=0),
                "rows_available_v2": min([row["v2_nonmissing_count"] for row in members], default=0),
                "months_covered": min(EXPECTED_MONTHS, panels["v1"]["year_month"].n_unique(), panels["v2"]["year_month"].n_unique()),
                "main_missing_proxy_caveats": "paper text support and proxy definitions require human approval",
                "decisions_still_required": "outcome finalization; sort direction; transformations; scaling; winsorization/caps; DTD variant",
                "description": description,
                "portfolio_returns_constructed": False,
            }
        )
    return rows


def integrity_check(manifests: dict[str, pl.DataFrame], panels: dict[str, pl.DataFrame]) -> dict[str, Any]:
    v1_forbidden = forbidden_columns(panels["v1"].columns)
    v2_forbidden = forbidden_columns(panels["v2"].columns)
    return {
        "v1_rows": panels["v1"].height,
        "v2_rows": panels["v2"].height,
        "v1_months": panels["v1"]["year_month"].n_unique(),
        "v2_months": panels["v2"]["year_month"].n_unique(),
        "v1_manifest_rows": manifests["v1"].height,
        "v2_manifest_rows": manifests["v2"].height,
        "v1_duplicate_keys": duplicate_keys(panels["v1"]),
        "v2_duplicate_keys": duplicate_keys(panels["v2"]),
        "v1_bonds": unique_pair_count(panels["v1"]),
        "v2_bonds": unique_pair_count(panels["v2"]),
        "forbidden_columns_absent": not any(v1_forbidden.values()) and not any(v2_forbidden.values()),
        "row_counts_unchanged": panels["v1"].height == EXPECTED_V1_ROWS and panels["v2"].height == EXPECTED_V2_ROWS,
        "manifests_readable": manifests["v1"].height == EXPECTED_MONTHS and manifests["v2"].height == EXPECTED_MONTHS,
    }


def memo_text(
    catalog: list[dict[str, Any]],
    sort_rows: list[dict[str, Any]],
    design_sets: list[dict[str, Any]],
    integrity: dict[str, Any],
) -> str:
    available = [row for row in catalog if row["mapping_class"] in {"exact_or_close", "proxy"} and row["v1_nonmissing_count"] > 0]
    missing = [row for row in catalog if row["mapping_class"] in {"missing", "not_constructed"} or row["v1_nonmissing_count"] == 0]
    feasible_quintile = sorted({row["paper_characteristic"] for row in sort_rows if row["panel"] == "v1" and row["bucket_scheme"] == "quintile" and row["months_with_valid_bucket_assignment"] == EXPECTED_MONTHS})
    feasible_decile = sorted({row["paper_characteristic"] for row in sort_rows if row["panel"] == "v1" and row["bucket_scheme"] == "decile" and row["months_with_valid_bucket_assignment"] == EXPECTED_MONTHS})
    return f"""# TRACE Managed-Portfolio Design Specification

This package is a design specification only. It did not construct managed
portfolio returns, high-minus-low returns, bucket-assignment production panels,
scaled variables, winsorized/capped variables, a final analysis-ready panel, a
final return measure, a final excess-return measure, a final DTD measure, or a
full iterative Merton measure.

## Panel Stance

V1 remains primary for sample-anchor reconciliation: {integrity['v1_rows']:,}
rows and {integrity['v1_bonds']:,} CUSIP+symbol bonds. V2 remains robustness:
{integrity['v2_rows']:,} rows and {integrity['v2_bonds']:,} bonds. V2 is not
promoted.

## Feasibility

Managed-portfolio diagnostics are feasible as a dry run. The catalog contains
{len(available)} available exact/proxy candidate characteristics for v1 and
{len(missing)} missing, not constructed, or unavailable entries. Quintile sorts
are feasible in all months for: {', '.join(feasible_quintile) if feasible_quintile else 'none'}.
Decile sorts are feasible in all months for: {', '.join(feasible_decile) if feasible_decile else 'none'}.

## Outcome

`{LEADING_EXCESS}` should be carried as the leading diagnostic outcome, but it
is not final. Total return and simple RF excess remain candidate/robustness
outcomes.

## Transformations

Monthly rank sorting is the most defensible first diagnostic because it avoids
committing to production scaling while still supporting bucket assignment.
Large-scale variables such as market equity likely need logs or ranks before
any final portfolio design. Heavy-tailed accounting, beta, volatility, coupon,
and DTD fields require explicit winsorization/cap decisions before final
portfolio construction.

## DTD

Annual and quarterly naive DTD are both candidate-only. The broad design keeps
both as variants; the conservative design excludes DTD from the first dry run.

## Proposed Dry Run

The next dry run should be `minimal_exact_proxy_design`: v1 primary, v2
robustness, `{LEADING_EXCESS}` as the diagnostic outcome, quintile monthly-rank
sorts for exact/strong proxy characteristics, no production scaling, and no
portfolio return construction until explicitly approved.

## Candidate Design Sets

{chr(10).join(f"- {row['design_name']}: {row['description']}" for row in design_sets)}
"""


def summary_text(
    catalog: list[dict[str, Any]],
    sort_rows: list[dict[str, Any]],
    design_sets: list[dict[str, Any]],
    integrity: dict[str, Any],
) -> str:
    available = [row for row in catalog if row["mapping_class"] in {"exact_or_close", "proxy"} and row["v1_nonmissing_count"] > 0]
    missing = [row for row in catalog if row["mapping_class"] in {"missing", "not_constructed"} or row["v1_nonmissing_count"] == 0]
    feasible_tercile = len({row["candidate_field"] for row in sort_rows if row["panel"] == "v1" and row["bucket_scheme"] == "tercile" and row["months_with_valid_bucket_assignment"] == EXPECTED_MONTHS})
    feasible_quintile = len({row["candidate_field"] for row in sort_rows if row["panel"] == "v1" and row["bucket_scheme"] == "quintile" and row["months_with_valid_bucket_assignment"] == EXPECTED_MONTHS})
    feasible_decile = len({row["candidate_field"] for row in sort_rows if row["panel"] == "v1" and row["bucket_scheme"] == "decile" and row["months_with_valid_bucket_assignment"] == EXPECTED_MONTHS})
    return f"""design_package_status=PASS
v1_rows={integrity['v1_rows']}
v2_rows={integrity['v2_rows']}
candidate_outcome_status={LEADING_EXCESS} leading diagnostic; final_choice_made=False
available_exact_or_proxy_characteristics_v1={len(available)}
missing_or_not_constructed_or_unavailable_v1={len(missing)}
v1_fields_feasible_all_months_tercile={feasible_tercile}
v1_fields_feasible_all_months_quintile={feasible_quintile}
v1_fields_feasible_all_months_decile={feasible_decile}
proposed_design_sets={'; '.join(row['design_name'] for row in design_sets)}
recommended_next_dry_run=minimal_exact_proxy_design using monthly-rank quintiles, v1 primary, v2 robustness, treasury matched excess as diagnostic only
managed_portfolio_returns_constructed=False
final_panel_created=False
scaling_caps_winsorization_final_choices_made=False
"""


def validate_no_forbidden_state(integrity: dict[str, Any]) -> None:
    failures = []
    if not integrity["row_counts_unchanged"]:
        failures.append("v1/v2 row counts changed")
    if not integrity["manifests_readable"]:
        failures.append("v1/v2 manifests are not the expected 206 months")
    if integrity["v1_duplicate_keys"] or integrity["v2_duplicate_keys"]:
        failures.append("duplicate panel keys found")
    if not integrity["forbidden_columns_absent"]:
        failures.append("forbidden scaled/final/cap/winsor/full-Merton columns found")
    if failures:
        raise RuntimeError("; ".join(failures))


def main() -> None:
    manifests = {"v1": read_csv(V1_MANIFEST), "v2": read_csv(V2_MANIFEST)}
    panels = {"v1": read_panel(manifests["v1"]), "v2": read_panel(manifests["v2"])}
    integrity = integrity_check(manifests, panels)
    validate_no_forbidden_state(integrity)

    for required in [
        PREFLIGHT_DIR / "managed_portfolio_preflight_summary.txt",
        ADJUDICATION_DIR / "trace_characteristic_adjudication.csv",
        DECISION_DIR / "trace_reconciliation_decision_summary.csv",
    ]:
        if not required.exists():
            raise FileNotFoundError(required)

    characteristics = load_characteristic_base()
    outcome_rows = outcome_design_rows(panels)
    catalog_rows = characteristic_catalog_rows(characteristics, panels)
    sort_rows = sort_bucket_rows(catalog_rows, panels)
    transform_rows = transformation_rows(catalog_rows, panels)
    design_sets = design_set_rows(catalog_rows, panels)

    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_outcome_design.csv",
        outcome_rows,
        [
            "panel",
            "outcome_field",
            "nonmissing_count",
            "missing_count",
            "mean",
            "median",
            "std",
            "p10",
            "p90",
            "table1_alignment_status",
            "recommendation_status",
            "final_choice_made",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_characteristic_design_catalog.csv",
        catalog_rows,
        [
            "paper_characteristic_name",
            "candidate_field",
            "mapping_class",
            "v1_nonmissing_count",
            "v1_nonmissing_share",
            "v2_nonmissing_count",
            "v2_nonmissing_share",
            "monthly_minimum_nonmissing_count_v1",
            "feasible_for_tercile",
            "feasible_for_quintile",
            "feasible_for_decile",
            "candidate_sort_direction_if_obvious",
            "direction_source",
            "transformation_candidates",
            "transformation_required_before_returns",
            "winsorization_cap_decision_needed",
            "notes",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_sort_bucket_feasibility.csv",
        sort_rows,
        [
            "panel",
            "paper_characteristic",
            "candidate_field",
            "mapping_class",
            "bucket_scheme",
            "months_with_valid_bucket_assignment",
            "minimum_nonmissing_observations_per_month",
            "median_nonmissing_observations_per_month",
            "minimum_bucket_size",
            "median_bucket_size",
            "p10_bucket_size",
            "months_with_ties_or_too_few_unique_values",
            "rows_assigned_to_buckets",
            "rows_unassigned_due_to_missing_characteristic",
            "portfolio_returns_constructed",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_transformation_winsorization_audit.csv",
        transform_rows,
        [
            "panel",
            "paper_characteristic_name",
            "candidate_field",
            "mapping_class",
            "n",
            "missing",
            "min",
            "p01",
            "p05",
            "median",
            "mean",
            "p95",
            "p99",
            "max",
            "std",
            "log_positive_count",
            "log_zero_or_negative_count",
            "rank_months_with_ties",
            "rank_min_unique_values_by_month",
            "zscore_months_with_finite_std",
            "hypothetical_1_99_winsor_affected_count",
            "hypothetical_0_5_99_5_winsor_affected_count",
            "beyond_common_economic_threshold_count",
            "production_data_transformed",
            "production_data_winsorized",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_candidate_design_sets.csv",
        design_sets,
        [
            "design_name",
            "primary_panel",
            "robustness_panel",
            "outcome_candidate",
            "characteristics",
            "number_of_characteristics",
            "rows_available_v1",
            "rows_available_v2",
            "months_covered",
            "main_missing_proxy_caveats",
            "decisions_still_required",
            "description",
            "portfolio_returns_constructed",
        ],
    )
    write_text(OUTPUT_DIR / "managed_portfolio_design_memo.md", memo_text(catalog_rows, sort_rows, design_sets, integrity))
    write_text(OUTPUT_DIR / "managed_portfolio_design_summary.txt", summary_text(catalog_rows, sort_rows, design_sets, integrity))

    available = [row for row in catalog_rows if row["mapping_class"] in {"exact_or_close", "proxy"} and row["v1_nonmissing_count"] > 0]
    feasible_quintile = len({row["candidate_field"] for row in sort_rows if row["panel"] == "v1" and row["bucket_scheme"] == "quintile" and row["months_with_valid_bucket_assignment"] == EXPECTED_MONTHS})
    feasible_decile = len({row["candidate_field"] for row in sort_rows if row["panel"] == "v1" and row["bucket_scheme"] == "decile" and row["months_with_valid_bucket_assignment"] == EXPECTED_MONTHS})
    print("TRACE managed-portfolio design spec complete")
    print(f"status=PASS")
    print(f"candidate_outcome={LEADING_EXCESS} (diagnostic only; final_choice_made=False)")
    print(f"available_characteristics_v1={len(available)}")
    print(f"bucket_feasibility_v1_all_months: quintile_fields={feasible_quintile}, decile_fields={feasible_decile}")
    print("transformation_winsorization_caveat=monthly ranks preferred for dry run; scaling/winsorization/caps undecided")
    print("design_sets=minimal_exact_proxy_design; broad_proxy_design; conservative_no_dtd_design")
    print("recommended_next_dry_run=minimal_exact_proxy_design with v1 primary and v2 robustness")


if __name__ == "__main__":
    main()
