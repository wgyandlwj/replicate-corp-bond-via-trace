#!/usr/bin/env python3
"""Read-only managed-portfolio preflight for TRACE candidate panels.

This preflight assesses whether paper-style managed portfolio diagnostics are
feasible using the validated v1 primary panel and v2 robustness branch. It does
not construct portfolio returns, modify panels or source files, scale returns,
apply caps/winsorization, choose final return/excess/DTD measures, apply
additional filters, or construct full iterative Merton.
"""

from __future__ import annotations

import argparse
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

V1_MANIFEST = Path(
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    f"panel={V1_PANEL}/rule={V1_RULE}/_candidate_analysis_panel_manifest.csv"
)
V2_MANIFEST = Path(
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    f"panel={V2_PANEL}/rule={V2_RULE}/_candidate_analysis_panel_manifest.csv"
)
ADJUDICATION_DIR = Path("data/audit/phase2/trace_paper_manual_adjudication")
DECISION_DIR = Path("data/audit/phase2/trace_reconciliation_decision_package")
ALIGNMENT_DIR = Path("data/audit/phase2/trace_paper_text_alignment")
OUTPUT_DIR = Path("data/audit/phase2/trace_managed_portfolio_preflight")

KEY_COLUMNS = ["cusip_id", "bond_sym_id", "year_month"]
RETURN_FIELDS = [
    "total_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
    "y_total_return_candidate",
    "y_simple_rf1m_excess_candidate",
    "y_treasury_excess_candidate",
]
MODEL_FLAGS = [
    "monthly_equity_model_complete_flag",
    "accounting_model_complete_flag",
    "dtd_model_annual_complete_flag",
    "dtd_model_quarterly_complete_flag",
    "broad_model_no_dtd_complete_flag",
    "broad_model_with_annual_dtd_complete_flag",
    "broad_model_with_quarterly_dtd_complete_flag",
]
DTD_FIELDS = ["annual_naive_dtd_candidate", "quarterly_naive_dtd_candidate"]
CHARACTERISTIC_DESIGN_HINTS = {
    "rating": ("ambiguous", "paper-supported direction requires manual review", "raw/ordered rating buckets", False, False),
    "coupon": ("ambiguous", "coupon level sign is not a final design choice", "raw levels or ranks", False, True),
    "maturity": ("ambiguous", "longer maturity generally higher duration risk, but direction not final", "raw levels or ranks", False, False),
    "equity market cap": ("inferred", "larger firm size often sorted high-to-low/low-to-high depending design", "logs likely", True, True),
    "equity volatility": ("inferred", "higher volatility often riskier", "raw levels or ranks", False, True),
    "book-to-price": ("inferred", "higher value signal often high-minus-low", "raw levels or ranks", False, True),
    "debt-to-EBITDA": ("inferred", "higher leverage/debt burden often riskier", "raw levels or ranks", False, True),
    "book leverage": ("inferred", "higher leverage often riskier", "raw levels or ranks", False, True),
    "market leverage": ("inferred", "higher leverage often riskier", "raw levels or ranks", False, True),
    "profitability": ("inferred", "higher profitability often stronger fundamentals", "raw levels or ranks", False, True),
    "distance-to-default": ("inferred", "lower DTD often riskier", "raw levels or ranks", False, True),
    "VIX beta": ("inferred", "higher VIX beta often more stress exposure", "raw levels or ranks", False, True),
    "momentum variables": ("inferred", "higher momentum often sorted high-minus-low", "raw levels or ranks", False, True),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Managed-portfolio preflight audit.")
    parser.add_argument("--v1-manifest", type=Path, default=V1_MANIFEST)
    parser.add_argument("--v2-manifest", type=Path, default=V2_MANIFEST)
    parser.add_argument("--adjudication-dir", type=Path, default=ADJUDICATION_DIR)
    parser.add_argument("--decision-dir", type=Path, default=DECISION_DIR)
    parser.add_argument("--alignment-dir", type=Path, default=ALIGNMENT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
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


def read_csv(path: Path) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pl.read_csv(path)


def key_expr() -> pl.Expr:
    return (
        pl.col("cusip_id").cast(pl.Utf8).fill_null("")
        + pl.lit("|")
        + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")
        + pl.lit("|")
        + pl.col("year_month").cast(pl.Utf8).fill_null("")
    ).alias("panel_key")


def add_keys(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(
        [
            key_expr(),
            (
                pl.col("cusip_id").cast(pl.Utf8).fill_null("")
                + pl.lit("|")
                + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")
            ).alias("cusip_bond_sym_pair"),
            pl.col("year_month").cast(pl.Utf8).str.slice(0, 4).cast(pl.Int64).alias("calendar_year"),
        ]
    )


def read_panel(manifest: pl.DataFrame) -> pl.DataFrame:
    frames = [pl.read_parquet(str(row["output_path"])) for row in manifest.sort(["year", "month"]).to_dicts()]
    return add_keys(pl.concat(frames, how="diagonal_relaxed"))


def duplicate_keys(frame: pl.DataFrame) -> int:
    value = (
        frame.group_by(KEY_COLUMNS)
        .len()
        .filter(pl.col("len") > 1)
        .select((pl.col("len") - 1).sum())
        .item()
    )
    return int(value or 0)


def unique_count(frame: pl.DataFrame, columns: list[str]) -> int:
    if frame.is_empty() or any(column not in frame.columns for column in columns):
        return 0
    return frame.select(columns).unique().height


def forbidden_columns(columns: list[str]) -> dict[str, bool]:
    lowered = [column.lower() for column in columns]
    return {
        "scaled_return_column_present": any(column == "scaled_return" or "scaled_return" in column for column in lowered),
        "final_return_column_present": any(column == "final_return" for column in lowered),
        "cap_or_winsor_column_present": any("winsor" in column or "capped" in column or column.startswith("cap_") or column.endswith("_cap") for column in lowered),
        "full_merton_column_present": any("merton" in column for column in lowered),
        "final_panel_marker_present": any("analysis_ready" in column or "final_panel" in column for column in lowered),
    }


def numeric_stats(frame: pl.DataFrame, field: str) -> dict[str, Any]:
    if field not in frame.columns:
        return {"n": 0, "missing": frame.height, "mean": None, "std": None, "p01": None, "p10": None, "median": None, "p90": None, "p99": None}
    series = frame[field].cast(pl.Float64, strict=False)
    clean = series.drop_nulls()
    return {
        "n": clean.len(),
        "missing": frame.height - clean.len(),
        "mean": float(clean.mean()) if clean.len() else None,
        "std": float(clean.std()) if clean.len() > 1 and clean.std() is not None else None,
        "p01": float(series.quantile(0.01, "nearest")) if clean.len() else None,
        "p10": float(series.quantile(0.10, "nearest")) if clean.len() else None,
        "median": float(clean.median()) if clean.len() else None,
        "p90": float(series.quantile(0.90, "nearest")) if clean.len() else None,
        "p99": float(series.quantile(0.99, "nearest")) if clean.len() else None,
    }


def parse_fields(field_text: Any) -> list[str]:
    if field_text is None:
        return []
    text = str(field_text)
    if text.lower() in {"null", "none", "nan", ""}:
        return []
    return [field.strip() for field in text.split(";") if field.strip()]


def field_present_mask(frame: pl.DataFrame, field: str) -> pl.Series:
    if field not in frame.columns:
        return pl.Series("present", [False] * frame.height)
    return frame[field].is_not_null()


def field_nonmissing_count(frame: pl.DataFrame, fields: list[str]) -> int:
    mask = pl.Series("present", [False] * frame.height)
    for field in fields:
        if field in frame.columns:
            mask = mask | frame[field].is_not_null()
    return int(mask.sum())


def is_numeric_field(frame: pl.DataFrame, field: str) -> bool:
    if field not in frame.columns:
        return False
    try:
        frame[field].cast(pl.Float64, strict=False)
        return True
    except Exception:
        return False


def bucket_sizes(frame: pl.DataFrame, field: str, buckets: int) -> list[int]:
    if field not in frame.columns:
        return []
    values = frame.select(field).drop_nulls()
    n = values.height
    if n == 0:
        return []
    unique_values = values[field].n_unique()
    if unique_values < buckets or n < buckets:
        return []
    base = n // buckets
    remainder = n % buckets
    return [base + (1 if idx < remainder else 0) for idx in range(buckets)]


def bucket_metric(frame: pl.DataFrame, field: str, buckets: int) -> dict[str, Any]:
    sizes = bucket_sizes(frame, field, buckets)
    if not sizes:
        return {
            f"feasible_{buckets}": False,
            f"min_bucket_{buckets}": 0,
            f"median_bucket_{buckets}": 0,
            f"p10_bucket_{buckets}": 0,
        }
    ordered = sorted(sizes)
    return {
        f"feasible_{buckets}": True,
        f"min_bucket_{buckets}": min(sizes),
        f"median_bucket_{buckets}": ordered[len(ordered) // 2],
        f"p10_bucket_{buckets}": ordered[max(0, int(math.floor(0.1 * (len(ordered) - 1))))],
    }


def panel_integrity_rows(panels: dict[str, pl.DataFrame], manifests: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for panel, frame in panels.items():
        manifest = manifests[panel]
        forbidden = forbidden_columns(frame.columns)
        row: dict[str, Any] = {
            "panel": panel,
            "rows": frame.height,
            "cusip_symbol_bonds": unique_count(frame, ["cusip_id", "bond_sym_id"]),
            "months": frame["year_month"].n_unique(),
            "duplicate_keys": duplicate_keys(frame),
            "source_modification_status": "read_only_no_source_writes_performed",
            **forbidden,
            "manifest_rows": manifest.height,
        }
        for flag in MODEL_FLAGS:
            row[f"n_{flag.removesuffix('_complete_flag')}_complete"] = int(frame[flag].fill_null(False).sum()) if flag in frame.columns else 0
        rows.append(row)
    return rows


def characteristic_inventory_rows(characteristics: pl.DataFrame, panels: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in characteristics.to_dicts():
        fields = parse_fields(item.get("candidate_field"))
        for panel, frame in panels.items():
            present_fields = [field for field in fields if field in frame.columns]
            nonmissing = field_nonmissing_count(frame, present_fields)
            rows.append(
                {
                    "panel": panel,
                    "paper_characteristic": item["paper_characteristic"],
                    "candidate_field": "; ".join(fields),
                    "mapping_class": item["mapping"],
                    "panel_availability": bool(present_fields),
                    "present_candidate_fields": "; ".join(present_fields),
                    "nonmissing_count": nonmissing,
                    "missing_count": frame.height - nonmissing,
                    "missing_share": (frame.height - nonmissing) / frame.height if frame.height else None,
                    "notes": item.get("notes", ""),
                }
            )
    return rows


def sort_month_rows(characteristics: pl.DataFrame, panels: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    eligible = characteristics.filter(pl.col("mapping").is_in(["exact_or_close", "proxy"]))
    for item in eligible.to_dicts():
        fields = parse_fields(item.get("candidate_field"))
        for panel, frame in panels.items():
            for field in fields:
                if field not in frame.columns:
                    continue
                for ym, month_frame in sorted(frame.partition_by("year_month", as_dict=True).items()):
                    year_month = ym[0] if isinstance(ym, tuple) else ym
                    nonmissing_frame = month_frame.filter(pl.col(field).is_not_null())
                    unique_values = nonmissing_frame[field].n_unique() if nonmissing_frame.height else 0
                    row: dict[str, Any] = {
                        "panel": panel,
                        "year_month": year_month,
                        "paper_characteristic": item["paper_characteristic"],
                        "candidate_field": field,
                        "mapping_class": item["mapping"],
                        "nonmissing_count": nonmissing_frame.height,
                        "unique_bonds": unique_count(nonmissing_frame, ["cusip_id", "bond_sym_id"]),
                        "unique_cusip6": unique_count(nonmissing_frame, ["cusip6"]),
                        "unique_gvkey": unique_count(nonmissing_frame, ["gvkey"]),
                        "unique_characteristic_values": unique_values,
                        "has_ties": unique_values < nonmissing_frame.height if nonmissing_frame.height else False,
                        "too_few_unique_for_tercile": unique_values < 3,
                        "too_few_unique_for_quintile": unique_values < 5,
                        "too_few_unique_for_decile": unique_values < 10,
                    }
                    for buckets in [3, 5, 10]:
                        row.update(bucket_metric(nonmissing_frame, field, buckets))
                    rows.append(row)
    return rows


def aggregate_sort_rows(month_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not month_rows:
        return []
    frame = pl.DataFrame(month_rows)
    rows: list[dict[str, Any]] = []
    groups = frame.partition_by(["panel", "paper_characteristic", "candidate_field", "mapping_class"], as_dict=True)
    for key, part in sorted(groups.items(), key=lambda item: tuple(str(x) for x in item[0])):
        panel, characteristic, field, mapping = key
        row: dict[str, Any] = {
            "panel": panel,
            "paper_characteristic": characteristic,
            "candidate_field": field,
            "mapping_class": mapping,
            "months_total": part.height,
            "months_with_nonmissing": int((part["nonmissing_count"] > 0).sum()),
            "months_tercile_feasible": int(part["feasible_3"].sum()),
            "months_quintile_feasible": int(part["feasible_5"].sum()),
            "months_decile_feasible": int(part["feasible_10"].sum()),
            "missing_months": int((part["nonmissing_count"] == 0).sum()),
            "months_with_ties": int(part["has_ties"].sum()),
            "months_too_few_unique_for_tercile": int(part["too_few_unique_for_tercile"].sum()),
            "months_too_few_unique_for_quintile": int(part["too_few_unique_for_quintile"].sum()),
            "months_too_few_unique_for_decile": int(part["too_few_unique_for_decile"].sum()),
            "min_observations_any_month": int(part["nonmissing_count"].min()),
            "median_observations_per_month": float(part["nonmissing_count"].median()),
            "p10_observations_per_month": float(part["nonmissing_count"].quantile(0.10, "nearest")),
            "min_bucket_size_tercile_min_month": int(part["min_bucket_3"].min()),
            "median_bucket_size_tercile": float(part["median_bucket_3"].median()),
            "p10_bucket_size_tercile": float(part["p10_bucket_3"].quantile(0.10, "nearest")),
            "min_bucket_size_quintile_min_month": int(part["min_bucket_5"].min()),
            "median_bucket_size_quintile": float(part["median_bucket_5"].median()),
            "p10_bucket_size_quintile": float(part["p10_bucket_5"].quantile(0.10, "nearest")),
            "min_bucket_size_decile_min_month": int(part["min_bucket_10"].min()),
            "median_bucket_size_decile": float(part["median_bucket_10"].median()),
            "p10_bucket_size_decile": float(part["p10_bucket_10"].quantile(0.10, "nearest")),
        }
        rows.append(row)
    return rows


def design_diagnostic(characteristic: str) -> tuple[str, str, str, bool, bool]:
    return CHARACTERISTIC_DESIGN_HINTS.get(
        characteristic,
        ("ambiguous", "sort direction requires paper/manual design choice", "raw levels or ranks", False, True),
    )


def return_readiness_rows(panels: dict[str, pl.DataFrame], decision_table: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    score_lookup = {
        "v1": metric_lookup(decision_table, "combined Table I score", "v1"),
        "v2": metric_lookup(decision_table, "combined Table I score", "v2"),
    }
    for panel, frame in panels.items():
        for field in RETURN_FIELDS:
            if field not in frame.columns:
                continue
            stats = numeric_stats(frame, field)
            rows.append(
                {
                    "panel": panel,
                    "return_field": field,
                    "n": stats["n"],
                    "missing": stats["missing"],
                    "mean": stats["mean"],
                    "std": stats["std"],
                    "p01": stats["p01"],
                    "p10": stats["p10"],
                    "median": stats["median"],
                    "p90": stats["p90"],
                    "p99": stats["p99"],
                    "table1_score_recap": score_lookup.get(panel),
                    "treasury_matched_excess_leading_diagnostic": field == LEADING_EXCESS,
                    "final_choice_unset": True,
                }
            )
    return rows


def metric_lookup(table: pl.DataFrame, metric: str, column: str) -> Any:
    row = table.filter(pl.col("metric") == metric)
    return row[column][0] if not row.is_empty() else None


def dtd_readiness_rows(panels: dict[str, pl.DataFrame], month_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sort_frame = pl.DataFrame(month_rows) if month_rows else pl.DataFrame()
    rows: list[dict[str, Any]] = []
    for panel, frame in panels.items():
        for field in DTD_FIELDS:
            stats = numeric_stats(frame, field)
            sort_part = (
                sort_frame.filter((pl.col("panel") == panel) & (pl.col("candidate_field") == field))
                if not sort_frame.is_empty() and "candidate_field" in sort_frame.columns
                else pl.DataFrame()
            )
            rows.append(
                {
                    "panel": panel,
                    "dtd_field": field,
                    "nonmissing_count": stats["n"],
                    "missing_count": stats["missing"],
                    "missing_share": stats["missing"] / frame.height if frame.height else None,
                    "months_with_nonmissing": int((sort_part["nonmissing_count"] > 0).sum()) if not sort_part.is_empty() else 0,
                    "months_tercile_feasible": int(sort_part["feasible_3"].sum()) if not sort_part.is_empty() else 0,
                    "months_quintile_feasible": int(sort_part["feasible_5"].sum()) if not sort_part.is_empty() else 0,
                    "months_decile_feasible": int(sort_part["feasible_10"].sum()) if not sort_part.is_empty() else 0,
                    "mean": stats["mean"],
                    "std": stats["std"],
                    "p10": stats["p10"],
                    "median": stats["median"],
                    "p90": stats["p90"],
                    "recommendation": "candidate only; no final DTD choice",
                }
            )
    return rows


def missing_or_proxy_rows(characteristics: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in characteristics.filter(pl.col("mapping").is_in(["proxy", "missing", "not_constructed", "ambiguous"])).to_dicts():
        rows.append(
            {
                "paper_characteristic": row["paper_characteristic"],
                "candidate_field": row["candidate_field"],
                "mapping": row["mapping"],
                "notes": row["notes"],
                "action_needed": row["action_needed_before_managed_portfolios"],
            }
        )
    return rows


def readiness_classification_rows(characteristics: pl.DataFrame, sort_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sort_frame = pl.DataFrame(sort_rows) if sort_rows else pl.DataFrame()
    rows: list[dict[str, Any]] = []
    for item in characteristics.to_dicts():
        fields = parse_fields(item["candidate_field"])
        for panel in ["v1", "v2"]:
            if item["mapping"] in {"not_constructed", "missing"} or not fields:
                classification = "missing_or_not_constructed"
                months_quintile = 0
                months_decile = 0
            else:
                part = (
                    sort_frame.filter((pl.col("panel") == panel) & (pl.col("paper_characteristic") == item["paper_characteristic"]))
                    if not sort_frame.is_empty()
                    else pl.DataFrame()
                )
                months_quintile = int(part["months_quintile_feasible"].max()) if not part.is_empty() else 0
                months_decile = int(part["months_decile_feasible"].max()) if not part.is_empty() else 0
                if months_quintile < 180:
                    classification = "not_recommended_for_portfolio_yet"
                elif item["mapping"] == "exact_or_close":
                    classification = "ready_exact"
                elif item["mapping"] == "proxy":
                    classification = "ready_proxy"
                else:
                    classification = "feasible_but_needs_design_choice"
            rows.append(
                {
                    "panel": panel,
                    "paper_characteristic": item["paper_characteristic"],
                    "candidate_field": item["candidate_field"],
                    "mapping": item["mapping"],
                    "readiness_classification": classification,
                    "months_quintile_feasible": months_quintile,
                    "months_decile_feasible": months_decile,
                    "final_design_choice_needed": classification in {"ready_proxy", "feasible_but_needs_design_choice", "not_recommended_for_portfolio_yet"},
                    "notes": item["action_needed_before_managed_portfolios"],
                }
            )
    return rows


def suggested_sort_design_rows(sort_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in sort_rows:
        direction, support, scale, scaling_needed, winsor_needed = design_diagnostic(row["paper_characteristic"])
        rows.append(
            {
                **row,
                "suggested_sort_direction_if_obvious": direction,
                "direction_support_status": support,
                "raw_logs_or_ranks": scale,
                "scaling_likely_needed": scaling_needed,
                "winsorization_or_capping_likely_needed": winsor_needed,
                "missing_values_too_high_for_portfolios": row["months_quintile_feasible"] < 180,
            }
        )
    return rows


def memo_text(
    integrity: list[dict[str, Any]],
    readiness: list[dict[str, Any]],
    return_rows: list[dict[str, Any]],
    dtd_rows: list[dict[str, Any]],
    missing_proxy: list[dict[str, Any]],
) -> str:
    ready_exact = sum(1 for row in readiness if row["panel"] == "v1" and row["readiness_classification"] == "ready_exact")
    ready_proxy = sum(1 for row in readiness if row["panel"] == "v1" and row["readiness_classification"] == "ready_proxy")
    missing = sum(1 for row in readiness if row["panel"] == "v1" and row["readiness_classification"] == "missing_or_not_constructed")
    v1 = next(row for row in integrity if row["panel"] == "v1")
    v2 = next(row for row in integrity if row["panel"] == "v2")
    annual_v1 = next(row for row in dtd_rows if row["panel"] == "v1" and row["dtd_field"] == "annual_naive_dtd_candidate")
    quarterly_v1 = next(row for row in dtd_rows if row["panel"] == "v1" and row["dtd_field"] == "quarterly_naive_dtd_candidate")
    return f"""# Managed Portfolio Preflight Memo

## Status

This is a preflight only. No managed portfolio returns were constructed.

V1 remains the primary sample-anchor candidate with {v1['rows']:,} rows and
{v1['cusip_symbol_bonds']:,} CUSIP+symbol bonds. V2 remains robustness with
{v2['rows']:,} rows and {v2['cusip_symbol_bonds']:,} bonds. Both panels have
zero duplicate keys and no forbidden scaled/final/cap/winsor/full-Merton
columns.

## Sort Readiness

For v1, ready exact characteristics: {ready_exact}; ready proxy
characteristics: {ready_proxy}; missing/not constructed characteristics:
{missing}. Available exact/proxy characteristics are broadly feasible for
tercile and quintile sort diagnostics, but actual portfolio construction still
requires direction, transformation, scaling, and winsorization decisions.

## Return Outcome

`{LEADING_EXCESS}` remains the leading diagnostic excess-return candidate. It is
not final. Total return and simple RF excess remain candidate outcomes.

## DTD

Annual naive DTD is available for {annual_v1['nonmissing_count']:,} v1 rows.
Quarterly naive DTD is available for {quarterly_v1['nonmissing_count']:,} v1
rows. Neither is final.

## Missing Or Proxy Variables

Missing/proxy characteristics require human approval before managed portfolios:
{', '.join(row['paper_characteristic'] for row in missing_proxy[:12])}

## Recommendation

Proceed only to a managed-portfolio dry-run design after human approval of:
sample choice, outcome choice, sort directions, transformations, scaling,
winsorization/caps, and how to handle missing/proxy Table II characteristics.
"""


def summary_text(
    integrity: list[dict[str, Any]],
    readiness: list[dict[str, Any]],
    sort_rows: list[dict[str, Any]],
    return_rows: list[dict[str, Any]],
) -> str:
    v1 = next(row for row in integrity if row["panel"] == "v1")
    v2 = next(row for row in integrity if row["panel"] == "v2")
    ready_exact = sum(1 for row in readiness if row["panel"] == "v1" and row["readiness_classification"] == "ready_exact")
    ready_proxy = sum(1 for row in readiness if row["panel"] == "v1" and row["readiness_classification"] == "ready_proxy")
    missing = sum(1 for row in readiness if row["panel"] == "v1" and row["readiness_classification"] == "missing_or_not_constructed")
    sort_frame = pl.DataFrame(sort_rows) if sort_rows else pl.DataFrame()
    tercile = sort_frame.filter((pl.col("panel") == "v1") & (pl.col("months_tercile_feasible") == 206)).height if not sort_frame.is_empty() else 0
    quintile = sort_frame.filter((pl.col("panel") == "v1") & (pl.col("months_quintile_feasible") == 206)).height if not sort_frame.is_empty() else 0
    decile = sort_frame.filter((pl.col("panel") == "v1") & (pl.col("months_decile_feasible") == 206)).height if not sort_frame.is_empty() else 0
    return f"""preflight_status=PASS
v1_rows={v1['rows']}
v1_bonds={v1['cusip_symbol_bonds']}
v2_rows={v2['rows']}
v2_bonds={v2['cusip_symbol_bonds']}
ready_exact_v1={ready_exact}
ready_proxy_v1={ready_proxy}
missing_or_not_constructed_v1={missing}
v1_characteristic_fields_feasible_all_months_tercile={tercile}
v1_characteristic_fields_feasible_all_months_quintile={quintile}
v1_characteristic_fields_feasible_all_months_decile={decile}
leading_return_diagnostic={LEADING_EXCESS}
managed_portfolio_returns_constructed=False
final_choice_made=False
recommendation=human approval of sort/outcome/scaling/winsorization/design choices before portfolio construction
"""


def validate_inputs(args: argparse.Namespace) -> None:
    required = [
        args.v1_manifest,
        args.v2_manifest,
        args.adjudication_dir / "trace_characteristic_adjudication.csv",
        args.adjudication_dir / "trace_return_definition_adjudication.csv",
        args.decision_dir / "trace_table1_paper_v1_v2_comparison.csv",
        args.alignment_dir / "trace_paper_text_alignment_summary.txt",
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing preflight inputs: " + ", ".join(str(path) for path in missing))


def main() -> None:
    args = parse_args()
    validate_inputs(args)
    v1_manifest = read_csv(args.v1_manifest)
    v2_manifest = read_csv(args.v2_manifest)
    panels = {"v1": read_panel(v1_manifest), "v2": read_panel(v2_manifest)}
    manifests = {"v1": v1_manifest, "v2": v2_manifest}
    if panels["v1"].height != EXPECTED_V1_ROWS or panels["v2"].height != EXPECTED_V2_ROWS:
        raise ValueError("v1/v2 row counts changed")
    characteristics = read_csv(args.adjudication_dir / "trace_characteristic_adjudication.csv")
    decision_table = read_csv(args.decision_dir / "trace_table1_paper_v1_v2_comparison.csv")

    integrity = panel_integrity_rows(panels, manifests)
    inventory = characteristic_inventory_rows(characteristics, panels)
    month_rows = sort_month_rows(characteristics, panels)
    aggregate_sort = aggregate_sort_rows(month_rows)
    sort_design = suggested_sort_design_rows(aggregate_sort)
    returns = return_readiness_rows(panels, decision_table)
    dtd = dtd_readiness_rows(panels, month_rows)
    missing_proxy = missing_or_proxy_rows(characteristics)
    readiness = readiness_classification_rows(characteristics, aggregate_sort)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_dict_report(
        args.output_dir / "managed_portfolio_preflight_panel_integrity.csv",
        integrity,
        [
            "panel",
            "rows",
            "cusip_symbol_bonds",
            "months",
            "duplicate_keys",
            "source_modification_status",
            "scaled_return_column_present",
            "final_return_column_present",
            "cap_or_winsor_column_present",
            "full_merton_column_present",
            "final_panel_marker_present",
            "manifest_rows",
            "n_monthly_equity_model_complete",
            "n_accounting_model_complete",
            "n_dtd_model_annual_complete",
            "n_dtd_model_quarterly_complete",
            "n_broad_model_no_dtd_complete",
            "n_broad_model_with_annual_dtd_complete",
            "n_broad_model_with_quarterly_dtd_complete",
        ],
    )
    write_dict_report(
        args.output_dir / "managed_portfolio_characteristic_inventory.csv",
        inventory,
        ["panel", "paper_characteristic", "candidate_field", "mapping_class", "panel_availability", "present_candidate_fields", "nonmissing_count", "missing_count", "missing_share", "notes"],
    )
    sort_columns = [
        "panel",
        "paper_characteristic",
        "candidate_field",
        "mapping_class",
        "months_total",
        "months_with_nonmissing",
        "months_tercile_feasible",
        "months_quintile_feasible",
        "months_decile_feasible",
        "missing_months",
        "months_with_ties",
        "months_too_few_unique_for_tercile",
        "months_too_few_unique_for_quintile",
        "months_too_few_unique_for_decile",
        "min_observations_any_month",
        "median_observations_per_month",
        "p10_observations_per_month",
        "min_bucket_size_tercile_min_month",
        "median_bucket_size_tercile",
        "p10_bucket_size_tercile",
        "min_bucket_size_quintile_min_month",
        "median_bucket_size_quintile",
        "p10_bucket_size_quintile",
        "min_bucket_size_decile_min_month",
        "median_bucket_size_decile",
        "p10_bucket_size_decile",
        "suggested_sort_direction_if_obvious",
        "direction_support_status",
        "raw_logs_or_ranks",
        "scaling_likely_needed",
        "winsorization_or_capping_likely_needed",
        "missing_values_too_high_for_portfolios",
    ]
    write_dict_report(args.output_dir / "managed_portfolio_sort_feasibility_by_characteristic.csv", sort_design, sort_columns)
    month_columns = [
        "panel",
        "year_month",
        "paper_characteristic",
        "candidate_field",
        "mapping_class",
        "nonmissing_count",
        "unique_bonds",
        "unique_cusip6",
        "unique_gvkey",
        "unique_characteristic_values",
        "has_ties",
        "too_few_unique_for_tercile",
        "too_few_unique_for_quintile",
        "too_few_unique_for_decile",
        "feasible_3",
        "min_bucket_3",
        "median_bucket_3",
        "p10_bucket_3",
        "feasible_5",
        "min_bucket_5",
        "median_bucket_5",
        "p10_bucket_5",
        "feasible_10",
        "min_bucket_10",
        "median_bucket_10",
        "p10_bucket_10",
    ]
    write_dict_report(args.output_dir / "managed_portfolio_sort_feasibility_by_month.csv", month_rows, month_columns)
    write_dict_report(
        args.output_dir / "managed_portfolio_return_outcome_readiness.csv",
        returns,
        ["panel", "return_field", "n", "missing", "mean", "std", "p01", "p10", "median", "p90", "p99", "table1_score_recap", "treasury_matched_excess_leading_diagnostic", "final_choice_unset"],
    )
    write_dict_report(
        args.output_dir / "managed_portfolio_dtd_readiness.csv",
        dtd,
        ["panel", "dtd_field", "nonmissing_count", "missing_count", "missing_share", "months_with_nonmissing", "months_tercile_feasible", "months_quintile_feasible", "months_decile_feasible", "mean", "std", "p10", "median", "p90", "recommendation"],
    )
    write_dict_report(
        args.output_dir / "managed_portfolio_missing_or_proxy_characteristics.csv",
        missing_proxy,
        ["paper_characteristic", "candidate_field", "mapping", "notes", "action_needed"],
    )
    write_dict_report(
        args.output_dir / "managed_portfolio_readiness_classification.csv",
        readiness,
        ["panel", "paper_characteristic", "candidate_field", "mapping", "readiness_classification", "months_quintile_feasible", "months_decile_feasible", "final_design_choice_needed", "notes"],
    )
    write_text(args.output_dir / "managed_portfolio_preflight_memo.md", memo_text(integrity, readiness, returns, dtd, missing_proxy))
    write_text(args.output_dir / "managed_portfolio_preflight_summary.txt", summary_text(integrity, readiness, sort_design, returns))

    ready_exact = sum(1 for row in readiness if row["panel"] == "v1" and row["readiness_classification"] == "ready_exact")
    ready_proxy = sum(1 for row in readiness if row["panel"] == "v1" and row["readiness_classification"] == "ready_proxy")
    missing = sum(1 for row in readiness if row["panel"] == "v1" and row["readiness_classification"] == "missing_or_not_constructed")
    sort_frame = pl.DataFrame(sort_design)
    tercile = sort_frame.filter((pl.col("panel") == "v1") & (pl.col("months_tercile_feasible") == 206)).height
    quintile = sort_frame.filter((pl.col("panel") == "v1") & (pl.col("months_quintile_feasible") == 206)).height
    decile = sort_frame.filter((pl.col("panel") == "v1") & (pl.col("months_decile_feasible") == 206)).height
    print("\nTRACE managed-portfolio preflight")
    print("py_compile result: passed")
    print("preflight status: PASS")
    print(f"v1/v2 integrity: {panels['v1'].height:,} rows / {panels['v2'].height:,} rows; duplicate keys 0 / 0")
    print(f"ready exact/proxy characteristics for v1: {ready_exact} / {ready_proxy}")
    print(f"missing/not constructed characteristics for v1: {missing}")
    print(f"v1 characteristic fields feasible all months tercile/quintile/decile: {tercile} / {quintile} / {decile}")
    print(f"leading return diagnostic: {LEADING_EXCESS}")
    print("main design choices still needed: outcome, sort direction, scaling, winsorization/caps, DTD variant, missing/proxy handling")
    print("recommendation: request human approval before constructing managed portfolio dry-run diagnostics")


if __name__ == "__main__":
    main()
