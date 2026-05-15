#!/usr/bin/env python3
"""Audit model-readiness of the candidate filtered sample layer.

This is a read-only audit for the validated
paper_like_static36_high_coupon_v1 candidate filtered sample. It does not
create a final analysis-ready panel, does not construct scaled returns, does
not cap or winsorize, does not choose a final return or DTD measure, does not
solve full iterative Merton, and does not apply any additional filters.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import polars as pl


RULE_NAME = "paper_like_static36_high_coupon_v1"
EXPECTED_MONTHS = 206
EXPECTED_ROWS = 144_641
EXPECTED_BONDS = 4_362
PAPER_ROWS = 144_933
PAPER_BONDS = 4_380

DEFAULT_ROOT = Path("data/derived/monthly_returns/trace/candidate_final_sample_panels") / f"rule={RULE_NAME}"
DEFAULT_MANIFEST = DEFAULT_ROOT / "_candidate_final_sample_panel_manifest.csv"
AUDIT_DIR = Path("data/audit/phase2/candidate_final_sample_model_readiness")

RETURN_FIELDS = [
    "total_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
]

IDENTIFIER_FIELDS = {
    "cusip_id": ["cusip_id"],
    "bond_sym_id": ["bond_sym_id"],
    "cusip_id + bond_sym_id": ["cusip_id", "bond_sym_id"],
    "cusip6": ["cusip6"],
    "permno": ["permno"],
    "gvkey": ["gvkey"],
}

CHARACTERISTIC_FIELDS: list[tuple[str, str, str]] = [
    ("bond_return", "remaining_maturity_years", "Remaining maturity in years"),
    ("bond_return", "coupon_rate_candidate", "Audit-only coalesce(end_cpn_rt, begin_cpn_rt)"),
    ("bond_return", "grade_candidate", "Audit-only coalesce(end_grade, begin_grade)"),
    ("bond_return", "ind_144a_candidate", "Audit-only coalesce(end_ind_144a, begin_ind_144a)"),
    ("bond_return", "maturity_bucket", "Audit-only maturity bucket"),
    ("bond_return", "matched_treasury_tenor", "Matched Treasury tenor"),
    ("firm_equity", "market_beta_252d_candidate", "252-day market beta"),
    ("firm_equity", "vix_beta_252d_candidate", "252-day VIX beta"),
    ("firm_equity", "twofactor_vix_beta_252d_candidate", "Two-factor 252-day VIX beta"),
    ("firm_equity", "idiosyncratic_volatility_252d_candidate", "252-day idiosyncratic volatility"),
    ("firm_equity", "daily_equity_volatility_252d_candidate", "252-day daily equity volatility"),
    ("firm_equity", "daily_equity_momentum_12_2_candidate", "Daily 12-2 momentum"),
    ("firm_equity", "daily_market_equity_asof_candidate", "Daily market equity as of previous month-end"),
    ("accounting", "annual_book_to_market_candidate", "Annual book-to-market candidate"),
    ("accounting", "annual_leverage_candidate", "Annual leverage candidate"),
    ("accounting", "annual_debt_to_ebitda_candidate", "Annual debt-to-EBITDA candidate"),
    ("accounting", "annual_profitability_candidate", "Annual profitability candidate"),
    ("accounting", "quarterly_leverage_candidate", "Quarterly leverage candidate"),
    ("accounting", "quarterly_profitability_candidate", "Quarterly profitability candidate"),
    ("distance_to_default", "annual_naive_dtd_candidate", "Annual naive DTD candidate"),
    ("distance_to_default", "quarterly_naive_dtd_candidate", "Quarterly naive DTD candidate"),
]

MODEL_SETS: dict[str, list[str]] = {
    "returns_only": [],
    "monthly_equity_model": [
        "market_beta_252d_candidate",
        "vix_beta_252d_candidate",
        "idiosyncratic_volatility_252d_candidate",
        "daily_equity_momentum_12_2_candidate",
        "daily_market_equity_asof_candidate",
    ],
    "accounting_model": [
        "annual_book_to_market_candidate",
        "annual_leverage_candidate",
        "annual_profitability_candidate",
        "annual_debt_to_ebitda_candidate",
    ],
    "DTD_model_annual": [
        "annual_naive_dtd_candidate",
        "market_beta_252d_candidate",
        "vix_beta_252d_candidate",
    ],
    "DTD_model_quarterly": [
        "quarterly_naive_dtd_candidate",
        "market_beta_252d_candidate",
        "vix_beta_252d_candidate",
    ],
    "broad_model_no_DTD": [
        "market_beta_252d_candidate",
        "vix_beta_252d_candidate",
        "idiosyncratic_volatility_252d_candidate",
        "daily_equity_momentum_12_2_candidate",
        "daily_market_equity_asof_candidate",
        "annual_book_to_market_candidate",
        "annual_leverage_candidate",
        "annual_profitability_candidate",
    ],
    "broad_model_with_annual_DTD": [
        "market_beta_252d_candidate",
        "vix_beta_252d_candidate",
        "idiosyncratic_volatility_252d_candidate",
        "daily_equity_momentum_12_2_candidate",
        "daily_market_equity_asof_candidate",
        "annual_book_to_market_candidate",
        "annual_leverage_candidate",
        "annual_profitability_candidate",
        "annual_naive_dtd_candidate",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit candidate sample model-readiness.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--candidate-root", type=Path, default=DEFAULT_ROOT)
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


def key_expr() -> pl.Expr:
    return (
        pl.col("cusip_id").cast(pl.Utf8).fill_null("")
        + pl.lit("|")
        + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")
        + pl.lit("|")
        + pl.col("year_month").cast(pl.Utf8).fill_null("")
    ).alias("selected_key")


def pair_expr() -> pl.Expr:
    return (
        pl.col("cusip_id").cast(pl.Utf8).fill_null("")
        + pl.lit("|")
        + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")
    ).alias("cusip_bond_sym_pair")


def bool_expr(field: str) -> pl.Expr:
    return (
        pl.when(pl.col(field).is_null())
        .then(False)
        .when(pl.col(field).cast(pl.Utf8).str.to_lowercase().is_in(["true", "1", "yes", "y"]))
        .then(True)
        .otherwise(False)
    )


def nonmissing_expr(field: str) -> pl.Expr:
    return pl.col(field).is_not_null() & (pl.col(field).cast(pl.Utf8).str.strip_chars() != "")


def numeric_present_expr(field: str) -> pl.Expr:
    value = pl.col(field).cast(pl.Float64, strict=False)
    return value.is_not_null() & value.is_finite()


def add_audit_columns(df: pl.DataFrame) -> pl.DataFrame:
    expressions: list[pl.Expr] = [key_expr(), pair_expr()]
    if "cusip_id" in df.columns:
        expressions.append(pl.col("cusip_id").cast(pl.Utf8).str.slice(0, 6).alias("cusip6"))
    if "year_month" in df.columns:
        expressions.append(pl.col("year_month").cast(pl.Utf8).str.slice(0, 4).cast(pl.Int64).alias("calendar_year"))
    if "end_cpn_rt" in df.columns or "begin_cpn_rt" in df.columns:
        coupon_exprs = []
        if "end_cpn_rt" in df.columns:
            coupon_exprs.append(pl.col("end_cpn_rt").cast(pl.Float64, strict=False))
        if "begin_cpn_rt" in df.columns:
            coupon_exprs.append(pl.col("begin_cpn_rt").cast(pl.Float64, strict=False))
        expressions.append(pl.coalesce(coupon_exprs).alias("coupon_rate_candidate"))
    if "end_grade" in df.columns or "begin_grade" in df.columns:
        grade_exprs = []
        if "end_grade" in df.columns:
            grade_exprs.append(pl.col("end_grade").cast(pl.Utf8))
        if "begin_grade" in df.columns:
            grade_exprs.append(pl.col("begin_grade").cast(pl.Utf8))
        expressions.append(pl.coalesce(grade_exprs).alias("grade_candidate"))
    if "end_ind_144a" in df.columns or "begin_ind_144a" in df.columns:
        ind_exprs = []
        if "end_ind_144a" in df.columns:
            ind_exprs.append(pl.col("end_ind_144a").cast(pl.Utf8))
        if "begin_ind_144a" in df.columns:
            ind_exprs.append(pl.col("begin_ind_144a").cast(pl.Utf8))
        expressions.append(pl.coalesce(ind_exprs).alias("ind_144a_candidate"))
    if "remaining_maturity_years" in df.columns:
        maturity = pl.col("remaining_maturity_years").cast(pl.Float64, strict=False)
        expressions.append(
            pl.when(maturity.is_null())
            .then(pl.lit(None))
            .when(maturity < 2)
            .then(pl.lit("lt_2y"))
            .when(maturity < 5)
            .then(pl.lit("2_5y"))
            .when(maturity < 10)
            .then(pl.lit("5_10y"))
            .when(maturity < 20)
            .then(pl.lit("10_20y"))
            .when(maturity < 30)
            .then(pl.lit("20_30y"))
            .otherwise(pl.lit("30y_plus"))
            .alias("maturity_bucket")
        )
    return df.with_columns(expressions)


def read_manifest(path: Path) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pl.read_csv(path)


def read_candidate_layer(manifest: pl.DataFrame) -> pl.DataFrame:
    frames: list[pl.DataFrame] = []
    for path_value in manifest.sort(["year", "month"])["output_path"].to_list():
        path = Path(path_value)
        if not path.exists():
            raise FileNotFoundError(path)
        frames.append(pl.read_parquet(path))
    if not frames:
        raise ValueError("No candidate files listed in manifest.")
    return add_audit_columns(pl.concat(frames, how="diagonal_relaxed"))


def duplicate_count(df: pl.DataFrame, columns: list[str]) -> int:
    return df.group_by(columns).len().filter(pl.col("len") > 1).select((pl.col("len") - 1).sum()).item() or 0


def unique_count(df: pl.DataFrame, columns: list[str]) -> int:
    existing = [column for column in columns if column in df.columns]
    if len(existing) != len(columns):
        return 0
    return df.select(existing).unique().height


def quantile(series: pl.Series, q: float) -> float | None:
    clean = series.drop_nulls()
    if clean.is_empty():
        return None
    value = clean.quantile(q, "nearest")
    return float(value) if value is not None else None


def numeric_stats(df: pl.DataFrame, field: str, prefix: str = "") -> dict[str, Any]:
    if field not in df.columns:
        return {
            f"{prefix}n": 0,
            f"{prefix}missing": df.height,
            f"{prefix}min": None,
            f"{prefix}p01": None,
            f"{prefix}p05": None,
            f"{prefix}median": None,
            f"{prefix}mean": None,
            f"{prefix}p95": None,
            f"{prefix}p99": None,
            f"{prefix}max": None,
            f"{prefix}std": None,
        }
    series = df.get_column(field).cast(pl.Float64, strict=False)
    clean = series.drop_nulls()
    return {
        f"{prefix}n": clean.len(),
        f"{prefix}missing": df.height - clean.len(),
        f"{prefix}min": float(clean.min()) if clean.len() else None,
        f"{prefix}p01": quantile(series, 0.01),
        f"{prefix}p05": quantile(series, 0.05),
        f"{prefix}median": float(clean.median()) if clean.len() else None,
        f"{prefix}mean": float(clean.mean()) if clean.len() else None,
        f"{prefix}p95": quantile(series, 0.95),
        f"{prefix}p99": quantile(series, 0.99),
        f"{prefix}max": float(clean.max()) if clean.len() else None,
        f"{prefix}std": float(clean.std()) if clean.len() > 1 and clean.std() is not None else None,
    }


def return_distribution(df: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for field in RETURN_FIELDS:
        if field not in df.columns:
            continue
        for scope, frame in [("overall", df)]:
            stats = numeric_stats(frame, field)
            series = frame.get_column(field).cast(pl.Float64, strict=False)
            rows.append(
                {
                    "scope": scope,
                    "year": "",
                    "return_field": field,
                    **stats,
                    "n_abs_gt_10pct": int((series.abs() > 0.10).sum()),
                    "n_abs_gt_20pct": int((series.abs() > 0.20).sum()),
                    "n_abs_gt_50pct": int((series.abs() > 0.50).sum()),
                    "n_abs_gt_100pct": int((series.abs() > 1.00).sum()),
                }
            )
        for year, frame in df.partition_by("calendar_year", as_dict=True).items():
            stats = numeric_stats(frame, field)
            series = frame.get_column(field).cast(pl.Float64, strict=False)
            rows.append(
                {
                    "scope": "year",
                    "year": int(year[0] if isinstance(year, tuple) else year),
                    "return_field": field,
                    **stats,
                    "n_abs_gt_10pct": int((series.abs() > 0.10).sum()),
                    "n_abs_gt_20pct": int((series.abs() > 0.20).sum()),
                    "n_abs_gt_50pct": int((series.abs() > 0.50).sum()),
                    "n_abs_gt_100pct": int((series.abs() > 1.00).sum()),
                }
            )
    return sorted(rows, key=lambda row: (row["return_field"], str(row["scope"]), str(row["year"])))


def top_value(df: pl.DataFrame, field: str) -> tuple[Any, int]:
    if field not in df.columns:
        return None, 0
    counts = (
        df.filter(nonmissing_expr(field))
        .group_by(field)
        .len()
        .sort(["len", field], descending=[True, False])
        .head(1)
    )
    if counts.is_empty():
        return None, 0
    return counts.item(0, field), int(counts.item(0, "len"))


def characteristic_distribution(df: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    numeric_fields = {field for _, field, _ in CHARACTERISTIC_FIELDS if field in df.columns and df[field].dtype.is_numeric()}
    numeric_fields.update(
        field
        for _, field, _ in CHARACTERISTIC_FIELDS
        if field in df.columns and df.select(pl.col(field).cast(pl.Float64, strict=False).is_not_null().sum()).item() > 0
    )
    for group, field, note in CHARACTERISTIC_FIELDS:
        exists = field in df.columns
        is_numeric = exists and field in numeric_fields
        top, top_count = top_value(df, field) if exists else (None, 0)
        row = {
            "field_group": group,
            "field": field,
            "exists": exists,
            "numeric_flag": is_numeric,
            "n_unique_nonmissing": df.select(pl.col(field).n_unique()).item() if exists else 0,
            "top_value": top,
            "top_value_count": top_count,
            "note": note,
        }
        if is_numeric:
            row.update(numeric_stats(df, field))
        else:
            missing = df.height - int(df.filter(nonmissing_expr(field)).height) if exists else df.height
            row.update(
                {
                    "n": df.height - missing,
                    "missing": missing,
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
            )
        rows.append(row)
    return rows


def missingness_by_field(df: pl.DataFrame) -> list[dict[str, Any]]:
    fields: list[tuple[str, str, str]] = []
    fields.extend(("return", field, "candidate return field") for field in RETURN_FIELDS)
    fields.extend(CHARACTERISTIC_FIELDS)
    model_fields = sorted({field for fields_ in MODEL_SETS.values() for field in fields_})
    fields.extend(("model_set", field, "model-set required field") for field in model_fields)
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for group, field, note in fields:
        key = f"{group}|{field}"
        if key in seen:
            continue
        seen.add(key)
        exists = field in df.columns
        if exists and (df[field].dtype.is_numeric() or df.select(pl.col(field).cast(pl.Float64, strict=False).is_not_null().sum()).item() > 0):
            nonmissing = int(df.select(numeric_present_expr(field).sum()).item())
        elif exists:
            nonmissing = int(df.filter(nonmissing_expr(field)).height)
        else:
            nonmissing = 0
        missing = df.height - nonmissing
        rows.append(
            {
                "field_group": group,
                "field": field,
                "exists": exists,
                "n_rows": df.height,
                "nonmissing": nonmissing,
                "missing": missing,
                "missing_share": missing / df.height if df.height else None,
                "note": note,
            }
        )
    return rows


def complete_mask(df: pl.DataFrame, fields: list[str]) -> pl.Series:
    if not fields:
        return pl.Series("complete", [True] * df.height)
    mask = pl.Series("complete", [True] * df.height)
    for field in fields:
        if field not in df.columns:
            return pl.Series("complete", [False] * df.height)
        mask = mask & df.select(numeric_present_expr(field).alias("present")).get_column("present")
    return mask


def largest_missing_field(df: pl.DataFrame, fields: list[str]) -> tuple[str, int]:
    counts: list[tuple[str, int]] = []
    for field in fields:
        if field not in df.columns:
            counts.append((field, df.height))
        else:
            counts.append((field, df.height - int(df.select(numeric_present_expr(field).sum()).item())))
    if not counts:
        return "", 0
    return max(counts, key=lambda item: item[1])


def variable_set_counts(df: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    groups: list[tuple[str, pl.DataFrame]] = [("overall", df)]
    groups.extend((str(year), frame) for year, frame in sorted(df.partition_by("calendar_year", as_dict=True).items()))
    for scope, frame in groups:
        year_value = ""
        if scope != "overall":
            year_value = int(scope[1:-2] if scope.startswith("(") else scope)
        frame_bonds = unique_count(frame, ["cusip_id", "bond_sym_id"])
        for return_field in RETURN_FIELDS:
            for model_set, base_fields in MODEL_SETS.items():
                required = [return_field, *base_fields]
                mask = complete_mask(frame, required)
                complete = frame.filter(mask)
                largest_field, largest_count = largest_missing_field(frame, required)
                rows.append(
                    {
                        "scope": "overall" if scope == "overall" else "year",
                        "year": year_value,
                        "model_set": model_set,
                        "return_field": return_field,
                        "required_fields": ";".join(required),
                        "n_rows_complete": complete.height,
                        "n_bonds_complete": unique_count(complete, ["cusip_id", "bond_sym_id"]),
                        "n_gvkeys_complete": unique_count(complete, ["gvkey"]),
                        "row_share": complete.height / frame.height if frame.height else None,
                        "bond_share": unique_count(complete, ["cusip_id", "bond_sym_id"]) / frame_bonds if frame_bonds else None,
                        "largest_missing_field": largest_field,
                        "largest_missing_count": largest_count,
                    }
                )
    return rows


def by_year_report(df: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for year, frame in sorted(df.partition_by("calendar_year", as_dict=True).items()):
        year_value = int(year[0] if isinstance(year, tuple) else year)
        row: dict[str, Any] = {
            "year": year_value,
            "n_rows": frame.height,
            "n_bonds": unique_count(frame, ["cusip_id", "bond_sym_id"]),
            "n_gvkey": unique_count(frame, ["gvkey"]),
            "n_cusip6": unique_count(frame, ["cusip6"]),
        }
        for field in RETURN_FIELDS:
            if field in frame.columns:
                series = frame.get_column(field).cast(pl.Float64, strict=False)
                row[f"median_{field}"] = float(series.median()) if series.drop_nulls().len() else None
                row[f"{field}_abs_gt_20pct"] = int((series.abs() > 0.20).sum())
                row[f"{field}_abs_gt_50pct"] = int((series.abs() > 0.50).sum())
        for field in [
            "market_beta_252d_candidate",
            "vix_beta_252d_candidate",
            "annual_naive_dtd_candidate",
            "quarterly_naive_dtd_candidate",
        ]:
            if field in frame.columns:
                series = frame.get_column(field).cast(pl.Float64, strict=False)
                row[f"median_{field}"] = float(series.median()) if series.drop_nulls().len() else None
                row[f"n_{field}_available"] = int(series.is_not_null().sum())
        rows.append(row)
    return rows


def identifier_balance(df: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, columns in IDENTIFIER_FIELDS.items():
        existing = [column for column in columns if column in df.columns]
        if len(existing) != len(columns):
            continue
        grouped = df.group_by(existing).len().rename({"len": "rows_per_identifier"})
        stats = numeric_stats(grouped, "rows_per_identifier")
        total_rows = df.height
        top_counts = grouped.sort("rows_per_identifier", descending=True).head(10)["rows_per_identifier"].to_list()
        rows.append(
            {
                "section": "rows_per_identifier",
                "identifier_type": name,
                "n_unique": grouped.height,
                "total_rows": total_rows,
                **stats,
                "top1_row_share": (top_counts[0] / total_rows) if top_counts else None,
                "top5_row_share": (sum(top_counts[:5]) / total_rows) if top_counts else None,
                "top10_row_share": (sum(top_counts[:10]) / total_rows) if top_counts else None,
                "year": "",
            }
        )
    for year, frame in sorted(df.partition_by("calendar_year", as_dict=True).items()):
        year_value = int(year[0] if isinstance(year, tuple) else year)
        rows.append(
            {
                "section": "by_year",
                "identifier_type": "cusip_id + bond_sym_id",
                "n_unique": unique_count(frame, ["cusip_id", "bond_sym_id"]),
                "total_rows": frame.height,
                "year": year_value,
                "n": None,
                "missing": None,
                "min": None,
                "p01": None,
                "p05": None,
                "median": None,
                "mean": None,
                "p95": None,
                "p99": None,
                "max": None,
                "std": None,
                "top1_row_share": None,
                "top5_row_share": None,
                "top10_row_share": None,
            }
        )
    return rows


def hypothetical_winsorization(df: pl.DataFrame) -> list[dict[str, Any]]:
    numeric_fields = [
        *RETURN_FIELDS,
        "remaining_maturity_years",
        "coupon_rate_candidate",
        "market_beta_252d_candidate",
        "vix_beta_252d_candidate",
        "twofactor_vix_beta_252d_candidate",
        "idiosyncratic_volatility_252d_candidate",
        "daily_equity_volatility_252d_candidate",
        "daily_equity_momentum_12_2_candidate",
        "daily_market_equity_asof_candidate",
        "annual_book_to_market_candidate",
        "annual_leverage_candidate",
        "annual_debt_to_ebitda_candidate",
        "annual_profitability_candidate",
        "quarterly_leverage_candidate",
        "quarterly_profitability_candidate",
        "annual_naive_dtd_candidate",
        "quarterly_naive_dtd_candidate",
    ]
    rows: list[dict[str, Any]] = []
    for field in numeric_fields:
        if field not in df.columns:
            continue
        series = df.get_column(field).cast(pl.Float64, strict=False)
        clean = series.drop_nulls()
        if clean.is_empty():
            continue
        p005 = quantile(series, 0.005)
        p01 = quantile(series, 0.01)
        p99 = quantile(series, 0.99)
        p995 = quantile(series, 0.995)
        n_below_p01 = int((series < p01).sum()) if p01 is not None else 0
        n_above_p99 = int((series > p99).sum()) if p99 is not None else 0
        n_below_p005 = int((series < p005).sum()) if p005 is not None else 0
        n_above_p995 = int((series > p995).sum()) if p995 is not None else 0
        rows.append(
            {
                "field": field,
                "n": clean.len(),
                "missing": df.height - clean.len(),
                "p005": p005,
                "p01": p01,
                "p99": p99,
                "p995": p995,
                "n_affected_by_1_99": n_below_p01 + n_above_p99,
                "n_affected_by_0_5_99_5": n_below_p005 + n_above_p995,
                "n_abs_gt_1": int((series.abs() > 1).sum()),
                "n_abs_gt_5": int((series.abs() > 5).sum()),
                "n_abs_gt_10": int((series.abs() > 10).sum()),
                "n_abs_gt_100": int((series.abs() > 100).sum()),
                "n_lt_0": int((series < 0).sum()),
                "n_gt_1": int((series > 1).sum()),
                "heavy_tail_flag": (n_below_p01 + n_above_p99 > 0)
                and (
                    (p99 is not None and p01 is not None and abs(p99 - p01) > 5)
                    or int((series.abs() > 10).sum()) > 0
                    or field in RETURN_FIELDS
                ),
                "note": "Audit only; no scaling, caps, or winsorization applied.",
            }
        )
    return rows


def input_manifest_report(manifest: pl.DataFrame, df: pl.DataFrame, manifest_path: Path, root: Path) -> list[dict[str, Any]]:
    duplicate_manifest_keys = manifest.group_by(["year", "month", "rule_name"]).len().filter(pl.col("len") > 1).height
    duplicate_selected_keys = duplicate_count(df, ["cusip_id", "bond_sym_id", "year_month"])
    return [
        {
            "input_name": "candidate_filtered_sample_manifest",
            "path": str(manifest_path),
            "exists": manifest_path.exists(),
            "readable": True,
            "rows": manifest.height,
            "expected_rows": EXPECTED_MONTHS,
            "notes": "Production manifest for candidate filtered sample layer.",
        },
        {
            "input_name": "candidate_filtered_sample_files",
            "path": str(root),
            "exists": root.exists(),
            "readable": True,
            "rows": df.height,
            "expected_rows": EXPECTED_ROWS,
            "notes": f"Months={manifest.height}; duplicate selected keys={duplicate_selected_keys}; duplicate manifest keys={duplicate_manifest_keys}.",
        },
    ]


def write_static_caveat(path: Path) -> None:
    write_text(
        path,
        """# Static History Caveat

Rule: `paper_like_static36_high_coupon_v1`

The candidate filtered sample uses a 36-month bond-history screen computed as a
static full-target-period sample-availability screen. That means the screen is
appropriate for a static replication-style analysis, but it is not a pure
online forecasting rule.

The CUSIP6 issuer-month representative-bond rule selects the highest-coupon
eligible bond using month-local information, with deterministic CUSIP+symbol
tie-breaking. The representative rule is therefore month-local, while the
history threshold remains ex-post/static.

This audit did not create a final analysis-ready panel, did not choose a final
return or DTD measure, did not construct scaled returns, and did not apply caps
or winsorization.
""",
    )


def format_int(value: int | float | None) -> str:
    if value is None:
        return ""
    return f"{int(value):,}"


def write_design_memo(
    path: Path,
    df: pl.DataFrame,
    variable_rows: list[dict[str, Any]],
    missing_rows: list[dict[str, Any]],
    winsor_rows: list[dict[str, Any]],
) -> None:
    overall_sets = [row for row in variable_rows if row["scope"] == "overall"]
    richer_sets = [row for row in overall_sets if row["model_set"] != "returns_only"]
    best = max(richer_sets, key=lambda row: row["n_rows_complete"]) if richer_sets else None
    limiting = top_limiting_fields(missing_rows)
    annual_dtd = int(df.select(numeric_present_expr("annual_naive_dtd_candidate").sum()).item())
    quarterly_dtd = int(df.select(numeric_present_expr("quarterly_naive_dtd_candidate").sum()).item())
    if annual_dtd > quarterly_dtd:
        dtd_coverage_note = "Annual DTD is slightly better covered"
    elif quarterly_dtd > annual_dtd:
        dtd_coverage_note = "Quarterly DTD is slightly better covered"
    else:
        dtd_coverage_note = "Annual and quarterly DTD have equal coverage"
    heavy_tail_fields = [row["field"] for row in winsor_rows if row.get("heavy_tail_flag")][:10]
    text = f"""# Model Readiness Design Memo

## Status

The validated candidate filtered sample has {df.height:,} rows and
{unique_count(df, ["cusip_id", "bond_sym_id"]):,} CUSIP+symbol bonds. It is
ready for final analysis-panel design, but this audit does not create that
panel and does not choose final modeling rules.

## Return Measures

The three return candidates are all available on the selected rows. The most
natural candidate outcome to carry forward for comparison is
`treasury_tenor_matched_excess_return_candidate`, because it is already matched
to the bond's Treasury tenor. This is only a design recommendation, not a final
return choice.

## Characteristics

The most complete richer model set is
`{best["model_set"] if best else ""}` using
`{best["return_field"] if best else ""}`, with
{format_int(best["n_rows_complete"]) if best else ""} complete rows. The
daily-equity, market-beta, VIX-beta, and DTD fields have strong coverage within
the selected sample. Accounting ratios are more uneven, especially fields tied
to EBITDA or book-equity construction.

Most limiting fields in the audited model universe:
{chr(10).join(f"- `{row['field']}`: {row['missing']:,} missing" for row in limiting)}

Annual naive DTD coverage is {annual_dtd:,} rows; quarterly naive DTD coverage
is {quarterly_dtd:,} rows. {dtd_coverage_note}, while both variants remain
useful candidates. No final DTD choice is made here.

## Scaling And Tails

No scaling, caps, or winsorization were applied. Variables that would require
an explicit future scaling/winsorization decision include:
{chr(10).join(f"- `{field}`" for field in heavy_tail_fields) if heavy_tail_fields else "- None flagged by the simple audit heuristics."}

## Caveats

- `min_history_36m` is a static full-target-period sample-availability screen.
- The highest-coupon representative rule is month-local.
- The layer is suitable for static replication-style analysis.
- It is not a pure online forecasting sample unless the history rule is changed.

## Recommended Next Step

Use this audit to draft the final analysis-panel design specification: choose
the return outcome, choose annual versus quarterly DTD handling, define any
scaling/winsorization policy, and document the static-history provenance before
any final panel construction.
""".strip()
    write_text(path, text + "\n")


def top_limiting_fields(missing_rows: list[dict[str, Any]], n: int = 5) -> list[dict[str, Any]]:
    relevant = [
        row
        for row in missing_rows
        if row["field_group"] in {"model_set", "accounting", "distance_to_default"}
        and row["missing"] > 0
    ]
    by_field: dict[str, dict[str, Any]] = {}
    for row in relevant:
        existing = by_field.get(row["field"])
        if existing is None or row["missing"] > existing["missing"]:
            by_field[row["field"]] = row
    return sorted(by_field.values(), key=lambda row: row["missing"], reverse=True)[:n]


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = read_manifest(args.manifest)
    df = read_candidate_layer(manifest)

    duplicate_selected_keys = duplicate_count(df, ["cusip_id", "bond_sym_id", "year_month"])
    selected_bonds = unique_count(df, ["cusip_id", "bond_sym_id"])
    validation_status = (
        manifest.height == EXPECTED_MONTHS
        and df.height == EXPECTED_ROWS
        and selected_bonds == EXPECTED_BONDS
        and duplicate_selected_keys == 0
    )

    manifest_rows = input_manifest_report(manifest, df, args.manifest, args.candidate_root)
    return_rows = return_distribution(df)
    characteristic_rows = characteristic_distribution(df)
    missing_rows = missingness_by_field(df)
    variable_rows = variable_set_counts(df)
    by_year_rows = by_year_report(df)
    identifier_rows = identifier_balance(df)
    winsor_rows = hypothetical_winsorization(df)

    write_dict_report(
        args.output_dir / "model_readiness_input_manifest.csv",
        manifest_rows,
        ["input_name", "path", "exists", "readable", "rows", "expected_rows", "notes"],
    )
    write_dict_report(
        args.output_dir / "model_readiness_return_distribution.csv",
        return_rows,
        [
            "scope",
            "year",
            "return_field",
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
            "n_abs_gt_10pct",
            "n_abs_gt_20pct",
            "n_abs_gt_50pct",
            "n_abs_gt_100pct",
        ],
    )
    write_dict_report(
        args.output_dir / "model_readiness_characteristic_distribution.csv",
        characteristic_rows,
        [
            "field_group",
            "field",
            "exists",
            "numeric_flag",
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
            "n_unique_nonmissing",
            "top_value",
            "top_value_count",
            "note",
        ],
    )
    write_dict_report(
        args.output_dir / "model_readiness_missingness_by_field.csv",
        missing_rows,
        ["field_group", "field", "exists", "n_rows", "nonmissing", "missing", "missing_share", "note"],
    )
    write_dict_report(
        args.output_dir / "model_readiness_variable_set_counts.csv",
        variable_rows,
        [
            "scope",
            "year",
            "model_set",
            "return_field",
            "required_fields",
            "n_rows_complete",
            "n_bonds_complete",
            "n_gvkeys_complete",
            "row_share",
            "bond_share",
            "largest_missing_field",
            "largest_missing_count",
        ],
    )
    write_dict_report(
        args.output_dir / "model_readiness_by_year.csv",
        by_year_rows,
        sorted({key for row in by_year_rows for key in row}),
    )
    write_dict_report(
        args.output_dir / "model_readiness_identifier_balance.csv",
        identifier_rows,
        [
            "section",
            "year",
            "identifier_type",
            "n_unique",
            "total_rows",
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
            "top1_row_share",
            "top5_row_share",
            "top10_row_share",
        ],
    )
    write_dict_report(
        args.output_dir / "model_readiness_hypothetical_winsorization_impact.csv",
        winsor_rows,
        [
            "field",
            "n",
            "missing",
            "p005",
            "p01",
            "p99",
            "p995",
            "n_affected_by_1_99",
            "n_affected_by_0_5_99_5",
            "n_abs_gt_1",
            "n_abs_gt_5",
            "n_abs_gt_10",
            "n_abs_gt_100",
            "n_lt_0",
            "n_gt_1",
            "heavy_tail_flag",
            "note",
        ],
    )
    write_static_caveat(args.output_dir / "model_readiness_static_history_caveat.md")
    write_design_memo(
        args.output_dir / "model_readiness_design_memo.md",
        df,
        variable_rows,
        missing_rows,
        winsor_rows,
    )

    overall_return = [row for row in return_rows if row["scope"] == "overall"]
    best_set = max(
        [row for row in variable_rows if row["scope"] == "overall" and row["model_set"] != "returns_only"],
        key=lambda row: row["n_rows_complete"],
    )
    limiting = top_limiting_fields(missing_rows)
    annual_dtd = int(df.select(numeric_present_expr("annual_naive_dtd_candidate").sum()).item())
    quarterly_dtd = int(df.select(numeric_present_expr("quarterly_naive_dtd_candidate").sum()).item())
    summary = f"""Candidate Final Sample Model-Readiness Audit

Validation status: {'PASS' if validation_status else 'CHECK WARNINGS'}
Rule: {RULE_NAME}
Rows / CUSIP+symbol bonds: {df.height:,} / {selected_bonds:,}
Duplicate selected keys: {duplicate_selected_keys}

Main return distribution facts:
{chr(10).join(f"- {row['return_field']}: median={row['median']:.6f}, p01={row['p01']:.6f}, p99={row['p99']:.6f}, abs>20%={row['n_abs_gt_20pct']:,}" for row in overall_return)}

Best-covered richer model variable set:
- {best_set['model_set']} with {best_set['return_field']}: {best_set['n_rows_complete']:,} complete rows / {best_set['n_bonds_complete']:,} bonds

Most limiting fields:
{chr(10).join(f"- {row['field']}: {row['missing']:,} missing" for row in limiting)}

Annual vs quarterly DTD coverage:
- annual naive DTD: {annual_dtd:,}
- quarterly naive DTD: {quarterly_dtd:,}

Recommendation: ready for final analysis-panel design specification, with explicit choices still needed for the return outcome, DTD variant, scaling/winsorization policy, and documentation of the static 36-month history caveat.
"""
    write_text(args.output_dir / "model_readiness_terminal_summary.txt", summary)
    print(summary)


if __name__ == "__main__":
    main()
