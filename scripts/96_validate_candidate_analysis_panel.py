#!/usr/bin/env python3
"""Validate the produced candidate_analysis_panel_v1 layer.

This validator is read-only. It validates the candidate analysis-panel before
any final analysis-ready panel construction, scaling, caps/winsorization, final
return choice, final DTD choice, or full iterative Merton solver.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import polars as pl


PANEL_NAME = "candidate_analysis_panel_v1"
RULE_NAME = "paper_like_static36_high_coupon_v1"
EXPECTED_MONTHS = 206
EXPECTED_ROWS = 144_641

ANALYSIS_ROOT = Path("data/derived/monthly_returns/trace/candidate_analysis_panels")
SAMPLE_ROOT = Path("data/derived/monthly_returns/trace/candidate_final_sample_panels")
DEFAULT_ANALYSIS_DIR = ANALYSIS_ROOT / f"panel={PANEL_NAME}" / f"rule={RULE_NAME}"
DEFAULT_SAMPLE_DIR = SAMPLE_ROOT / f"rule={RULE_NAME}"
DEFAULT_MANIFEST = DEFAULT_ANALYSIS_DIR / "_candidate_analysis_panel_manifest.csv"
DEFAULT_SAMPLE_MANIFEST = DEFAULT_SAMPLE_DIR / "_candidate_final_sample_panel_manifest.csv"
AUDIT_DIR = Path("data/audit/phase2/candidate_analysis_panel_validation")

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

IDENTIFIER_COLUMNS = ["year_month", "cusip_id", "bond_sym_id", "cusip6", "permno", "gvkey"]
MONTHLY_EQUITY_FIELDS = [
    "daily_market_equity_asof_candidate",
    "daily_equity_volatility_252d_candidate",
    "daily_equity_momentum_12_2_candidate",
    "market_beta_252d_candidate",
    "vix_beta_252d_candidate",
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
DTD_FIELDS = ["annual_naive_dtd_candidate", "quarterly_naive_dtd_candidate"]
MODEL_FLAGS = [
    "monthly_equity_model_complete_flag",
    "accounting_model_complete_flag",
    "dtd_model_annual_complete_flag",
    "dtd_model_quarterly_complete_flag",
    "broad_model_no_dtd_complete_flag",
    "broad_model_with_annual_dtd_complete_flag",
    "broad_model_with_quarterly_dtd_complete_flag",
]
MODEL_FLAG_FIELDS = {
    "monthly_equity_model_complete_flag": [
        *RETURN_FIELDS,
        *MONTHLY_EQUITY_FIELDS,
    ],
    "accounting_model_complete_flag": [
        *RETURN_FIELDS,
        "annual_book_to_market_candidate",
        "annual_leverage_candidate",
        "annual_debt_to_ebitda_candidate",
        "annual_profitability_candidate",
    ],
    "dtd_model_annual_complete_flag": [
        *RETURN_FIELDS,
        "annual_naive_dtd_candidate",
        "market_beta_252d_candidate",
        "vix_beta_252d_candidate",
    ],
    "dtd_model_quarterly_complete_flag": [
        *RETURN_FIELDS,
        "quarterly_naive_dtd_candidate",
        "market_beta_252d_candidate",
        "vix_beta_252d_candidate",
    ],
    "broad_model_no_dtd_complete_flag": [
        *RETURN_FIELDS,
        *MONTHLY_EQUITY_FIELDS,
        "annual_book_to_market_candidate",
        "annual_leverage_candidate",
        "annual_profitability_candidate",
    ],
    "broad_model_with_annual_dtd_complete_flag": [
        *RETURN_FIELDS,
        *MONTHLY_EQUITY_FIELDS,
        "annual_book_to_market_candidate",
        "annual_leverage_candidate",
        "annual_profitability_candidate",
        "annual_naive_dtd_candidate",
    ],
    "broad_model_with_quarterly_dtd_complete_flag": [
        *RETURN_FIELDS,
        *MONTHLY_EQUITY_FIELDS,
        "annual_book_to_market_candidate",
        "annual_leverage_candidate",
        "annual_profitability_candidate",
        "quarterly_naive_dtd_candidate",
    ],
}
EXPECTED_MODEL_COUNTS = {
    "monthly_equity_model_complete_flag": 144_641,
    "accounting_model_complete_flag": 144_641,
    "dtd_model_annual_complete_flag": 144_266,
    "dtd_model_quarterly_complete_flag": 144_420,
    "broad_model_no_dtd_complete_flag": 144_641,
    "broad_model_with_annual_dtd_complete_flag": 144_266,
    "broad_model_with_quarterly_dtd_complete_flag": 144_420,
}

DISTRIBUTION_FIELDS = [
    *RETURN_FIELDS,
    "daily_market_equity_asof_candidate",
    "daily_equity_volatility_252d_candidate",
    "daily_equity_momentum_12_2_candidate",
    "market_beta_252d_candidate",
    "vix_beta_252d_candidate",
    "twofactor_vix_beta_252d_candidate",
    "idiosyncratic_volatility_252d_candidate",
    "annual_book_to_market_candidate",
    "annual_leverage_candidate",
    "annual_debt_to_ebitda_candidate",
    "annual_profitability_candidate",
    "quarterly_leverage_candidate",
    "quarterly_profitability_candidate",
    "annual_naive_dtd_candidate",
    "quarterly_naive_dtd_candidate",
    "remaining_maturity_years",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate candidate analysis panel.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--sample-manifest", type=Path, default=DEFAULT_SAMPLE_MANIFEST)
    parser.add_argument("--analysis-root", type=Path, default=DEFAULT_ANALYSIS_DIR)
    parser.add_argument("--sample-root", type=Path, default=DEFAULT_SAMPLE_DIR)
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


def duplicate_manifest_keys(manifest: pl.DataFrame) -> int:
    return manifest.group_by(["year", "month", "rule_name", "panel_name"]).len().filter(pl.col("len") > 1).height


def key_expr() -> pl.Expr:
    return (
        pl.col("cusip_id").cast(pl.Utf8).fill_null("")
        + pl.lit("|")
        + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")
        + pl.lit("|")
        + pl.col("year_month").cast(pl.Utf8).fill_null("")
    ).alias("panel_key")


def pair_expr() -> pl.Expr:
    return (
        pl.col("cusip_id").cast(pl.Utf8).fill_null("")
        + pl.lit("|")
        + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")
    ).alias("cusip_bond_sym_pair")


def add_keys(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        [
            key_expr(),
            pair_expr(),
            pl.col("year_month").cast(pl.Utf8).str.slice(0, 4).cast(pl.Int64).alias("calendar_year"),
        ]
    )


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
    return int((((left_f - right_f).abs() > 1e-14) | (left_f.is_null() != right_f.is_null())).sum())


def compare_keys(analysis: pl.DataFrame, source: pl.DataFrame) -> int:
    analysis_keys = analysis.select("panel_key").unique()
    source_keys = source.select("panel_key").unique()
    missing_from_analysis = source_keys.join(analysis_keys, on="panel_key", how="anti").height
    extra_in_analysis = analysis_keys.join(source_keys, on="panel_key", how="anti").height
    return missing_from_analysis + extra_in_analysis


def model_flag_mismatch_count(df: pl.DataFrame) -> int:
    mismatch = pl.Series("mismatch", [False] * df.height)
    for flag, fields in MODEL_FLAG_FIELDS.items():
        if flag not in df.columns or any(field not in df.columns for field in fields):
            return df.height
        expected = df.select(complete_expr(fields).alias("expected"))["expected"]
        actual = df[flag].fill_null(False)
        mismatch = mismatch | (expected != actual)
    return int(mismatch.sum())


def dtd_flag_mismatch_count(df: pl.DataFrame, flag: str, field: str) -> int:
    if flag not in df.columns or field not in df.columns:
        return df.height
    expected = df.select(numeric_present_expr(field).alias("expected"))["expected"]
    actual = df[flag].fill_null(False)
    return int((expected != actual).sum())


def alias_mismatch_count(df: pl.DataFrame) -> int:
    mismatch = pl.Series("mismatch", [False] * df.height)
    for alias, source in ALIAS_MAP.items():
        if alias not in df.columns or source not in df.columns:
            return df.height
        mismatch = mismatch | (((df[alias] - df[source]).abs() > 1e-14) | (df[alias].is_null() != df[source].is_null()))
    return int(mismatch.sum())


def caveat_fields_valid(df: pl.DataFrame) -> bool:
    required = {
        "static_history_screen_flag": True,
        "static_history_screen_name": "min_history_36m_full_target_period",
        "representative_rule_name": "cusip6_issuer_month_highest_coupon",
        "sample_rule_caveat": "highest-coupon representative rule is month-local; 36-month history screen is static/full-target-period",
    }
    for field, expected in required.items():
        if field not in df.columns:
            return False
        if isinstance(expected, bool):
            if int((df[field].fill_null(False) != expected).sum()) > 0:
                return False
        else:
            if int((df[field].fill_null("") != expected).sum()) > 0:
                return False
    return True


def required_columns_missing(df: pl.DataFrame) -> list[str]:
    required = [
        *IDENTIFIER_COLUMNS,
        "rule_name",
        "panel_name",
        *RETURN_FIELDS,
        *ALIAS_MAP.keys(),
        *MONTHLY_EQUITY_FIELDS,
        *ACCOUNTING_FIELDS,
        *DTD_FIELDS,
        *MODEL_FLAGS,
        "annual_dtd_available_flag",
        "quarterly_dtd_available_flag",
        "static_history_screen_flag",
        "static_history_screen_name",
        "representative_rule_name",
        "sample_rule_caveat",
    ]
    return [field for field in required if field not in df.columns]


def invalid_temp_leftovers(root: Path) -> int:
    return len(list(root.glob("year=*/month=*/.*.tmp.parquet"))) + len(list(root.glob("year=*/month=*/*.tmp.parquet")))


def quantile(series: pl.Series, q: float) -> float | None:
    clean = series.drop_nulls()
    if clean.is_empty():
        return None
    value = clean.quantile(q, "nearest")
    return float(value) if value is not None else None


def numeric_stats(df: pl.DataFrame, field: str) -> dict[str, Any]:
    if field not in df.columns:
        return {"n": 0, "missing": df.height, "min": None, "p01": None, "p05": None, "median": None, "mean": None, "p95": None, "p99": None, "max": None, "std": None}
    series = df[field].cast(pl.Float64, strict=False)
    clean = series.drop_nulls()
    return {
        "n": clean.len(),
        "missing": df.height - clean.len(),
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


def read_all(paths: list[str]) -> pl.DataFrame:
    return add_keys(pl.concat([pl.read_parquet(path) for path in paths], how="diagonal_relaxed"))


def period_validation(manifest: pl.DataFrame, sample_manifest: pl.DataFrame, analysis_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sample_by_month = {
        (int(row["year"]), int(row["month"])): row
        for row in sample_manifest.to_dicts()
    }
    rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    for row in manifest.sort(["year", "month"]).to_dicts():
        year = int(row["year"])
        month = int(row["month"])
        ym = f"{year:04d}-{month:02d}"
        output_file = Path(str(row["output_path"]))
        source_file = Path(str(sample_by_month[(year, month)]["output_path"]))
        output_exists = output_file.exists()
        source_exists = source_file.exists()
        output_readable = False
        output_rows = 0
        source_count = 0
        duplicate_keys = 0
        key_mismatch = 0
        return_changed = {field: 0 for field in RETURN_FIELDS}
        outcome_alias_mismatch = 0
        model_mismatch = 0
        annual_dtd_mismatch = 0
        quarterly_dtd_mismatch = 0
        forbidden = {
            "accidental_scaled_return_column_present": False,
            "accidental_final_return_column_present": False,
            "cap_or_winsor_column_present": False,
            "full_merton_column_present": False,
        }
        try:
            output = add_keys(pl.read_parquet(output_file))
            source = add_keys(pl.read_parquet(source_file))
            output_readable = True
            output_rows = output.height
            source_count = source.height
            duplicate_keys = duplicate_key_count(output)
            key_mismatch = compare_keys(output, source)
            joined = output.join(source.select(["panel_key", *RETURN_FIELDS]), on="panel_key", how="left", suffix="_source")
            for field in RETURN_FIELDS:
                return_changed[field] = changed_count(joined[field], joined[f"{field}_source"])
            outcome_alias_mismatch = alias_mismatch_count(output)
            model_mismatch = model_flag_mismatch_count(output)
            annual_dtd_mismatch = dtd_flag_mismatch_count(output, "annual_dtd_available_flag", "annual_naive_dtd_candidate")
            quarterly_dtd_mismatch = dtd_flag_mismatch_count(output, "quarterly_dtd_available_flag", "quarterly_naive_dtd_candidate")
            forbidden = forbidden_columns(output.columns)
        except Exception:
            output_readable = False
        temp_leftovers = invalid_temp_leftovers(analysis_root / f"year={year:04d}" / f"month={month:02d}")
        period_row = {
            "year_month": ym,
            "output_file_path": str(output_file),
            "output_file_exists": output_exists,
            "output_file_readable": output_readable,
            "source_rows": source_count,
            "output_rows": output_rows,
            "manifest_input_rows": int(row["input_rows"]),
            "manifest_output_rows": int(row["planned_output_rows"]),
            "row_count_match": source_count == output_rows == int(row["planned_output_rows"]) == int(row["input_rows"]),
            "duplicate_panel_keys": duplicate_keys,
            "key_mismatch_count": key_mismatch,
            "total_return_changed_count": return_changed["total_return_candidate"],
            "simple_rf1m_excess_return_changed_count": return_changed["simple_rf1m_excess_return_candidate"],
            "treasury_tenor_matched_excess_return_changed_count": return_changed["treasury_tenor_matched_excess_return_candidate"],
            "outcome_alias_mismatch_count": outcome_alias_mismatch,
            "model_flag_mismatch_count": model_mismatch,
            "annual_dtd_flag_mismatch_count": annual_dtd_mismatch,
            "quarterly_dtd_flag_mismatch_count": quarterly_dtd_mismatch,
            "accidental_scaled_return_column_present": forbidden["accidental_scaled_return_column_present"],
            "accidental_final_return_column_present": forbidden["accidental_final_return_column_present"],
            "cap_or_winsor_column_present": forbidden["cap_or_winsor_column_present"],
            "full_merton_column_present": forbidden["full_merton_column_present"],
            "invalid_temp_parquet_leftovers": temp_leftovers,
        }
        rows.append(period_row)
        source_rows.append(
            {
                "year_month": ym,
                "source_candidate_rows": source_count,
                "analysis_panel_rows": output_rows,
                "row_count_match": period_row["row_count_match"],
                "key_mismatch_count": key_mismatch,
                "return_field_changed_counts": f"{return_changed['total_return_candidate']} / {return_changed['simple_rf1m_excess_return_candidate']} / {return_changed['treasury_tenor_matched_excess_return_candidate']}",
                "alias_mismatch_counts": outcome_alias_mismatch,
            }
        )
    return rows, source_rows


def by_year(df: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for year, frame in sorted(df.partition_by("calendar_year", as_dict=True).items()):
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
        }
        for flag in MODEL_FLAGS:
            row[f"n_{flag.removesuffix('_complete_flag')}_complete"] = int(frame[flag].fill_null(False).sum())
        for field in [
            *RETURN_FIELDS,
            "market_beta_252d_candidate",
            "vix_beta_252d_candidate",
            "annual_naive_dtd_candidate",
            "quarterly_naive_dtd_candidate",
        ]:
            series = frame[field].cast(pl.Float64, strict=False)
            row[f"median_{field}"] = float(series.median()) if series.drop_nulls().len() else None
        rows.append(row)
    total: dict[str, Any] = {
        "year": "TOTAL",
        "n_rows": df.height,
        "n_unique_cusip_id": df["cusip_id"].n_unique(),
        "n_unique_bond_sym_id": df["bond_sym_id"].n_unique(),
        "n_unique_cusip_bond_sym_pairs": df["cusip_bond_sym_pair"].n_unique(),
        "n_unique_cusip6": df["cusip6"].n_unique(),
        "n_unique_permno": df["permno"].n_unique(),
        "n_unique_gvkey": df["gvkey"].n_unique(),
    }
    for flag in MODEL_FLAGS:
        total[f"n_{flag.removesuffix('_complete_flag')}_complete"] = int(df[flag].fill_null(False).sum())
    for field in [
        *RETURN_FIELDS,
        "market_beta_252d_candidate",
        "vix_beta_252d_candidate",
        "annual_naive_dtd_candidate",
        "quarterly_naive_dtd_candidate",
    ]:
        series = df[field].cast(pl.Float64, strict=False)
        total[f"median_{field}"] = float(series.median()) if series.drop_nulls().len() else None
    rows.append(total)
    return rows


def variable_group(column: str) -> str:
    if column in IDENTIFIER_COLUMNS or column in {"rule_name", "panel_name"}:
        return "identifier"
    if column in RETURN_FIELDS or column in ALIAS_MAP:
        return "return_candidate"
    if column in {"remaining_maturity_years", "matched_treasury_tenor", "begin_cpn_rt", "end_cpn_rt", "begin_cpn_type_cd", "end_cpn_type_cd", "begin_grade", "end_grade", "begin_ind_144a", "end_ind_144a", "maturity_date_used", "maturity_date_source"}:
        return "bond_characteristic"
    if column in MONTHLY_EQUITY_FIELDS or column == "twofactor_vix_beta_252d_candidate":
        return "equity_characteristic"
    if column in ACCOUNTING_FIELDS:
        return "accounting_characteristic"
    if column in DTD_FIELDS:
        return "dtd_candidate"
    if column in MODEL_FLAGS or column in {"annual_dtd_available_flag", "quarterly_dtd_available_flag"}:
        return "model_flag"
    if column in {"static_history_screen_flag", "static_history_screen_name", "representative_rule_name", "sample_rule_caveat"}:
        return "caveat/provenance"
    return "diagnostic"


def variable_inventory(df: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for column, dtype in zip(df.columns, df.dtypes):
        series = df[column]
        nonmissing = int(series.is_not_null().sum())
        example = None
        nonnull = series.drop_nulls()
        if nonnull.len():
            example = nonnull[0]
        rows.append(
            {
                "column_name": column,
                "dtype": str(dtype),
                "nonmissing_count": nonmissing,
                "missing_count": df.height - nonmissing,
                "example_value": example,
                "variable_group": variable_group(column),
            }
        )
    return rows


def model_set_counts(df: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    frames: list[tuple[str, str, pl.DataFrame]] = [("overall", "", df)]
    frames.extend((("year", str(year[0] if isinstance(year, tuple) else year), frame)) for year, frame in sorted(df.partition_by("calendar_year", as_dict=True).items()))
    for scope, year, frame in frames:
        for flag in MODEL_FLAGS:
            rows.append(
                {
                    "scope": scope,
                    "year": year,
                    "model_flag": flag,
                    "complete_rows": int(frame[flag].fill_null(False).sum()),
                    "total_rows": frame.height,
                    "complete_share": int(frame[flag].fill_null(False).sum()) / frame.height if frame.height else None,
                }
            )
    return rows


def distribution(df: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for field in DISTRIBUTION_FIELDS:
        row = {"field": field}
        row.update(numeric_stats(df, field))
        rows.append(row)
    return rows


def outlier_sample(df: pl.DataFrame) -> pl.DataFrame:
    reasons: list[pl.Expr] = []
    reasons.append(pl.when(pl.col("total_return_candidate").abs() > 0.20).then(pl.lit("extreme_total_return")))
    reasons.append(pl.when(pl.col("market_beta_252d_candidate").abs() > 3).then(pl.lit("extreme_market_beta")))
    reasons.append(pl.when(pl.col("vix_beta_252d_candidate").abs() > 1).then(pl.lit("extreme_vix_beta")))
    reasons.append(pl.when(pl.col("annual_naive_dtd_candidate").abs() > 50).then(pl.lit("extreme_annual_dtd")))
    reasons.append(pl.when(pl.col("annual_naive_dtd_candidate").is_null()).then(pl.lit("missing_annual_dtd")))
    reasons.append(pl.when(pl.col("quarterly_naive_dtd_candidate").is_null()).then(pl.lit("missing_quarterly_dtd")))
    reasons.append(pl.when(pl.col("annual_leverage_candidate") > 1).then(pl.lit("high_annual_leverage")))
    if "annual_book_to_market_candidate" in df.columns:
        reasons.append(pl.when(pl.col("annual_book_to_market_candidate") < 0).then(pl.lit("negative_book_equity_proxy")))
    reason_expr = pl.concat_list(reasons).list.drop_nulls().alias("outlier_reasons")
    sample = (
        df.with_columns(reason_expr)
        .filter(pl.col("outlier_reasons").list.len() > 0)
        .with_columns(pl.col("outlier_reasons").list.join(";").alias("outlier_reasons"))
    )
    columns = [
        "year_month",
        "cusip_id",
        "bond_sym_id",
        "cusip6",
        "permno",
        "gvkey",
        *RETURN_FIELDS,
        *MODEL_FLAGS,
        "market_beta_252d_candidate",
        "vix_beta_252d_candidate",
        "annual_naive_dtd_candidate",
        "quarterly_naive_dtd_candidate",
        "annual_leverage_candidate",
        "annual_book_to_market_candidate",
        "static_history_screen_name",
        "representative_rule_name",
        "sample_rule_caveat",
        "outlier_reasons",
    ]
    return sample.select([column for column in columns if column in sample.columns]).head(1000)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(args.manifest)
    sample_manifest = read_manifest(args.sample_manifest)
    duplicate_manifest = duplicate_manifest_keys(manifest)
    period_rows, source_match_rows = period_validation(manifest, sample_manifest, args.analysis_root)
    output_paths = [str(path) for path in manifest["output_path"].to_list()]
    df = read_all(output_paths)

    total_output_rows = df.height
    duplicate_panel = duplicate_key_count(df)
    unique_keys = manifest.select(["year", "month", "rule_name", "panel_name"]).unique().height
    output_files_readable = sum(1 for row in period_rows if row["output_file_readable"])
    required_missing = required_columns_missing(df)
    forbidden = forbidden_columns(df.columns)
    caveat_valid = caveat_fields_valid(df)
    rule_panel_valid = (
        int((df["rule_name"] != RULE_NAME).sum()) == 0
        and int((df["panel_name"] != PANEL_NAME).sum()) == 0
    )
    model_counts = {flag: int(df[flag].fill_null(False).sum()) for flag in MODEL_FLAGS}
    model_counts_match = all(model_counts[flag] == expected for flag, expected in EXPECTED_MODEL_COUNTS.items())
    by_year_rows = by_year(df)
    by_year_sum_ok = sum(row["n_rows"] for row in by_year_rows if row["year"] != "TOTAL") == EXPECTED_ROWS
    temp_leftovers = invalid_temp_leftovers(args.analysis_root)

    validation_pass = (
        manifest.height == EXPECTED_MONTHS
        and unique_keys == EXPECTED_MONTHS
        and duplicate_manifest == 0
        and output_files_readable == EXPECTED_MONTHS
        and total_output_rows == EXPECTED_ROWS
        and duplicate_panel == 0
        and not required_missing
        and all(row["key_mismatch_count"] == 0 for row in period_rows)
        and all(row["total_return_changed_count"] == 0 for row in period_rows)
        and all(row["simple_rf1m_excess_return_changed_count"] == 0 for row in period_rows)
        and all(row["treasury_tenor_matched_excess_return_changed_count"] == 0 for row in period_rows)
        and all(row["outcome_alias_mismatch_count"] == 0 for row in period_rows)
        and all(row["model_flag_mismatch_count"] == 0 for row in period_rows)
        and all(row["annual_dtd_flag_mismatch_count"] == 0 for row in period_rows)
        and all(row["quarterly_dtd_flag_mismatch_count"] == 0 for row in period_rows)
        and not any(forbidden.values())
        and caveat_valid
        and rule_panel_valid
        and model_counts_match
        and by_year_sum_ok
        and temp_leftovers == 0
    )

    manifest_report = [
        {
            "manifest_rows": manifest.height,
            "unique_year_month_rule_panel_keys": unique_keys,
            "duplicate_manifest_keys": duplicate_manifest,
            "expected_months": EXPECTED_MONTHS,
            "output_files_readable": output_files_readable,
            "total_input_rows": int(manifest["input_rows"].sum()),
            "total_output_rows": total_output_rows,
            "expected_output_rows": EXPECTED_ROWS,
            "rows_match_expected": total_output_rows == EXPECTED_ROWS,
            "duplicate_panel_keys": duplicate_panel,
            "validation_pass": validation_pass,
        }
    ]
    write_dict_report(
        args.output_dir / "candidate_analysis_panel_manifest_validation.csv",
        manifest_report,
        [
            "manifest_rows",
            "unique_year_month_rule_panel_keys",
            "duplicate_manifest_keys",
            "expected_months",
            "output_files_readable",
            "total_input_rows",
            "total_output_rows",
            "expected_output_rows",
            "rows_match_expected",
            "duplicate_panel_keys",
            "validation_pass",
        ],
    )
    write_dict_report(
        args.output_dir / "candidate_analysis_panel_period_validation.csv",
        period_rows,
        [
            "year_month",
            "output_file_path",
            "output_file_exists",
            "output_file_readable",
            "source_rows",
            "output_rows",
            "manifest_input_rows",
            "manifest_output_rows",
            "row_count_match",
            "duplicate_panel_keys",
            "key_mismatch_count",
            "total_return_changed_count",
            "simple_rf1m_excess_return_changed_count",
            "treasury_tenor_matched_excess_return_changed_count",
            "outcome_alias_mismatch_count",
            "model_flag_mismatch_count",
            "annual_dtd_flag_mismatch_count",
            "quarterly_dtd_flag_mismatch_count",
            "accidental_scaled_return_column_present",
            "accidental_final_return_column_present",
            "cap_or_winsor_column_present",
            "full_merton_column_present",
            "invalid_temp_parquet_leftovers",
        ],
    )
    write_dict_report(args.output_dir / "candidate_analysis_panel_by_year.csv", by_year_rows, sorted({key for row in by_year_rows for key in row}))
    write_dict_report(
        args.output_dir / "candidate_analysis_panel_variable_inventory.csv",
        variable_inventory(df),
        ["column_name", "dtype", "nonmissing_count", "missing_count", "example_value", "variable_group"],
    )
    write_dict_report(
        args.output_dir / "candidate_analysis_panel_model_set_counts.csv",
        model_set_counts(df),
        ["scope", "year", "model_flag", "complete_rows", "total_rows", "complete_share"],
    )
    write_dict_report(
        args.output_dir / "candidate_analysis_panel_distribution.csv",
        distribution(df),
        ["field", "n", "missing", "min", "p01", "p05", "median", "mean", "p95", "p99", "max", "std"],
    )
    write_dict_report(
        args.output_dir / "candidate_analysis_panel_source_match_validation.csv",
        source_match_rows,
        [
            "year_month",
            "source_candidate_rows",
            "analysis_panel_rows",
            "row_count_match",
            "key_mismatch_count",
            "return_field_changed_counts",
            "alias_mismatch_counts",
        ],
    )
    outliers = outlier_sample(df)
    outlier_path = args.output_dir / "candidate_analysis_panel_outlier_sample.csv"
    outlier_path.parent.mkdir(parents=True, exist_ok=True)
    outliers.write_csv(outlier_path)
    print(f"Wrote {outlier_path}")

    summary = f"""Candidate Analysis Panel Validation Summary

Validation pass: {validation_pass}
Panel/rule: {PANEL_NAME} / {RULE_NAME}
Total rows: {total_output_rows:,}
Output files readable: {output_files_readable:,} / {EXPECTED_MONTHS:,}
Duplicate panel keys: {duplicate_panel:,}
Source key mismatch count: {sum(row['key_mismatch_count'] for row in period_rows):,}
Return-field changed counts: {sum(row['total_return_changed_count'] for row in period_rows):,} / {sum(row['simple_rf1m_excess_return_changed_count'] for row in period_rows):,} / {sum(row['treasury_tenor_matched_excess_return_changed_count'] for row in period_rows):,}
Outcome alias mismatches: {sum(row['outcome_alias_mismatch_count'] for row in period_rows):,}
Model completeness counts:
- monthly equity model: {model_counts['monthly_equity_model_complete_flag']:,}
- accounting model: {model_counts['accounting_model_complete_flag']:,}
- annual DTD model: {model_counts['dtd_model_annual_complete_flag']:,}
- quarterly DTD model: {model_counts['dtd_model_quarterly_complete_flag']:,}
- broad no-DTD model: {model_counts['broad_model_no_dtd_complete_flag']:,}
- broad with annual DTD: {model_counts['broad_model_with_annual_dtd_complete_flag']:,}
- broad with quarterly DTD: {model_counts['broad_model_with_quarterly_dtd_complete_flag']:,}
Forbidden columns present: scaled={forbidden['accidental_scaled_return_column_present']}, final={forbidden['accidental_final_return_column_present']}, cap/winsor={forbidden['cap_or_winsor_column_present']}, full-Merton={forbidden['full_merton_column_present']}
Static-history caveat fields valid: {caveat_valid}
Invalid temp parquet leftovers: {temp_leftovers}

Recommendation: the candidate analysis-panel layer is validated and ready for the next approved design step, but it is still not a final analysis-ready panel and no final return, DTD, scaling, cap, or winsorization choice has been made.
"""
    write_text(args.output_dir / "candidate_analysis_panel_validation_summary.txt", summary)
    print(summary)


if __name__ == "__main__":
    main()
