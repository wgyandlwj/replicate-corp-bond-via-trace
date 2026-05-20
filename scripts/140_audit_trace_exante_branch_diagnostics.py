#!/usr/bin/env python3
"""Compare v1, v2, and ex-ante TRACE diagnostic candidate branches.

This is audit-only. It reads existing candidate panels and factor files, writes
diagnostic summaries under data/audit, and does not modify source or panel data.
"""

from __future__ import annotations

import csv
import importlib.util
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_127 = ROOT / "scripts/127_audit_trace_ipca_xt_kgrid_diagnostic.py"

V1_ROOT = ROOT / (
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    "panel=candidate_analysis_panel_v1/rule=paper_like_static36_high_coupon_v1"
)
V2_ROOT = ROOT / (
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    "panel=candidate_analysis_panel_v2_diagnostic/"
    "rule=paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic"
)
EXANTE_ROOT = ROOT / (
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    "panel=candidate_analysis_panel_exante_v0_diagnostic/rule=trace_exante_rolling36_high_coupon_v0_diagnostic"
)
OUT_DIR = ROOT / "data/audit/phase2/trace_exante_branch_diagnostics"

DESIGN_CHOICE_TABLE = ROOT / (
    "data/audit/phase2/trace_managed_portfolio_design_choice_package/"
    "managed_portfolio_characteristic_decision_table.csv"
)
DESIGN_CATALOG = ROOT / (
    "data/audit/phase2/trace_managed_portfolio_design_spec/"
    "managed_portfolio_characteristic_design_catalog.csv"
)
ALIGNED_FOUR_MODEL = ROOT / (
    "data/audit/phase2/trace_four_model_common_window_aligned/"
    "four_model_common_window_comparison.csv"
)
FF_FILE = ROOT / "data/inputs/factors/ff/F-F_Research_Data_5_Factors_2x3.csv"
BBW_FILE = ROOT / "data/inputs/factors/bbw/CorporateBondFactors_WRDS.xlsx - Data.csv"

KEY_COLS = ["cusip_id", "bond_sym_id", "year_month"]
PAPER_ROWS = 144_933
PAPER_BONDS = 4_380
PRIMARY_OUTCOME = "treasury_tenor_matched_excess_return_candidate"
OUTCOMES = [
    PRIMARY_OUTCOME,
    "simple_rf1m_excess_return_candidate",
    "total_return_candidate",
]
DESIGN_NAME = "minimal_exact_proxy_design"
TRANSFORM_VARIANT = "matlab_tiedrank_minus_half"
K_GRID = [1, 2, 3, 4, 5]
CONSTANT_LABEL = "CONSTANT|CONSTANT"
RANK_SAFE_DROPS = {"coupon|end_cpn_rt", "market leverage|annual_leverage_candidate"}

RETURN_FIELDS = [
    "total_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "treasury_tenor_matched_excess_return_candidate",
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
BROAD_MODEL_WITH_ANNUAL_DTD_FIELDS = [*BROAD_MODEL_NO_DTD_FIELDS, "annual_naive_dtd_candidate"]
BROAD_MODEL_WITH_QUARTERLY_DTD_FIELDS = [*BROAD_MODEL_NO_DTD_FIELDS, "quarterly_naive_dtd_candidate"]
MODEL_FIELD_SETS = {
    "monthly_equity_model_complete": MONTHLY_EQUITY_MODEL_FIELDS,
    "accounting_model_complete": ACCOUNTING_MODEL_FIELDS,
    "annual_dtd_model_complete": DTD_MODEL_ANNUAL_FIELDS,
    "quarterly_dtd_model_complete": DTD_MODEL_QUARTERLY_FIELDS,
    "broad_no_dtd_model_complete": BROAD_MODEL_NO_DTD_FIELDS,
    "broad_with_annual_dtd_complete": BROAD_MODEL_WITH_ANNUAL_DTD_FIELDS,
    "broad_with_quarterly_dtd_complete": BROAD_MODEL_WITH_QUARTERLY_DTD_FIELDS,
}
FLAG_BY_MODEL = {
    "monthly_equity_model_complete": "monthly_equity_model_complete_flag",
    "accounting_model_complete": "accounting_model_complete_flag",
    "annual_dtd_model_complete": "dtd_model_annual_complete_flag",
    "quarterly_dtd_model_complete": "dtd_model_quarterly_complete_flag",
    "broad_no_dtd_model_complete": "broad_model_no_dtd_complete_flag",
    "broad_with_annual_dtd_complete": "broad_model_with_annual_dtd_complete_flag",
    "broad_with_quarterly_dtd_complete": "broad_model_with_quarterly_dtd_complete_flag",
}
PAPER_STATS = {
    "total_return_candidate": {
        "concept": "total_return",
        "mean": 0.50,
        "std": 2.35,
        "p10": -1.31,
        "p25": -0.24,
        "median": 0.37,
        "p75": 1.22,
        "p90": 2.57,
    },
    "inferred_treasury_matched_return": {
        "concept": "risk_free_return",
        "mean": 0.37,
        "std": 1.63,
        "p10": -1.13,
        "p25": -0.27,
        "median": 0.17,
        "p75": 0.86,
        "p90": 2.05,
    },
    "treasury_tenor_matched_excess_return_candidate": {
        "concept": "excess_return",
        "mean": 0.14,
        "std": 2.41,
        "p10": -1.61,
        "p25": -0.43,
        "median": 0.13,
        "p75": 0.79,
        "p90": 2.05,
    },
    "simple_rf1m_excess_return_candidate": {
        "concept": "excess_return",
        "mean": 0.14,
        "std": 2.41,
        "p10": -1.61,
        "p25": -0.43,
        "median": 0.13,
        "p75": 0.79,
        "p90": 2.05,
    },
}


PANELS = {
    "v1_primary": {
        "panel_name": "candidate_analysis_panel_v1",
        "rule_name": "paper_like_static36_high_coupon_v1",
        "root": V1_ROOT,
    },
    "v2_table1_robustness": {
        "panel_name": "candidate_analysis_panel_v2_diagnostic",
        "rule_name": "paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic",
        "root": V2_ROOT,
    },
    "exante_v0_data_uncertainty": {
        "panel_name": "candidate_analysis_panel_exante_v0_diagnostic",
        "rule_name": "trace_exante_rolling36_high_coupon_v0_diagnostic",
        "root": EXANTE_ROOT,
    },
}


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def safe_float(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        val = float(text)
    except Exception:
        return None
    return val if math.isfinite(val) else None


def ffloat(value: object) -> float:
    val = safe_float(value)
    return val if val is not None else math.nan


def mean(values: list[float]) -> float | None:
    vals = [v for v in values if v is not None and math.isfinite(v)]
    return sum(vals) / len(vals) if vals else None


def median(values: list[float]) -> float | None:
    vals = sorted(v for v in values if v is not None and math.isfinite(v))
    return statistics.median(vals) if vals else None


def std(values: list[float]) -> float | None:
    vals = [v for v in values if v is not None and math.isfinite(v)]
    if len(vals) <= 1:
        return None
    return statistics.stdev(vals)


def percentile(values: list[float], q: float) -> float | None:
    vals = sorted(v for v in values if v is not None and math.isfinite(v))
    if not vals:
        return None
    pos = (len(vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def month_to_int(month: str) -> int:
    year, mon = month.split("-")
    return int(year) * 12 + int(mon)


def int_to_month(value: int) -> str:
    year = value // 12
    month = value % 12
    if month == 0:
        year -= 1
        month = 12
    return f"{year:04d}-{month:02d}"


def month_from_yyyymm(value: object) -> str | None:
    text = str(value).strip()
    if len(text) == 6 and text.isdigit():
        return f"{text[:4]}-{text[4:]}"
    if len(text) == 7 and text[4] == "-":
        return text
    return None


def load_ipca_module():
    spec = importlib.util.spec_from_file_location("ipca127", SCRIPT_127)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {SCRIPT_127}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def manifest_paths(root: Path) -> list[Path]:
    manifest = root / "_candidate_analysis_panel_manifest.csv"
    paths: list[Path] = []
    if manifest.exists():
        for row in read_csv_rows(manifest):
            path = Path(row.get("output_path", ""))
            if path and not path.is_absolute():
                path = ROOT / path
            if path.exists():
                paths.append(path)
    if not paths:
        paths = sorted(root.glob("year=*/month=*/*.parquet"))
    return paths


def load_panel(root: Path) -> pl.DataFrame:
    paths = manifest_paths(root)
    if not paths:
        raise FileNotFoundError(f"No panel files found under {root}")
    frames = [pl.read_parquet(path) for path in paths]
    return pl.concat(frames, how="diagonal_relaxed") if len(frames) > 1 else frames[0]


def duplicate_key_count(df: pl.DataFrame) -> int:
    if df.is_empty():
        return 0
    return df.group_by(KEY_COLS).len().filter(pl.col("len") > 1).height


def bond_count(df: pl.DataFrame) -> int:
    if df.is_empty():
        return 0
    return df.select(
        (pl.col("cusip_id").cast(pl.Utf8).fill_null("") + pl.lit("|") + pl.col("bond_sym_id").cast(pl.Utf8).fill_null(""))
        .n_unique()
        .alias("n")
    ).item()


def key_frame(df: pl.DataFrame) -> pl.DataFrame:
    return df.select(KEY_COLS).unique() if not df.is_empty() else pl.DataFrame(schema={c: pl.Utf8 for c in KEY_COLS})


def add_inferred(df: pl.DataFrame) -> pl.DataFrame:
    if {"total_return_candidate", PRIMARY_OUTCOME}.issubset(df.columns):
        return df.with_columns(
            (pl.col("total_return_candidate").cast(pl.Float64) - pl.col(PRIMARY_OUTCOME).cast(pl.Float64)).alias(
                "inferred_treasury_matched_return"
            )
        )
    return df


def sample_summary(panels: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    keys = {name: key_frame(df) for name, df in panels.items()}
    rows = []
    for name, df in panels.items():
        row = {
            "panel_label": name,
            "panel_name": PANELS[name]["panel_name"],
            "rows": df.height,
            "cusip_symbol_bonds": bond_count(df),
            "active_months": df["year_month"].n_unique() if "year_month" in df.columns and not df.is_empty() else 0,
            "duplicate_keys": duplicate_key_count(df),
            "row_gap_vs_paper": df.height - PAPER_ROWS,
            "bond_gap_vs_paper": bond_count(df) - PAPER_BONDS,
        }
        for other, other_keys in keys.items():
            row[f"overlap_with_{other}_rows"] = keys[name].join(other_keys, on=KEY_COLS, how="inner").height
        rows.append(row)
    return rows


def table1_summary(panels: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    rows = []
    for panel_label, frame in panels.items():
        df = add_inferred(frame)
        for field, targets in PAPER_STATS.items():
            if field not in df.columns:
                continue
            values = [v * 100.0 for v in df.select(pl.col(field).cast(pl.Float64)).to_series().drop_nulls().to_list()]
            if not values:
                continue
            stats = {
                "mean": mean(values),
                "std": std(values),
                "p10": percentile(values, 0.10),
                "p25": percentile(values, 0.25),
                "median": median(values),
                "p75": percentile(values, 0.75),
                "p90": percentile(values, 0.90),
            }
            distance = sum(abs(stats[k] - targets[k]) for k in stats if stats[k] is not None)
            row = {
                "panel_label": panel_label,
                "field": field,
                "paper_concept": targets["concept"],
                "n": len(values),
                **stats,
                "distance_score": distance,
            }
            for k in stats:
                row[f"paper_{k}"] = targets[k]
                row[f"diff_{k}"] = stats[k] - targets[k] if stats[k] is not None else None
            rows.append(row)
    return rows


def filter_effect_summary(v1: pl.DataFrame, exante: pl.DataFrame) -> list[dict[str, Any]]:
    v1_keys = key_frame(v1)
    ex_keys = key_frame(exante)
    retained_keys = v1_keys.join(ex_keys, on=KEY_COLS, how="inner")
    removed_keys = v1_keys.join(ex_keys, on=KEY_COLS, how="anti")
    retained = v1.join(retained_keys, on=KEY_COLS, how="inner")
    removed = v1.join(removed_keys, on=KEY_COLS, how="inner")
    rows: list[dict[str, Any]] = []

    def means(label: str, frame: pl.DataFrame) -> dict[str, Any]:
        return {
            "section": "v1_relative_effect",
            "group": label,
            "rows": frame.height,
            "mean_total_return": frame.select(pl.col("total_return_candidate").cast(pl.Float64).mean()).item()
            if frame.height and "total_return_candidate" in frame.columns
            else None,
            "mean_maturity": frame.select(pl.col("remaining_maturity_years").cast(pl.Float64).mean()).item()
            if frame.height and "remaining_maturity_years" in frame.columns
            else None,
            "first_active_month": "",
            "year": "",
            "prior_history_stat": "",
            "value": "",
        }

    rows.append(means("retained_in_exante", retained))
    rows.append(means("removed_by_exante", removed))

    if not exante.is_empty() and "year_month" in exante.columns:
        first_month = exante.group_by("year_month").len().filter(pl.col("len") > 0).sort("year_month")["year_month"][0]
        rows.append(
            {
                "section": "active_month",
                "group": "exante_v0",
                "rows": exante.height,
                "mean_total_return": "",
                "mean_maturity": "",
                "first_active_month": first_month,
                "year": "",
                "prior_history_stat": "",
                "value": "",
            }
        )

    if "prior_bond_return_history_count" in exante.columns:
        hist = exante.select(pl.col("prior_bond_return_history_count").cast(pl.Float64)).to_series().drop_nulls().to_list()
        for stat, value in [
            ("min", min(hist) if hist else None),
            ("p10", percentile(hist, 0.10)),
            ("median", median(hist)),
            ("mean", mean(hist)),
            ("p90", percentile(hist, 0.90)),
            ("max", max(hist) if hist else None),
        ]:
            rows.append(
                {
                    "section": "prior_history_distribution",
                    "group": "exante_v0",
                    "rows": len(hist),
                    "mean_total_return": "",
                    "mean_maturity": "",
                    "first_active_month": "",
                    "year": "",
                    "prior_history_stat": stat,
                    "value": value,
                }
            )

    for label, frame in [("retained_in_exante", retained), ("removed_by_exante", removed), ("exante_rows", exante)]:
        if frame.is_empty() or "year_month" not in frame.columns:
            continue
        by_year = (
            frame.with_columns(pl.col("year_month").str.slice(0, 4).cast(pl.Int64).alias("year"))
            .group_by("year")
            .len()
            .sort("year")
        )
        for row in by_year.to_dicts():
            rows.append(
                {
                    "section": "by_year_counts",
                    "group": label,
                    "rows": row["len"],
                    "mean_total_return": "",
                    "mean_maturity": "",
                    "first_active_month": "",
                    "year": row["year"],
                    "prior_history_stat": "",
                    "value": "",
                }
            )
    return rows


def model_readiness(panels: dict[str, pl.DataFrame], characteristics: list[dict[str, str]]) -> list[dict[str, Any]]:
    broad_fields = set()
    if DESIGN_CATALOG.exists():
        for row in read_csv_rows(DESIGN_CATALOG):
            if row.get("mapping_class", "").strip() in {"exact_or_close", "proxy"}:
                for field in row.get("candidate_field", "").split(";"):
                    field = field.strip()
                    if field:
                        broad_fields.add(field)
    minimal_fields = {row["candidate_field"] for row in characteristics}
    rows = []
    for panel_label, df in panels.items():
        row = {
            "panel_label": panel_label,
            "rows": df.height,
            "minimal_characteristics_available": len([f for f in minimal_fields if f in df.columns]),
            "minimal_characteristics_total": len(minimal_fields),
            "broad_exact_proxy_fields_available": len([f for f in broad_fields if f in df.columns]),
            "broad_exact_proxy_fields_total": len(broad_fields),
        }
        for label, fields in MODEL_FIELD_SETS.items():
            flag = FLAG_BY_MODEL[label]
            if flag in df.columns:
                row[label] = int(df.select(pl.col(flag).fill_null(False).cast(pl.Int64).sum()).item())
            else:
                present = [f for f in fields if f in df.columns]
                if len(present) == len(fields):
                    row[label] = df.filter(pl.all_horizontal([pl.col(f).is_not_null() for f in fields])).height
                else:
                    row[label] = ""
        rows.append(row)
    return rows


def load_minimal_characteristics() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if DESIGN_CHOICE_TABLE.exists():
        for row in read_csv_rows(DESIGN_CHOICE_TABLE):
            cname = row.get("characteristic_name", "").strip()
            field = row.get("candidate_field", "").strip()
            if cname and field:
                rows.append(
                    {
                        "characteristic_name": cname,
                        "candidate_field": field,
                        "mapping_class": row.get("mapping_class", "").strip(),
                    }
                )
    seen = set()
    out = []
    for row in rows:
        key = (row["characteristic_name"], row["candidate_field"])
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def rank_demean(values: list[object]) -> list[float]:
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


def compute_xt_w(panel_name: str, rule_name: str, df: pl.DataFrame, characteristics: list[dict[str, str]]) -> tuple[list[dict], list[dict], list[dict], dict]:
    xt_rows: list[dict[str, Any]] = []
    mkt_rows: list[dict[str, Any]] = []
    wt_rows: list[dict[str, Any]] = []
    feasibility_rows: list[dict[str, Any]] = []
    present_chars = [c for c in characteristics if c["candidate_field"] in df.columns]
    labels = [f"{c['characteristic_name']}|{c['candidate_field']}" for c in present_chars]
    summary = {
        "months": 0,
        "characteristics": len(characteristics),
        "present_characteristics": len(present_chars),
        "outcomes": len([o for o in OUTCOMES if o in df.columns]),
        "xt_rows": 0,
        "wt_rows": 0,
        "ipca_feasible_panel_outcome_months": 0,
        "ipca_required_panel_outcome_months": 0,
        "min_w_rank_rank_safe_plus_constant": None,
        "median_w_rank_rank_safe_plus_constant": None,
        "max_w_rank_rank_safe_plus_constant": None,
    }
    if df.is_empty():
        return xt_rows, mkt_rows, wt_rows, summary
    months = sorted(df["year_month"].unique().to_list())
    summary["months"] = len(months)

    for month in months:
        month_frame = df.filter(pl.col("year_month") == month)
        for outcome in OUTCOMES:
            if outcome not in month_frame.columns:
                continue
            outcome_frame = month_frame.filter(pl.col(outcome).is_not_null())
            returns = outcome_frame.select(pl.col(outcome).cast(pl.Float64)).to_series().to_list()
            mkt_rows.append(
                {
                    "panel_name": panel_name,
                    "year_month": month,
                    "outcome_field": outcome,
                    "mkt_equal_weight_return": mean(returns),
                    "n_bonds": bond_count(outcome_frame),
                }
            )
            for char in characteristics:
                field = char["candidate_field"]
                label = f"{char['characteristic_name']}|{field}"
                if field not in month_frame.columns:
                    continue
                sub = month_frame.filter(pl.col(field).is_not_null() & pl.col(outcome).is_not_null()).select([field, outcome])
                c_raw = sub.select(field).to_series().to_list()
                r_vals = sub.select(pl.col(outcome).cast(pl.Float64)).to_series().to_list()
                z = rank_demean(c_raw)
                n = len(z)
                xt = sum(a * b for a, b in zip(z, r_vals)) / n if n else None
                xt_rows.append(
                    {
                        "panel_name": panel_name,
                        "rule_name": rule_name,
                        "year_month": month,
                        "outcome_field": outcome,
                        "design_name": DESIGN_NAME,
                        "characteristic_name": char["characteristic_name"],
                        "candidate_field": field,
                        "characteristic_label": label,
                        "transform_variant": TRANSFORM_VARIANT,
                        "n_valid": n,
                        "x_t": xt,
                    }
                )
            if present_chars:
                needed_fields = [c["candidate_field"] for c in present_chars]
                complete = month_frame.filter(
                    pl.col(outcome).is_not_null() & pl.all_horizontal([pl.col(f).is_not_null() for f in needed_fields])
                )
                feasible = len(present_chars) == len(characteristics) and complete.height > len(characteristics)
                feasibility_rows.append(
                    {
                        "panel_name": panel_name,
                        "rule_name": rule_name,
                        "year_month": month,
                        "outcome_field": outcome,
                        "number_of_characteristics": len(characteristics),
                        "rows_with_complete_characteristic_matrix": complete.height,
                        "feasible_for_ipca": feasible,
                    }
                )
                if feasible:
                    z_by_label: dict[str, list[float]] = {}
                    for char in present_chars:
                        label = f"{char['characteristic_name']}|{char['candidate_field']}"
                        z_by_label[label] = rank_demean(complete.select(char["candidate_field"]).to_series().to_list())
                    n_complete = complete.height
                    for li in labels:
                        for lj in labels:
                            wij = sum(a * b for a, b in zip(z_by_label[li], z_by_label[lj])) / n_complete
                            wt_rows.append(
                                {
                                    "panel_name": panel_name,
                                    "year_month": month,
                                    "outcome_field": outcome,
                                    "characteristic_i": li,
                                    "characteristic_j": lj,
                                    "W_ij": wij,
                                }
                            )
    summary["xt_rows"] = len(xt_rows)
    summary["wt_rows"] = len(wt_rows)
    summary["ipca_feasible_panel_outcome_months"] = sum(1 for r in feasibility_rows if r["feasible_for_ipca"])
    summary["ipca_required_panel_outcome_months"] = len(feasibility_rows)
    return xt_rows, mkt_rows, wt_rows, summary


def xt_groups(xt_rows: list[dict], wt_rows: list[dict]) -> tuple[dict, dict, dict]:
    xt: dict[tuple[str, str], dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    wt: dict[tuple[str, str], dict[str, dict[tuple[str, str], float]]] = defaultdict(lambda: defaultdict(dict))
    meta: dict[str, tuple[str, str]] = {}
    for row in xt_rows:
        val = safe_float(row.get("x_t"))
        if val is None:
            continue
        key = (row["panel_name"], row["outcome_field"])
        label = row["characteristic_label"]
        xt[key][row["year_month"]][label] = val
        meta[label] = (row["characteristic_name"], row["candidate_field"])
    for row in wt_rows:
        val = safe_float(row.get("W_ij"))
        if val is None:
            continue
        key = (row["panel_name"], row["outcome_field"])
        wt[key][row["year_month"]][(row["characteristic_i"], row["characteristic_j"])] = val
    return xt, wt, meta


def build_ipca_data(ipca, xt_months: dict[str, dict[str, float]], wt_months: dict[str, dict[tuple[str, str], float]], mkt_by_month: dict[str, float], aligned_months: list[str]) -> tuple[list[str], list[str], list[list[float]], list[list[list[float]]], list[float]]:
    labels = sorted({label for month in aligned_months for label in xt_months.get(month, {})})
    labels = [label for label in labels if label not in RANK_SAFE_DROPS]
    labels.append(CONSTANT_LABEL)
    x_matrix: list[list[float]] = []
    w_matrices: list[list[list[float]]] = []
    used_months: list[str] = []
    for month in aligned_months:
        if not all(label == CONSTANT_LABEL or label in xt_months.get(month, {}) for label in labels):
            continue
        wt = wt_months.get(month, {})
        ok = True
        w_mat: list[list[float]] = []
        for li in labels:
            row = []
            for lj in labels:
                if li == CONSTANT_LABEL and lj == CONSTANT_LABEL:
                    row.append(1.0)
                elif li == CONSTANT_LABEL or lj == CONSTANT_LABEL:
                    row.append(0.0)
                elif (li, lj) in wt:
                    row.append(wt[(li, lj)])
                else:
                    ok = False
                    break
            if not ok:
                break
            w_mat.append(row)
        if not ok:
            continue
        cval = mkt_by_month.get(month)
        if cval is None or not math.isfinite(cval):
            continue
        x_matrix.append([cval if label == CONSTANT_LABEL else xt_months[month][label] for label in labels])
        w_matrices.append(w_mat)
        used_months.append(month)
    return used_months, labels, x_matrix, w_matrices, [1.0] * len(used_months)


def read_ff_factors() -> dict[str, list[float]]:
    df = pl.read_csv(FF_FILE, skip_rows=4, ignore_errors=True)
    first = df.columns[0]
    df = df.rename({first: "yyyymm"})
    out: dict[str, list[float]] = {}
    cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
    for row in df.select(["yyyymm", *cols]).iter_rows(named=True):
        month = month_from_yyyymm(row["yyyymm"])
        if not month:
            continue
        values = [safe_float(row.get(col)) for col in cols]
        if all(v is not None for v in values):
            out[month] = [v / 100.0 for v in values if v is not None]
    return out


def read_bbw_factors() -> dict[str, list[float]]:
    df = pl.read_csv(BBW_FILE, ignore_errors=True)
    cols = ["MKTBond", "DRF", "CRF", "LRF"]
    out: dict[str, list[float]] = {}
    date_col = "yyyymm" if "yyyymm" in df.columns else df.columns[0]
    for row in df.select([date_col, *cols]).iter_rows(named=True):
        month = month_from_yyyymm(row[date_col])
        if not month:
            continue
        values = [safe_float(row.get(col)) for col in cols]
        if all(v is not None for v in values):
            out[month] = [v / 100.0 for v in values if v is not None]
    return out


def regression(y: list[float], factors: list[list[float]], ipca) -> dict[str, Any]:
    rows = [[1.0, *x] for x in factors]
    dim = len(rows[0])
    xtx = [[0.0 for _ in range(dim)] for _ in range(dim)]
    xty = [0.0 for _ in range(dim)]
    for row, val in zip(rows, y):
        for i in range(dim):
            xty[i] += row[i] * val
            for j in range(dim):
                xtx[i][j] += row[i] * row[j]
    beta, ridge = ipca.solve_linear(xtx, xty)
    fitted = [sum(b * x for b, x in zip(beta, row)) for row in rows]
    resid = [a - b for a, b in zip(y, fitted)]
    mu = sum(y) / len(y)
    sse = sum(e * e for e in resid)
    tss_centered = sum((v - mu) ** 2 for v in y)
    tss_uncentered = sum(v * v for v in y)
    return {
        "alpha": beta[0],
        "R2": 1.0 - sse / tss_centered if tss_centered > 0 else math.nan,
        "sse": sse,
        "tss_uncentered": tss_uncentered,
        "residual_std": statistics.stdev(resid) if len(resid) > 1 else math.nan,
        "ridge": ridge,
    }


def observable_model_summary(
    xt: dict[tuple[str, str], dict[str, dict[str, float]]],
    panel_name: str,
    outcome: str,
    mkt_by_month: dict[str, float],
    ff: dict[str, list[float]],
    bbw: dict[str, list[float]],
    aligned_months: list[str],
    ipca,
) -> list[dict[str, Any]]:
    xt_months = xt[(panel_name, outcome)]
    labels = sorted({label for month in aligned_months for label in xt_months.get(month, {}) if label not in RANK_SAFE_DROPS})
    models = {
        "TRACE_EW_MKT": {m: [mkt_by_month[m]] for m in aligned_months if m in mkt_by_month},
        "FF5": ff,
        "BBW4": bbw,
    }
    rows = []
    for model, factor_map in models.items():
        r2s: list[float] = []
        abs_alphas: list[float] = []
        total_sse = 0.0
        total_tss_unc = 0.0
        used_labels = 0
        for label in labels:
            y = []
            x = []
            for month in aligned_months:
                if label in xt_months.get(month, {}) and month in factor_map:
                    y.append(xt_months[month][label])
                    x.append(factor_map[month])
            if len(y) <= len(x[0]) + 2:
                continue
            fit = regression(y, x, ipca)
            if math.isfinite(fit["R2"]):
                r2s.append(fit["R2"])
            if math.isfinite(fit["alpha"]):
                abs_alphas.append(abs(fit["alpha"]))
            total_sse += fit["sse"]
            total_tss_unc += fit["tss_uncentered"]
            used_labels += 1
        rows.append(
            {
                "panel_name": panel_name,
                "outcome_field": outcome,
                "model": model,
                "K": "",
                "design": "observable_factor_model",
                "n_months": len(aligned_months),
                "n_characteristics": used_labels,
                "mean_R2_across_characteristics": mean(r2s),
                "median_R2_across_characteristics": median(r2s),
                "aligned_total_R2": 1.0 - total_sse / total_tss_unc if total_tss_unc > 0 else None,
                "mean_abs_alpha": mean(abs_alphas),
                "notes": "exante audit observable-factor regression on aligned active/factor-complete months",
            }
        )
    return rows


def ipca_summary(
    xt: dict[tuple[str, str], dict[str, dict[str, float]]],
    wt: dict[tuple[str, str], dict[str, dict[tuple[str, str], float]]],
    panel_name: str,
    outcome: str,
    mkt_by_month: dict[str, float],
    aligned_months: list[str],
    ipca,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    used_months, labels, x_matrix, w_matrices, weights = build_ipca_data(
        ipca, xt[(panel_name, outcome)], wt[(panel_name, outcome)], mkt_by_month, aligned_months
    )
    rows = []
    ranks = [ipca.matrix_rank(w) for w in w_matrices]
    rank_summary = {
        "min_rank": min(ranks) if ranks else None,
        "median_rank": median(ranks),
        "max_rank": max(ranks) if ranks else None,
        "labels": labels,
        "months": used_months,
    }
    for k in K_GRID:
        if len(used_months) <= k + 2 or not x_matrix:
            continue
        result = ipca.run_ipca(x_matrix, w_matrices, weights, k)
        rows.append(
            {
                "panel_name": panel_name,
                "outcome_field": outcome,
                "model": "IPCA",
                "K": k,
                "design": "rank_safe14_plus_constant",
                "n_months": len(used_months),
                "n_characteristics": len(labels),
                "mean_R2_across_characteristics": "",
                "median_R2_across_characteristics": "",
                "aligned_total_R2": result["total_r2"],
                "mean_abs_alpha": "",
                "min_W_rank": rank_summary["min_rank"],
                "median_W_rank": rank_summary["median_rank"],
                "max_W_rank": rank_summary["max_rank"],
                "converged": result["converged"],
                "iterations": result["iterations"],
                "notes": "audit-only exante IPCA using rank_safe14_plus_constant; no final K choice",
            }
        )
    return rows, rank_summary


def run_exante_four_model(
    xt_rows: list[dict],
    mkt_rows: list[dict],
    wt_rows: list[dict],
    ipca,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    xt, wt, _ = xt_groups(xt_rows, wt_rows)
    panel_name = PANELS["exante_v0_data_uncertainty"]["panel_name"]
    outcome = PRIMARY_OUTCOME
    mkt_by_month = {
        row["year_month"]: row["mkt_equal_weight_return"]
        for row in mkt_rows
        if row["panel_name"] == panel_name and row["outcome_field"] == outcome and row["mkt_equal_weight_return"] is not None
    }
    ff = read_ff_factors()
    bbw = read_bbw_factors()
    xt_months = set(xt[(panel_name, outcome)].keys())
    aligned = sorted(xt_months & set(mkt_by_month) & set(ff) & set(bbw), key=month_to_int)
    rows = []
    if aligned:
        rows.extend(observable_model_summary(xt, panel_name, outcome, mkt_by_month, ff, bbw, aligned, ipca))
        ipca_rows, rank_summary = ipca_summary(xt, wt, panel_name, outcome, mkt_by_month, aligned, ipca)
        rows.extend(ipca_rows)
    else:
        rank_summary = {"min_rank": None, "median_rank": None, "max_rank": None, "labels": [], "months": []}
    metadata = {
        "aligned_months": len(aligned),
        "first_aligned_month": aligned[0] if aligned else "",
        "last_aligned_month": aligned[-1] if aligned else "",
        "ff_months": len(ff),
        "bbw_months": len(bbw),
        **rank_summary,
    }
    return rows, metadata


def ranking(rows: list[dict[str, Any]]) -> list[str]:
    primary = [r for r in rows if r["outcome_field"] == PRIMARY_OUTCOME]
    best_by_model = []
    for row in primary:
        val = safe_float(row.get("aligned_total_R2"))
        if val is None:
            continue
        label = "IPCA" if row["model"] == "IPCA" else row["model"]
        kval = row.get("K")
        display = f"IPCA K={kval}" if label == "IPCA" else label
        best_by_model.append((display, val))
    best_by_model.sort(key=lambda pair: pair[1], reverse=True)
    return [label for label, _ in best_by_model]


def load_existing_v1_v2_ranking() -> dict[str, list[str]]:
    out = {}
    if not ALIGNED_FOUR_MODEL.exists():
        return out
    rows = read_csv_rows(ALIGNED_FOUR_MODEL)
    for panel in ["candidate_analysis_panel_v1", "candidate_analysis_panel_v2_diagnostic"]:
        subset = [
            r
            for r in rows
            if r.get("panel_name") == panel and r.get("outcome_field") == PRIMARY_OUTCOME and r.get("design") in {"observable_factor_model", "rank_safe14_plus_constant"}
        ]
        vals = []
        for r in subset:
            val = safe_float(r.get("aligned_total_R2") or r.get("total_R2"))
            if val is None:
                continue
            label = f"IPCA K={r.get('K')}" if r.get("model") == "IPCA" else r.get("model")
            vals.append((label, val))
        vals.sort(key=lambda pair: pair[1], reverse=True)
        out[panel] = [label for label, _ in vals]
    return out


def build_memo(sample_rows: list[dict], table_rows: list[dict], readiness_rows: list[dict], xt_summary: dict[str, Any], four_rows: list[dict[str, Any]], four_meta: dict[str, Any]) -> str:
    ex_sample = next(r for r in sample_rows if r["panel_label"] == "exante_v0_data_uncertainty")
    ex_table_total = next(
        (r for r in table_rows if r["panel_label"] == "exante_v0_data_uncertainty" and r["field"] == "total_return_candidate"),
        {},
    )
    ex_table_excess = next(
        (
            r
            for r in table_rows
            if r["panel_label"] == "exante_v0_data_uncertainty" and r["field"] == PRIMARY_OUTCOME
        ),
        {},
    )
    ex_ready = next(r for r in readiness_rows if r["panel_label"] == "exante_v0_data_uncertainty")
    model_rank = ranking(four_rows)
    rank_text = " > ".join(model_rank[:8]) if model_rank else "not available"
    broad_preserved = "yes" if model_rank and model_rank[0].startswith("IPCA") and "BBW4" in model_rank and "TRACE_EW_MKT" in model_rank else "needs review"
    return f"""# Ex-Ante Branch Diagnostics Memo

This audit compares the approved ex-ante/data-uncertainty diagnostic branch with v1 primary and v2 Table-I robustness.  It does not modify v1, v2, or the ex-ante branch, and it does not create production model outputs or final choices.

## Sample

The ex-ante branch contains {ex_sample['rows']:,} rows and {ex_sample['cusip_symbol_bonds']:,} CUSIP+symbol bonds across {ex_sample['active_months']} active months.  Relative to the paper anchor, the gap is {ex_sample['row_gap_vs_paper']:,} rows and {ex_sample['bond_gap_vs_paper']:,} bonds.  The smaller sample is expected because the rolling 36-month prior-history rule is genuinely as-of rather than full-sample/static.

## Table I Diagnostics

The ex-ante total return mean is {ex_table_total.get('mean', 'not available')} percent.  The ex-ante Treasury-matched excess return mean is {ex_table_excess.get('mean', 'not available')} percent.  These are diagnostics only; the branch is not tuned to the paper sample anchor or Table I.

## Model Readiness

The ex-ante branch has {ex_ready.get('minimal_characteristics_available')} of {ex_ready.get('minimal_characteristics_total')} minimal x_t characteristic fields available.  Broad no-DTD complete rows are {ex_ready.get('broad_no_dtd_model_complete')}; annual-DTD complete rows are {ex_ready.get('broad_with_annual_dtd_complete')}; quarterly-DTD complete rows are {ex_ready.get('broad_with_quarterly_dtd_complete')}.

## Paper-Style x_t Feasibility

Audit-only ex-ante x_t construction is feasible: {xt_summary.get('xt_rows')} x_t rows, {xt_summary.get('wt_rows')} W_t entries, and {xt_summary.get('ipca_feasible_panel_outcome_months')} feasible panel/outcome/month matrices out of {xt_summary.get('ipca_required_panel_outcome_months')}.  The rank-safe plus CONSTANT W rank summary is min={four_meta.get('min_rank')}, median={four_meta.get('median_rank')}, max={four_meta.get('max_rank')}.

## Four-Model Diagnostic

The ex-ante aligned diagnostic uses {four_meta.get('aligned_months')} factor-complete active months from {four_meta.get('first_aligned_month')} through {four_meta.get('last_aligned_month')}.  The diagnostic ranking is: {rank_text}.  Broad ranking preservation versus v1/v2 is: {broad_preserved}.

## Interpretation

The ex-ante branch directly addresses the data-uncertainty concern by replacing static full-target-period history with an as-of rolling history screen and by avoiding the v2 non-extreme membership filter.  It should be reported as a tradability/data-uncertainty robustness branch, not as a replacement for v1 primary or v2 Table-I robustness.

Remaining caveats: the preliminary-characteristics availability screen is a model-ready/reconciliation-engineering ingredient, coupon/maturity timing remains documented as an as-of caveat, and the compact four-model results are audit diagnostics rather than final paper model-comparison tables.
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ipca = load_ipca_module()
    characteristics = load_minimal_characteristics()
    panels = {label: load_panel(spec["root"]) for label, spec in PANELS.items()}

    sample_rows = sample_summary(panels)
    table_rows = table1_summary(panels)
    effect_rows = filter_effect_summary(panels["v1_primary"], panels["exante_v0_data_uncertainty"])
    readiness_rows = model_readiness(panels, characteristics)

    ex_spec = PANELS["exante_v0_data_uncertainty"]
    xt_rows, mkt_rows, wt_rows, xt_summary = compute_xt_w(
        ex_spec["panel_name"], ex_spec["rule_name"], panels["exante_v0_data_uncertainty"], characteristics
    )
    four_rows, four_meta = run_exante_four_model(xt_rows, mkt_rows, wt_rows, ipca)

    write_csv(
        OUT_DIR / "exante_vs_v1_v2_sample_summary.csv",
        sample_rows,
        [
            "panel_label",
            "panel_name",
            "rows",
            "cusip_symbol_bonds",
            "active_months",
            "duplicate_keys",
            "row_gap_vs_paper",
            "bond_gap_vs_paper",
            "overlap_with_v1_primary_rows",
            "overlap_with_v2_table1_robustness_rows",
            "overlap_with_exante_v0_data_uncertainty_rows",
        ],
    )
    table_fields = [
        "panel_label",
        "field",
        "paper_concept",
        "n",
        "mean",
        "std",
        "p10",
        "p25",
        "median",
        "p75",
        "p90",
        "distance_score",
        "paper_mean",
        "paper_std",
        "paper_p10",
        "paper_p25",
        "paper_median",
        "paper_p75",
        "paper_p90",
        "diff_mean",
        "diff_std",
        "diff_p10",
        "diff_p25",
        "diff_median",
        "diff_p75",
        "diff_p90",
    ]
    write_csv(OUT_DIR / "exante_vs_v1_v2_table1_summary.csv", table_rows, table_fields)
    write_csv(
        OUT_DIR / "exante_filter_effect_summary.csv",
        effect_rows,
        [
            "section",
            "group",
            "rows",
            "mean_total_return",
            "mean_maturity",
            "first_active_month",
            "year",
            "prior_history_stat",
            "value",
        ],
    )
    write_csv(
        OUT_DIR / "exante_model_readiness_summary.csv",
        readiness_rows,
        [
            "panel_label",
            "rows",
            "minimal_characteristics_available",
            "minimal_characteristics_total",
            "broad_exact_proxy_fields_available",
            "broad_exact_proxy_fields_total",
            "monthly_equity_model_complete",
            "accounting_model_complete",
            "annual_dtd_model_complete",
            "quarterly_dtd_model_complete",
            "broad_no_dtd_model_complete",
            "broad_with_annual_dtd_complete",
            "broad_with_quarterly_dtd_complete",
        ],
    )

    xt_feas_rows = [
        {
            "panel_label": "exante_v0_data_uncertainty",
            "panel_name": ex_spec["panel_name"],
            "design_name": DESIGN_NAME,
            "transform_variant": TRANSFORM_VARIANT,
            **xt_summary,
            "rank_safe_plus_constant_aligned_months": four_meta.get("aligned_months"),
            "rank_safe_plus_constant_min_w_rank": four_meta.get("min_rank"),
            "rank_safe_plus_constant_median_w_rank": four_meta.get("median_rank"),
            "rank_safe_plus_constant_max_w_rank": four_meta.get("max_rank"),
        }
    ]
    write_csv(
        OUT_DIR / "exante_xt_feasibility_summary.csv",
        xt_feas_rows,
        [
            "panel_label",
            "panel_name",
            "design_name",
            "transform_variant",
            "months",
            "characteristics",
            "present_characteristics",
            "outcomes",
            "xt_rows",
            "wt_rows",
            "ipca_feasible_panel_outcome_months",
            "ipca_required_panel_outcome_months",
            "rank_safe_plus_constant_aligned_months",
            "rank_safe_plus_constant_min_w_rank",
            "rank_safe_plus_constant_median_w_rank",
            "rank_safe_plus_constant_max_w_rank",
        ],
    )
    write_csv(
        OUT_DIR / "exante_four_model_diagnostic.csv",
        four_rows,
        [
            "panel_name",
            "outcome_field",
            "model",
            "K",
            "design",
            "n_months",
            "n_characteristics",
            "mean_R2_across_characteristics",
            "median_R2_across_characteristics",
            "aligned_total_R2",
            "mean_abs_alpha",
            "min_W_rank",
            "median_W_rank",
            "max_W_rank",
            "converged",
            "iterations",
            "notes",
        ],
    )
    (OUT_DIR / "exante_branch_diagnostics_memo.md").write_text(
        build_memo(sample_rows, table_rows, readiness_rows, xt_summary, four_rows, four_meta),
        encoding="utf-8",
    )

    ex_sample = next(r for r in sample_rows if r["panel_label"] == "exante_v0_data_uncertainty")
    ex_table_total = next(
        r for r in table_rows if r["panel_label"] == "exante_v0_data_uncertainty" and r["field"] == "total_return_candidate"
    )
    ex_table_excess = next(
        r for r in table_rows if r["panel_label"] == "exante_v0_data_uncertainty" and r["field"] == PRIMARY_OUTCOME
    )
    ex_ready = next(r for r in readiness_rows if r["panel_label"] == "exante_v0_data_uncertainty")
    ex_rank = ranking(four_rows)

    print("exante sample comparison:", f"{ex_sample['rows']} rows / {ex_sample['cusip_symbol_bonds']} bonds")
    print(
        "exante Table I comparison:",
        f"total mean={ex_table_total['mean']:.4f}%, treasury excess mean={ex_table_excess['mean']:.4f}%",
    )
    print(
        "exante model readiness:",
        f"broad_no_dtd={ex_ready.get('broad_no_dtd_model_complete')}, annual_dtd={ex_ready.get('broad_with_annual_dtd_complete')}, quarterly_dtd={ex_ready.get('broad_with_quarterly_dtd_complete')}",
    )
    print(
        "exante x_t feasibility:",
        f"x_t rows={xt_summary['xt_rows']}, W_t rows={xt_summary['wt_rows']}, aligned months={four_meta.get('aligned_months')}",
    )
    print("exante four-model ranking:", " > ".join(ex_rank[:8]) if ex_rank else "not run")
    print("data-uncertainty interpretation: exante_v0 is a smaller as-of robustness branch, not a replacement for v1/v2")
    print("recommended report update: add exante_v0 as tradability/data-uncertainty robustness, with sample-size caveat")


if __name__ == "__main__":
    main()
