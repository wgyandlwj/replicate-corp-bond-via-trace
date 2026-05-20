#!/usr/bin/env python3
"""Run the TRACE ex-ante v0 diagnostic candidate-panel branch over a period."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import time
from pathlib import Path
from typing import Any

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_138 = ROOT / "scripts/138_construct_trace_exante_candidate_panel_v0.py"

spec = importlib.util.spec_from_file_location("trace_exante_builder", SCRIPT_138)
builder = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(builder)

DEFAULT_PANEL_NAME = "candidate_analysis_panel_exante_v0_diagnostic"
DEFAULT_RULE_NAME = "trace_exante_rolling36_high_coupon_v0_diagnostic"
V1_ROOT = ROOT / (
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    "panel=candidate_analysis_panel_v1/rule=paper_like_static36_high_coupon_v1"
)
V2_ROOT = ROOT / (
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    "panel=candidate_analysis_panel_v2_diagnostic/"
    "rule=paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic"
)
OUT_ROOT = ROOT / (
    "data/derived/monthly_returns/trace/candidate_analysis_panels/"
    "panel=candidate_analysis_panel_exante_v0_diagnostic/"
    "rule=trace_exante_rolling36_high_coupon_v0_diagnostic"
)
REPORT_DIR = ROOT / "data/audit/phase2/trace_exante_candidate_panel_v0"

KEY_COLS = ["cusip_id", "bond_sym_id", "year_month"]
PAPER_ROWS = 144_933
PAPER_BONDS = 4_380
PAPER_STATS = {
    "total_return_candidate": {
        "paper_concept": "paper_total_return",
        "mean": 0.50,
        "std": 2.35,
        "p10": -1.31,
        "p25": -0.24,
        "median": 0.37,
        "p75": 1.22,
        "p90": 2.57,
    },
    "inferred_treasury_matched_return": {
        "paper_concept": "paper_risk_free_return",
        "mean": 0.37,
        "std": 1.63,
        "p10": -1.13,
        "p25": -0.27,
        "median": 0.17,
        "p75": 0.86,
        "p90": 2.05,
    },
    "treasury_tenor_matched_excess_return_candidate": {
        "paper_concept": "paper_excess_return",
        "mean": 0.14,
        "std": 2.41,
        "p10": -1.61,
        "p25": -0.43,
        "median": 0.13,
        "p75": 0.79,
        "p90": 2.05,
    },
    "simple_rf1m_excess_return_candidate": {
        "paper_concept": "paper_excess_return",
        "mean": 0.14,
        "std": 2.41,
        "p10": -1.61,
        "p25": -0.43,
        "median": 0.13,
        "p75": 0.79,
        "p90": 2.05,
    },
}


def ym(year: int, month: int) -> str:
    return f"{year}-{month:02d}"


def month_index(year: int, month: int) -> int:
    return year * 12 + month


def month_range(start_year: int, start_month: int, end_year: int, end_month: int) -> list[tuple[int, int]]:
    start = month_index(start_year, start_month)
    end = month_index(end_year, end_month)
    return [(idx // 12, idx % 12 or 12) if idx % 12 else (idx // 12 - 1, 12) for idx in range(start, end + 1)]


def month_range_safe(start_year: int, start_month: int, end_year: int, end_month: int) -> list[tuple[int, int]]:
    rows: list[tuple[int, int]] = []
    year, month = start_year, start_month
    while (year, month) <= (end_year, end_month):
        rows.append((year, month))
        month += 1
        if month == 13:
            year += 1
            month = 1
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def precompute_history_counts(end_year: int, end_month: int) -> pl.DataFrame:
    end_idx = month_index(end_year, end_month)
    paths = [(y, m, p) for y, m, p in builder.available_prelim_paths() if month_index(y, m) <= end_idx]
    if not paths:
        raise FileNotFoundError("No preliminary-characteristics files found for history precompute")

    frames = []
    for _, _, path in paths:
        frames.append(pl.read_parquet(path, columns=["cusip_id", "bond_sym_id", "year_month", "total_return_candidate"]))
    base = pl.concat(frames, how="vertical_relaxed").unique(subset=KEY_COLS, keep="first")
    base = base.with_columns(
        [
            pl.col("cusip_id").cast(pl.Utf8).str.slice(0, 6).alias("cusip6"),
            (
                pl.col("year_month").str.slice(0, 4).cast(pl.Int64) * 12
                + pl.col("year_month").str.slice(5, 2).cast(pl.Int64)
            ).alias("month_number"),
            pl.col("total_return_candidate").is_not_null().cast(pl.Int64).alias("return_observation_available"),
        ]
    )
    bond_counts = (
        base.sort(["cusip_id", "bond_sym_id", "month_number"])
        .with_columns(
            (
                pl.col("return_observation_available").cum_sum().over(["cusip_id", "bond_sym_id"])
                - pl.col("return_observation_available")
            ).alias("prior_bond_return_history_count")
        )
        .select(KEY_COLS + ["cusip6", "prior_bond_return_history_count"])
    )
    issuer_counts = (
        base.group_by(["cusip6", "year_month", "month_number"])
        .agg(pl.col("return_observation_available").max().alias("issuer_return_observation_available"))
        .sort(["cusip6", "month_number"])
        .with_columns(
            (
                pl.col("issuer_return_observation_available").cum_sum().over("cusip6")
                - pl.col("issuer_return_observation_available")
            ).alias("prior_issuer_return_history_count")
        )
        .select(["cusip6", "year_month", "prior_issuer_return_history_count"])
    )
    return bond_counts.join(issuer_counts, on=["cusip6", "year_month"], how="left")


def manifest_path(dry_run: bool) -> Path:
    name = "_candidate_analysis_panel_dry_run_manifest.csv" if dry_run else "_candidate_analysis_panel_manifest.csv"
    return OUT_ROOT / name


def upsert_manifest(rows: list[dict[str, Any]], dry_run: bool, requested_months: set[tuple[int, int]]) -> None:
    path = manifest_path(dry_run)
    new_df = pl.DataFrame(rows)
    if path.exists():
        old = pl.read_csv(path)
        if {"year", "month", "panel_name", "rule_name"}.issubset(old.columns):
            old = old.filter(
                ~(
                    pl.struct(["year", "month"]).map_elements(
                        lambda x: (int(x["year"]), int(x["month"])) in requested_months,
                        return_dtype=pl.Boolean,
                    )
                    & (pl.col("panel_name") == DEFAULT_PANEL_NAME)
                    & (pl.col("rule_name") == DEFAULT_RULE_NAME)
                )
            )
            combined = pl.concat([old, new_df], how="diagonal_relaxed")
        else:
            combined = new_df
    else:
        combined = new_df
    combined = combined.sort(["year", "month", "panel_name", "rule_name"])
    path.parent.mkdir(parents=True, exist_ok=True)
    combined.write_csv(path)


def read_panel_from_manifest(root: Path) -> pl.DataFrame:
    manifest = root / "_candidate_analysis_panel_manifest.csv"
    paths: list[Path] = []
    if manifest.exists():
        df = pl.read_csv(manifest)
        if "output_path" in df.columns:
            paths = [Path(str(p)) for p in df["output_path"].drop_nulls().to_list() if Path(str(p)).exists()]
    if not paths:
        paths = sorted(root.glob("year=*/month=*/*.parquet"))
    frames: list[pl.DataFrame] = []
    cols = [
        "cusip_id",
        "bond_sym_id",
        "year_month",
        "total_return_candidate",
        "simple_rf1m_excess_return_candidate",
        "treasury_tenor_matched_excess_return_candidate",
        "remaining_maturity_years",
        "coupon_return_component",
        "price_return",
    ]
    for path in paths:
        schema = pl.read_parquet(path, n_rows=1).columns
        read_cols = [c for c in cols if c in schema]
        frames.append(pl.read_parquet(path, columns=read_cols))
    if not frames:
        return pl.DataFrame(schema={c: pl.Utf8 for c in KEY_COLS})
    return pl.concat(frames, how="diagonal_relaxed")


def unique_bonds(df: pl.DataFrame) -> int:
    if df.is_empty():
        return 0
    return df.select(
        (pl.col("cusip_id").cast(pl.Utf8).fill_null("") + pl.lit("|") + pl.col("bond_sym_id").cast(pl.Utf8).fill_null(""))
        .n_unique()
        .alias("n")
    ).item()


def key_frame(df: pl.DataFrame) -> pl.DataFrame:
    if df.is_empty():
        return pl.DataFrame(schema={"cusip_id": pl.Utf8, "bond_sym_id": pl.Utf8, "year_month": pl.Utf8})
    return df.select(KEY_COLS).unique()


def membership_summary(exante: pl.DataFrame, v1: pl.DataFrame, v2: pl.DataFrame) -> list[dict[str, Any]]:
    ex_keys = key_frame(exante)
    v1_keys = key_frame(v1)
    v2_keys = key_frame(v2)
    rows = []
    for label, ref_keys in [("v1_primary", v1_keys), ("v2_robustness", v2_keys)]:
        both = ex_keys.join(ref_keys, on=KEY_COLS, how="inner")
        ex_only = ex_keys.join(ref_keys, on=KEY_COLS, how="anti")
        ref_only = ref_keys.join(ex_keys, on=KEY_COLS, how="anti")
        rows.append(
            {
                "comparison": f"exante_vs_{label}",
                "rows_in_both": both.height,
                "exante_only_rows": ex_only.height,
                f"{label}_only_rows": ref_only.height,
                "exante_rows": ex_keys.height,
                f"{label}_rows": ref_keys.height,
            }
        )
    return rows


def panel_summary(label: str, df: pl.DataFrame) -> dict[str, Any]:
    return {
        "panel": label,
        "rows": df.height,
        "cusip_symbol_bonds": unique_bonds(df),
        "row_gap_vs_paper": df.height - PAPER_ROWS,
        "bond_gap_vs_paper": unique_bonds(df) - PAPER_BONDS,
        "months": df["year_month"].n_unique() if not df.is_empty() and "year_month" in df.columns else 0,
        "duplicate_keys": builder.duplicate_key_count(df) if not df.is_empty() else 0,
    }


def add_inferred_returns(df: pl.DataFrame) -> pl.DataFrame:
    if {
        "total_return_candidate",
        "treasury_tenor_matched_excess_return_candidate",
    }.issubset(df.columns):
        df = df.with_columns(
            (
                pl.col("total_return_candidate").cast(pl.Float64)
                - pl.col("treasury_tenor_matched_excess_return_candidate").cast(pl.Float64)
            ).alias("inferred_treasury_matched_return")
        )
    return df


def stats_for_field(df: pl.DataFrame, panel: str, field: str) -> dict[str, Any] | None:
    if field not in df.columns:
        return None
    s = df.select((pl.col(field).cast(pl.Float64) * 100.0).alias(field))[field].drop_nulls()
    if len(s) == 0:
        return None
    targets = PAPER_STATS.get(field, {})
    out: dict[str, Any] = {
        "panel": panel,
        "field": field,
        "paper_concept": targets.get("paper_concept", ""),
        "n": len(s),
        "mean": s.mean(),
        "std": s.std(),
        "p10": s.quantile(0.10),
        "p25": s.quantile(0.25),
        "median": s.median(),
        "p75": s.quantile(0.75),
        "p90": s.quantile(0.90),
    }
    distance = 0.0
    for stat in ["mean", "std", "p10", "p25", "median", "p75", "p90"]:
        target = targets.get(stat)
        out[f"paper_{stat}"] = target
        out[f"diff_{stat}"] = out[stat] - target if target is not None and out[stat] is not None else None
        if target is not None and out[stat] is not None:
            distance += abs(out[stat] - target)
    out["distance_score"] = distance if targets else None
    return out


def table1_rows(panels: dict[str, pl.DataFrame]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for panel, df in panels.items():
        frame = add_inferred_returns(df)
        for field in PAPER_STATS:
            row = stats_for_field(frame, panel, field)
            if row:
                rows.append(row)
    return rows


def by_year_rows(exante: pl.DataFrame) -> list[dict[str, Any]]:
    if exante.is_empty():
        return []
    return (
        exante.with_columns(pl.col("year_month").str.slice(0, 4).cast(pl.Int64).alias("year"))
        .group_by("year")
        .agg(
            [
                pl.len().alias("rows"),
                (
                    pl.col("cusip_id").cast(pl.Utf8).fill_null("")
                    + pl.lit("|")
                    + pl.col("bond_sym_id").cast(pl.Utf8).fill_null("")
                )
                .n_unique()
                .alias("cusip_symbol_bonds"),
                pl.col("total_return_candidate").cast(pl.Float64).mean().alias("mean_total_return"),
                pl.col("remaining_maturity_years").cast(pl.Float64).mean().alias("mean_maturity"),
            ]
        )
        .sort("year")
        .to_dicts()
    )


def by_month_rows(manifest_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for row in manifest_rows:
        rows.append(
            {
                "year_month": ym(int(row["year"]), int(row["month"])),
                "source_rows": row.get("source_rows"),
                "pre_history_candidate_rows": row.get("pre_history_candidate_rows"),
                "selected_v0_rows": row.get("selected_v0_rows"),
                "selected_cusip_symbol_bonds": row.get("selected_cusip_symbol_bonds"),
                "duplicate_selected_keys": row.get("duplicate_selected_keys"),
                "history_min_months": row.get("history_min_months"),
                "status": row.get("status"),
            }
        )
    return rows


def waterfall_rows(manifest_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    fields = [
        "source_rows",
        "pre_history_candidate_rows",
        "history_12m_eligible_rows",
        "history_12m_selected_rows",
        "history_18m_eligible_rows",
        "history_18m_selected_rows",
        "history_24m_eligible_rows",
        "history_24m_selected_rows",
        "history_36m_eligible_rows",
        "history_36m_selected_rows",
    ]
    totals = {field: sum(int(r.get(field) or 0) for r in manifest_rows) for field in fields}
    for field in fields:
        rows.append({"stage": field, "rows": totals[field], "notes": "Summed across requested months"})
    return rows


def create_reports(manifest_rows: list[dict[str, Any]], dry_run: bool) -> dict[str, Any]:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    exante = read_panel_from_manifest(OUT_ROOT) if not dry_run else pl.DataFrame()
    v1 = read_panel_from_manifest(V1_ROOT)
    v2 = read_panel_from_manifest(V2_ROOT)

    summary_rows = [panel_summary("paper_anchor", pl.DataFrame())]
    summary_rows[0].update(
        {
            "rows": PAPER_ROWS,
            "cusip_symbol_bonds": PAPER_BONDS,
            "row_gap_vs_paper": 0,
            "bond_gap_vs_paper": 0,
            "months": 206,
            "duplicate_keys": None,
        }
    )
    summary_rows.extend([panel_summary("candidate_analysis_panel_v1", v1), panel_summary("candidate_analysis_panel_v2_diagnostic", v2)])
    if not dry_run:
        summary_rows.append(panel_summary("candidate_analysis_panel_exante_v0_diagnostic", exante))

    write_csv(
        REPORT_DIR / "exante_candidate_panel_manifest_summary.csv",
        summary_rows,
        ["panel", "rows", "cusip_symbol_bonds", "row_gap_vs_paper", "bond_gap_vs_paper", "months", "duplicate_keys"],
    )
    write_csv(
        REPORT_DIR / "exante_candidate_panel_by_month.csv",
        by_month_rows(manifest_rows),
        [
            "year_month",
            "source_rows",
            "pre_history_candidate_rows",
            "selected_v0_rows",
            "selected_cusip_symbol_bonds",
            "duplicate_selected_keys",
            "history_min_months",
            "status",
        ],
    )
    write_csv(
        REPORT_DIR / "exante_candidate_panel_by_year.csv",
        by_year_rows(exante),
        ["year", "rows", "cusip_symbol_bonds", "mean_total_return", "mean_maturity"],
    )
    membership = membership_summary(exante, v1, v2) if not dry_run else []
    write_csv(
        REPORT_DIR / "exante_candidate_panel_vs_v1_v2_summary.csv",
        membership,
        [
            "comparison",
            "rows_in_both",
            "exante_only_rows",
            "v1_primary_only_rows",
            "v2_robustness_only_rows",
            "exante_rows",
            "v1_primary_rows",
            "v2_robustness_rows",
        ],
    )
    table_rows = table1_rows(
        {
            "candidate_analysis_panel_v1": v1,
            "candidate_analysis_panel_v2_diagnostic": v2,
            "candidate_analysis_panel_exante_v0_diagnostic": exante,
        }
    )
    table_fields = [
        "panel",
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
        "distance_score",
    ]
    write_csv(REPORT_DIR / "exante_candidate_panel_table1_diagnostic.csv", table_rows, table_fields)
    write_csv(
        REPORT_DIR / "exante_candidate_panel_filter_waterfall.csv",
        waterfall_rows(manifest_rows),
        ["stage", "rows", "notes"],
    )

    ex_summary = panel_summary("candidate_analysis_panel_exante_v0_diagnostic", exante) if not dry_run else {}
    table_ex = [r for r in table_rows if r["panel"] == "candidate_analysis_panel_exante_v0_diagnostic"]
    ex_total_mean = next((r["mean"] for r in table_ex if r["field"] == "total_return_candidate"), None)
    ex_treasury_excess_mean = next(
        (r["mean"] for r in table_ex if r["field"] == "treasury_tenor_matched_excess_return_candidate"), None
    )
    v1_overlap = next((r for r in membership if r["comparison"] == "exante_vs_v1_primary"), {})
    v2_overlap = next((r for r in membership if r["comparison"] == "exante_vs_v2_robustness"), {})
    memo = f"""# TRACE Ex-Ante Candidate Panel v0 Diagnostic Memo

Status: {'DRY RUN' if dry_run else 'CONSTRUCTED'}

Branch: `candidate_analysis_panel_exante_v0_diagnostic`

Rule: `trace_exante_rolling36_high_coupon_v0_diagnostic`

This branch is a tradability/data-uncertainty robustness diagnostic.  It does not replace v1, does not replace v2, and is not a final analysis-ready panel.

Construction source: `preliminary_characteristics_candidates`, policy `{builder.POLICY_VARIANT}`.

Main rule: paper-style candidate screens, rolling prior bond return-history count, and month-local CUSIP6 highest-coupon representative selection.  The rolling history screen uses observations strictly before the current `year_month`; the branch does not use v2 non-extreme policy membership and does not filter on realized return values.

Ex-ante rows: {ex_summary.get('rows', 'not available')}

Ex-ante CUSIP+symbol bonds: {ex_summary.get('cusip_symbol_bonds', 'not available')}

Paper gap: {ex_summary.get('row_gap_vs_paper', 'not available')} rows / {ex_summary.get('bond_gap_vs_paper', 'not available')} bonds

Overlap with v1: {v1_overlap.get('rows_in_both', 'not available')} rows in both; {v1_overlap.get('exante_only_rows', 'not available')} ex-ante-only rows; {v1_overlap.get('v1_primary_only_rows', 'not available')} v1-only rows.

Overlap with v2: {v2_overlap.get('rows_in_both', 'not available')} rows in both; {v2_overlap.get('exante_only_rows', 'not available')} ex-ante-only rows; {v2_overlap.get('v2_robustness_only_rows', 'not available')} v2-only rows.

Table I diagnostic means in percentage units:

- Ex-ante total return mean: {ex_total_mean if ex_total_mean is not None else 'not available'}
- Ex-ante Treasury-matched excess mean: {ex_treasury_excess_mean if ex_treasury_excess_mean is not None else 'not available'}

Main caveats:

- `year_month` combines return candidates with begin/end endpoint information.  The branch treats it as the return/evaluation month and avoids end endpoint or realized return values for inclusion.
- Coupon and maturity are contractual/as-of style fields, but begin/end field timing remains a documentation caveat.
- The preliminary-characteristics availability requirement is a model-ready/reconciliation-engineering ingredient, not a pure tradability screen.
- The 36-month rolling history screen is intentionally not tuned to match the paper anchor.

Recommended next step: compare this ex-ante branch in Table I and model-readiness diagnostics against v1 primary and v2 robustness before deciding whether it should enter any portfolio/model robustness table.
"""
    (REPORT_DIR / "exante_candidate_panel_memo.md").write_text(memo)
    return {
        "exante_rows": ex_summary.get("rows"),
        "exante_bonds": ex_summary.get("cusip_symbol_bonds"),
        "v1_overlap": v1_overlap,
        "v2_overlap": v2_overlap,
        "ex_total_mean": ex_total_mean,
        "ex_treasury_excess_mean": ex_treasury_excess_mean,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, required=True)
    parser.add_argument("--start-month", type=int, required=True)
    parser.add_argument("--end-year", type=int, required=True)
    parser.add_argument("--end-month", type=int, required=True)
    parser.add_argument("--history-min-months", type=int, default=36)
    parser.add_argument("--panel-name", default=DEFAULT_PANEL_NAME)
    parser.add_argument("--rule-name", default=DEFAULT_RULE_NAME)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    months = month_range_safe(args.start_year, args.start_month, args.end_year, args.end_month)
    start = time.time()
    history_counts = precompute_history_counts(args.end_year, args.end_month)
    rows: list[dict[str, Any]] = []

    for year, month in months:
        try:
            row = builder.construct_month(
                year,
                month,
                history_min_months=args.history_min_months,
                panel_name=args.panel_name,
                rule_name=args.rule_name,
                history_counts=history_counts,
                write_output=not args.dry_run,
                overwrite=args.overwrite,
            )
            row["history_min_months"] = args.history_min_months
            rows.append(row)
            if row["duplicate_selected_keys"]:
                raise ValueError(f"Duplicate selected keys in {ym(year, month)}")
            if row["forbidden_column_present"]:
                raise ValueError(f"Forbidden columns in {ym(year, month)}: {row.get('forbidden_columns')}")
        except Exception as exc:
            failed = {
                "year": year,
                "month": month,
                "panel_name": args.panel_name,
                "rule_name": args.rule_name,
                "status": "failed",
                "selected_v0_rows": 0,
                "selected_cusip_symbol_bonds": 0,
                "duplicate_selected_keys": None,
                "forbidden_column_present": None,
                "output_path": str(builder.output_path(year, month, args.panel_name, args.rule_name)),
                "runtime_seconds": None,
                "error_message": str(exc),
                "history_min_months": args.history_min_months,
            }
            rows.append(failed)
            upsert_manifest(rows, args.dry_run, set(months))
            raise

    upsert_manifest(rows, args.dry_run, set(months))
    report_summary = create_reports(rows, args.dry_run)
    elapsed = time.time() - start

    statuses = {row["status"] for row in rows}
    print("ex-ante branch construction status:", "PASS" if statuses <= {"succeeded", "skipped_existing", "dry_run"} else "CHECK")
    print("months processed:", len(rows))
    print("upstream source used: preliminary_characteristics_candidates / baseline_median_w5_10_200")
    print("history minimum months:", args.history_min_months)
    print("ex-ante rows/bonds:", report_summary.get("exante_rows"), "/", report_summary.get("exante_bonds"))
    print("overlap with v1:", report_summary.get("v1_overlap"))
    print("overlap with v2:", report_summary.get("v2_overlap"))
    print(
        "Table I diagnostic means:",
        "total_return=",
        report_summary.get("ex_total_mean"),
        "treasury_excess=",
        report_summary.get("ex_treasury_excess_mean"),
    )
    print("elapsed seconds:", round(elapsed, 2))


if __name__ == "__main__":
    main()
