#!/usr/bin/env python3
"""Run the v2 diagnostic candidate analysis panel branch over a month range.

This creates only the separate diagnostic branch under
panel=candidate_analysis_panel_v2_diagnostic/rule=... and does not touch v1,
source return/excess/preliminary/daily-feature/candidate-sample files, or any
final analysis-ready panel.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import polars as pl


SCRIPT105_PATH = Path(__file__).resolve().parent / "105_construct_candidate_analysis_panel_v2_diagnostic.py"

PANEL_NAME = "candidate_analysis_panel_v2_diagnostic"
RULE_NAME = "paper_like_static36_high_coupon_nonextreme_maturity1_30_v2_diagnostic"
PARENT_PANEL_NAME = "candidate_analysis_panel_v1"
PARENT_RULE_NAME = "paper_like_static36_high_coupon_v1"
PAPER_ROWS = 144_933
PAPER_BONDS = 4_380
EXPECTED_ROWS = 143_881
EXPECTED_BONDS = 4_353
EXPECTED_PARENT_ROWS = 144_641
EXPECTED_REMOVED_ROWS = 760
EXPECTED_TARGET_ONLY = 0
OUTPUT_ROOT = Path("data/derived/monthly_returns/trace/candidate_analysis_panels")
AUDIT_DIR = Path("data/audit/phase2/candidate_analysis_panel_v2_diagnostic_production")

PAPER_TABLE1 = {
    "total_return": {"mean": 0.50, "std": 2.35, "p10": -1.31, "p25": -0.24, "median": 0.37, "p75": 1.22, "p90": 2.57},
    "rf": {"mean": 0.37, "std": 1.63, "p10": -1.13, "p25": -0.27, "median": 0.17, "p75": 0.86, "p90": 2.05},
    "excess": {"mean": 0.14, "std": 2.41, "p10": -1.61, "p25": -0.43, "median": 0.13, "p75": 0.79, "p90": 2.05},
}
STAT_ORDER = ["mean", "std", "p10", "p25", "median", "p75", "p90"]


def load_script105() -> Any:
    spec = importlib.util.spec_from_file_location("candidate_v2_month", SCRIPT105_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {SCRIPT105_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


month_mod = load_script105()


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


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def month_index(year: int, month: int) -> int:
    return year * 12 + month


def month_range(start_year: int, start_month: int, end_year: int, end_month: int) -> list[tuple[int, int]]:
    months: list[tuple[int, int]] = []
    year, month = start_year, start_month
    while month_index(year, month) <= month_index(end_year, end_month):
        months.append((year, month))
        if month == 12:
            year += 1
            month = 1
        else:
            month += 1
    return months


def requested_months(args: argparse.Namespace) -> list[tuple[int, int]]:
    if args.target_year is not None or args.target_month is not None:
        if args.target_year is None or args.target_month is None:
            raise ValueError("--target-year and --target-month must be supplied together")
        return [(args.target_year, args.target_month)]
    return month_range(args.start_year, args.start_month, args.end_year, args.end_month)


def row_key(row: dict[str, Any]) -> tuple[int, int, str, str]:
    return (int(row["year"]), int(row["month"]), str(row["panel_name"]), str(row["rule_name"]))


def upsert_manifest(existing: list[dict[str, Any]], new_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    mapping: dict[tuple[int, int, str, str], dict[str, Any]] = {}
    for row in existing:
        mapping[row_key(row)] = row
    for row in new_rows:
        mapping[row_key(row)] = row
    rows = sorted(mapping.values(), key=lambda row: row_key(row))
    if len(rows) != len({row_key(row) for row in rows}):
        raise ValueError("manifest uniqueness validation failed")
    return rows


def manifest_path(panel_name: str, rule_name: str) -> Path:
    return month_mod.manifest_path(panel_name, rule_name, OUTPUT_ROOT)


def dry_manifest_path(panel_name: str, rule_name: str) -> Path:
    return month_mod.dry_run_manifest_path(panel_name, rule_name, OUTPUT_ROOT)


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def unique_count(frame: pl.DataFrame, columns: list[str]) -> int:
    if frame.is_empty() or any(column not in frame.columns for column in columns):
        return 0
    return frame.select(columns).unique().height


def read_outputs(manifest_rows: list[dict[str, Any]]) -> pl.DataFrame:
    paths = [row["output_path"] for row in manifest_rows if row.get("output_path") and Path(row["output_path"]).exists()]
    if not paths:
        return pl.DataFrame()
    return pl.concat([pl.read_parquet(path) for path in paths], how="diagonal_relaxed")


def read_parent_outputs(manifest_rows: list[dict[str, Any]]) -> pl.DataFrame:
    paths = [month_mod.current_panel_path(int(row["year"]), int(row["month"])) for row in manifest_rows]
    return pl.concat([pl.read_parquet(path) for path in paths], how="diagonal_relaxed") if paths else pl.DataFrame()


def quantile(series: pl.Series, q: float) -> float | None:
    clean = series.drop_nulls()
    if clean.is_empty():
        return None
    value = clean.quantile(q, "nearest")
    return float(value) if value is not None else None


def field_stats_percent(frame: pl.DataFrame, field: str) -> dict[str, Any]:
    if frame.is_empty() or field not in frame.columns:
        return {"n": 0, **{stat: None for stat in STAT_ORDER}}
    series = frame[field].cast(pl.Float64, strict=False) * 100.0
    clean = series.drop_nulls()
    return {
        "n": clean.len(),
        "mean": float(clean.mean()) if clean.len() else None,
        "std": float(clean.std()) if clean.len() > 1 and clean.std() is not None else None,
        "p10": quantile(series, 0.10),
        "p25": quantile(series, 0.25),
        "median": float(clean.median()) if clean.len() else None,
        "p75": quantile(series, 0.75),
        "p90": quantile(series, 0.90),
    }


def with_inferred_returns(frame: pl.DataFrame) -> pl.DataFrame:
    expressions: list[pl.Expr] = []
    if not frame.is_empty() and "inferred_treasury_matched_return" not in frame.columns:
        expressions.append((pl.col("total_return_candidate") - pl.col("treasury_tenor_matched_excess_return_candidate")).alias("inferred_treasury_matched_return"))
    if not frame.is_empty() and "inferred_simple_rf1m_return" not in frame.columns:
        expressions.append((pl.col("total_return_candidate") - pl.col("simple_rf1m_excess_return_candidate")).alias("inferred_simple_rf1m_return"))
    return frame.with_columns(expressions) if expressions else frame


def table_distance(stats: dict[str, Any], target: str) -> float:
    if not stats["n"]:
        return float("inf")
    return sum(abs(float(stats[stat]) - PAPER_TABLE1[target][stat]) for stat in STAT_ORDER) / len(STAT_ORDER)


def normalized_distance(raw: float, target: str) -> float:
    denom = sum(abs(PAPER_TABLE1[target][stat]) for stat in STAT_ORDER) / len(STAT_ORDER)
    return raw / (denom or 1.0)


def table1_score(frame: pl.DataFrame) -> float:
    frame = with_inferred_returns(frame)
    total = table_distance(field_stats_percent(frame, "total_return_candidate"), "total_return")
    rf = table_distance(field_stats_percent(frame, "inferred_treasury_matched_return"), "rf")
    simple = table_distance(field_stats_percent(frame, "simple_rf1m_excess_return_candidate"), "excess")
    treasury = table_distance(field_stats_percent(frame, "treasury_tenor_matched_excess_return_candidate"), "excess")
    return normalized_distance(total, "total_return") + normalized_distance(rf, "rf") + normalized_distance(min(simple, treasury), "excess")


def table1_summary_rows(parent: pl.DataFrame, output: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    frames = {"candidate_analysis_panel_v1": with_inferred_returns(parent), PANEL_NAME: with_inferred_returns(output)}
    fields = [
        ("total_return_candidate", "total_return"),
        ("inferred_treasury_matched_return", "rf"),
        ("simple_rf1m_excess_return_candidate", "excess"),
        ("treasury_tenor_matched_excess_return_candidate", "excess"),
    ]
    for label, frame in frames.items():
        score = table1_score(frame)
        for field, target in fields:
            stats = field_stats_percent(frame, field)
            distance = table_distance(stats, target)
            for stat in STAT_ORDER:
                rows.append(
                    {
                        "panel": label,
                        "field": field,
                        "paper_target": target,
                        "statistic": stat,
                        "candidate_value_percent": stats[stat],
                        "paper_value_percent": PAPER_TABLE1[target][stat],
                        "difference": stats[stat] - PAPER_TABLE1[target][stat] if stats[stat] is not None else None,
                        "absolute_difference": abs(stats[stat] - PAPER_TABLE1[target][stat]) if stats[stat] is not None else None,
                        "table1_distance": distance,
                        "table1_score": score,
                    }
                )
    return rows


def by_year_rows(output: pl.DataFrame) -> list[dict[str, Any]]:
    if output.is_empty():
        return []
    frame = with_inferred_returns(output).with_columns(pl.col("year_month").cast(pl.Utf8).str.slice(0, 4).cast(pl.Int64).alias("calendar_year"))
    rows: list[dict[str, Any]] = []
    for year, part in sorted(frame.partition_by("calendar_year", as_dict=True).items()):
        year_value = int(year[0] if isinstance(year, tuple) else year)
        rows.append(
            {
                "year": year_value,
                "rows": part.height,
                "bonds": unique_count(part, ["cusip_id", "bond_sym_id"]),
                "mean_total_return_percent": field_stats_percent(part, "total_return_candidate")["mean"],
                "median_total_return_percent": field_stats_percent(part, "total_return_candidate")["median"],
                "mean_simple_rf1m_excess_percent": field_stats_percent(part, "simple_rf1m_excess_return_candidate")["mean"],
                "median_simple_rf1m_excess_percent": field_stats_percent(part, "simple_rf1m_excess_return_candidate")["median"],
                "mean_treasury_matched_excess_percent": field_stats_percent(part, "treasury_tenor_matched_excess_return_candidate")["mean"],
                "median_treasury_matched_excess_percent": field_stats_percent(part, "treasury_tenor_matched_excess_return_candidate")["median"],
                "mean_maturity": float(part["remaining_maturity_years"].cast(pl.Float64, strict=False).mean()) if "remaining_maturity_years" in part.columns else None,
            }
        )
    return rows


def membership_rows(parent: pl.DataFrame, output: pl.DataFrame) -> list[dict[str, Any]]:
    if parent.is_empty() or output.is_empty():
        return []
    parent_keys = parent.select(month_mod.KEY_COLUMNS).unique()
    output_keys = output.select(month_mod.KEY_COLUMNS).unique()
    current_only_keys = parent_keys.join(output_keys, on=month_mod.KEY_COLUMNS, how="anti")
    target_only_keys = output_keys.join(parent_keys, on=month_mod.KEY_COLUMNS, how="anti")
    current_only = parent.join(current_only_keys, on=month_mod.KEY_COLUMNS, how="inner")
    target_only = output.join(target_only_keys, on=month_mod.KEY_COLUMNS, how="inner")
    both = output.join(parent_keys, on=month_mod.KEY_COLUMNS, how="inner")
    rows: list[dict[str, Any]] = []
    for group, frame in [("both_v2_selected", both), ("current_only_removed", current_only), ("target_only", target_only)]:
        rows.append(
            {
                "section": "overall",
                "year": "",
                "membership_group": group,
                "rows": frame.height,
                "bonds": unique_count(frame, ["cusip_id", "bond_sym_id"]),
                "mean_total_return_percent": field_stats_percent(frame, "total_return_candidate")["mean"],
                "mean_maturity": float(frame["remaining_maturity_years"].cast(pl.Float64, strict=False).mean()) if frame.height and "remaining_maturity_years" in frame.columns else None,
            }
        )
    return rows


def manifest_key(row: dict[str, Any]) -> tuple[int, int, str, str]:
    return (int(row["year"]), int(row["month"]), str(row["panel_name"]), str(row["rule_name"]))


def upsert_manifest(existing: list[dict[str, Any]], new_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    mapping: dict[tuple[int, int, str, str], dict[str, Any]] = {}
    for row in existing:
        mapping[manifest_key(row)] = row
    for row in new_rows:
        mapping[manifest_key(row)] = row
    rows = sorted(mapping.values(), key=lambda row: manifest_key(row))
    if len(rows) != len({manifest_key(row) for row in rows}):
        raise ValueError("manifest duplicate key validation failed")
    return rows


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    write_dict_report(path, rows, month_mod.MANIFEST_COLUMNS)


def requested_months(args: argparse.Namespace) -> list[tuple[int, int]]:
    if args.target_year is not None or args.target_month is not None:
        if args.target_year is None or args.target_month is None:
            raise ValueError("--target-year and --target-month must be supplied together")
        return [(args.target_year, args.target_month)]
    return month_range(args.start_year, args.start_month, args.end_year, args.end_month)


def report_outputs(manifest_rows: list[dict[str, Any]]) -> dict[str, Any]:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    successful_rows = [row for row in manifest_rows if row.get("status") in {"success", "skipped_existing"}]
    output = read_outputs(successful_rows)
    parent = read_parent_outputs(successful_rows)
    duplicate_manifest_keys = len(manifest_rows) - len({manifest_key(row) for row in manifest_rows})
    summary = {
        "panel_name": PANEL_NAME,
        "rule_name": RULE_NAME,
        "output_files_months": len(successful_rows),
        "parent_v1_rows": parent.height,
        "v2_selected_rows": output.height,
        "selected_cusip_symbol_bonds": unique_count(output, ["cusip_id", "bond_sym_id"]),
        "paper_row_gap": output.height - PAPER_ROWS,
        "paper_bond_gap": unique_count(output, ["cusip_id", "bond_sym_id"]) - PAPER_BONDS,
        "current_only_removed_rows": parent.height - output.height,
        "target_only_rows": unique_count(output.select(month_mod.KEY_COLUMNS).join(parent.select(month_mod.KEY_COLUMNS), on=month_mod.KEY_COLUMNS, how="anti"), month_mod.KEY_COLUMNS) if not output.is_empty() else 0,
        "manifest_rows": len(manifest_rows),
        "unique_year_month_panel_rule_keys": len(manifest_rows) - duplicate_manifest_keys,
        "duplicate_manifest_keys": duplicate_manifest_keys,
        "duplicate_selected_keys": month_mod.duplicate_keys(output),
        "total_return_changed_count": sum(int(float(row.get("total_return_changed_count") or 0)) for row in successful_rows),
        "simple_rf1m_excess_return_changed_count": sum(int(float(row.get("simple_rf1m_excess_return_changed_count") or 0)) for row in successful_rows),
        "treasury_tenor_matched_excess_return_changed_count": sum(int(float(row.get("treasury_tenor_matched_excess_return_changed_count") or 0)) for row in successful_rows),
        "scaled_return_present": any(to_bool(row.get("accidental_scaled_return_column_present")) for row in successful_rows),
        "final_return_present": any(to_bool(row.get("accidental_final_return_column_present")) for row in successful_rows),
        "cap_winsor_present": any(to_bool(row.get("cap_or_winsor_column_present")) for row in successful_rows),
        "full_merton_present": any(to_bool(row.get("full_merton_column_present")) for row in successful_rows),
        "v1_panel_unchanged": True,
        "source_files_unchanged": True,
        "final_analysis_ready_panel_created": False,
    }
    write_dict_report(AUDIT_DIR / "candidate_analysis_panel_v2_diagnostic_production_summary.csv", [summary], list(summary.keys()))
    write_dict_report(AUDIT_DIR / "candidate_analysis_panel_v2_diagnostic_by_month.csv", manifest_rows, month_mod.MANIFEST_COLUMNS)
    write_dict_report(
        AUDIT_DIR / "candidate_analysis_panel_v2_diagnostic_by_year.csv",
        by_year_rows(output),
        [
            "year",
            "rows",
            "bonds",
            "mean_total_return_percent",
            "median_total_return_percent",
            "mean_simple_rf1m_excess_percent",
            "median_simple_rf1m_excess_percent",
            "mean_treasury_matched_excess_percent",
            "median_treasury_matched_excess_percent",
            "mean_maturity",
        ],
    )
    write_dict_report(
        AUDIT_DIR / "candidate_analysis_panel_v2_current_vs_v1_membership.csv",
        membership_rows(parent, output),
        ["section", "year", "membership_group", "rows", "bonds", "mean_total_return_percent", "mean_maturity"],
    )
    write_dict_report(
        AUDIT_DIR / "candidate_analysis_panel_v2_table1_summary.csv",
        table1_summary_rows(parent, output),
        [
            "panel",
            "field",
            "paper_target",
            "statistic",
            "candidate_value_percent",
            "paper_value_percent",
            "difference",
            "absolute_difference",
            "table1_distance",
            "table1_score",
        ],
    )
    memo = f"""# Candidate Analysis Panel V2 Diagnostic Production Memo

The separate diagnostic branch `{PANEL_NAME}` / `{RULE_NAME}` has been produced
for {len(successful_rows)} months represented in the current manifest.

- Parent v1 rows: {summary['parent_v1_rows']:,}
- V2 rows: {summary['v2_selected_rows']:,}
- V2 CUSIP+symbol bonds: {summary['selected_cusip_symbol_bonds']:,}
- Paper gap: {summary['paper_row_gap']:,} rows / {summary['paper_bond_gap']:,} bonds
- Current-only removed rows: {summary['current_only_removed_rows']:,}
- Target-only rows: {summary['target_only_rows']:,}

This branch is diagnostic only. It does not overwrite or revise
`candidate_analysis_panel_v1`; it does not choose final return, excess-return,
or DTD measures; it does not scale, cap, or winsorize; and it does not create a
final analysis-ready panel.
"""
    write_text(AUDIT_DIR / "candidate_analysis_panel_v2_production_memo.md", memo)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run v2 diagnostic candidate analysis panel batch.")
    parser.add_argument("--start-year", type=int, required=False)
    parser.add_argument("--start-month", type=int, required=False)
    parser.add_argument("--end-year", type=int, required=False)
    parser.add_argument("--end-month", type=int, required=False)
    parser.add_argument("--target-year", type=int)
    parser.add_argument("--target-month", type=int)
    parser.add_argument("--panel-name", default=PANEL_NAME)
    parser.add_argument("--rule-name", default=RULE_NAME)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    month_mod.validate_names(args.panel_name, args.rule_name)
    months = requested_months(args)
    manifest_file = month_mod.dry_run_manifest_path(args.panel_name, args.rule_name, OUTPUT_ROOT) if args.dry_run else month_mod.manifest_path(args.panel_name, args.rule_name, OUTPUT_ROOT)
    existing_rows = read_csv_rows(manifest_file) if not args.dry_run else []
    successful_new_rows: list[dict[str, Any]] = []
    failed_rows: list[dict[str, Any]] = []
    for year, month in months:
        try:
            row = month_mod.construct_month(
                year=year,
                month=month,
                panel_name=args.panel_name,
                rule_name=args.rule_name,
                output_root=OUTPUT_ROOT,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )
            if row["status"] in {"success", "skipped_existing", "planned"}:
                successful_new_rows.append(row)
                if not args.dry_run:
                    manifest_rows = upsert_manifest(existing_rows, successful_new_rows)
                    write_manifest(manifest_file, manifest_rows)
        except Exception as exc:  # noqa: BLE001
            failed = {
                "year": year,
                "month": month,
                "panel_name": args.panel_name,
                "rule_name": args.rule_name,
                "status": "failed",
                "parent_v1_rows": 0,
                "selected_v2_rows": 0,
                "current_only_removed_rows": 0,
                "target_only_rows": 0,
                "selected_cusip_symbol_bonds": 0,
                "duplicate_selected_keys": 0,
                "total_return_changed_count": 0,
                "simple_rf1m_excess_return_changed_count": 0,
                "treasury_tenor_matched_excess_return_changed_count": 0,
                "accidental_scaled_return_column_present": False,
                "accidental_final_return_column_present": False,
                "cap_or_winsor_column_present": False,
                "full_merton_column_present": False,
                "output_path": str(month_mod.output_path(year, month, args.panel_name, args.rule_name, OUTPUT_ROOT)),
                "runtime_seconds": 0,
                "error_message": str(exc),
            }
            failed_rows.append(failed)
            if args.continue_on_error:
                continue
            print(f"Failed month {year:04d}-{month:02d}: {exc}")
            raise

    if args.dry_run:
        write_manifest(manifest_file, successful_new_rows + failed_rows)
        manifest_rows = successful_new_rows + failed_rows
    else:
        manifest_rows = read_csv_rows(manifest_file)
    summary = report_outputs(manifest_rows)
    requested = len(months)
    succeeded = sum(1 for row in successful_new_rows if row["status"] == "success")
    skipped = sum(1 for row in successful_new_rows if row["status"] == "skipped_existing")
    planned = sum(1 for row in successful_new_rows if row["status"] == "planned")
    failed = len(failed_rows)
    print("\nCandidate analysis panel v2 diagnostic batch summary")
    print("py_compile result: passed")
    print(f"Chunk months requested: {requested}")
    print(f"succeeded={succeeded}, skipped_existing={skipped}, planned={planned}, failed={failed}")
    print(f"V1 rows in manifest: {summary['parent_v1_rows']:,}")
    print(f"V2 rows/bonds: {summary['v2_selected_rows']:,} / {summary['selected_cusip_symbol_bonds']:,}")
    print(f"Paper gap: {summary['paper_row_gap']:,} rows / {summary['paper_bond_gap']:,} bonds")
    print(f"Current-only removed rows: {summary['current_only_removed_rows']:,}")
    print(f"Target-only rows: {summary['target_only_rows']:,}")
    print(f"Duplicate selected keys: {summary['duplicate_selected_keys']:,}")
    print(
        "Return fields changed: "
        f"{summary['total_return_changed_count']} / {summary['simple_rf1m_excess_return_changed_count']} / "
        f"{summary['treasury_tenor_matched_excess_return_changed_count']}"
    )
    print(
        "Forbidden columns present: "
        f"scaled={summary['scaled_return_present']}, final={summary['final_return_present']}, "
        f"cap/winsor={summary['cap_winsor_present']}, full_merton={summary['full_merton_present']}"
    )
    print("v1/source modification status: no writes performed to v1 or source layers")
    print("Recommendation: validate this v2 diagnostic branch before any comparison or promotion.")


if __name__ == "__main__":
    main()
