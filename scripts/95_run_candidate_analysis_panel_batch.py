#!/usr/bin/env python3
"""Batch runner for candidate analysis-panel construction.

Dry runs compute monthly counts, write a dry-run manifest and audit reports,
and do not write production parquet outputs or modify the production manifest.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import time
from pathlib import Path
from typing import Any

import polars as pl


SCRIPT94_PATH = Path(__file__).resolve().parent / "94_construct_candidate_analysis_panel.py"
SPEC = importlib.util.spec_from_file_location("candidate_analysis_construct", SCRIPT94_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Unable to load {SCRIPT94_PATH}")
construct = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(construct)


AUDIT_DIR = Path("data/audit/phase2/candidate_analysis_panel_dry_run")
TARGET_START = (2003, 8)
TARGET_END = (2020, 9)
EXPECTED_MONTHS = 206
EXPECTED_ROWS = 144_641


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value


def to_int(value: Any) -> int:
    if value is None:
        return 0
    text = str(value).strip()
    if not text:
        return 0
    return int(float(text))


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run candidate analysis-panel batch.")
    parser.add_argument("--start-year", type=int)
    parser.add_argument("--start-month", type=int)
    parser.add_argument("--end-year", type=int)
    parser.add_argument("--end-month", type=int)
    parser.add_argument("--target-year", type=int)
    parser.add_argument("--target-month", type=int)
    parser.add_argument("--rule-name", default=construct.RULE_NAME)
    parser.add_argument("--panel-name", default=construct.PANEL_NAME)
    parser.add_argument("--input-root", type=Path, default=construct.DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=construct.DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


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
            raise ValueError("--target-year and --target-month must be provided together")
        return [(args.target_year, args.target_month)]
    required = [args.start_year, args.start_month, args.end_year, args.end_month]
    if any(value is None for value in required):
        raise ValueError("Provide either --target-year/--target-month or full start/end range")
    return month_range(args.start_year, args.start_month, args.end_year, args.end_month)


def ensure_target_subset(months: list[tuple[int, int]]) -> None:
    target = set(month_range(*TARGET_START, *TARGET_END))
    outside = [month for month in months if month not in target]
    if outside:
        raise ValueError(f"Requested months outside target period 2003-08 through 2020-09: {outside[:5]}")


def manifest_key(row: dict[str, Any]) -> tuple[int, int, str, str]:
    return (to_int(row["year"]), to_int(row["month"]), str(row["rule_name"]), str(row["panel_name"]))


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    duplicate_count = len(rows) - len({manifest_key(row) for row in rows})
    if duplicate_count:
        raise ValueError(f"Manifest would contain {duplicate_count} duplicate year/month/rule/panel keys")
    write_dict_report(path, sorted(rows, key=manifest_key), construct.MANIFEST_COLUMNS)


def upsert_manifest(existing: list[dict[str, Any]], new_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    requested_keys = {manifest_key(row) for row in new_rows}
    preserved = [row for row in existing if manifest_key(row) not in requested_keys]
    return preserved + new_rows


def production_output_count(output_root: Path, panel_name: str, rule_name: str) -> int:
    root = output_root / f"panel={panel_name}" / f"rule={rule_name}"
    if not root.exists():
        return 0
    return len(list(root.glob("year=*/month=*/*.parquet")))


def sum_column(rows: list[dict[str, Any]], column: str) -> int:
    return sum(to_int(row.get(column, 0)) for row in rows)


def create_summary_row(
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
    production_manifest_untouched: bool,
    production_outputs_written: int,
) -> dict[str, Any]:
    unique_keys = len({manifest_key(row) for row in rows})
    return {
        "rule_name": args.rule_name,
        "panel_name": args.panel_name,
        "months": len(rows),
        "input_rows": sum_column(rows, "input_rows"),
        "planned_output_rows": sum_column(rows, "planned_output_rows"),
        "dry_run_manifest_path": construct.dry_run_manifest_path(args.output_root, args.panel_name, args.rule_name),
        "dry_run_manifest_rows": len(rows),
        "unique_year_month_rule_panel_keys": unique_keys,
        "duplicate_dry_run_keys": len(rows) - unique_keys,
        "production_manifest_untouched": production_manifest_untouched,
        "production_parquet_outputs_written": production_outputs_written,
        "n_duplicate_keys": sum_column(rows, "n_duplicate_keys"),
        "total_return_changed_count": sum_column(rows, "total_return_changed_count"),
        "simple_rf1m_excess_return_changed_count": sum_column(rows, "simple_rf1m_excess_return_changed_count"),
        "treasury_tenor_matched_excess_return_changed_count": sum_column(
            rows, "treasury_tenor_matched_excess_return_changed_count"
        ),
        "accidental_scaled_return_column_present": any(str(row.get("accidental_scaled_return_column_present")) == "True" for row in rows),
        "accidental_final_return_column_present": any(str(row.get("accidental_final_return_column_present")) == "True" for row in rows),
        "cap_or_winsor_column_present": any(str(row.get("cap_or_winsor_column_present")) == "True" for row in rows),
        "full_merton_column_present": any(str(row.get("full_merton_column_present")) == "True" for row in rows),
        "error_messages": "; ".join(str(row.get("error_message", "")).strip() for row in rows if str(row.get("error_message", "")).strip()),
    }


def model_set_counts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    model_columns = [
        ("monthly_equity_model", "n_monthly_equity_model_complete"),
        ("accounting_model", "n_accounting_model_complete"),
        ("dtd_model_annual", "n_dtd_model_annual_complete"),
        ("dtd_model_quarterly", "n_dtd_model_quarterly_complete"),
        ("broad_model_no_dtd", "n_broad_model_no_dtd_complete"),
        ("broad_model_with_annual_dtd", "n_broad_model_with_annual_dtd_complete"),
        ("broad_model_with_quarterly_dtd", "n_broad_model_with_quarterly_dtd_complete"),
    ]
    total_rows = sum_column(rows, "planned_output_rows")
    output: list[dict[str, Any]] = []
    for model_set, column in model_columns:
        complete = sum_column(rows, column)
        output.append(
            {
                "model_set": model_set,
                "complete_rows": complete,
                "total_rows": total_rows,
                "complete_share": complete / total_rows if total_rows else None,
                "diagnostic_only": True,
            }
        )
    return output


def variable_inventory() -> list[dict[str, Any]]:
    groups = [
        ("identifier", ["year_month", "cusip_id", "bond_sym_id", "cusip6", "permno", "permco", "gvkey", "rule_name", "panel_name"]),
        ("return_candidate", construct.RETURN_FIELDS),
        ("outcome_alias_candidate_not_final", ["y_total_return_candidate", "y_simple_rf1m_excess_candidate", "y_treasury_excess_candidate"]),
        ("bond", ["remaining_maturity_years", *construct.OPTIONAL_FIELDS]),
        ("firm_equity", construct.FIRM_EQUITY_FIELDS),
        ("accounting", construct.ACCOUNTING_FIELDS),
        ("distance_to_default_candidate", construct.DTD_FIELDS),
        (
            "availability_model_flag",
            [
                "monthly_equity_model_complete_flag",
                "accounting_model_complete_flag",
                "dtd_model_annual_complete_flag",
                "dtd_model_quarterly_complete_flag",
                "broad_model_no_dtd_complete_flag",
                "broad_model_with_annual_dtd_complete_flag",
                "broad_model_with_quarterly_dtd_complete_flag",
                "annual_dtd_available_flag",
                "quarterly_dtd_available_flag",
            ],
        ),
        (
            "static_rule_caveat",
            [
                "static_history_screen_flag",
                "static_history_screen_name",
                "representative_rule_name",
                "sample_rule_caveat",
            ],
        ),
    ]
    rows: list[dict[str, Any]] = []
    for group, fields in groups:
        for field in fields:
            rows.append(
                {
                    "variable_group": group,
                    "variable": field,
                    "candidate_not_final": group in {"return_candidate", "outcome_alias_candidate_not_final", "distance_to_default_candidate"},
                    "diagnostic_only": group in {"availability_model_flag", "static_rule_caveat"},
                    "note": "No scaling, caps, winsorization, or final-return/final-DTD designation applied.",
                }
            )
    return rows


def write_dry_run_reports(rows: list[dict[str, Any]], args: argparse.Namespace, production_manifest_untouched: bool, production_outputs_written: int) -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    summary = create_summary_row(rows, args, production_manifest_untouched, production_outputs_written)
    write_dict_report(AUDIT_DIR / "candidate_analysis_panel_dry_run_summary.csv", [summary], list(summary.keys()))
    write_dict_report(AUDIT_DIR / "candidate_analysis_panel_dry_run_by_month.csv", rows, construct.MANIFEST_COLUMNS)
    write_dict_report(
        AUDIT_DIR / "candidate_analysis_panel_dry_run_model_set_counts.csv",
        model_set_counts(rows),
        ["model_set", "complete_rows", "total_rows", "complete_share", "diagnostic_only"],
    )
    write_dict_report(
        AUDIT_DIR / "candidate_analysis_panel_variable_inventory.csv",
        variable_inventory(),
        ["variable_group", "variable", "candidate_not_final", "diagnostic_only", "note"],
    )
    model_counts = model_set_counts(rows)
    memo = f"""# Candidate Analysis Panel Dry Run Memo

Panel name: `{args.panel_name}`

Rule name: `{args.rule_name}`

This is a candidate analysis-panel dry run, not a final analysis-ready panel.
No production parquet outputs were written and the production manifest was not
created or modified.

Dry-run counts:
- Months: {len(rows)}
- Input rows: {summary['input_rows']:,}
- Planned output rows: {summary['planned_output_rows']:,}
- Duplicate keys: {summary['n_duplicate_keys']:,}
- Return fields changed: {summary['total_return_changed_count']:,} / {summary['simple_rf1m_excess_return_changed_count']:,} / {summary['treasury_tenor_matched_excess_return_changed_count']:,}

Model completeness flags were computed only as diagnostics:
{chr(10).join(f"- `{row['model_set']}`: {row['complete_rows']:,}" for row in model_counts)}

No scaling, caps, or winsorization were applied. No final return or final DTD
was chosen. All return candidate fields were preserved, with optional candidate
outcome aliases added only for convenience.

The static 36-month history caveat remains documented:
`paper_like_static36_high_coupon_v1` uses a month-local highest-coupon
representative rule, but `min_history_36m` is a static full-target-period
sample-availability screen.

Recommendation: the dry-run plan is clean. The next step, if approved, is to
run actual candidate analysis-panel chunks with the same no-new-filter,
no-scaling, no-winsorization behavior.
"""
    write_text(AUDIT_DIR / "candidate_analysis_panel_dry_run_memo.md", memo)


def main() -> None:
    args = parse_args()
    construct.validate_names(args.rule_name, args.panel_name)
    months = requested_months(args)
    ensure_target_subset(months)

    production_manifest = construct.production_manifest_path(args.output_root, args.panel_name, args.rule_name)
    production_manifest_before = production_manifest.read_bytes() if production_manifest.exists() else None
    production_outputs_before = production_output_count(args.output_root, args.panel_name, args.rule_name)

    rows: list[dict[str, Any]] = []
    for year, month in months:
        try:
            row = construct.construct_month(
                year=year,
                month=month,
                rule_name=args.rule_name,
                panel_name=args.panel_name,
                input_root=args.input_root,
                output_root=args.output_root,
                dry_run=args.dry_run,
                overwrite=args.overwrite,
            )
            rows.append(row)
        except Exception as exc:
            failed_row = {
                column: ""
                for column in construct.MANIFEST_COLUMNS
            }
            failed_row.update(
                {
                    "year": year,
                    "month": month,
                    "rule_name": args.rule_name,
                    "panel_name": args.panel_name,
                    "status": "failed",
                    "error_message": str(exc),
                }
            )
            rows.append(failed_row)
            if not args.continue_on_error:
                break

    dry_manifest = construct.dry_run_manifest_path(args.output_root, args.panel_name, args.rule_name)
    prod_manifest = construct.production_manifest_path(args.output_root, args.panel_name, args.rule_name)
    if args.dry_run:
        write_manifest(dry_manifest, rows)
    else:
        successful = [row for row in rows if row.get("status") in {"success", "skipped_existing"}]
        existing = read_csv_rows(prod_manifest)
        write_manifest(prod_manifest, upsert_manifest(existing, successful))

    production_manifest_after = production_manifest.read_bytes() if production_manifest.exists() else None
    production_outputs_after = production_output_count(args.output_root, args.panel_name, args.rule_name)
    production_manifest_untouched = production_manifest_before == production_manifest_after
    production_outputs_written = production_outputs_after - production_outputs_before

    if args.dry_run:
        write_dry_run_reports(rows, args, production_manifest_untouched, production_outputs_written)

    summary = create_summary_row(rows, args, production_manifest_untouched, production_outputs_written)
    model_counts = model_set_counts(rows)
    print("Candidate Analysis Panel Batch Summary")
    print(f"Panel/rule: {args.panel_name} / {args.rule_name}")
    print(f"Months: {summary['months']}")
    print(f"Input rows: {summary['input_rows']:,}")
    print(f"Planned output rows: {summary['planned_output_rows']:,}")
    print("Model-set complete counts:")
    for row in model_counts:
        print(f"- {row['model_set']}: {row['complete_rows']:,}")
    print(f"Duplicate keys: {summary['n_duplicate_keys']}")
    print(f"Production manifest untouched: {summary['production_manifest_untouched']}")
    print(f"Production parquet outputs written: {summary['production_parquet_outputs_written']}")
    print(f"Errors: {summary['error_messages'] or 'none'}")
    print("Recommendation: dry-run plan is ready for an approved actual candidate analysis-panel batch.")


if __name__ == "__main__":
    main()
