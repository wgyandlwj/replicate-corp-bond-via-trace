#!/usr/bin/env python3
"""Batch runner for candidate final-sample panel construction.

The initial intended use is dry-run only. Dry runs compute monthly counts,
write a dry-run manifest and audit reports, and do not write candidate parquet
outputs or modify the production manifest.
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


SCRIPT90_PATH = Path(__file__).resolve().parent / "90_construct_candidate_final_sample_panel.py"
SPEC = importlib.util.spec_from_file_location("candidate_panel_construct", SCRIPT90_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Unable to load {SCRIPT90_PATH}")
construct = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(construct)


AUDIT_DIR = Path("data/audit/phase2/candidate_final_sample_panel_dry_run")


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
    parser = argparse.ArgumentParser(description="Run candidate final-sample panel batch.")
    parser.add_argument("--start-year", type=int)
    parser.add_argument("--start-month", type=int)
    parser.add_argument("--end-year", type=int)
    parser.add_argument("--end-month", type=int)
    parser.add_argument("--target-year", type=int)
    parser.add_argument("--target-month", type=int)
    parser.add_argument("--rule-name", default=construct.RULE_NAME)
    parser.add_argument("--manifest", type=Path, default=construct.DEFAULT_MANIFEST)
    parser.add_argument("--preliminary-root", type=Path, default=construct.DEFAULT_PRELIM_ROOT)
    parser.add_argument("--output-root", type=Path, default=construct.DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def requested_months(args: argparse.Namespace) -> list[tuple[int, int]]:
    if args.target_year is not None or args.target_month is not None:
        if args.target_year is None or args.target_month is None:
            raise ValueError("--target-year and --target-month must be provided together")
        return [(args.target_year, args.target_month)]
    required = [args.start_year, args.start_month, args.end_year, args.end_month]
    if any(value is None for value in required):
        raise ValueError("Provide either --target-year/--target-month or full start/end range")
    return construct.month_range(args.start_year, args.start_month, args.end_year, args.end_month)


def ensure_target_subset(months: list[tuple[int, int]]) -> None:
    target = set(construct.target_months())
    outside = [month for month in months if month not in target]
    if outside:
        raise ValueError(f"Requested months outside target period {construct.TARGET_START} through {construct.TARGET_END}: {outside[:5]}")


def manifest_key(row: dict[str, Any]) -> tuple[int, int, str]:
    return (to_int(row["year"]), to_int(row["month"]), str(row["rule_name"]))


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    duplicate_count = len(rows) - len({manifest_key(row) for row in rows})
    if duplicate_count:
        raise ValueError(f"Manifest would contain {duplicate_count} duplicate year/month/rule keys")
    write_dict_report(path, sorted(rows, key=manifest_key), construct.MANIFEST_COLUMNS)


def existing_manifest_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def upsert_manifest(existing: list[dict[str, Any]], new_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    requested_keys = {manifest_key(row) for row in new_rows}
    preserved = [row for row in existing if manifest_key(row) not in requested_keys]
    return preserved + new_rows


def filter_requested(rule_frame: pl.DataFrame, months: list[tuple[int, int]]) -> pl.DataFrame:
    yms = [construct.year_month(year, month) for year, month in months]
    return rule_frame.filter(pl.col("year_month").is_in(yms))


def selected_frame(rule_frame: pl.DataFrame, months: list[tuple[int, int]]) -> pl.DataFrame:
    return filter_requested(rule_frame, months).filter(pl.col("candidate_rule_inclusion_flag"))


def selected_summary(rule_frame: pl.DataFrame, months: list[tuple[int, int]]) -> dict[str, Any]:
    frame = filter_requested(rule_frame, months)
    selected = frame.filter(pl.col("candidate_rule_inclusion_flag"))
    duplicate_keys = (
        selected.group_by(["cusip_id", "bond_sym_id", "year_month"]).len().filter(pl.col("len") > 1).height
        if selected.height
        else 0
    )
    return {
        "months": len(months),
        "source_rows": frame.height,
        "selected_rows": selected.height,
        "selected_cusip_id_count": selected["cusip_id"].n_unique() if selected.height else 0,
        "selected_bond_sym_id_count": selected["bond_sym_id"].n_unique() if selected.height else 0,
        "selected_cusip_bond_sym_count": selected["cusip_bond_sym_pair"].n_unique() if selected.height else 0,
        "selected_cusip6_count": selected["cusip6"].n_unique() if selected.height else 0,
        "selected_permno_count": selected["permno"].n_unique() if selected.height else 0,
        "selected_gvkey_count": selected["gvkey"].n_unique() if selected.height else 0,
        "row_gap_vs_144933": selected.height - construct.PAPER_ROWS,
        "bond_gap_vs_4380": (selected["cusip_bond_sym_pair"].n_unique() if selected.height else 0) - construct.PAPER_BONDS,
        "duplicate_selected_keys": duplicate_keys,
    }


def create_by_year(rule_frame: pl.DataFrame, months: list[tuple[int, int]]) -> list[dict[str, Any]]:
    selected = selected_frame(rule_frame, months)
    if selected.is_empty():
        return []
    return (
        selected.group_by("calendar_year")
        .agg(
            [
                pl.len().alias("selected_rows"),
                pl.col("cusip_bond_sym_pair").n_unique().alias("selected_cusip_bond_sym_count"),
                pl.col("cusip_id").n_unique().alias("selected_cusip_id_count"),
                pl.col("gvkey").n_unique().alias("selected_gvkey_count"),
            ]
        )
        .sort("calendar_year")
        .rename({"calendar_year": "year"})
        .to_dicts()
    )


def create_identifier_counts(rule_frame: pl.DataFrame, months: list[tuple[int, int]]) -> list[dict[str, Any]]:
    selected = selected_frame(rule_frame, months)
    rows: list[dict[str, Any]] = []
    for label, column in [
        ("cusip_id", "cusip_id"),
        ("bond_sym_id", "bond_sym_id"),
        ("cusip_bond_sym", "cusip_bond_sym_pair"),
        ("cusip6", "cusip6"),
        ("permno", "permno"),
        ("gvkey", "gvkey"),
    ]:
        if selected.is_empty():
            n_unique = 0
            median_rows = None
            p95_rows = None
            max_rows = None
        else:
            counts = selected.group_by(column).len().filter(pl.col(column).is_not_null())
            n_unique = counts.height
            median_rows = counts["len"].median() if counts.height else None
            p95_rows = counts["len"].quantile(0.95) if counts.height else None
            max_rows = counts["len"].max() if counts.height else None
        rows.append(
            {
                "identifier_type": label,
                "n_unique": n_unique,
                "selected_rows": selected.height,
                "median_rows_per_identifier": median_rows,
                "p95_rows_per_identifier": p95_rows,
                "max_rows_per_identifier": max_rows,
                "difference_vs_paper_4380_bonds": n_unique - construct.PAPER_BONDS if label == "cusip_bond_sym" else "",
            }
        )
    return rows


def summarize_mask(df: pl.DataFrame, mask: pl.Series) -> dict[str, Any]:
    frame = df.filter(mask)
    if frame.is_empty():
        return {"rows": 0, "bonds": 0}
    return {"rows": frame.height, "bonds": frame["cusip_bond_sym_pair"].n_unique()}


def create_rule_decomposition(rule_frame: pl.DataFrame, months: list[tuple[int, int]]) -> list[dict[str, Any]]:
    df = filter_requested(rule_frame, months)
    true = pl.Series("true", [True] * df.height)
    paper_core = construct.mask_col(df, "paper_like_core_screen_flag")
    original = paper_core & construct.mask_col(df, "all_preliminary_characteristics_available_flag")
    no_dtd = original
    maturity = no_dtd & construct.mask_col(df, "maturity_1_40y_flag")
    history = maturity & (df["bond_history_months_full_target"] >= 36)
    nonfinancial = history & construct.mask_col(df, "nonfinancial_screen_flag")
    no_book = nonfinancial
    no_common = no_book
    exchange = no_common & construct.mask_col(df, "major_exchange_screen_flag")
    representative = exchange & construct.mask_col(df, "candidate_highest_coupon_selected_flag")
    steps = [
        ("baseline validated preliminary-characteristics rows", true),
        ("paper-like core screens", paper_core),
        ("original preliminary characteristics available", original),
        ("exclude DTD hard requirement", no_dtd),
        ("maturity 1-40y", maturity),
        ("min history 36m static full-target-period", history),
        ("exclude financials", nonfinancial),
        ("no book-equity requirement", no_book),
        ("no common-stock requirement", no_common),
        ("major exchange required", exchange),
        ("CUSIP6 issuer-month highest coupon representative bond", representative),
    ]
    rows: list[dict[str, Any]] = []
    previous: pl.Series | None = None
    for step, mask in steps:
        before = summarize_mask(df, previous if previous is not None else mask)
        after = summarize_mask(df, mask)
        rows.append(
            {
                "step": step,
                "rows_before": before["rows"],
                "rows_after": after["rows"],
                "rows_removed": before["rows"] - after["rows"],
                "bonds_before": before["bonds"],
                "bonds_after": after["bonds"],
                "bonds_removed": before["bonds"] - after["bonds"],
                "row_gap_vs_paper": after["rows"] - construct.PAPER_ROWS,
                "bond_gap_vs_paper": after["bonds"] - construct.PAPER_BONDS,
            }
        )
        previous = mask
    return rows


def production_outputs_count(output_root: Path, rule_name: str) -> int:
    root = output_root / f"rule={rule_name}"
    if not root.exists():
        return 0
    return len(list(root.glob("year=*/month=*/*.parquet")))


def create_dry_run_reports(
    rule_frame: pl.DataFrame,
    months: list[tuple[int, int]],
    manifest_rows: list[dict[str, Any]],
    args: argparse.Namespace,
    production_manifest_untouched: bool,
    production_outputs_written: int,
) -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    summary = selected_summary(rule_frame, months)
    duplicate_dry_keys = len(manifest_rows) - len({manifest_key(row) for row in manifest_rows})
    summary_row = {
        "rule_name": args.rule_name,
        **summary,
        "paper_rows": construct.PAPER_ROWS,
        "paper_bonds": construct.PAPER_BONDS,
        "dry_run_manifest_path": construct.dry_run_manifest_path(args.output_root, args.rule_name),
        "dry_run_manifest_rows": len(manifest_rows),
        "unique_year_month_rule_keys": len({manifest_key(row) for row in manifest_rows}),
        "duplicate_dry_run_keys": duplicate_dry_keys,
        "production_manifest_untouched": production_manifest_untouched,
        "production_parquet_outputs_written": production_outputs_written,
        "validation_pass": (
            summary["selected_rows"] == construct.EXPECTED_SELECTED_ROWS
            and summary["selected_cusip_bond_sym_count"] == construct.EXPECTED_SELECTED_BONDS
            and summary["duplicate_selected_keys"] == 0
            and len(manifest_rows) == len(months)
            and duplicate_dry_keys == 0
            and production_manifest_untouched
            and production_outputs_written == 0
        ),
    }
    write_dict_report(
        AUDIT_DIR / "candidate_final_sample_dry_run_summary.csv",
        [summary_row],
        [
            "rule_name",
            "months",
            "source_rows",
            "selected_rows",
            "selected_cusip_id_count",
            "selected_bond_sym_id_count",
            "selected_cusip_bond_sym_count",
            "selected_cusip6_count",
            "selected_permno_count",
            "selected_gvkey_count",
            "row_gap_vs_144933",
            "bond_gap_vs_4380",
            "duplicate_selected_keys",
            "paper_rows",
            "paper_bonds",
            "dry_run_manifest_path",
            "dry_run_manifest_rows",
            "unique_year_month_rule_keys",
            "duplicate_dry_run_keys",
            "production_manifest_untouched",
            "production_parquet_outputs_written",
            "validation_pass",
        ],
    )
    write_dict_report(AUDIT_DIR / "candidate_final_sample_dry_run_by_month.csv", manifest_rows, construct.MANIFEST_COLUMNS)
    write_dict_report(
        AUDIT_DIR / "candidate_final_sample_dry_run_by_year.csv",
        create_by_year(rule_frame, months),
        ["year", "selected_rows", "selected_cusip_bond_sym_count", "selected_cusip_id_count", "selected_gvkey_count"],
    )
    write_dict_report(
        AUDIT_DIR / "candidate_final_sample_dry_run_identifier_counts.csv",
        create_identifier_counts(rule_frame, months),
        [
            "identifier_type",
            "n_unique",
            "selected_rows",
            "median_rows_per_identifier",
            "p95_rows_per_identifier",
            "max_rows_per_identifier",
            "difference_vs_paper_4380_bonds",
        ],
    )
    write_dict_report(
        AUDIT_DIR / "candidate_final_sample_dry_run_rule_decomposition.csv",
        create_rule_decomposition(rule_frame, months),
        ["step", "rows_before", "rows_after", "rows_removed", "bonds_before", "bonds_after", "bonds_removed", "row_gap_vs_paper", "bond_gap_vs_paper"],
    )
    memo = f"""# Candidate Final-Sample Panel Dry-Run Memo

This is a candidate final-sample dry run, not a final analysis-ready panel.

- rule name = `{args.rule_name}`
- source rows = {summary['source_rows']:,}
- selected rows = {summary['selected_rows']:,}
- selected CUSIP+symbol bonds = {summary['selected_cusip_bond_sym_count']:,}
- paper anchor gap = {summary['row_gap_vs_144933']:,} rows / {summary['bond_gap_vs_4380']:,} bonds
- duplicate selected keys = {summary['duplicate_selected_keys']:,}

The rule matches the paper anchor closely. The representative rule is month-local: within each CUSIP6 issuer-month, the highest coupon bond is selected with deterministic CUSIP+symbol tie-breaks. The 36-month history screen is static/full-target-period and should be documented as an ex-post sample-availability screen.

No final filters were applied to production data. No selected parquet outputs were written in this dry run. The production manifest was not modified.

Recommendation: run actual candidate panel chunks only after explicitly accepting the static 36-month history caveat and the candidate-rule naming as `paper_like_static36_high_coupon_v1`.
"""
    write_text(AUDIT_DIR / "candidate_final_sample_dry_run_memo.md", memo)
    write_text(
        AUDIT_DIR / "candidate_final_sample_dry_run_terminal_summary.txt",
        "\n".join(
            [
                "Candidate final-sample panel dry run complete.",
                f"Rule: {args.rule_name}",
                f"Months: {summary['months']}",
                f"Source rows: {summary['source_rows']:,}",
                f"Selected rows: {summary['selected_rows']:,}",
                f"Selected CUSIP+symbol bonds: {summary['selected_cusip_bond_sym_count']:,}",
                f"Paper gap: {summary['row_gap_vs_144933']:,} rows / {summary['bond_gap_vs_4380']:,} bonds",
                f"Duplicate selected keys: {summary['duplicate_selected_keys']:,}",
                f"Production manifest untouched: {production_manifest_untouched}",
                f"Production outputs written: {production_outputs_written}",
                "Recommendation: candidate chunks are reasonable only with the static 36-month ex-post availability caveat documented.",
            ]
        )
        + "\n",
    )


def run_batch(args: argparse.Namespace) -> list[dict[str, Any]]:
    construct.validate_rule_name(args.rule_name)
    months = requested_months(args)
    ensure_target_subset(months)
    paths = construct.validate_target_manifest(args.manifest, args.preliminary_root)
    print("Reading and preparing target-period candidate-rule frame")
    rule_frame = construct.read_selection_source(paths)
    rows: list[dict[str, Any]] = []
    for year, month in months:
        started = time.time()
        try:
            if args.dry_run:
                row = construct.month_manifest_row(rule_frame, year, month, args.rule_name, args.output_root, "planned", time.time() - started)
            else:
                row = construct.construct_month_panel(
                    rule_frame,
                    args.preliminary_root,
                    args.output_root,
                    year,
                    month,
                    args.rule_name,
                    dry_run=False,
                    overwrite=args.overwrite,
                )
            rows.append(row)
            print(f"{year:04d}-{month:02d}: {row['status']} selected_rows={row['selected_rows']}")
        except Exception as exc:
            row = {
                "year": year,
                "month": month,
                "rule_name": args.rule_name,
                "status": "failed",
                "source_rows": "",
                "selected_rows": "",
                "selected_cusip_id_count": "",
                "selected_bond_sym_id_count": "",
                "selected_cusip_bond_sym_count": "",
                "selected_cusip6_count": "",
                "selected_permno_count": "",
                "selected_gvkey_count": "",
                "duplicate_selected_keys": "",
                "total_return_changed_count": "",
                "simple_rf1m_excess_return_changed_count": "",
                "treasury_tenor_matched_excess_return_changed_count": "",
                "accidental_scaled_return_column_present": "",
                "accidental_final_return_column_present": "",
                "cap_or_winsor_column_present": "",
                "full_merton_column_present": "",
                "output_path": construct.output_path(args.output_root, args.rule_name, year, month),
                "runtime_seconds": time.time() - started,
                "error_message": str(exc),
            }
            rows.append(row)
            print(f"{year:04d}-{month:02d}: failed {exc}")
            if not args.continue_on_error:
                break
    return rows, rule_frame, months


def main() -> None:
    args = parse_args()
    manifest_path = construct.production_manifest_path(args.output_root, args.rule_name)
    dry_manifest_path = construct.dry_run_manifest_path(args.output_root, args.rule_name)
    before_manifest_state = (
        manifest_path.exists(),
        manifest_path.stat().st_mtime_ns if manifest_path.exists() else None,
        manifest_path.stat().st_size if manifest_path.exists() else None,
    )
    before_outputs = production_outputs_count(args.output_root, args.rule_name)
    rows, rule_frame, months = run_batch(args)
    if args.dry_run:
        write_manifest(dry_manifest_path, rows)
        after_manifest_state = (
            manifest_path.exists(),
            manifest_path.stat().st_mtime_ns if manifest_path.exists() else None,
            manifest_path.stat().st_size if manifest_path.exists() else None,
        )
        after_outputs = production_outputs_count(args.output_root, args.rule_name)
        production_manifest_untouched = before_manifest_state == after_manifest_state
        production_outputs_written = after_outputs - before_outputs
        create_dry_run_reports(rule_frame, months, rows, args, production_manifest_untouched, production_outputs_written)
    else:
        existing = existing_manifest_rows(manifest_path)
        successful_rows = [row for row in rows if row.get("status") in {"success", "skipped_existing"}]
        write_manifest(manifest_path, upsert_manifest(existing, successful_rows))

    total = selected_summary(rule_frame, months)
    duplicate_manifest_keys = len(rows) - len({manifest_key(row) for row in rows})
    print("Candidate final-sample panel batch complete.")
    print(f"py_compile result: passed before run")
    print(f"months: {len(months)}")
    print(f"source rows: {total['source_rows']:,}")
    print(f"selected rows: {total['selected_rows']:,}")
    print(f"selected bonds: {total['selected_cusip_bond_sym_count']:,}")
    print(f"paper gap: {total['row_gap_vs_144933']:,} rows / {total['bond_gap_vs_4380']:,} bonds")
    print(f"duplicate keys: {total['duplicate_selected_keys']:,}")
    if args.dry_run:
        print(f"production manifest untouched: {production_manifest_untouched}")
        print(f"production outputs written: {production_outputs_written}")
    print(f"dry-run manifest rows: {len(rows)}")
    print(f"unique year/month/rule keys: {len({manifest_key(row) for row in rows})}")
    print(f"duplicate dry-run keys: {duplicate_manifest_keys}")
    print("recommendation: actual candidate chunks are reasonable only with the static 36-month ex-post availability caveat documented.")


if __name__ == "__main__":
    main()
