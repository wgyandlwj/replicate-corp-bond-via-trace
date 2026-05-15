#!/usr/bin/env python3
"""Run the audit-only TRACE managed-portfolio dry run over v1 and v2.

This batch script writes only audit reports under
data/audit/phase2/trace_managed_portfolio_dry_run. It does not write production
managed-portfolio outputs, row-level bucket panels, final panels, scaled
returns, caps/winsorized values, or final return/excess/DTD choices.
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


EXPECTED_V1_ROWS = 144_641
EXPECTED_V2_ROWS = 143_881
OUTPUT_DIR = Path("data/audit/phase2/trace_managed_portfolio_dry_run")
SCRIPT_114_PATH = Path(__file__).with_name("114_construct_trace_managed_portfolio_dry_run.py")


def load_construct_module() -> Any:
    spec = importlib.util.spec_from_file_location("trace_mp_dry_run_one_month", SCRIPT_114_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {SCRIPT_114_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit-only TRACE managed-portfolio dry-run batch.")
    parser.add_argument("--start-year", type=int, required=True)
    parser.add_argument("--start-month", type=int, required=True)
    parser.add_argument("--end-year", type=int, required=True)
    parser.add_argument("--end-month", type=int, required=True)
    parser.add_argument("--design-name", default="minimal_exact_proxy_design")
    parser.add_argument("--bucket-scheme", default="quintile")
    parser.add_argument("--primary-panel", default="candidate_analysis_panel_v1")
    parser.add_argument("--robustness-panel", default="candidate_analysis_panel_v2_diagnostic")
    parser.add_argument("--outcome", default="treasury_tenor_matched_excess_return_candidate")
    parser.add_argument("--dry-run", action="store_true", required=True)
    return parser.parse_args()


def month_sequence(start_year: int, start_month: int, end_year: int, end_month: int) -> list[tuple[int, int]]:
    months: list[tuple[int, int]] = []
    year, month = start_year, start_month
    while (year, month) <= (end_year, end_month):
        months.append((year, month))
        month += 1
        if month == 13:
            year += 1
            month = 1
    return months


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


def mean(values: list[float]) -> Any:
    clean = [value for value in values if value is not None and not math.isnan(value)]
    return sum(clean) / len(clean) if clean else None


def median(values: list[float]) -> Any:
    clean = sorted(value for value in values if value is not None and not math.isnan(value))
    return clean[len(clean) // 2] if clean else None


def tstat(values: list[float]) -> Any:
    clean = [value for value in values if value is not None and not math.isnan(value)]
    n = len(clean)
    if n < 2:
        return None
    m = sum(clean) / n
    variance = sum((value - m) ** 2 for value in clean) / (n - 1)
    std = math.sqrt(variance)
    if std == 0:
        return None
    return m / (std / math.sqrt(n))


def group_rows(rows: list[dict[str, Any]], keys: list[str]) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(column) for column in keys)
        grouped.setdefault(key, []).append(row)
    return grouped


def summary_by_characteristic(long_short_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    grouped = group_rows(long_short_rows, ["panel_name", "characteristic_name", "candidate_field"])
    for (panel, characteristic, field), rows in sorted(grouped.items(), key=lambda item: tuple(str(x) for x in item[0])):
        feasible_rows = [row for row in rows if str(row.get("feasible_flag")).lower() in {"true", "1"} or row.get("feasible_flag") is True]
        q5q1_treasury = [row.get("q5_minus_q1_treasury_excess") for row in feasible_rows]
        q1q5_treasury = [row.get("q1_minus_q5_treasury_excess") for row in feasible_rows]
        q5q1_total = [row.get("q5_minus_q1_total_return") for row in feasible_rows]
        q5q1_simple = [row.get("q5_minus_q1_simple_rf1m_excess") for row in feasible_rows]
        q1_sizes = [row.get("n_q1") for row in feasible_rows]
        q5_sizes = [row.get("n_q5") for row in feasible_rows]
        summaries.append(
            {
                "panel_name": panel,
                "characteristic_name": characteristic,
                "candidate_field": field,
                "months_feasible": len(feasible_rows),
                "mean_q5_minus_q1_treasury_excess": mean(q5q1_treasury),
                "tstat_q5_minus_q1_treasury_excess": tstat(q5q1_treasury),
                "mean_q1_minus_q5_treasury_excess": mean(q1q5_treasury),
                "tstat_q1_minus_q5_treasury_excess": tstat(q1q5_treasury),
                "mean_q5_minus_q1_total_return": mean(q5q1_total),
                "mean_q5_minus_q1_simple_rf1m_excess": mean(q5q1_simple),
                "median_q1_size": median(q1_sizes),
                "median_q5_size": median(q5_sizes),
                "notes": "diagnostic monthly long-short only; no final direction or outcome chosen",
            }
        )
    return summaries


def v1_v2_comparison(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped = group_rows(summary_rows, ["characteristic_name", "candidate_field"])
    rows: list[dict[str, Any]] = []
    for (characteristic, field), parts in sorted(grouped.items(), key=lambda item: tuple(str(x) for x in item[0])):
        v1 = next((row for row in parts if row["panel_name"] == "candidate_analysis_panel_v1"), {})
        v2 = next((row for row in parts if row["panel_name"] == "candidate_analysis_panel_v2_diagnostic"), {})
        v1_mean = v1.get("mean_q5_minus_q1_treasury_excess")
        v2_mean = v2.get("mean_q5_minus_q1_treasury_excess")
        rows.append(
            {
                "characteristic_name": characteristic,
                "candidate_field": field,
                "v1_months_feasible": v1.get("months_feasible", 0),
                "v2_months_feasible": v2.get("months_feasible", 0),
                "v1_mean_diagnostic_long_short": v1_mean,
                "v2_mean_diagnostic_long_short": v2_mean,
                "v1_tstat": v1.get("tstat_q5_minus_q1_treasury_excess"),
                "v2_tstat": v2.get("tstat_q5_minus_q1_treasury_excess"),
                "difference": v1_mean - v2_mean if v1_mean is not None and v2_mean is not None else None,
                "notes": "diagnostic comparison only; v2 remains robustness and is not promoted",
            }
        )
    return rows


def top_abs(summary_rows: list[dict[str, Any]], panel: str, n: int = 5) -> list[dict[str, Any]]:
    rows = [
        row for row in summary_rows
        if row["panel_name"] == panel and row.get("mean_q5_minus_q1_treasury_excess") is not None
    ]
    return sorted(rows, key=lambda row: abs(row["mean_q5_minus_q1_treasury_excess"]), reverse=True)[:n]


def characteristics_used_rows(module: Any, design_name: str, bucket_scheme: str) -> list[dict[str, Any]]:
    specs = module.load_characteristics(design_name, bucket_scheme)
    return [
        {
            "design_name": spec.design_name,
            "characteristic_name": spec.characteristic_name,
            "candidate_field": spec.candidate_field,
            "mapping_class": spec.mapping_class,
            "panel_v1_nonmissing": spec.panel_v1_nonmissing,
            "panel_v2_nonmissing": spec.panel_v2_nonmissing,
            "included_flag": spec.included_flag,
            "exclusion_reason": spec.exclusion_reason,
            "notes": spec.notes,
        }
        for spec in specs
    ]


def memo_text(
    manifest_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    comparison_rows: list[dict[str, Any]],
    infeasible_rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> str:
    v1_top = top_abs(summary_rows, args.primary_panel)
    v2_top = top_abs(summary_rows, args.robustness_panel)
    attempted = max(int(row["n_characteristics_attempted"]) for row in manifest_rows) if manifest_rows else 0
    feasible = max(int(row["n_characteristics_feasible"]) for row in manifest_rows) if manifest_rows else 0
    return f"""# TRACE Managed-Portfolio Dry Run Memo

This is an audit-only managed-portfolio dry run. It did not create production
managed-portfolio returns, a production bucket-assignment panel, a final
analysis-ready panel, scaled returns, capped or winsorized variables, a final
return measure, a final excess-return measure, a final DTD measure, or a full
Merton measure.

## Design

- design: `{args.design_name}`
- bucket scheme: `{args.bucket_scheme}`
- sort method: monthly rank within panel/month with deterministic CUSIP+symbol tie-breaks
- diagnostic outcome: `{args.outcome}`
- secondary diagnostic outcomes: `total_return_candidate`,
  `simple_rf1m_excess_return_candidate`
- primary panel: `{args.primary_panel}`
- robustness panel: `{args.robustness_panel}`

No final sort direction was chosen. The q5-minus-q1 and q1-minus-q5 summaries
are diagnostic long-short summaries only.

## Feasibility

Characteristics attempted per panel-month: {attempted}. Feasible per
panel-month: {feasible}. Infeasible panel/month/characteristic cases:
{len(infeasible_rows)}.

## Strongest Diagnostic Long-Short Summaries

V1 top absolute mean q5-minus-q1 Treasury-excess diagnostics:
{chr(10).join(f"- {row['characteristic_name']} / {row['candidate_field']}: {row['mean_q5_minus_q1_treasury_excess']:.6f}" for row in v1_top) if v1_top else '- none'}

V2 top absolute mean q5-minus-q1 Treasury-excess diagnostics:
{chr(10).join(f"- {row['characteristic_name']} / {row['candidate_field']}: {row['mean_q5_minus_q1_treasury_excess']:.6f}" for row in v2_top) if v2_top else '- none'}

## Remaining Design Choices

Human approval is still needed for final outcome selection, final excess-return
selection, sort directions, transformations/logs/ranks, scaling,
winsorization/caps, final DTD variant, missing/proxy characteristic handling,
and whether v2 remains robustness only.

## Recommendation

Review the audit-only long-short diagnostics and characteristic feasibility.
The next step should be a managed-portfolio pre-production specification only
after the final design choices above are approved.
"""


def validate_results(manifest_rows: list[dict[str, Any]], panels: list[str]) -> None:
    failures: list[str] = []
    by_panel = group_rows(manifest_rows, ["panel_name"])
    expected = {
        "candidate_analysis_panel_v1": EXPECTED_V1_ROWS,
        "candidate_analysis_panel_v2_diagnostic": EXPECTED_V2_ROWS,
    }
    for panel in panels:
        rows = by_panel.get((panel,), [])
        total_rows = sum(int(row.get("input_rows") or 0) for row in rows)
        if total_rows != expected.get(panel):
            failures.append(f"{panel} row count {total_rows} != {expected.get(panel)}")
        if any(int(row.get("duplicate_input_keys") or 0) != 0 for row in rows):
            failures.append(f"{panel} duplicate input keys found")
        if any(str(row.get("forbidden_column_present")).lower() == "true" for row in rows):
            failures.append(f"{panel} forbidden columns found")
        if any(row.get("status") != "success" for row in rows):
            failures.append(f"{panel} non-success month found")
    if failures:
        raise RuntimeError("; ".join(failures))


def main() -> None:
    args = parse_args()
    if not args.dry_run:
        raise SystemExit("--dry-run is required; this script only writes audit outputs.")

    module = load_construct_module()
    months = month_sequence(args.start_year, args.start_month, args.end_year, args.end_month)
    panels = [args.primary_panel, args.robustness_panel]

    manifest_rows: list[dict[str, Any]] = []
    bucket_counts: list[dict[str, Any]] = []
    bucket_returns: list[dict[str, Any]] = []
    long_short: list[dict[str, Any]] = []
    infeasible: list[dict[str, Any]] = []

    for year, month in months:
        for panel in panels:
            try:
                result = module.construct_panel_month(
                    panel_name=panel,
                    year=year,
                    month=month,
                    design_name=args.design_name,
                    bucket_scheme=args.bucket_scheme,
                    outcome=args.outcome,
                )
            except Exception as exc:  # keep the failure visible in the manifest
                rule_name = module.panel_rule(panel)
                result = {
                    "manifest": {
                        "year": year,
                        "month": month,
                        "panel_name": panel,
                        "rule_name": rule_name,
                        "design_name": args.design_name,
                        "bucket_scheme": args.bucket_scheme,
                        "input_rows": 0,
                        "n_characteristics_attempted": 0,
                        "n_characteristics_feasible": 0,
                        "n_characteristics_infeasible": 0,
                        "n_bucket_summaries": 0,
                        "duplicate_input_keys": 0,
                        "forbidden_column_present": False,
                        "status": "error",
                        "error_message": str(exc),
                    },
                    "bucket_counts": [],
                    "bucket_returns": [],
                    "long_short": [],
                    "infeasible": [],
                }
            manifest_rows.append(result["manifest"])
            bucket_counts.extend(result["bucket_counts"])
            bucket_returns.extend(result["bucket_returns"])
            long_short.extend(result["long_short"])
            infeasible.extend(result["infeasible"])

    validate_results(manifest_rows, panels)

    characteristics_rows = characteristics_used_rows(module, args.design_name, args.bucket_scheme)
    summary_rows = summary_by_characteristic(long_short)
    comparison_rows = v1_v2_comparison(summary_rows)

    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_dry_run_manifest.csv",
        manifest_rows,
        [
            "year",
            "month",
            "panel_name",
            "rule_name",
            "design_name",
            "bucket_scheme",
            "input_rows",
            "n_characteristics_attempted",
            "n_characteristics_feasible",
            "n_characteristics_infeasible",
            "n_bucket_summaries",
            "duplicate_input_keys",
            "forbidden_column_present",
            "status",
            "error_message",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_dry_run_characteristics_used.csv",
        characteristics_rows,
        [
            "design_name",
            "characteristic_name",
            "candidate_field",
            "mapping_class",
            "panel_v1_nonmissing",
            "panel_v2_nonmissing",
            "included_flag",
            "exclusion_reason",
            "notes",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_dry_run_bucket_counts.csv",
        bucket_counts,
        [
            "panel_name",
            "rule_name",
            "year_month",
            "characteristic_name",
            "candidate_field",
            "quintile",
            "n_rows",
            "n_bonds",
            "n_gvkeys",
            "characteristic_mean",
            "characteristic_median",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_dry_run_bucket_returns.csv",
        bucket_returns,
        [
            "panel_name",
            "rule_name",
            "year_month",
            "characteristic_name",
            "candidate_field",
            "quintile",
            "n_rows",
            "mean_treasury_excess",
            "median_treasury_excess",
            "mean_total_return",
            "mean_simple_rf1m_excess",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_dry_run_long_short_by_month.csv",
        long_short,
        [
            "panel_name",
            "rule_name",
            "year_month",
            "characteristic_name",
            "candidate_field",
            "q5_minus_q1_treasury_excess",
            "q1_minus_q5_treasury_excess",
            "q5_minus_q1_total_return",
            "q1_minus_q5_total_return",
            "q5_minus_q1_simple_rf1m_excess",
            "q1_minus_q5_simple_rf1m_excess",
            "n_q1",
            "n_q5",
            "feasible_flag",
            "infeasible_reason",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_dry_run_summary_by_characteristic.csv",
        summary_rows,
        [
            "panel_name",
            "characteristic_name",
            "candidate_field",
            "months_feasible",
            "mean_q5_minus_q1_treasury_excess",
            "tstat_q5_minus_q1_treasury_excess",
            "mean_q1_minus_q5_treasury_excess",
            "tstat_q1_minus_q5_treasury_excess",
            "mean_q5_minus_q1_total_return",
            "mean_q5_minus_q1_simple_rf1m_excess",
            "median_q1_size",
            "median_q5_size",
            "notes",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_dry_run_v1_v2_comparison.csv",
        comparison_rows,
        [
            "characteristic_name",
            "candidate_field",
            "v1_months_feasible",
            "v2_months_feasible",
            "v1_mean_diagnostic_long_short",
            "v2_mean_diagnostic_long_short",
            "v1_tstat",
            "v2_tstat",
            "difference",
            "notes",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_dry_run_infeasible_cases.csv",
        infeasible,
        ["panel_name", "rule_name", "year_month", "characteristic_name", "candidate_field", "infeasible_reason"],
    )
    write_text(
        OUTPUT_DIR / "managed_portfolio_dry_run_memo.md",
        memo_text(manifest_rows, summary_rows, comparison_rows, infeasible, args),
    )

    v1_rows = sum(row["input_rows"] for row in manifest_rows if row["panel_name"] == args.primary_panel)
    v2_rows = sum(row["input_rows"] for row in manifest_rows if row["panel_name"] == args.robustness_panel)
    attempted = max(row["n_characteristics_attempted"] for row in manifest_rows)
    feasible = max(row["n_characteristics_feasible"] for row in manifest_rows)
    v1_top = top_abs(summary_rows, args.primary_panel, 3)
    v2_top = top_abs(summary_rows, args.robustness_panel, 3)

    print("TRACE managed-portfolio dry run complete")
    print("status=PASS")
    print(f"panels_evaluated={args.primary_panel},{args.robustness_panel}")
    print(f"months_evaluated={len(months)}")
    print(f"characteristics_attempted={attempted}")
    print(f"characteristics_feasible={feasible}")
    print(f"infeasible_cases={len(infeasible)}")
    print(f"v1_rows={v1_rows}; v2_rows={v2_rows}; unchanged=True")
    print(f"bucket_return_diagnostic_rows={len(bucket_returns)}")
    print(
        "top_v1_abs_long_short="
        + "; ".join(f"{row['characteristic_name']}[{row['candidate_field']}]={row['mean_q5_minus_q1_treasury_excess']:.6f}" for row in v1_top)
    )
    print(
        "top_v2_abs_long_short="
        + "; ".join(f"{row['characteristic_name']}[{row['candidate_field']}]={row['mean_q5_minus_q1_treasury_excess']:.6f}" for row in v2_top)
    )
    print("production_outputs_written=False; final_choices_made=False")
    print("recommendation=review audit-only diagnostics before approving any managed-portfolio production design")


if __name__ == "__main__":
    main()
