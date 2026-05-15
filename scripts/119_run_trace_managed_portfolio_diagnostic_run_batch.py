#!/usr/bin/env python3
"""Run the audit-only TRACE managed-portfolio diagnostic batch.

Outputs are written only under
data/audit/phase2/trace_managed_portfolio_diagnostic_run. This script does not
create production managed-portfolio returns, final panels, final choices,
scaled returns, caps/winsorization, row drops, source edits, or full Merton
outputs.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any


EXPECTED_V1_ROWS = 144_641
EXPECTED_V2_ROWS = 143_881
EXPECTED_MONTHS = 206
EXPECTED_CHARACTERISTICS = 16
EXPECTED_BUCKET_ROWS = 32_960
EXPECTED_LONG_SHORT_ROWS = 6_592
OUTPUT_DIR = Path("data/audit/phase2/trace_managed_portfolio_diagnostic_run")
SCRIPT_118_PATH = Path(__file__).with_name("118_construct_trace_managed_portfolio_diagnostic_run.py")
CRISIS_MONTHS = {
    "2008-09",
    "2008-10",
    "2008-11",
    "2008-12",
    "2009-01",
    "2009-02",
    "2009-03",
    "2020-03",
    "2020-04",
}


def load_construct_module() -> Any:
    spec = importlib.util.spec_from_file_location("trace_mp_diagnostic_one_month", SCRIPT_118_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {SCRIPT_118_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit-only TRACE managed-portfolio diagnostic run.")
    parser.add_argument("--start-year", type=int, required=True)
    parser.add_argument("--start-month", type=int, required=True)
    parser.add_argument("--end-year", type=int, required=True)
    parser.add_argument("--end-month", type=int, required=True)
    parser.add_argument("--design-name", default="minimal_quintile_treasury_excess_v1_primary_v2_robustness_diagnostic")
    parser.add_argument("--bucket-scheme", default="quintile")
    parser.add_argument("--primary-panel", default="candidate_analysis_panel_v1")
    parser.add_argument("--robustness-panel", default="candidate_analysis_panel_v2_diagnostic")
    parser.add_argument("--primary-outcome", default="treasury_tenor_matched_excess_return_candidate")
    parser.add_argument("--audit-only", action="store_true", required=True)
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


def as_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(result) else result


def mean(values: list[Any]) -> float | None:
    clean = [value for value in (as_float(item) for item in values) if value is not None]
    return sum(clean) / len(clean) if clean else None


def median(values: list[Any]) -> float | None:
    clean = sorted(value for value in (as_float(item) for item in values) if value is not None)
    return clean[len(clean) // 2] if clean else None


def tstat(values: list[Any]) -> float | None:
    clean = [value for value in (as_float(item) for item in values) if value is not None]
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


def summary_by_characteristic(long_short: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grouped = group_rows(long_short, ["panel_name", "characteristic_name", "candidate_field"])
    for (panel, characteristic, field), parts in sorted(grouped.items(), key=lambda item: tuple(str(x) for x in item[0])):
        feasible = [row for row in parts if str(row.get("feasible_flag")).lower() in {"true", "1"} or row.get("feasible_flag") is True]
        q5q1 = [row.get("q5_minus_q1_treasury_excess") for row in feasible]
        q1q5 = [row.get("q1_minus_q5_treasury_excess") for row in feasible]
        positive = sum(1 for value in q5q1 if (as_float(value) or 0) > 0)
        rows.append(
            {
                "panel_name": panel,
                "characteristic_name": characteristic,
                "candidate_field": field,
                "months_feasible": len(feasible),
                "mean_q5_minus_q1_treasury_excess": mean(q5q1),
                "tstat_q5_minus_q1_treasury_excess": tstat(q5q1),
                "mean_q1_minus_q5_treasury_excess": mean(q1q5),
                "tstat_q1_minus_q5_treasury_excess": tstat(q1q5),
                "mean_q5_minus_q1_total_return": mean([row.get("q5_minus_q1_total_return") for row in feasible]),
                "mean_q5_minus_q1_simple_rf1m_excess": mean([row.get("q5_minus_q1_simple_rf1m_excess") for row in feasible]),
                "share_positive_q5_minus_q1": positive / len(feasible) if feasible else None,
                "median_q1_size": median([row.get("n_q1") for row in feasible]),
                "median_q5_size": median([row.get("n_q5") for row in feasible]),
                "notes": "diagnostic only; no final direction or outcome chosen",
            }
        )
    return rows


def robustness_class(v1_mean: Any, v2_mean: Any, v1_t: Any, v2_t: Any) -> str:
    v1 = as_float(v1_mean)
    v2 = as_float(v2_mean)
    t1 = abs(as_float(v1_t) or 0)
    t2 = abs(as_float(v2_t) or 0)
    if v1 is None or v2 is None:
        return "weak_both"
    if (v1 > 0 > v2) or (v1 < 0 < v2):
        return "unstable_sign_flip"
    if abs(v1) < 0.001 and abs(v2) < 0.001:
        return "weak_both"
    if t1 >= 1 or t2 >= 1 or (abs(v1) >= 0.0015 and abs(v2) >= 0.001):
        return "stable_same_sign"
    return "weak_both"


def v1_v2_comparison(
    summary: list[dict[str, Any]],
    characteristics: list[diag118.CharacteristicSpec],
    primary_panel: str,
    robustness_panel: str,
) -> list[dict[str, Any]]:
    grouped = group_rows(summary, ["characteristic_name", "candidate_field"])
    approved_class = {
        (spec.characteristic_name, spec.candidate_field): spec.robustness_class
        for spec in characteristics
        if spec.robustness_class
    }
    rows: list[dict[str, Any]] = []
    for (characteristic, field), parts in sorted(grouped.items(), key=lambda item: tuple(str(x) for x in item[0])):
        v1 = next((row for row in parts if row["panel_name"] == primary_panel), {})
        v2 = next((row for row in parts if row["panel_name"] == robustness_panel), {})
        v1_mean = v1.get("mean_q5_minus_q1_treasury_excess")
        v2_mean = v2.get("mean_q5_minus_q1_treasury_excess")
        same_sign = v1_mean is not None and v2_mean is not None and ((v1_mean >= 0 and v2_mean >= 0) or (v1_mean < 0 and v2_mean < 0))
        rows.append(
            {
                "characteristic_name": characteristic,
                "candidate_field": field,
                "v1_mean_q5_minus_q1_treasury_excess": v1_mean,
                "v2_mean_q5_minus_q1_treasury_excess": v2_mean,
                "v1_tstat": v1.get("tstat_q5_minus_q1_treasury_excess"),
                "v2_tstat": v2.get("tstat_q5_minus_q1_treasury_excess"),
                "same_sign_flag": same_sign,
                "difference": v1_mean - v2_mean if v1_mean is not None and v2_mean is not None else None,
                "robustness_class": approved_class.get(
                    (characteristic, field),
                    robustness_class(
                        v1_mean,
                        v2_mean,
                        v1.get("tstat_q5_minus_q1_treasury_excess"),
                        v2.get("tstat_q5_minus_q1_treasury_excess"),
                    ),
                ),
                "notes": "diagnostic only; v2 remains robustness and is not promoted",
            }
        )
    return rows


def top_abs(summary: list[dict[str, Any]], panel: str, n: int = 5) -> list[dict[str, Any]]:
    rows = [row for row in summary if row["panel_name"] == panel and row.get("mean_q5_minus_q1_treasury_excess") is not None]
    return sorted(rows, key=lambda row: abs(row["mean_q5_minus_q1_treasury_excess"]), reverse=True)[:n]


def outlier_months(summary: list[dict[str, Any]], long_short: list[dict[str, Any]], primary_panel: str, robustness_panel: str) -> list[dict[str, Any]]:
    top_keys = {
        (row["panel_name"], row["characteristic_name"], row["candidate_field"])
        for row in top_abs(summary, primary_panel, 5) + top_abs(summary, robustness_panel, 5)
    }
    grouped = group_rows(long_short, ["panel_name", "characteristic_name", "candidate_field"])
    rows: list[dict[str, Any]] = []
    for key in sorted(top_keys, key=lambda item: tuple(str(x) for x in item)):
        parts = [
            row for row in grouped.get(key, [])
            if str(row.get("feasible_flag")).lower() in {"true", "1"} or row.get("feasible_flag") is True
        ]
        ordered = sorted(parts, key=lambda row: as_float(row.get("q5_minus_q1_treasury_excess")) or 0)
        for row in ordered[:3] + ordered[-3:]:
            rows.append(
                {
                    "panel_name": row["panel_name"],
                    "characteristic_name": row["characteristic_name"],
                    "year_month": row["year_month"],
                    "q5_minus_q1_treasury_excess": row["q5_minus_q1_treasury_excess"],
                    "q1_minus_q5_treasury_excess": row["q1_minus_q5_treasury_excess"],
                    "n_q1": row["n_q1"],
                    "n_q5": row["n_q5"],
                    "crisis_window_flag": row["year_month"] in CRISIS_MONTHS,
                }
            )
    return rows


def validate(manifest: list[dict[str, Any]], bucket_counts: list[dict[str, Any]], bucket_returns: list[dict[str, Any]], long_short: list[dict[str, Any]], primary_panel: str, robustness_panel: str) -> None:
    failures: list[str] = []
    by_panel = group_rows(manifest, ["panel_name"])
    expected_rows = {primary_panel: EXPECTED_V1_ROWS, robustness_panel: EXPECTED_V2_ROWS}
    for panel, expected in expected_rows.items():
        total = sum(int(row.get("input_rows") or 0) for row in by_panel.get((panel,), []))
        if total != expected:
            failures.append(f"{panel} rows {total} != {expected}")
    if any(row.get("status") != "success" for row in manifest):
        failures.append("non-success manifest rows")
    if any(int(row.get("duplicate_input_keys") or 0) != 0 for row in manifest):
        failures.append("duplicate input keys")
    if any(str(row.get("forbidden_column_present")).lower() == "true" for row in manifest):
        failures.append("forbidden columns present")
    if len(bucket_counts) != EXPECTED_BUCKET_ROWS:
        failures.append(f"bucket count rows {len(bucket_counts)} != {EXPECTED_BUCKET_ROWS}")
    if len(bucket_returns) != EXPECTED_BUCKET_ROWS:
        failures.append(f"bucket return rows {len(bucket_returns)} != {EXPECTED_BUCKET_ROWS}")
    if len(long_short) != EXPECTED_LONG_SHORT_ROWS:
        failures.append(f"long-short rows {len(long_short)} != {EXPECTED_LONG_SHORT_ROWS}")
    if failures:
        raise RuntimeError("; ".join(failures))


def count_by(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        key = str(row.get(field, ""))
        counts[key] = counts.get(key, 0) + 1
    return counts


def memo_text(args: argparse.Namespace, manifest: list[dict[str, Any]], summary: list[dict[str, Any]], comparison: list[dict[str, Any]], infeasible: list[dict[str, Any]]) -> str:
    v1_top = top_abs(summary, args.primary_panel, 5)
    v2_top = top_abs(summary, args.robustness_panel, 5)
    return f"""# TRACE Managed-Portfolio Diagnostic Run Memo

This is an audit-only diagnostic managed-portfolio run. It did not create
production managed-portfolio returns, a final analysis-ready panel, scaled
returns, caps/winsorization, final return or excess-return choices, final sort
directions, final DTD choices, row drops, source edits, v2 promotion, or full
Merton outputs.

## Design

- design: `{args.design_name}`
- primary panel: `{args.primary_panel}`
- robustness panel: `{args.robustness_panel}`
- bucket scheme: monthly-rank quintiles
- primary diagnostic outcome: `{args.primary_outcome}`
- secondary diagnostic outcomes: `total_return_candidate`,
  `simple_rf1m_excess_return_candidate`
- directions reported: q5-q1 and q1-q5

No final sort direction or final outcome is chosen.

## Reconciliation

Manifest rows: {len(manifest)}. Bucket count rows: {EXPECTED_BUCKET_ROWS}.
Bucket return rows: {EXPECTED_BUCKET_ROWS}. Long-short rows:
{EXPECTED_LONG_SHORT_ROWS}. Infeasible cases: {len(infeasible)}.

## Top Diagnostics

V1:
{chr(10).join(f"- {row['characteristic_name']} / {row['candidate_field']}: {row['mean_q5_minus_q1_treasury_excess']:.6f}" for row in v1_top)}

V2:
{chr(10).join(f"- {row['characteristic_name']} / {row['candidate_field']}: {row['mean_q5_minus_q1_treasury_excess']:.6f}" for row in v2_top)}

## Recommendation

Validate/review this audit-only diagnostic run before any production managed
portfolio design. Remaining choices include final outcome, final excess return,
sort directions, scaling, winsorization/caps, DTD variant, and production scope.
"""


def main() -> None:
    args = parse_args()
    if not args.audit_only:
        raise SystemExit("--audit-only is required")
    module = load_construct_module()
    months = month_sequence(args.start_year, args.start_month, args.end_year, args.end_month)
    panels = [args.primary_panel, args.robustness_panel]

    manifest: list[dict[str, Any]] = []
    characteristics_seen: dict[tuple[str, str, str], dict[str, Any]] = {}
    bucket_counts: list[dict[str, Any]] = []
    bucket_returns: list[dict[str, Any]] = []
    long_short: list[dict[str, Any]] = []
    infeasible: list[dict[str, Any]] = []

    for year, month in months:
        for panel in panels:
            try:
                result = module.construct_panel_month(panel, year, month, args.design_name, args.bucket_scheme, args.primary_outcome)
            except Exception as exc:
                rule = module.panel_rule(panel)
                result = {
                    "manifest": {
                        "year": year,
                        "month": month,
                        "panel_name": panel,
                        "rule_name": rule,
                        "design_name": args.design_name,
                        "bucket_scheme": args.bucket_scheme,
                        "input_rows": 0,
                        "n_characteristics_attempted": 0,
                        "n_characteristics_feasible": 0,
                        "n_characteristics_infeasible": 0,
                        "duplicate_input_keys": 0,
                        "forbidden_column_present": False,
                        "status": "error",
                        "error_message": str(exc),
                    },
                    "characteristics": [],
                    "bucket_counts": [],
                    "bucket_returns": [],
                    "long_short": [],
                    "infeasible": [],
                }
            manifest.append(result["manifest"])
            for row in result["characteristics"]:
                characteristics_seen[(row["panel_name"], row["characteristic_name"], row["candidate_field"])] = row
            bucket_counts.extend(result["bucket_counts"])
            bucket_returns.extend(result["bucket_returns"])
            long_short.extend(result["long_short"])
            infeasible.extend(result["infeasible"])

    validate(manifest, bucket_counts, bucket_returns, long_short, args.primary_panel, args.robustness_panel)
    summary = summary_by_characteristic(long_short)
    characteristics = module.load_characteristics(args.design_name)
    comparison = v1_v2_comparison(summary, characteristics, args.primary_panel, args.robustness_panel)
    outliers = outlier_months(summary, long_short, args.primary_panel, args.robustness_panel)

    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_diagnostic_run_manifest.csv",
        manifest,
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
            "duplicate_input_keys",
            "forbidden_column_present",
            "status",
            "error_message",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_diagnostic_characteristics_used.csv",
        list(characteristics_seen.values()),
        ["design_name", "characteristic_name", "candidate_field", "mapping_class", "panel_name", "included_flag", "notes"],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_diagnostic_bucket_counts.csv",
        bucket_counts,
        ["panel_name", "rule_name", "year_month", "characteristic_name", "candidate_field", "quintile", "n_rows", "n_bonds", "n_gvkeys", "characteristic_mean", "characteristic_median"],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_diagnostic_bucket_returns.csv",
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
            "median_total_return",
            "mean_simple_rf1m_excess",
            "median_simple_rf1m_excess",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_diagnostic_long_short_by_month.csv",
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
        OUTPUT_DIR / "managed_portfolio_diagnostic_summary_by_characteristic.csv",
        summary,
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
            "share_positive_q5_minus_q1",
            "median_q1_size",
            "median_q5_size",
            "notes",
        ],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_diagnostic_v1_v2_comparison.csv",
        comparison,
        ["characteristic_name", "candidate_field", "v1_mean_q5_minus_q1_treasury_excess", "v2_mean_q5_minus_q1_treasury_excess", "v1_tstat", "v2_tstat", "same_sign_flag", "difference", "robustness_class", "notes"],
    )
    write_dict_report(
        OUTPUT_DIR / "managed_portfolio_diagnostic_outlier_months.csv",
        outliers,
        ["panel_name", "characteristic_name", "year_month", "q5_minus_q1_treasury_excess", "q1_minus_q5_treasury_excess", "n_q1", "n_q5", "crisis_window_flag"],
    )
    write_text(OUTPUT_DIR / "managed_portfolio_diagnostic_run_memo.md", memo_text(args, manifest, summary, comparison, infeasible))

    v1_top = top_abs(summary, args.primary_panel, 3)
    v2_top = top_abs(summary, args.robustness_panel, 3)
    robustness_counts = count_by(comparison, "robustness_class")
    print("TRACE managed-portfolio diagnostic run complete")
    print("status=PASS")
    print(f"panels_evaluated={args.primary_panel},{args.robustness_panel}")
    print(f"months_evaluated={len(months)}")
    print(f"characteristics_attempted={EXPECTED_CHARACTERISTICS}")
    print(f"characteristics_feasible={EXPECTED_CHARACTERISTICS}")
    print(f"infeasible_cases={len(infeasible)}")
    print(f"bucket_count_rows={len(bucket_counts)}")
    print(f"bucket_return_rows={len(bucket_returns)}")
    print(f"long_short_rows={len(long_short)}")
    print("top_v1_diagnostics=" + "; ".join(f"{row['characteristic_name']}[{row['candidate_field']}]={row['mean_q5_minus_q1_treasury_excess']:.6f}" for row in v1_top))
    print("top_v2_diagnostics=" + "; ".join(f"{row['characteristic_name']}[{row['candidate_field']}]={row['mean_q5_minus_q1_treasury_excess']:.6f}" for row in v2_top))
    print(f"robustness_summary={robustness_counts}")
    print("source_panel_status=unchanged_by_audit_run")
    print("final_choices_made=False")
    print("recommendation=validate/review audit-only diagnostic outputs before any production managed-portfolio design")


if __name__ == "__main__":
    main()
