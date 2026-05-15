#!/usr/bin/env python3
"""Validate promoted total-return policy-applied candidate panels.

This read-only validator compares the production-style promoted candidate layer
against the already validated audit-only source layer. It does not recompute
returns, construct excess returns, subtract risk-free rates, cap or winsorize
returns, drop rows, exclude 144A, filter on grade, choose a final endpoint rule,
or create a final single-policy analysis-ready panel.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path
from typing import Any

import duckdb


def load_policy_base() -> Any:
    path = Path(__file__).with_name("50_validate_total_return_policy_applied_candidates.py")
    spec = importlib.util.spec_from_file_location("policy_applied_validation_base", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load validation helpers from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BASE = load_policy_base()

EXPECTED_MONTHS = BASE.EXPECTED_MONTHS
POLICY_VARIANTS = BASE.POLICY_VARIANTS
POLICY_ORDER = BASE.POLICY_ORDER
EXPECTED_MONTH_POLICY_OUTPUTS = BASE.EXPECTED_MONTH_POLICY_OUTPUTS
SAMPLE_PERIODS = BASE.SAMPLE_PERIODS
REQUIRED_COLUMNS = {
    "cusip_id",
    "bond_sym_id",
    "year_month",
    "policy_variant",
    "rule_id",
    "total_return_candidate",
    "price_return",
    "coupon_return_component",
    "coupon_cash_flow_candidate",
    "begin_price",
    "end_price",
    "begin_endpoint_trade_date",
    "end_endpoint_trade_date",
    "begin_cpn_type_cd",
    "end_cpn_type_cd",
    "begin_grade",
    "end_grade",
    "begin_ind_144a",
    "end_ind_144a",
    "price_transition_category",
    "coupon_feasibility_category",
    "total_return_extreme_flag",
    "total_extreme_but_price_not_extreme",
    "price_extreme_but_total_not_extreme",
    "price_valid_positive_pair_flag",
    "price_valid_1_200_pair_flag",
    "price_valid_1_500_pair_flag",
    "price_valid_10_200_pair_flag",
    "price_valid_10_500_pair_flag",
    "begin_endpoint_price_lt_1",
    "begin_endpoint_price_lt_10",
    "begin_endpoint_price_gt_200",
    "begin_endpoint_price_gt_500",
    "begin_endpoint_price_gt_1000",
    "end_endpoint_price_lt_1",
    "end_endpoint_price_lt_10",
    "end_endpoint_price_gt_200",
    "end_endpoint_price_gt_500",
    "end_endpoint_price_gt_1000",
    "either_endpoint_price_flagged_lt_1",
    "either_endpoint_price_flagged_lt_10",
    "either_endpoint_price_flagged_gt_200",
    "either_endpoint_price_flagged_gt_500",
    "either_endpoint_price_flagged_gt_1000",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate promoted total-return policy-applied candidates."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/"
            "total_return_policy_applied_candidates/"
            "_total_return_policy_applied_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--source-audit-manifest",
        type=Path,
        default=Path(
            "data/audit/phase2/total_return_policy_applied_full/"
            "_total_return_policy_applied_manifest.csv"
        ),
    )
    parser.add_argument(
        "--source-validation-dir",
        type=Path,
        default=Path(
            "data/audit/phase2/total_return_policy_applied_full_validation"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "data/audit/phase2/total_return_policy_applied_candidates_validation"
        ),
    )
    parser.add_argument("--start-year", type=int, default=BASE.EXPECTED_START_YEAR)
    parser.add_argument("--start-month", type=int, default=BASE.EXPECTED_START_MONTH)
    parser.add_argument("--end-year", type=int, default=BASE.EXPECTED_END_YEAR)
    parser.add_argument("--end-month", type=int, default=BASE.EXPECTED_END_MONTH)
    parser.add_argument("--outlier-sample-size", type=int, default=1000)
    parser.add_argument("--duckdb-memory-limit", default="12GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_promoted_policy_validation_duckdb"),
    )
    return parser.parse_args()


def default_promoted_path(target: Any, policy_variant: str) -> Path:
    return (
        Path("data/derived/monthly_returns/trace/total_return_policy_applied_candidates")
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"policy_variant={policy_variant}"
        / (
            f"trace_total_return_policy_applied_candidates_"
            f"{target.year:04d}_{target.month:02d}_{policy_variant}.parquet"
        )
    )


def default_source_path(target: Any, policy_variant: str) -> Path:
    return (
        Path("data/audit/phase2/total_return_policy_applied_full")
        / "panels"
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"policy_variant={policy_variant}"
        / f"total_return_policy_applied_{target.year:04d}_{target.month:02d}_{policy_variant}.parquet"
    )


def read_policy_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            year = BASE.to_int(raw.get("year"))
            month = BASE.to_int(raw.get("month"))
            BASE.validate_month(year, month)
            row = dict(raw)
            row["year"] = year
            row["month"] = month
            row["year_month"] = f"{year:04d}-{month:02d}"
            row["policy_variant"] = str(raw.get("policy_variant", "")).strip()
            row["n_rows"] = BASE.to_int(raw.get("n_rows"))
            rows.append(row)
    return rows


def manifest_key(row: dict[str, Any]) -> tuple[int, int, str]:
    return int(row["year"]), int(row["month"]), str(row["policy_variant"])


def expected_keys(months: list[Any]) -> set[tuple[int, int, str]]:
    return {
        (target.year, target.month, policy_variant)
        for target in months
        for policy_variant in POLICY_VARIANTS
    }


def manifest_dict(rows: list[dict[str, Any]]) -> dict[tuple[int, int, str], dict[str, Any]]:
    return {manifest_key(row): row for row in rows}


def duplicate_count(rows: list[dict[str, Any]]) -> int:
    keys = [manifest_key(row) for row in rows]
    return len(keys) - len(set(keys))


def check_source_validation(validation_dir: Path) -> dict[str, Any]:
    path = validation_dir / "policy_applied_manifest_validation.csv"
    if not path.exists():
        raise FileNotFoundError(f"Source audit validation report not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(f"Expected one source validation row in {path}, got {len(rows)}")
    row = rows[0]
    checks = {
        "validation_pass": str(row.get("validation_pass", "")).lower() == "true",
        "n_manifest_rows": BASE.to_int(row.get("n_manifest_rows"))
        == EXPECTED_MONTH_POLICY_OUTPUTS,
        "n_unique_year_month_policy_variant_keys": BASE.to_int(
            row.get("n_unique_year_month_policy_variant_keys")
        )
        == EXPECTED_MONTH_POLICY_OUTPUTS,
        "n_duplicate_manifest_keys": BASE.to_int(row.get("n_duplicate_manifest_keys"))
        == 0,
        "n_output_files_readable": BASE.to_int(row.get("n_output_files_readable"))
        == EXPECTED_MONTH_POLICY_OUTPUTS,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(
            "Source audit validation preflight failed: " + ", ".join(failed)
        )
    return row


def describe_and_count(
    con: duckdb.DuckDBPyConnection, path: Path
) -> tuple[bool, int, set[str], str]:
    if not path.exists():
        return False, 0, set(), "file_missing"
    try:
        columns = {
            item[0]
            for item in con.execute(
                f"DESCRIBE SELECT * FROM read_parquet({BASE.qstr(path)})"
            ).fetchall()
        }
        count = BASE.to_int(
            con.execute(
                f"SELECT count(*) FROM read_parquet({BASE.qstr(path)})"
            ).fetchone()[0]
        )
        return True, count, columns, ""
    except Exception as exc:  # noqa: BLE001 - report unreadable file.
        return False, 0, set(), str(exc)[-1000:]


def promoted_stats(
    con: duckdb.DuckDBPyConnection, path: Path
) -> tuple[dict[str, Any], set[str], bool, str]:
    readable, _, columns, error = describe_and_count(con, path)
    blank = {
        "promoted_rows": 0,
        "n_unique_cusip_id": 0,
        "n_unique_bond_sym_id": 0,
        "duplicate_keys": 0,
        "policy_violations": 0,
        "accidental_excess_return_column_present": False,
        "accidental_risk_free_return_column_present": False,
        "accidental_scaled_return_column_present": False,
        "n_extreme_total_returns": 0,
        "n_abs_gt_100pct": 0,
        "n_endpoint_price_flagged_lt10": 0,
        "n_endpoint_price_flagged_gt200": 0,
        "n_144a_y": 0,
        "n_unknown_grade": 0,
    }
    if not readable:
        return blank, columns, False, error
    stats = BASE.fetch_one_dict(
        con,
        f"""
        WITH base AS (
            SELECT *
            FROM read_parquet({BASE.qstr(path)})
        ),
        duplicate_counts AS (
            SELECT coalesce(sum(n_rows - 1), 0)::BIGINT AS duplicate_keys
            FROM (
                SELECT count(*)::BIGINT AS n_rows
                FROM base
                GROUP BY cusip_id, bond_sym_id, year_month, policy_variant
                HAVING count(*) > 1
            )
        ),
        policy_checks AS (
            SELECT sum({BASE.policy_violation_sql()})::BIGINT AS policy_violations
            FROM base
        )
        SELECT
            count(*)::BIGINT AS promoted_rows,
            count(DISTINCT cusip_id)::BIGINT AS n_unique_cusip_id,
            count(DISTINCT bond_sym_id)::BIGINT AS n_unique_bond_sym_id,
            (SELECT duplicate_keys FROM duplicate_counts) AS duplicate_keys,
            (SELECT policy_violations FROM policy_checks) AS policy_violations,
            sum(CASE WHEN coalesce(total_return_extreme_flag, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_extreme_total_returns,
            sum(CASE WHEN abs(total_return_candidate) > 1.0
                THEN 1 ELSE 0 END)::BIGINT AS n_abs_gt_100pct,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_lt_10, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged_lt10,
            sum(CASE WHEN coalesce(either_endpoint_price_flagged_gt_200, false)
                THEN 1 ELSE 0 END)::BIGINT AS n_endpoint_price_flagged_gt200,
            sum(CASE
                WHEN upper(trim(coalesce(begin_ind_144a, ''))) = 'Y'
                  OR upper(trim(coalesce(end_ind_144a, ''))) = 'Y'
                THEN 1 ELSE 0 END)::BIGINT AS n_144a_y,
            sum(CASE
                WHEN upper(trim(coalesce(end_grade, ''))) NOT IN ('I', 'H')
                THEN 1 ELSE 0 END)::BIGINT AS n_unknown_grade
        FROM base
        """,
    )
    stats["accidental_excess_return_column_present"] = "excess_return" in columns
    stats["accidental_risk_free_return_column_present"] = "risk_free_return" in columns
    stats["accidental_scaled_return_column_present"] = "scaled_return" in columns
    return stats, columns, True, ""


def sort_period(row: dict[str, Any]) -> tuple[int, int, int]:
    year, month = str(row["year_month"]).split("-")
    return int(year), int(month), POLICY_ORDER.get(row["policy_variant"], 999)


def validate_pair(
    con: duckdb.DuckDBPyConnection,
    target: Any,
    policy_variant: str,
    promoted_row: dict[str, Any] | None,
    source_row: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any], Path | None]:
    promoted_path = (
        Path(str(promoted_row.get("output_path")))
        if promoted_row and str(promoted_row.get("output_path", "")).strip()
        else default_promoted_path(target, policy_variant)
    )
    source_path = (
        Path(str(source_row.get("output_path")))
        if source_row and str(source_row.get("output_path", "")).strip()
        else default_source_path(target, policy_variant)
    )
    stats, promoted_columns, promoted_readable, promoted_error = promoted_stats(
        con, promoted_path
    )
    source_readable, source_count, source_columns, source_error = describe_and_count(
        con, source_path
    )
    source_rows = source_count if source_readable else BASE.to_int(
        source_row.get("n_rows") if source_row else 0
    )
    rows_match_source = promoted_readable and source_readable and (
        BASE.to_int(stats.get("promoted_rows")) == source_rows
    )
    required_present = REQUIRED_COLUMNS.issubset(promoted_columns) and REQUIRED_COLUMNS.issubset(
        source_columns
    )
    promoted_only = sorted(promoted_columns - source_columns)
    source_only = sorted(source_columns - promoted_columns)
    if promoted_only or source_only:
        diff_note = f"promoted_only={promoted_only}; source_only={source_only}"
    elif promoted_error or source_error:
        diff_note = f"promoted_error={promoted_error}; source_error={source_error}"
    else:
        diff_note = ""
    period_row = {
        "year_month": target.year_month,
        "policy_variant": policy_variant,
        "manifest_status": promoted_row.get("status", "") if promoted_row else "",
        "promoted_file_path": str(promoted_path),
        "source_audit_file_path": str(source_path),
        "promoted_file_exists": promoted_path.exists(),
        "source_audit_file_exists": source_path.exists(),
        "promoted_file_readable": promoted_readable,
        "source_audit_file_readable": source_readable,
        "promoted_rows": stats.get("promoted_rows", 0),
        "source_audit_rows": source_rows,
        "rows_match_source": rows_match_source,
        "n_unique_cusip_id": stats.get("n_unique_cusip_id", 0),
        "n_unique_bond_sym_id": stats.get("n_unique_bond_sym_id", 0),
        "duplicate_keys": stats.get("duplicate_keys", 0),
        "policy_violations": stats.get("policy_violations", 0),
        "accidental_excess_return_column_present": stats.get(
            "accidental_excess_return_column_present", False
        ),
        "accidental_risk_free_return_column_present": stats.get(
            "accidental_risk_free_return_column_present", False
        ),
        "accidental_scaled_return_column_present": stats.get(
            "accidental_scaled_return_column_present", False
        ),
        "n_extreme_total_returns": stats.get("n_extreme_total_returns", 0),
        "n_abs_gt_100pct": stats.get("n_abs_gt_100pct", 0),
        "n_endpoint_price_flagged_lt10": stats.get(
            "n_endpoint_price_flagged_lt10", 0
        ),
        "n_endpoint_price_flagged_gt200": stats.get(
            "n_endpoint_price_flagged_gt200", 0
        ),
        "n_144a_y": stats.get("n_144a_y", 0),
        "n_unknown_grade": stats.get("n_unknown_grade", 0),
    }
    match_row = {
        "year_month": target.year_month,
        "policy_variant": policy_variant,
        "promoted_rows": stats.get("promoted_rows", 0),
        "source_audit_rows": source_rows,
        "row_count_match": rows_match_source,
        "promoted_columns_count": len(promoted_columns),
        "source_columns_count": len(source_columns),
        "required_columns_present": required_present,
        "optional_sha256_match_if_available": "not_computed",
        "column_difference_note": diff_note,
    }
    return period_row, match_row, promoted_path if promoted_readable else None


def source_sums(period_rows: list[dict[str, Any]]) -> dict[str, dict[Any, int]]:
    by_policy: dict[Any, int] = {}
    by_sample_policy: dict[Any, int] = {}
    by_year_policy: dict[Any, int] = {}
    for row in period_rows:
        policy = row["policy_variant"]
        year_month = row["year_month"]
        year = int(str(year_month)[:4])
        source_rows = BASE.to_int(row.get("source_audit_rows"))
        by_policy[policy] = by_policy.get(policy, 0) + source_rows
        by_year_policy[(year, policy)] = by_year_policy.get((year, policy), 0) + source_rows
        for sample_period, start, end in SAMPLE_PERIODS:
            if start <= year_month <= end:
                key = (sample_period, policy)
                by_sample_policy[key] = by_sample_policy.get(key, 0) + source_rows
    return {
        "policy": by_policy,
        "sample_policy": by_sample_policy,
        "year_policy": by_year_policy,
    }


def add_source_counts(
    totals: list[dict[str, Any]],
    sample_totals: list[dict[str, Any]],
    year_totals: list[dict[str, Any]],
    sums: dict[str, dict[Any, int]],
) -> None:
    for row in totals:
        source_rows = sums["policy"].get(row["policy_variant"], 0)
        row["source_audit_n_rows"] = source_rows
        row["rows_match_source"] = BASE.to_int(row.get("n_rows")) == source_rows
    for row in sample_totals:
        key = (row["sample_period"], row["policy_variant"])
        source_rows = sums["sample_policy"].get(key, 0)
        row["source_audit_n_rows"] = source_rows
        row["rows_match_source"] = BASE.to_int(row.get("n_rows")) == source_rows
    for row in year_totals:
        key = (BASE.to_int(row["year"]), row["policy_variant"])
        source_rows = sums["year_policy"].get(key, 0)
        row["source_audit_n_rows"] = source_rows
        row["rows_match_source"] = BASE.to_int(row.get("n_rows")) == source_rows


def validation_summary(
    manifest_validation: dict[str, Any],
    totals: list[dict[str, Any]],
    sample_totals: list[dict[str, Any]],
    overlap_rows: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    count_mismatches: list[str],
) -> str:
    lines = [
        "Promoted total-return policy-applied candidate validation summary",
        "",
        f"Validation status: {'PASS' if manifest_validation.get('validation_pass') else 'WARN/FAIL'}",
        f"Promoted month-policy outputs: {manifest_validation.get('n_manifest_rows', 0):,}",
        f"Readable promoted files: {manifest_validation.get('n_output_files_readable', 0):,}",
        f"Duplicate manifest keys: {manifest_validation.get('n_duplicate_manifest_keys', 0):,}",
        f"Promoted rows match source audit: {manifest_validation.get('promoted_matches_source_manifest_flag')}",
        "",
        "Rows and extremes by policy variant:",
    ]
    for row in totals:
        lines.append(
            "  "
            + f"{row['policy_variant']}: rows={row['n_rows']:,}, "
            + f"source_rows={row['source_audit_n_rows']:,}, "
            + f"extremes={row['n_extreme_total_returns']:,}"
        )
    lines.extend(["", "Target-period counts:"])
    for policy in POLICY_VARIANTS:
        row = BASE.sample_row(sample_totals, "target_2003_08_to_2020_09", policy)
        lines.append(
            "  "
            + f"{policy}: rows={row.get('n_rows', 0):,}, "
            + f"source_rows={row.get('source_audit_n_rows', 0):,}, "
            + f"extremes={row.get('n_extreme_total_returns', 0):,}"
        )
    removal_failures = sum(
        1
        for row in overlap_rows
        if not row.get("rows_removed_by_non_extreme_equals_baseline_extremes")
    )
    lines.extend(
        [
            "",
            "Baseline vs non-extreme removal check:",
            f"  Month failures: {removal_failures:,}",
            "",
            "Rule comparison highlights:",
        ]
    )
    for row in comparisons:
        lines.append(
            "  "
            + f"{row['comparison']}: common={row['n_common_rows']:,}, "
            + f"p95_abs_diff={row['p95_abs_total_return_diff']}, "
            + f"p99_abs_diff={row['p99_abs_total_return_diff']}, "
            + f"max_abs_diff={row['max_abs_total_return_diff']}"
        )
    lines.extend(
        [
            "",
            "Accidental return-column checks:",
            "  excess_return/risk_free_return/scaled_return present: "
            + (
                "False"
                if not any(
                    [
                        manifest_validation.get(
                            "any_accidental_excess_return_column_present"
                        ),
                        manifest_validation.get(
                            "any_accidental_risk_free_return_column_present"
                        ),
                        manifest_validation.get(
                            "any_accidental_scaled_return_column_present"
                        ),
                    ]
                )
                else "True"
            ),
            "",
            "Expected count checks:",
        ]
    )
    if count_mismatches:
        lines.extend(f"  {message}" for message in count_mismatches)
    else:
        lines.append("  Full-sample and target-period expected counts match.")
    lines.extend(
        [
            "",
            "Recommendation:",
            (
                "  The promoted production-style candidate layer matches the "
                "validated audit-only source layer. Any final single-policy "
                "analysis-ready panel, excess-return construction, risk-free "
                "subtraction, caps/winsorization, 144A filtering, grade filtering, "
                "or final endpoint-rule selection should remain separately "
                "approved future work."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    for path, label in [
        (args.manifest, "Promoted manifest"),
        (args.source_audit_manifest, "Source audit manifest"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")

    source_validation = check_source_validation(args.source_validation_dir)
    months = BASE.target_months(args)
    if len(months) != EXPECTED_MONTHS:
        raise ValueError(f"Expected {EXPECTED_MONTHS} months, got {len(months)}")

    promoted_manifest_rows = read_policy_manifest(args.manifest)
    source_manifest_rows = read_policy_manifest(args.source_audit_manifest)
    promoted_by_key = manifest_dict(promoted_manifest_rows)
    source_by_key = manifest_dict(source_manifest_rows)
    expected_key_set = expected_keys(months)
    promoted_key_set = set(promoted_by_key)
    source_key_set = set(source_by_key)
    missing_keys = expected_key_set - promoted_key_set
    unexpected_keys = promoted_key_set - expected_key_set

    con = duckdb.connect()
    BASE.configure_duckdb(con, args)
    print("Validating promoted files against source audit files...")
    period_rows: list[dict[str, Any]] = []
    source_match_rows: list[dict[str, Any]] = []
    readable_promoted_paths: list[Path] = []
    for target in months:
        for policy_variant in POLICY_VARIANTS:
            key = (target.year, target.month, policy_variant)
            period_row, match_row, readable_path = validate_pair(
                con,
                target,
                policy_variant,
                promoted_by_key.get(key),
                source_by_key.get(key),
            )
            period_rows.append(period_row)
            source_match_rows.append(match_row)
            if readable_path is not None:
                readable_promoted_paths.append(readable_path)

    print("Loading promoted files for aggregate validation reports...")
    BASE.create_all_policy(con, readable_promoted_paths)
    totals_rows = BASE.totals_by_policy(con)
    sample_period_rows = BASE.totals_by_sample_period(con)
    by_year_rows = BASE.by_year(con)
    overlap_rows = BASE.overlap_validation(con)
    comparison_rows = BASE.rule_comparison_summary(con)
    sample_rows = BASE.outlier_sample(con, args.outlier_sample_size)

    sums = source_sums(period_rows)
    add_source_counts(totals_rows, sample_period_rows, by_year_rows, sums)
    count_mismatches = BASE.expected_count_mismatches(
        totals_rows, sample_period_rows
    )

    status_counts: dict[str, int] = {}
    for row in promoted_manifest_rows:
        status = str(row.get("status", "")).strip()
        status_counts[status] = status_counts.get(status, 0) + 1
    promoted_matches_source = all(row.get("rows_match_source") for row in period_rows)
    any_accidental_excess = any(
        bool(row.get("accidental_excess_return_column_present")) for row in period_rows
    )
    any_accidental_rf = any(
        bool(row.get("accidental_risk_free_return_column_present"))
        for row in period_rows
    )
    any_accidental_scaled = any(
        bool(row.get("accidental_scaled_return_column_present")) for row in period_rows
    )
    duplicate_keys = sum(BASE.to_int(row.get("duplicate_keys")) for row in period_rows)
    policy_violations = sum(
        BASE.to_int(row.get("policy_violations")) for row in period_rows
    )
    removal_failures = sum(
        1
        for row in overlap_rows
        if not row.get("rows_removed_by_non_extreme_equals_baseline_extremes")
    )
    validation_pass = (
        len(promoted_manifest_rows) == EXPECTED_MONTH_POLICY_OUTPUTS
        and len(promoted_key_set) == EXPECTED_MONTH_POLICY_OUTPUTS
        and duplicate_count(promoted_manifest_rows) == 0
        and not missing_keys
        and not unexpected_keys
        and len(source_key_set) == EXPECTED_MONTH_POLICY_OUTPUTS
        and not (expected_key_set - source_key_set)
        and status_counts.get("failed", 0) == 0
        and sum(1 for row in period_rows if row["promoted_file_readable"])
        == EXPECTED_MONTH_POLICY_OUTPUTS
        and sum(1 for row in period_rows if row["source_audit_file_readable"])
        == EXPECTED_MONTH_POLICY_OUTPUTS
        and promoted_matches_source
        and duplicate_keys == 0
        and policy_violations == 0
        and not any_accidental_excess
        and not any_accidental_rf
        and not any_accidental_scaled
        and removal_failures == 0
        and not count_mismatches
    )
    manifest_validation = {
        "n_manifest_rows": len(promoted_manifest_rows),
        "n_unique_year_month_policy_variant_keys": len(promoted_key_set),
        "n_duplicate_manifest_keys": duplicate_count(promoted_manifest_rows),
        "n_expected_months": EXPECTED_MONTHS,
        "n_expected_policy_variants": len(POLICY_VARIANTS),
        "n_expected_month_policy_outputs": EXPECTED_MONTH_POLICY_OUTPUTS,
        "n_missing_month_policy_outputs": len(missing_keys),
        "n_unexpected_month_policy_outputs": len(unexpected_keys),
        "n_success": status_counts.get("success", 0),
        "n_skipped_exists": status_counts.get("skipped_exists", 0)
        + status_counts.get("skipped_existing", 0),
        "n_failed": status_counts.get("failed", 0),
        "n_output_files_readable": sum(
            1 for row in period_rows if row["promoted_file_readable"]
        ),
        "total_output_rows": sum(
            BASE.to_int(row.get("promoted_rows")) for row in period_rows
        ),
        "source_audit_manifest_rows": len(source_manifest_rows),
        "source_audit_total_rows": sum(
            BASE.to_int(row.get("source_audit_rows")) for row in period_rows
        ),
        "promoted_matches_source_manifest_flag": promoted_matches_source,
        "validation_pass": validation_pass,
        "any_accidental_excess_return_column_present": any_accidental_excess,
        "any_accidental_risk_free_return_column_present": any_accidental_rf,
        "any_accidental_scaled_return_column_present": any_accidental_scaled,
    }
    summary = validation_summary(
        manifest_validation,
        totals_rows,
        sample_period_rows,
        overlap_rows,
        comparison_rows,
        count_mismatches,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    BASE.write_dict_report(
        args.output_dir / "promoted_policy_manifest_validation.csv",
        [manifest_validation],
        [
            "n_manifest_rows",
            "n_unique_year_month_policy_variant_keys",
            "n_duplicate_manifest_keys",
            "n_expected_months",
            "n_expected_policy_variants",
            "n_expected_month_policy_outputs",
            "n_missing_month_policy_outputs",
            "n_unexpected_month_policy_outputs",
            "n_success",
            "n_skipped_exists",
            "n_failed",
            "n_output_files_readable",
            "total_output_rows",
            "source_audit_manifest_rows",
            "source_audit_total_rows",
            "promoted_matches_source_manifest_flag",
            "validation_pass",
        ],
    )
    BASE.write_dict_report(
        args.output_dir / "promoted_policy_period_validation.csv",
        sorted(period_rows, key=BASE.policy_order_key),
        [
            "year_month",
            "policy_variant",
            "manifest_status",
            "promoted_file_path",
            "source_audit_file_path",
            "promoted_file_exists",
            "source_audit_file_exists",
            "promoted_file_readable",
            "source_audit_file_readable",
            "promoted_rows",
            "source_audit_rows",
            "rows_match_source",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "duplicate_keys",
            "policy_violations",
            "accidental_excess_return_column_present",
            "accidental_risk_free_return_column_present",
            "accidental_scaled_return_column_present",
            "n_extreme_total_returns",
            "n_abs_gt_100pct",
            "n_endpoint_price_flagged_lt10",
            "n_endpoint_price_flagged_gt200",
            "n_144a_y",
            "n_unknown_grade",
        ],
    )
    BASE.write_dict_report(
        args.output_dir / "promoted_policy_totals_by_policy.csv",
        totals_rows,
        [
            "policy_variant",
            "n_rows",
            "source_audit_n_rows",
            "rows_match_source",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_year_months",
            "n_extreme_total_returns",
            "n_abs_gt_100pct",
            "n_endpoint_price_flagged_lt10",
            "n_endpoint_price_flagged_gt200",
            "n_144a_y",
            "n_unknown_grade",
            "min_total_return",
            "p01_total_return",
            "p05_total_return",
            "median_total_return",
            "mean_total_return",
            "p95_total_return",
            "p99_total_return",
            "max_total_return",
            "std_total_return",
        ],
    )
    BASE.write_dict_report(
        args.output_dir / "promoted_policy_totals_by_sample_period.csv",
        sample_period_rows,
        [
            "sample_period",
            "policy_variant",
            "n_rows",
            "source_audit_n_rows",
            "rows_match_source",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_year_months",
            "n_extreme_total_returns",
            "n_abs_gt_100pct",
            "median_total_return",
            "mean_total_return",
            "p01_total_return",
            "p99_total_return",
        ],
    )
    BASE.write_dict_report(
        args.output_dir / "promoted_policy_by_year.csv",
        by_year_rows,
        [
            "year",
            "policy_variant",
            "n_rows",
            "source_audit_n_rows",
            "rows_match_source",
            "n_unique_cusip_id",
            "n_extreme_total_returns",
            "n_abs_gt_100pct",
            "median_total_return",
            "mean_total_return",
            "p01_total_return",
            "p99_total_return",
        ],
    )
    BASE.write_dict_report(
        args.output_dir / "promoted_policy_source_match_validation.csv",
        sorted(source_match_rows, key=BASE.policy_order_key),
        [
            "year_month",
            "policy_variant",
            "promoted_rows",
            "source_audit_rows",
            "row_count_match",
            "promoted_columns_count",
            "source_columns_count",
            "required_columns_present",
            "optional_sha256_match_if_available",
            "column_difference_note",
        ],
    )
    BASE.write_dict_report(
        args.output_dir / "promoted_policy_overlap_validation.csv",
        overlap_rows,
        [
            "year_month",
            "baseline_median_w5_10_200_rows",
            "baseline_median_w5_10_200_non_extreme_rows",
            "rows_removed_by_non_extreme",
            "baseline_extremes",
            "rows_removed_by_non_extreme_equals_baseline_extremes",
            "baseline_median_w5_1_200_rows",
            "robustness_vwap_w5_10_200_rows",
            "comparison_last_w5_10_200_rows",
            "coverage_median_w10_10_200_rows",
            "median_w10_additional_rows_beyond_baseline",
            "vwap_overlap_with_baseline",
            "last_overlap_with_baseline",
        ],
    )
    BASE.write_dict_report(
        args.output_dir / "promoted_policy_rule_comparison_summary.csv",
        comparison_rows,
        [
            "comparison",
            "n_common_rows",
            "p50_abs_total_return_diff",
            "p95_abs_total_return_diff",
            "p99_abs_total_return_diff",
            "max_abs_total_return_diff",
            "n_baseline_extreme_other_not",
            "n_other_extreme_baseline_not",
        ],
    )
    BASE.write_dict_report(
        args.output_dir / "promoted_policy_outlier_sample.csv",
        sample_rows,
        [
            "cusip_id",
            "bond_sym_id",
            "year_month",
            "policy_variant",
            "total_return_candidate",
            "price_return",
            "coupon_return_component",
            "coupon_cash_flow_candidate",
            "begin_price",
            "end_price",
            "begin_endpoint_trade_date",
            "end_endpoint_trade_date",
            "begin_cpn_type_cd",
            "end_cpn_type_cd",
            "begin_grade",
            "end_grade",
            "begin_ind_144a",
            "end_ind_144a",
            "price_transition_category",
            "coupon_feasibility_category",
            "price_valid_positive_pair_flag",
            "price_valid_1_200_pair_flag",
            "price_valid_1_500_pair_flag",
            "price_valid_10_200_pair_flag",
            "price_valid_10_500_pair_flag",
            "begin_endpoint_price_lt_1",
            "begin_endpoint_price_lt_10",
            "begin_endpoint_price_gt_200",
            "begin_endpoint_price_gt_500",
            "begin_endpoint_price_gt_1000",
            "end_endpoint_price_lt_1",
            "end_endpoint_price_lt_10",
            "end_endpoint_price_gt_200",
            "end_endpoint_price_gt_500",
            "end_endpoint_price_gt_1000",
            "either_endpoint_price_flagged_lt_1",
            "either_endpoint_price_flagged_lt_10",
            "either_endpoint_price_flagged_gt_200",
            "either_endpoint_price_flagged_gt_500",
            "either_endpoint_price_flagged_gt_1000",
        ],
    )
    BASE.write_text_report(
        args.output_dir / "promoted_policy_validation_summary.txt",
        summary,
    )

    baseline_full = BASE.row_by_policy(totals_rows, "baseline_median_w5_10_200")
    baseline_target = BASE.sample_row(
        sample_period_rows,
        "target_2003_08_to_2020_09",
        "baseline_median_w5_10_200",
    )
    print("")
    print("Promoted total-return policy-applied candidate validation")
    print(f"  validation pass: {validation_pass}")
    print(f"  promoted manifest rows: {len(promoted_manifest_rows):,}")
    print(f"  unique year/month/policy_variant keys: {len(promoted_key_set):,}")
    print(f"  promoted files readable: {manifest_validation['n_output_files_readable']:,}")
    print(f"  total promoted rows: {manifest_validation['total_output_rows']:,}")
    print(
        "  source audit rows matched: "
        f"{manifest_validation['promoted_matches_source_manifest_flag']}"
    )
    print(
        "  baseline full rows/extremes: "
        f"{baseline_full.get('n_rows', 0):,}/"
        f"{baseline_full.get('n_extreme_total_returns', 0):,}"
    )
    print(
        "  baseline target rows/extremes: "
        f"{baseline_target.get('n_rows', 0):,}/"
        f"{baseline_target.get('n_extreme_total_returns', 0):,}"
    )
    print(f"  duplicate output keys: {duplicate_keys:,}")
    print(f"  policy violations: {policy_violations:,}")
    print(f"  non-extreme removal check failures: {removal_failures:,}")
    print(f"  expected count mismatches: {len(count_mismatches):,}")
    print(f"  output folder: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
