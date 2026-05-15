#!/usr/bin/env python3
"""Audit defensibility of the top paper-anchor sample candidate.

This read-only audit reconstructs and stress-tests the top bracketing sample
candidate before any final sample choice. It writes audit reports only and does
not create a final panel, drop production rows, construct scaled returns,
cap/winsorize, apply final filters, modify return candidate files, choose final
DTD, or solve full iterative Merton.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


POLICY_VARIANT = "baseline_median_w5_10_200"
TARGET_START = "2003-08"
TARGET_END = "2020-09"
EXPECTED_MONTHS = 206
PAPER_ROWS = 144_933
PAPER_BONDS = 4_380
EXPECTED_TOP_ROWS = 143_701
EXPECTED_TOP_BONDS = 4_352
TOP_VARIANT = (
    "paper_like_grid_all_original_preliminary_characteristics__exclude_dtd_requirement__"
    "maturity_2_30y__min_history_18m__cusip6_one_bond_per_issuer_month_most_observed"
)
TOP_VARIANT_REPORTED = (
    "paper_like_grid__all_original_preliminary_characteristics__exclude_dtd_requirement__"
    "maturity_2_30y__min_history_18m__cusip6_one_bond_per_issuer_month_most_observed"
)


@dataclass(frozen=True)
class MonthTarget:
    year: int
    month: int

    @property
    def year_month(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"

    @property
    def file_suffix(self) -> str:
        return f"{self.year:04d}_{self.month:02d}"


@dataclass(frozen=True)
class Variant:
    sample_variant: str
    condition: str
    notes: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit top sample candidate defensibility.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/derived/monthly_returns/trace/preliminary_characteristics_candidates/"
            "_preliminary_characteristics_candidates_manifest.csv"
        ),
    )
    parser.add_argument(
        "--preliminary-root",
        type=Path,
        default=Path("data/derived/monthly_returns/trace/preliminary_characteristics_candidates"),
    )
    parser.add_argument(
        "--bracketing-audit-dir",
        type=Path,
        default=Path("data/audit/phase2/paper_anchor_bracketing_sample"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/audit/phase2/top_sample_candidate_defensibility"),
    )
    parser.add_argument("--duckdb-memory-limit", default="16GB")
    parser.add_argument(
        "--duckdb-temp-dir",
        type=Path,
        default=Path("/tmp/trace_phase2_top_sample_candidate_defensibility_duckdb"),
    )
    return parser.parse_args()


def qstr(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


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


def month_index(year: int, month: int) -> int:
    return year * 12 + month


def month_targets() -> list[MonthTarget]:
    start_year, start_month = [int(part) for part in TARGET_START.split("-")]
    end_year, end_month = [int(part) for part in TARGET_END.split("-")]
    targets: list[MonthTarget] = []
    year, month = start_year, start_month
    while month_index(year, month) <= month_index(end_year, end_month):
        targets.append(MonthTarget(year, month))
        if month == 12:
            year += 1
            month = 1
        else:
            month += 1
    return targets


def preliminary_path(root: Path, target: MonthTarget) -> Path:
    return (
        root
        / f"year={target.year:04d}"
        / f"month={target.month:02d}"
        / f"policy_variant={POLICY_VARIANT}"
        / f"trace_preliminary_characteristics_candidates_{target.file_suffix}_{POLICY_VARIANT}.parquet"
    )


def parquet_list(paths: list[Path]) -> str:
    return "[" + ", ".join(qstr(path) for path in paths) + "]"


def connect(args: argparse.Namespace) -> duckdb.DuckDBPyConnection:
    args.duckdb_temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = {qstr(args.duckdb_memory_limit)}")
    con.execute(f"SET temp_directory = {qstr(args.duckdb_temp_dir)}")
    con.execute("SET preserve_insertion_order = false")
    return con


def write_query_report(con: duckdb.DuckDBPyConnection, path: Path, sql: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({sql}) TO {qstr(path)} (HEADER, DELIMITER ',')")
    print(f"Wrote {path}")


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


def fetch_rows(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, Any]]:
    result = con.execute(sql)
    names = [item[0] for item in result.description]
    return [dict(zip(names, row)) for row in result.fetchall()]


def fetch_one(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    rows = fetch_rows(con, sql)
    if len(rows) != 1:
        raise ValueError(f"Expected one row, got {len(rows)}")
    return rows[0]


def validate_inputs(args: argparse.Namespace) -> list[Path]:
    manifest_rows = read_csv_rows(args.manifest)
    if len(manifest_rows) != EXPECTED_MONTHS:
        raise ValueError(f"Expected {EXPECTED_MONTHS} manifest rows, found {len(manifest_rows)}")
    paths = [preliminary_path(args.preliminary_root, target) for target in month_targets()]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing preliminary-characteristics files: {missing[:5]}")
    return paths


def combine_conditions(*conditions: str) -> str:
    return " AND ".join(f"({condition})" for condition in conditions if condition and condition != "TRUE") or "TRUE"


def create_sample_base(con: duckdb.DuckDBPyConnection, parquet_paths: list[Path]) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE sample_raw AS
        SELECT
            *,
            substr(cusip_id, 1, 6) AS cusip6,
            COALESCE(cusip_id, '') || '|' || COALESCE(bond_sym_id, '') AS cusip_bond_sym_pair,
            TRY_CAST(substr(year_month, 1, 4) AS INTEGER) AS calendar_year,
            COALESCE(crsp_sic, annual_sic, ccm_sic) AS sic_for_screen,
            CASE
                WHEN UPPER(TRIM(COALESCE(begin_grade, ''))) IN ('', 'UNKNOWN', 'UNK', 'NA', 'N/A', 'NULL', 'NONE', 'NR', 'NOT RATED')
                  OR UPPER(TRIM(COALESCE(end_grade, ''))) IN ('', 'UNKNOWN', 'UNK', 'NA', 'N/A', 'NULL', 'NONE', 'NR', 'NOT RATED')
                THEN FALSE ELSE TRUE
            END AS known_grade_screen_flag,
            NOT COALESCE(total_return_extreme_flag, FALSE)
              AND NOT COALESCE(simple_rf1m_excess_return_extreme_flag, FALSE)
              AND NOT COALESCE(treasury_tenor_matched_excess_return_extreme_flag, FALSE)
              AS non_extreme_returns_screen_flag,
            COALESCE(bond_crsp_link_available_flag, FALSE)
              AND NOT COALESCE(unresolved_bond_crsp_multiple_flag, FALSE)
              AND COALESCE(ccm_link_available_flag, FALSE)
              AND NOT COALESCE(unresolved_ccm_multiple_flag, FALSE)
              AS clean_link_singleton_screen_flag,
            share_code IN (10, 11) AS common_stock_screen_flag,
            exchange_code IN (1, 2, 3) AS major_exchange_screen_flag,
            COALESCE(crsp_sic, annual_sic, ccm_sic) IS NOT NULL
              AND NOT (COALESCE(crsp_sic, annual_sic, ccm_sic) BETWEEN 6000 AND 6999)
              AS nonfinancial_screen_flag,
            annual_book_equity_candidate > 0 AS positive_book_equity_flag,
            annual_default_boundary_candidate > 0 AS positive_annual_debt_proxy_flag,
            quarterly_default_boundary_candidate > 0 AS positive_quarterly_debt_proxy_flag,
            market_equity_millions_candidate > 0 AS positive_market_equity_flag,
            daily_equity_volatility_252d_annualized_candidate > 0 AS positive_sigma_e_flag,
            remaining_maturity_years BETWEEN 1 AND 20 AS maturity_1_20y_flag,
            remaining_maturity_years BETWEEN 2 AND 20 AS maturity_2_20y_flag,
            remaining_maturity_years BETWEEN 1 AND 30 AS maturity_1_30y_flag,
            remaining_maturity_years BETWEEN 2 AND 30 AS maturity_2_30y_flag,
            remaining_maturity_years BETWEEN 1 AND 40 AS maturity_1_40y_flag,
            remaining_maturity_years BETWEEN 2 AND 40 AS maturity_2_40y_flag,
            UPPER(TRIM(COALESCE(begin_cpn_type_cd, ''))) LIKE 'FX%'
              AND UPPER(TRIM(COALESCE(end_cpn_type_cd, ''))) LIKE 'FX%'
              AS fixed_coupon_screen_flag,
            TRY_CAST(begin_cpn_rt AS DOUBLE) > 0
              AND TRY_CAST(end_cpn_rt AS DOUBLE) > 0
              AS nonzero_coupon_screen_flag
        FROM read_parquet({parquet_list(parquet_paths)}, union_by_name=true)
        WHERE policy_variant = {qstr(POLICY_VARIANT)}
          AND year_month BETWEEN {qstr(TARGET_START)} AND {qstr(TARGET_END)}
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE sample_stats AS
        SELECT
            *,
            COUNT(*) OVER (PARTITION BY cusip_id, bond_sym_id) AS bond_history_months,
            COUNT(*) OVER (PARTITION BY cusip6, cusip_id, bond_sym_id) AS cusip6_bond_obs,
            COUNT(*) FILTER (WHERE all_preliminary_characteristics_available_flag)
                OVER (PARTITION BY cusip6, cusip_id, bond_sym_id) AS cusip6_bond_available_obs,
            COUNT(*) OVER (PARTITION BY gvkey, cusip_id, bond_sym_id) AS gvkey_bond_obs,
            COUNT(*) OVER (PARTITION BY permco, cusip_id, bond_sym_id) AS permco_bond_obs,
            median(remaining_maturity_years) OVER (PARTITION BY cusip6, cusip_id, bond_sym_id) AS cusip6_bond_median_maturity
        FROM sample_raw
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE sample_base AS
        WITH ranked AS (
            SELECT
                *,
                row_number() OVER (PARTITION BY cusip6, year_month ORDER BY cusip_id, bond_sym_id) AS rn_cusip6_month_deterministic,
                row_number() OVER (PARTITION BY cusip6, year_month ORDER BY remaining_maturity_years DESC NULLS LAST, cusip_id, bond_sym_id) AS rn_cusip6_month_longest,
                row_number() OVER (PARTITION BY cusip6, year_month ORDER BY remaining_maturity_years ASC NULLS LAST, cusip_id, bond_sym_id) AS rn_cusip6_month_shortest,
                row_number() OVER (PARTITION BY cusip6, year_month ORDER BY cusip6_bond_obs DESC NULLS LAST, cusip_id, bond_sym_id) AS rn_cusip6_month_most_observed,
                row_number() OVER (PARTITION BY cusip6, year_month ORDER BY cusip6_bond_available_obs DESC NULLS LAST, cusip_id, bond_sym_id) AS rn_cusip6_month_highest_availability,
                row_number() OVER (PARTITION BY gvkey, year_month ORDER BY gvkey_bond_obs DESC NULLS LAST, cusip_id, bond_sym_id) AS rn_gvkey_month_most_observed,
                row_number() OVER (PARTITION BY permco, year_month ORDER BY permco_bond_obs DESC NULLS LAST, cusip_id, bond_sym_id) AS rn_permco_month_most_observed,
                dense_rank() OVER (PARTITION BY cusip6 ORDER BY cusip6_bond_obs DESC NULLS LAST, cusip_id, bond_sym_id) AS rank_cusip6_stable_most_observed,
                dense_rank() OVER (PARTITION BY cusip6 ORDER BY cusip_id, bond_sym_id) AS rank_cusip6_stable_deterministic
            FROM sample_stats
        )
        SELECT
            *,
            rn_cusip6_month_deterministic = 1 AS sel_cusip6_one_month_deterministic,
            rn_cusip6_month_longest = 1 AS sel_cusip6_one_month_longest_maturity,
            rn_cusip6_month_shortest = 1 AS sel_cusip6_one_month_shortest_maturity,
            rn_cusip6_month_most_observed = 1 AS sel_cusip6_one_month_most_observed,
            rn_cusip6_month_highest_availability = 1 AS sel_cusip6_one_month_highest_availability,
            gvkey IS NOT NULL AND rn_gvkey_month_most_observed = 1 AS sel_gvkey_one_month_most_observed,
            permco IS NOT NULL AND rn_permco_month_most_observed = 1 AS sel_permco_one_month_most_observed,
            rank_cusip6_stable_most_observed = 1 AS sel_cusip6_stable_most_observed,
            rank_cusip6_stable_deterministic = 1 AS sel_cusip6_stable_deterministic
        FROM ranked
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE top_preselection AS
        SELECT *
        FROM sample_base
        WHERE all_preliminary_characteristics_available_flag
          AND common_stock_screen_flag
          AND major_exchange_screen_flag
          AND nonfinancial_screen_flag
          AND fixed_coupon_screen_flag
          AND nonzero_coupon_screen_flag
          AND maturity_2_30y_flag
          AND bond_history_months >= 18
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE top_candidate AS
        SELECT *
        FROM top_preselection
        WHERE sel_cusip6_one_month_most_observed
        """
    )


def count_for_condition(con: duckdb.DuckDBPyConnection, condition: str) -> dict[str, Any]:
    return fetch_one(
        con,
        f"""
        SELECT
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
            COUNT(DISTINCT bond_sym_id) AS n_unique_bond_sym_id,
            COUNT(DISTINCT cusip_bond_sym_pair) AS n_unique_cusip_bond_sym_pairs,
            COUNT(DISTINCT cusip6) AS n_unique_cusip6,
            COUNT(DISTINCT permno) AS n_unique_permno,
            COUNT(DISTINCT gvkey) AS n_unique_gvkey
        FROM sample_base
        WHERE {condition}
        """,
    )


def create_reconstruction(con: duckdb.DuckDBPyConnection, output_dir: Path) -> dict[str, Any]:
    row = fetch_one(
        con,
        f"""
        SELECT
            {qstr(TOP_VARIANT)} AS top_candidate,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_bond_sym_pair) AS n_unique_cusip_symbol_bonds,
            COUNT(*) - {PAPER_ROWS} AS row_gap_vs_paper,
            COUNT(DISTINCT cusip_bond_sym_pair) - {PAPER_BONDS} AS bond_gap_vs_paper,
            COUNT(*) - COUNT(DISTINCT cusip_id || '|' || bond_sym_id || '|' || year_month) AS duplicate_output_keys,
            COUNT(*) = {EXPECTED_TOP_ROWS} AS row_count_matches_expected,
            COUNT(DISTINCT cusip_bond_sym_pair) = {EXPECTED_TOP_BONDS} AS bond_count_matches_expected,
            FALSE AS final_panel_written
        FROM top_candidate
        """,
    )
    write_dict_report(
        output_dir / "top_candidate_reconstruction.csv",
        [row],
        [
            "top_candidate",
            "n_rows",
            "n_unique_cusip_symbol_bonds",
            "row_gap_vs_paper",
            "bond_gap_vs_paper",
            "duplicate_output_keys",
            "row_count_matches_expected",
            "bond_count_matches_expected",
            "final_panel_written",
        ],
    )
    return row


def create_decomposition(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    steps = [
        ("baseline target-period rows", "TRUE", "Starting validated preliminary-characteristics target-period layer."),
        (
            "paper-like core screens",
            "common_stock_screen_flag AND major_exchange_screen_flag AND nonfinancial_screen_flag AND fixed_coupon_screen_flag AND nonzero_coupon_screen_flag",
            "Common stock, major exchange, nonfinancial SIC, fixed coupon, and nonzero coupon.",
        ),
        ("all original preliminary characteristics", "all_preliminary_characteristics_available_flag", "Original preliminary-characteristics flag required."),
        ("exclude DTD requirement", "TRUE", "No DTD hard requirement in the top candidate."),
        ("non-extreme return screens", "TRUE", "Not included in the top-candidate rule; diagnostic no-op."),
        ("known grade", "TRUE", "Not included as a separate top-candidate rule; diagnostic no-op."),
        ("clean link singleton", "TRUE", "Not included as a separate top-candidate rule; link availability is partly embedded in original preliminary characteristics."),
        ("maturity 2-30 years", "maturity_2_30y_flag", "Remaining maturity between 2 and 30 years."),
        ("minimum bond history 18 months", "bond_history_months >= 18", "At least 18 observed months for the CUSIP+symbol bond."),
        ("CUSIP6 one-bond-per-issuer-month most-observed", "sel_cusip6_one_month_most_observed", "Representative selection by highest full-sample observed months within CUSIP6 issuer-month."),
    ]
    rows: list[dict[str, Any]] = []
    previous = None
    cumulative = "TRUE"
    for step_number, (label, condition, notes) in enumerate(steps, start=1):
        before = count_for_condition(con, cumulative)
        cumulative = combine_conditions(cumulative, condition)
        after = count_for_condition(con, cumulative)
        rows.append(
            {
                "step_number": step_number,
                "sequential_step": label,
                "n_rows": to_int(after["n_rows"]),
                "n_unique_cusip_id": to_int(after["n_unique_cusip_id"]),
                "n_unique_bond_sym_id": to_int(after["n_unique_bond_sym_id"]),
                "n_unique_cusip_bond_sym_pairs": to_int(after["n_unique_cusip_bond_sym_pairs"]),
                "n_unique_cusip6": to_int(after["n_unique_cusip6"]),
                "n_unique_permno": to_int(after["n_unique_permno"]),
                "n_unique_gvkey": to_int(after["n_unique_gvkey"]),
                "rows_removed": to_int(before["n_rows"]) - to_int(after["n_rows"]) if previous is not None else 0,
                "bonds_removed": to_int(before["n_unique_cusip_bond_sym_pairs"]) - to_int(after["n_unique_cusip_bond_sym_pairs"]) if previous is not None else 0,
                "row_gap_vs_paper": to_int(after["n_rows"]) - PAPER_ROWS,
                "bond_gap_vs_paper": to_int(after["n_unique_cusip_bond_sym_pairs"]) - PAPER_BONDS,
                "notes": notes,
            }
        )
        previous = after
    write_dict_report(
        output_dir / "top_candidate_rule_decomposition.csv",
        rows,
        [
            "step_number",
            "sequential_step",
            "n_rows",
            "n_unique_cusip_id",
            "n_unique_bond_sym_id",
            "n_unique_cusip_bond_sym_pairs",
            "n_unique_cusip6",
            "n_unique_permno",
            "n_unique_gvkey",
            "rows_removed",
            "bonds_removed",
            "row_gap_vs_paper",
            "bond_gap_vs_paper",
            "notes",
        ],
    )


def create_representative_defensibility(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    rows: list[dict[str, Any]] = []
    metrics = fetch_one(
        con,
        """
        WITH issuer_months AS (
            SELECT
                cusip6,
                year_month,
                COUNT(DISTINCT cusip_bond_sym_pair) AS n_candidate_bonds
            FROM top_preselection
            GROUP BY cusip6, year_month
        ),
        selected_bonds_per_issuer AS (
            SELECT cusip6, COUNT(DISTINCT cusip_bond_sym_pair) AS n_selected_bonds
            FROM top_candidate
            GROUP BY cusip6
        ),
        months_per_selected_bond AS (
            SELECT cusip_bond_sym_pair, COUNT(*) AS n_months
            FROM top_candidate
            GROUP BY cusip_bond_sym_pair
        )
        SELECT
            COUNT(*) AS selected_rows,
            COUNT(DISTINCT cusip6 || '|' || year_month) AS selected_issuer_months,
            (SELECT COUNT(*) FROM issuer_months) AS preselection_issuer_months,
            (SELECT SUM(CASE WHEN n_candidate_bonds > 1 THEN 1 ELSE 0 END) FROM issuer_months) AS issuer_months_with_multiple_candidates,
            (SELECT SUM(CASE WHEN n_candidate_bonds > 1 THEN 1 ELSE 0 END)::DOUBLE / COUNT(*) FROM issuer_months) AS share_issuer_months_multiple_candidates,
            (SELECT median(n_selected_bonds) FROM selected_bonds_per_issuer) AS median_selected_bonds_per_issuer,
            (SELECT quantile_cont(n_selected_bonds, 0.95) FROM selected_bonds_per_issuer) AS p95_selected_bonds_per_issuer,
            (SELECT MAX(n_selected_bonds) FROM selected_bonds_per_issuer) AS max_selected_bonds_per_issuer,
            (SELECT SUM(CASE WHEN n_selected_bonds > 1 THEN 1 ELSE 0 END) FROM selected_bonds_per_issuer) AS issuers_with_month_to_month_selected_bond_changes,
            (SELECT median(n_months) FROM months_per_selected_bond) AS median_months_per_selected_bond,
            (SELECT quantile_cont(n_months, 0.05) FROM months_per_selected_bond) AS p05_months_per_selected_bond,
            (SELECT quantile_cont(n_months, 0.95) FROM months_per_selected_bond) AS p95_months_per_selected_bond,
            AVG(CASE WHEN sel_cusip6_one_month_longest_maturity THEN 1.0 ELSE 0.0 END) AS share_chosen_longest_remaining_maturity,
            AVG(CASE WHEN sel_cusip6_one_month_deterministic THEN 1.0 ELSE 0.0 END) AS share_chosen_shortest_cusip_deterministic,
            AVG(CASE WHEN sel_cusip6_one_month_most_observed THEN 1.0 ELSE 0.0 END) AS share_chosen_highest_observed_history,
            AVG(CASE WHEN sel_cusip6_one_month_highest_availability THEN 1.0 ELSE 0.0 END) AS share_chosen_highest_row_availability
        FROM top_candidate
        """,
    )
    metric_notes = {
        "how_most_observed_is_computed": "Full target-period count of rows by CUSIP6 + CUSIP + bond symbol; issuer-month winner is highest count, ties by CUSIP and bond symbol.",
        "uses_full_sample_information": "Yes. The rule uses full target-period observed months, so it has look-ahead risk if used as a predictive/live sample rule.",
    }
    rows.append({"metric": "how_most_observed_is_computed", "value": metric_notes["how_most_observed_is_computed"], "notes": "Definition of the top representative rule."})
    rows.append({"metric": "uses_full_sample_information", "value": "True", "notes": metric_notes["uses_full_sample_information"]})
    for key, value in metrics.items():
        rows.append({"metric": key, "value": value, "notes": ""})
    write_dict_report(output_dir / "representative_bond_defensibility.csv", rows, ["metric", "value", "notes"])


def count_variant(con: duckdb.DuckDBPyConnection, condition: str) -> dict[str, Any]:
    row = fetch_one(
        con,
        f"""
        SELECT
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_bond_sym_pair) AS n_bonds,
            COUNT(*) - {PAPER_ROWS} AS row_gap,
            COUNT(DISTINCT cusip_bond_sym_pair) - {PAPER_BONDS} AS bond_gap,
            COUNT(*)::DOUBLE / NULLIF(COUNT(DISTINCT cusip_bond_sym_pair), 0) AS rows_per_bond
        FROM sample_base
        WHERE {condition}
        """,
    )
    return row


def create_representative_rule_comparison(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    base = (
        "all_preliminary_characteristics_available_flag AND common_stock_screen_flag AND major_exchange_screen_flag "
        "AND nonfinancial_screen_flag AND fixed_coupon_screen_flag AND nonzero_coupon_screen_flag "
        "AND maturity_2_30y_flag AND bond_history_months >= 18"
    )
    variants = [
        Variant("no_representative_bond_selection", base, "No representative-bond selection; no look-ahead from selection."),
        Variant("cusip6_one_month_deterministic", combine_conditions(base, "sel_cusip6_one_month_deterministic"), "Issuer-month deterministic CUSIP fallback; transparent but arbitrary."),
        Variant("cusip6_one_month_longest_maturity", combine_conditions(base, "sel_cusip6_one_month_longest_maturity"), "Issuer-month longest remaining maturity; economically interpretable but maturity-tilting."),
        Variant("cusip6_one_month_shortest_maturity", combine_conditions(base, "sel_cusip6_one_month_shortest_maturity"), "Issuer-month shortest remaining maturity; economically interpretable but maturity-tilting."),
        Variant("cusip6_one_month_most_observed", combine_conditions(base, "sel_cusip6_one_month_most_observed"), "Top candidate rule; uses full-sample observed months, so it has look-ahead risk."),
        Variant("cusip6_stable_most_observed", combine_conditions(base, "sel_cusip6_stable_most_observed"), "Stable one bond per issuer over full sample by most observed; strong look-ahead risk, stable within issuer."),
        Variant("cusip6_stable_deterministic", combine_conditions(base, "sel_cusip6_stable_deterministic"), "Stable one bond per issuer by CUSIP fallback; transparent but arbitrary."),
        Variant("gvkey_one_month_most_observed", combine_conditions(base, "sel_gvkey_one_month_most_observed"), "GVKEY issuer-month most observed; uses full-sample observed months and depends on GVKEY linkage."),
        Variant("permco_one_month_most_observed", combine_conditions(base, "sel_permco_one_month_most_observed"), "PERMCO issuer-month most observed; uses full-sample observed months and depends on PERMCO linkage."),
    ]
    rows = []
    for variant in variants:
        count = count_variant(con, variant.condition)
        rows.append(
            {
                "representative_rule": variant.sample_variant,
                "n_rows": to_int(count["n_rows"]),
                "n_bonds": to_int(count["n_bonds"]),
                "row_gap": to_int(count["row_gap"]),
                "bond_gap": to_int(count["bond_gap"]),
                "rows_per_bond": count["rows_per_bond"],
                "notes_about_lookahead_or_defensibility": variant.notes,
            }
        )
    write_dict_report(
        output_dir / "representative_rule_comparison.csv",
        rows,
        [
            "representative_rule",
            "n_rows",
            "n_bonds",
            "row_gap",
            "bond_gap",
            "rows_per_bond",
            "notes_about_lookahead_or_defensibility",
        ],
    )


def create_sensitivity_grid(con: duckdb.DuckDBPyConnection, output_dir: Path) -> list[dict[str, Any]]:
    history_choices = [
        ("min_history_12m", "bond_history_months >= 12"),
        ("min_history_15m", "bond_history_months >= 15"),
        ("min_history_18m", "bond_history_months >= 18"),
        ("min_history_21m", "bond_history_months >= 21"),
        ("min_history_24m", "bond_history_months >= 24"),
        ("min_history_30m", "bond_history_months >= 30"),
        ("min_history_36m", "bond_history_months >= 36"),
    ]
    maturity_choices = [
        ("no_maturity_screen", "TRUE"),
        ("maturity_1_30y", "maturity_1_30y_flag"),
        ("maturity_2_30y", "maturity_2_30y_flag"),
        ("maturity_1_20y", "maturity_1_20y_flag"),
        ("maturity_2_20y", "maturity_2_20y_flag"),
        ("maturity_1_40y", "maturity_1_40y_flag"),
        ("maturity_2_40y", "maturity_2_40y_flag"),
    ]
    dtd_choices = [
        ("exclude_dtd_requirement", "TRUE"),
        ("require_annual_dtd", "annual_naive_dtd_available_flag"),
        ("require_quarterly_dtd", "quarterly_naive_dtd_available_flag"),
    ]
    book_choices = [
        ("require_valid_book_equity", "positive_book_equity_flag"),
        ("do_not_require_valid_book_equity", "TRUE"),
    ]
    financial_choices = [
        ("include_financials", "TRUE"),
        ("exclude_financials", "nonfinancial_screen_flag"),
    ]
    common_choices = [
        ("include_common_stock_screen", "common_stock_screen_flag"),
        ("do_not_require_common_stock_screen", "TRUE"),
    ]
    exchange_choices = [
        ("include_major_exchange_screen", "major_exchange_screen_flag"),
        ("do_not_require_major_exchange_screen", "TRUE"),
    ]
    rows: list[dict[str, Any]] = []
    base_core = "all_preliminary_characteristics_available_flag AND fixed_coupon_screen_flag AND nonzero_coupon_screen_flag AND sel_cusip6_one_month_most_observed"
    for history_name, history_condition in history_choices:
        for maturity_name, maturity_condition in maturity_choices:
            for dtd_name, dtd_condition in dtd_choices:
                for book_name, book_condition in book_choices:
                    for financial_name, financial_condition in financial_choices:
                        for common_name, common_condition in common_choices:
                            for exchange_name, exchange_condition in exchange_choices:
                                condition = combine_conditions(
                                    base_core,
                                    history_condition,
                                    maturity_condition,
                                    dtd_condition,
                                    book_condition,
                                    financial_condition,
                                    common_condition,
                                    exchange_condition,
                                )
                                count = fetch_one(
                                    con,
                                    f"""
                                    SELECT
                                        COUNT(*) AS n_rows,
                                        COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
                                        COUNT(DISTINCT cusip_bond_sym_pair) AS n_unique_cusip_bond_sym_pairs,
                                        COUNT(DISTINCT gvkey) AS n_unique_gvkey
                                    FROM sample_base
                                    WHERE {condition}
                                    """,
                                )
                                row_gap = to_int(count["n_rows"]) - PAPER_ROWS
                                bond_gap = to_int(count["n_unique_cusip_bond_sym_pairs"]) - PAPER_BONDS
                                rows.append(
                                    {
                                        "sample_variant": "__".join([history_name, maturity_name, dtd_name, book_name, financial_name, common_name, exchange_name]),
                                        "history_choice": history_name,
                                        "maturity_choice": maturity_name,
                                        "dtd_choice": dtd_name,
                                        "book_equity_choice": book_name,
                                        "financial_choice": financial_name,
                                        "common_stock_choice": common_name,
                                        "exchange_choice": exchange_name,
                                        "n_rows": to_int(count["n_rows"]),
                                        "n_unique_cusip_id": to_int(count["n_unique_cusip_id"]),
                                        "n_unique_cusip_bond_sym_pairs": to_int(count["n_unique_cusip_bond_sym_pairs"]),
                                        "n_unique_gvkey": to_int(count["n_unique_gvkey"]),
                                        "row_gap": row_gap,
                                        "bond_gap": bond_gap,
                                        "combined_normalized_distance": abs(row_gap) / PAPER_ROWS + abs(bond_gap) / PAPER_BONDS,
                                        "condition": condition,
                                    }
                                )
    columns = [
        "sample_variant",
        "history_choice",
        "maturity_choice",
        "dtd_choice",
        "book_equity_choice",
        "financial_choice",
        "common_stock_choice",
        "exchange_choice",
        "n_rows",
        "n_unique_cusip_id",
        "n_unique_cusip_bond_sym_pairs",
        "n_unique_gvkey",
        "row_gap",
        "bond_gap",
        "combined_normalized_distance",
        "condition",
    ]
    write_dict_report(output_dir / "top_candidate_sensitivity_grid.csv", rows, columns)
    top = sorted(rows, key=lambda row: (row["combined_normalized_distance"], abs(row["row_gap"]), abs(row["bond_gap"])))[:50]
    write_dict_report(output_dir / "top_candidate_sensitivity_top50.csv", top, columns)
    return top


def create_by_year(con: duckdb.DuckDBPyConnection, output_dir: Path, top_sensitivity: list[dict[str, Any]]) -> None:
    variants = [("top_candidate", "TRUE", "top_candidate")]
    for row in top_sensitivity[:5]:
        variants.append((str(row["sample_variant"]), str(row["condition"]), "sample_base"))
    parts = []
    for name, condition, table_name in variants:
        parts.append(
            f"""
            SELECT
                {qstr(name)} AS variant,
                calendar_year AS year,
                COUNT(*) AS n_rows,
                COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
                COUNT(DISTINCT cusip_bond_sym_pair) AS n_unique_cusip_bond_sym_pairs,
                COUNT(DISTINCT gvkey) AS n_unique_gvkey,
                median(total_return_candidate) AS median_total_return,
                median(simple_rf1m_excess_return_candidate) AS median_simple_rf1m_excess_return,
                median(treasury_tenor_matched_excess_return_candidate) AS median_treasury_matched_excess_return,
                median(market_beta_252d_candidate) AS median_market_beta,
                median(vix_beta_252d_candidate) AS median_vix_beta,
                median(annual_naive_dtd_candidate) AS median_annual_naive_dtd,
                SUM(CASE WHEN total_return_extreme_flag THEN 1 ELSE 0 END) AS n_extreme_total_return,
                SUM(CASE WHEN simple_rf1m_excess_return_extreme_flag THEN 1 ELSE 0 END) AS n_extreme_simple_rf1m,
                SUM(CASE WHEN treasury_tenor_matched_excess_return_extreme_flag THEN 1 ELSE 0 END) AS n_extreme_treasury_matched,
                CASE
                    WHEN COUNT(*) < 0.5 * AVG(COUNT(*)) OVER (PARTITION BY {qstr(name)})
                      OR COUNT(*) > 1.5 * AVG(COUNT(*)) OVER (PARTITION BY {qstr(name)})
                    THEN TRUE ELSE FALSE
                END AS sparse_or_dense_year_flag
            FROM {table_name}
            WHERE {condition}
            GROUP BY calendar_year
            """
        )
    write_query_report(
        con,
        output_dir / "top_candidate_by_year.csv",
        "\nUNION ALL\n".join(parts) + "\nORDER BY variant, year",
    )


def density_select_sql(label: str, table_name: str, condition: str, notes: str) -> str:
    return f"""
        WITH scoped AS (
            SELECT *
            FROM {table_name}
            WHERE {condition}
        ),
        per_cusip6 AS (
            SELECT cusip6, COUNT(DISTINCT cusip_bond_sym_pair) AS bonds_per_issuer
            FROM scoped
            GROUP BY cusip6
        ),
        per_gvkey_month AS (
            SELECT gvkey, COUNT(DISTINCT year_month) AS issuer_months
            FROM scoped
            WHERE gvkey IS NOT NULL
            GROUP BY gvkey
        )
        SELECT
            {qstr(label)} AS sample_name,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT cusip_bond_sym_pair) AS n_bonds_cusip_symbol,
            COUNT(DISTINCT cusip_id) AS n_unique_cusip_id,
            COUNT(DISTINCT gvkey) AS n_unique_gvkey,
            COUNT(*)::DOUBLE / NULLIF(COUNT(DISTINCT cusip_bond_sym_pair), 0) AS rows_per_bond,
            COUNT(*)::DOUBLE / NULLIF(COUNT(DISTINCT cusip_id), 0) AS rows_per_cusip,
            COUNT(*)::DOUBLE / NULLIF(COUNT(DISTINCT gvkey), 0) AS rows_per_gvkey,
            (SELECT median(issuer_months) FROM per_gvkey_month) AS median_issuer_months_per_gvkey,
            (SELECT median(bonds_per_issuer) FROM per_cusip6) AS median_bonds_per_issuer,
            (SELECT quantile_cont(bonds_per_issuer, 0.95) FROM per_cusip6) AS p95_bonds_per_issuer,
            {qstr(notes)} AS notes
        FROM scoped
    """


def create_density_comparison(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    columns = [
        "sample_name",
        "n_rows",
        "n_bonds_cusip_symbol",
        "n_unique_cusip_id",
        "n_unique_gvkey",
        "rows_per_bond",
        "rows_per_cusip",
        "rows_per_gvkey",
        "median_issuer_months_per_gvkey",
        "median_bonds_per_issuer",
        "p95_bonds_per_issuer",
        "notes",
    ]
    rows: list[dict[str, Any]] = [{
        "sample_name": "paper_anchor",
        "n_rows": PAPER_ROWS,
        "n_bonds_cusip_symbol": PAPER_BONDS,
        "n_unique_cusip_id": "",
        "n_unique_gvkey": "",
        "rows_per_bond": PAPER_ROWS / PAPER_BONDS,
        "rows_per_cusip": "",
        "rows_per_gvkey": "",
        "median_issuer_months_per_gvkey": "",
        "median_bonds_per_issuer": "",
        "p95_bonds_per_issuer": "",
        "notes": "Paper anchor rows per bond only.",
    }]
    for label, table_name, condition, notes in [
        ("baseline", "sample_base", "TRUE", "All validated target-period rows."),
        ("all_extended_preliminary", "sample_base", "all_extended_preliminary_characteristics_available_flag", "All extended preliminary characteristics available."),
        ("top_candidate", "top_candidate", "TRUE", "Reconstructed top candidate."),
        ("top_preselection_before_representative_rule", "top_preselection", "TRUE", "Top candidate before representative-bond rule."),
    ]:
        rows.append(fetch_one(con, density_select_sql(label, table_name, condition, notes)))
    write_dict_report(output_dir / "top_candidate_density_comparison.csv", rows, columns)
    (output_dir / "_paper_anchor_density_tmp.csv").unlink(missing_ok=True)


def create_membership_file(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    write_query_report(
        con,
        output_dir / "top_candidate_membership_keys.csv",
        """
        SELECT
            cusip_id,
            bond_sym_id,
            year_month,
            permno,
            gvkey,
            cusip6,
            all_preliminary_characteristics_available_flag
              AND common_stock_screen_flag
              AND major_exchange_screen_flag
              AND nonfinancial_screen_flag
              AND fixed_coupon_screen_flag
              AND nonzero_coupon_screen_flag
              AND maturity_2_30y_flag
              AND bond_history_months >= 18
              AND sel_cusip6_one_month_most_observed AS inclusion_flag,
            CASE
                WHEN NOT (common_stock_screen_flag AND major_exchange_screen_flag AND nonfinancial_screen_flag AND fixed_coupon_screen_flag AND nonzero_coupon_screen_flag) THEN 'paper_like_core_screens'
                WHEN NOT all_preliminary_characteristics_available_flag THEN 'all_original_preliminary_characteristics'
                WHEN NOT maturity_2_30y_flag THEN 'maturity_2_30y'
                WHEN NOT (bond_history_months >= 18) THEN 'minimum_bond_history_18m'
                WHEN NOT sel_cusip6_one_month_most_observed THEN 'cusip6_one_bond_per_issuer_month_most_observed'
                ELSE ''
            END AS exclusion_step,
            sel_cusip6_one_month_most_observed AS representative_rule_selected_flag,
            CASE
                WHEN sel_cusip6_one_month_most_observed THEN 'selected: highest full-sample observed bond within CUSIP6 issuer-month; ties by CUSIP and bond_sym_id'
                WHEN common_stock_screen_flag
                  AND major_exchange_screen_flag
                  AND nonfinancial_screen_flag
                  AND fixed_coupon_screen_flag
                  AND nonzero_coupon_screen_flag
                  AND all_preliminary_characteristics_available_flag
                  AND maturity_2_30y_flag
                  AND bond_history_months >= 18
                THEN 'eligible before representative rule but not selected'
                ELSE 'not eligible before representative rule'
            END AS representative_rule_reason
        FROM sample_base
        ORDER BY year_month, cusip_id, bond_sym_id
        """,
    )


def create_memo(
    output_dir: Path,
    reconstruction: dict[str, Any],
    top_sensitivity: list[dict[str, Any]],
    representative_summary: dict[str, Any],
) -> None:
    closest = top_sensitivity[0] if top_sensitivity else {}
    memo = f"""# Top Sample Candidate Defensibility Memo

## Reconstruction

The top candidate reconstructs to {to_int(reconstruction.get('n_rows')):,} rows and {to_int(reconstruction.get('n_unique_cusip_symbol_bonds')):,} CUSIP+symbol bonds. Expected counts are {EXPECTED_TOP_ROWS:,} rows and {EXPECTED_TOP_BONDS:,} bonds. Duplicate audited keys are {to_int(reconstruction.get('duplicate_output_keys')):,}. No final panel was written.

## Representative-Bond Rule

The top rule chooses one bond per CUSIP6 issuer-month using the bond with the most observed rows over the full target-period sample, with ties resolved by CUSIP and bond symbol. This is transparent and approximates a liquidity/availability choice, but it uses full-sample information and therefore creates a look-ahead concern if interpreted as an ex ante trading or prediction rule.

Issuer-months with multiple candidate bonds before selection: {to_int(representative_summary.get('issuer_months_with_multiple_candidates')):,}. Share with multiple candidates: {representative_summary.get('share_issuer_months_multiple_candidates')}.

## Nearby Variants

The closest sensitivity variant is `{closest.get('sample_variant', '')}`, with {to_int(closest.get('n_rows')):,} rows and {to_int(closest.get('n_unique_cusip_bond_sym_pairs')):,} CUSIP+symbol bonds. The closest count is not automatically the most defensible specification.

## DTD, Maturity, And History

Excluding DTD as a hard requirement is defensible at this stage because DTD is a candidate characteristic, not yet a final sample-defining variable. Maturity 2-30 years is economically defensible as a way to avoid very short and very long maturity edge cases, but it is still a final-sample choice. The 18-month history screen is a strong mechanical bracket to the paper anchor; it is less severe than 36/60 months but remains an explicit sample restriction that needs design approval.

## Ambiguities

Issue-level amount outstanding is not available in the current candidate layer, so a largest-amount bond selection rule cannot be assessed here. Exact paper-specific text and variables may still be needed for rating, spread/OAS/duration/DtS, and characteristic screens.

## Recommended Next Step

Prepare a final-sample design memo comparing the top candidate, the annual/quarterly DTD variants, and more defensible non-look-ahead representative rules. Do not construct a final panel until those choices are explicitly approved.

This audit did not create a final panel, apply final filters, drop production rows, construct scaled returns, cap/winsorize, modify return-candidate files, choose final DTD, or solve full iterative Merton.
"""
    write_text(output_dir / "top_candidate_defensibility_memo.md", memo)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    con = connect(args)
    parquet_paths = validate_inputs(args)
    create_sample_base(con, parquet_paths)
    reconstruction = create_reconstruction(con, args.output_dir)
    create_decomposition(con, args.output_dir)
    create_representative_defensibility(con, args.output_dir)
    representative_summary = fetch_one(
        con,
        f"""
        SELECT
            MAX(CASE WHEN metric = 'issuer_months_with_multiple_candidates' THEN TRY_CAST(value AS DOUBLE) ELSE NULL END) AS issuer_months_with_multiple_candidates,
            MAX(CASE WHEN metric = 'share_issuer_months_multiple_candidates' THEN TRY_CAST(value AS DOUBLE) ELSE NULL END) AS share_issuer_months_multiple_candidates
        FROM read_csv_auto({qstr(args.output_dir / "representative_bond_defensibility.csv")}, all_varchar=true)
        """,
    )
    create_representative_rule_comparison(con, args.output_dir)
    top_sensitivity = create_sensitivity_grid(con, args.output_dir)
    create_by_year(con, args.output_dir, top_sensitivity)
    create_density_comparison(con, args.output_dir)
    create_membership_file(con, args.output_dir)
    create_memo(args.output_dir, reconstruction, top_sensitivity, representative_summary)
    lines = [
        "Top sample candidate defensibility audit complete.",
        f"Reconstructed rows/bonds: {to_int(reconstruction.get('n_rows')):,} / {to_int(reconstruction.get('n_unique_cusip_symbol_bonds')):,}",
        f"Top candidate gap: {to_int(reconstruction.get('row_gap_vs_paper')):,} rows / {to_int(reconstruction.get('bond_gap_vs_paper')):,} bonds",
        "Top 5 sensitivity alternatives:",
    ]
    for idx, row in enumerate(top_sensitivity[:5], start=1):
        lines.append(
            f"{idx}. {row['sample_variant']} rows={to_int(row['n_rows']):,} "
            f"bonds={to_int(row['n_unique_cusip_bond_sym_pairs']):,} "
            f"distance={float(row['combined_normalized_distance']):.4f}"
        )
    lines.append("Representative-rule conclusion: most-observed CUSIP6 issuer-month selection matches the anchor closely but uses full-sample information, so it has look-ahead risk.")
    lines.append("Recommendation: prepare a final-sample design memo; no final panel was created.")
    write_text(args.output_dir / "top_candidate_defensibility_terminal_summary.txt", "\n".join(lines) + "\n")
    for line in lines:
        print(line)
    print(f"Output folder: {args.output_dir}")


if __name__ == "__main__":
    main()
