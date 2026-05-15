#!/usr/bin/env python3
"""Apply Dick-Nielsen agency/interdealer duplicate removal after error filters.

This script starts from the approved error-filter Parquet output produced by
scripts/10_clean_trace_error_filters_unified.py. It does not implement the
error filters itself and does not apply the optional/commented filters from
Dick-Nielsen (2014).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb


AUDIT_FILENAMES = [
    "agency_interdealer_stage_counts.csv",
    "agency_interdealer_removed_counts_by_reason.csv",
    "agency_interdealer_code_frequencies_before_after.csv",
    "agency_interdealer_optional_filter_audit.csv",
    "agency_interdealer_removed_sample.csv",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply Dick-Nielsen 2014 agency/interdealer duplicate removal "
            "after approved TRACE error filters."
        )
    )
    parser.add_argument("--input-parquet", type=Path, default=None)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/cleaning_pilot/btds"),
    )
    parser.add_argument("--target-year", type=int, required=True)
    parser.add_argument("--target-month", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def qident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def sql_literal(value: str | Path) -> str:
    text = str(value)
    return "'" + text.replace("'", "''") + "'"


def paths_for_target(
    out_dir: Path, target_year: int, target_month: int | None
) -> tuple[Path, Path, Path]:
    if target_month is None:
        target_dir = out_dir / f"year={target_year}"
        input_name = f"trace_enhanced_btds_{target_year}_clean_error_filters.parquet"
        output_name = (
            f"trace_enhanced_btds_{target_year}"
            "_clean_error_filters_agency_interdealer.parquet"
        )
    else:
        target_dir = out_dir / f"year={target_year}" / f"month={target_month:02d}"
        input_name = (
            f"trace_enhanced_btds_{target_year}_{target_month:02d}"
            "_clean_error_filters.parquet"
        )
        output_name = (
            f"trace_enhanced_btds_{target_year}_{target_month:02d}"
            "_clean_error_filters_agency_interdealer.parquet"
        )
    return target_dir, target_dir / input_name, target_dir / output_name


def fail_if_outputs_exist(target_dir: Path, output_parquet: Path, overwrite: bool) -> None:
    outputs = [output_parquet] + [target_dir / name for name in AUDIT_FILENAMES]
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        joined = "\n  ".join(str(path) for path in existing)
        raise FileExistsError(f"Output exists. Use --overwrite to replace:\n  {joined}")


def scalar(con: duckdb.DuckDBPyConnection, query: str) -> int:
    value = con.execute(query).fetchone()[0]
    return int(value or 0)


def create_input_and_working_tables(
    con: duckdb.DuckDBPyConnection, input_parquet: Path
) -> list[str]:
    con.execute(
        f"""
        CREATE OR REPLACE TABLE input_rows AS
        SELECT
            row_number() OVER () AS duplicate_row_id,
            *
        FROM read_parquet({sql_literal(input_parquet)})
        """
    )
    input_columns = [
        row[0]
        for row in con.execute("DESCRIBE input_rows").fetchall()
        if row[0] != "duplicate_row_id"
    ]
    con.execute(
        """
        CREATE OR REPLACE TABLE working_rows AS
        SELECT
            *,
            CASE
                WHEN upper(trim(rpt_side_cd)) = 'B'
                    THEN nullif(upper(trim(buy_cpcty_cd)), '')
                WHEN upper(trim(rpt_side_cd)) = 'S'
                    THEN nullif(upper(trim(sell_cpcty_cd)), '')
                ELSE NULL
            END AS agency_capacity_for_cleaning,
            CASE
                WHEN upper(trim(cntra_mp_id)) = 'D'
                 AND upper(trim(rpt_side_cd)) = 'S'
                    THEN 'D'
                ELSE rpt_side_cd
            END AS rpt_side_cd_clean,
            CASE
                WHEN upper(trim(rpt_side_cd)) = 'B'
                 AND nullif(upper(trim(buy_cpcty_cd)), '') = 'A'
                 AND upper(trim(cntra_mp_id)) = 'C'
                 AND upper(trim(cmsn_trd)) = 'N'
                    THEN 'agency_customer_no_commission'
                WHEN upper(trim(rpt_side_cd)) = 'S'
                 AND nullif(upper(trim(sell_cpcty_cd)), '') = 'A'
                 AND upper(trim(cntra_mp_id)) = 'C'
                 AND upper(trim(cmsn_trd)) = 'N'
                    THEN 'agency_customer_no_commission'
                WHEN upper(trim(cntra_mp_id)) = 'D'
                 AND upper(trim(rpt_side_cd)) = 'B'
                    THEN 'interdealer_buy_side_duplicate'
                ELSE NULL
            END AS duplicate_removal_reason,
            CASE
                WHEN upper(trim(rpt_side_cd)) IN ('B', 'S')
                 AND (
                     (
                         upper(trim(rpt_side_cd)) = 'B'
                         AND nullif(upper(trim(buy_cpcty_cd)), '') = 'A'
                     )
                     OR (
                         upper(trim(rpt_side_cd)) = 'S'
                         AND nullif(upper(trim(sell_cpcty_cd)), '') = 'A'
                     )
                 )
                 AND upper(trim(cntra_mp_id)) = 'C'
                 AND upper(trim(cmsn_trd)) = 'N'
                    THEN 'agency_removal'
                WHEN upper(trim(cntra_mp_id)) = 'D'
                 AND upper(trim(rpt_side_cd)) = 'B'
                    THEN 'interdealer_buy_side_removal'
                ELSE NULL
            END AS duplicate_stage_removed,
            CASE
                WHEN upper(trim(rpt_side_cd)) IN ('B', 'S')
                 AND (
                     (
                         upper(trim(rpt_side_cd)) = 'B'
                         AND nullif(upper(trim(buy_cpcty_cd)), '') = 'A'
                     )
                     OR (
                         upper(trim(rpt_side_cd)) = 'S'
                         AND nullif(upper(trim(sell_cpcty_cd)), '') = 'A'
                     )
                 )
                 AND upper(trim(cntra_mp_id)) = 'C'
                 AND upper(trim(cmsn_trd)) = 'N'
                    THEN FALSE
                WHEN upper(trim(cntra_mp_id)) = 'D'
                 AND upper(trim(rpt_side_cd)) = 'B'
                    THEN FALSE
                ELSE TRUE
            END AS duplicate_keep
        FROM input_rows
        """
    )
    return input_columns


def count_expr(where_clause: str) -> str:
    return f"""
        count(*) FILTER (WHERE {where_clause}) AS n_rows,
        count(DISTINCT nullif(cusip_id, '')) FILTER (WHERE {where_clause})
            AS n_unique_cusip_id,
        count(DISTINCT nullif(bond_sym_id, '')) FILTER (WHERE {where_clause})
            AS n_unique_bond_sym_id
    """


def create_stage_counts(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TABLE agency_interdealer_stage_counts AS
        WITH counts AS (
            SELECT
                {count_expr("TRUE")},
                {count_expr("duplicate_removal_reason IS DISTINCT FROM 'agency_customer_no_commission'")},
                {count_expr("duplicate_keep")}
            FROM working_rows
        )
        SELECT
            'input_after_error_filters' AS stage_name,
            n_rows AS n_rows_before,
            n_rows AS n_rows_after,
            0::BIGINT AS n_rows_removed,
            n_unique_cusip_id AS n_unique_cusip_id_before,
            n_unique_cusip_id AS n_unique_cusip_id_after,
            n_unique_bond_sym_id AS n_unique_bond_sym_id_before,
            n_unique_bond_sym_id AS n_unique_bond_sym_id_after
        FROM counts
        UNION ALL
        SELECT
            'after_agency_removal',
            n_rows,
            n_rows_1,
            n_rows - n_rows_1,
            n_unique_cusip_id,
            n_unique_cusip_id_1,
            n_unique_bond_sym_id,
            n_unique_bond_sym_id_1
        FROM counts
        UNION ALL
        SELECT
            'after_interdealer_buy_side_removal',
            n_rows_1,
            n_rows_2,
            n_rows_1 - n_rows_2,
            n_unique_cusip_id_1,
            n_unique_cusip_id_2,
            n_unique_bond_sym_id_1,
            n_unique_bond_sym_id_2
        FROM counts
        UNION ALL
        SELECT
            'final_after_agency_interdealer',
            n_rows,
            n_rows_2,
            n_rows - n_rows_2,
            n_unique_cusip_id,
            n_unique_cusip_id_2,
            n_unique_bond_sym_id,
            n_unique_bond_sym_id_2
        FROM counts
        """
    )


def create_removed_counts(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE OR REPLACE TABLE agency_interdealer_removed_counts_by_reason AS
        SELECT
            duplicate_removal_reason AS removal_reason,
            count(*) AS n_removed,
            count(DISTINCT nullif(cusip_id, '')) AS n_unique_cusip_id,
            count(DISTINCT nullif(bond_sym_id, '')) AS n_unique_bond_sym_id
        FROM working_rows
        WHERE NOT duplicate_keep
        GROUP BY duplicate_removal_reason
        ORDER BY duplicate_removal_reason
        """
    )


def create_code_frequencies(con: duckdb.DuckDBPyConnection) -> None:
    variables = [
        "rpt_side_cd",
        "rpt_side_cd_clean",
        "cntra_mp_id",
        "buy_cpcty_cd",
        "sell_cpcty_cd",
        "cmsn_trd",
        "agency_capacity_for_cleaning",
    ]
    selects = []
    for sample_name, where_clause in [
        ("before", "TRUE"),
        ("after", "duplicate_keep"),
    ]:
        for variable in variables:
            selects.append(
                f"""
                SELECT
                    {sql_literal(sample_name)} AS sample,
                    {sql_literal(variable)} AS variable,
                    coalesce(nullif(cast({qident(variable)} AS VARCHAR), ''),
                             '<blank_or_null>') AS value,
                    count(*) AS n
                FROM working_rows
                WHERE {where_clause}
                GROUP BY value
                """
            )
    con.execute(
        """
        CREATE OR REPLACE TABLE agency_interdealer_code_frequencies_before_after AS
        """
        + "\nUNION ALL\n".join(selects)
        + "\nORDER BY sample, variable, n DESC, value"
    )


def create_optional_filter_audit(con: duckdb.DuckDBPyConnection) -> None:
    filters = [
        (
            "when_issued",
            "Commented SAS line keeps WIS_FL='N'; affected rows are not N.",
            "coalesce(upper(trim(wis_fl)), '') <> 'N'",
        ),
        (
            "non_secondary_market",
            "Commented SAS: TRDG_MKT_CD in ('S2','P1','P2') then delete.",
            "upper(trim(trdg_mkt_cd)) IN ('S2', 'P1', 'P2')",
        ),
        (
            "special_trade",
            "Commented SAS: SPCL_TRD_FL='Y' then delete.",
            "upper(trim(spcl_trd_fl)) = 'Y'",
        ),
        (
            "equity_linked_note",
            "Commented SAS/comment refers to SCRTY_TYPE_CD='C'.",
            "upper(trim(scrty_type_cd)) = 'C'",
        ),
        (
            "settlement_days",
            "Commented SAS keeps DAYS_TO_STTL_CT<6; affected rows are >=6.",
            "try_cast(nullif(trim(days_to_sttl_ct), '') AS INTEGER) >= 6",
        ),
        (
            "cash_sale",
            "Commented SAS: sale_cndtn_cd='C' then delete.",
            "upper(trim(sale_cndtn_cd)) = 'C'",
        ),
        (
            "commissioned_trade",
            "Commented SAS keeps CMSN_TRD='N'; affected rows are not N.",
            "coalesce(upper(trim(cmsn_trd)), '') <> 'N'",
        ),
        (
            "automatic_give_up",
            "Commented SAS: AGU_QSR_ID in ('A','Q') then delete.",
            "upper(trim(agu_qsr_id)) IN ('A', 'Q')",
        ),
    ]
    selects = []
    for name, description, condition in filters:
        selects.append(
            f"""
            SELECT
                {sql_literal(name)} AS optional_filter,
                {sql_literal(description)} AS audit_definition,
                {sql_literal(condition)} AS audit_condition,
                count(*) FILTER (WHERE {condition}) AS n_input_rows_affected,
                count(DISTINCT nullif(cusip_id, '')) FILTER (WHERE {condition})
                    AS n_input_unique_cusip_id_affected,
                count(DISTINCT nullif(bond_sym_id, '')) FILTER (WHERE {condition})
                    AS n_input_unique_bond_sym_id_affected,
                count(*) FILTER (WHERE duplicate_keep AND {condition})
                    AS n_final_rows_affected,
                count(DISTINCT nullif(cusip_id, '')) FILTER (
                    WHERE duplicate_keep AND {condition}
                ) AS n_final_unique_cusip_id_affected,
                count(DISTINCT nullif(bond_sym_id, '')) FILTER (
                    WHERE duplicate_keep AND {condition}
                ) AS n_final_unique_bond_sym_id_affected
            FROM working_rows
            """
        )
    con.execute(
        """
        CREATE OR REPLACE TABLE agency_interdealer_optional_filter_audit AS
        """
        + "\nUNION ALL\n".join(selects)
        + "\nORDER BY optional_filter"
    )


def create_removed_sample(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE OR REPLACE TABLE agency_interdealer_removed_sample AS
        SELECT
            duplicate_removal_reason AS removal_reason,
            duplicate_row_id,
            cusip_id,
            bond_sym_id,
            trd_exctn_dt,
            trd_exctn_tm,
            trd_rpt_dt,
            trd_rpt_tm,
            rptd_pr,
            entrd_vol_qt,
            rpt_side_cd,
            rpt_side_cd_clean,
            cntra_mp_id,
            buy_cpcty_cd,
            sell_cpcty_cd,
            cmsn_trd,
            agency_capacity_for_cleaning,
            duplicate_stage_removed,
            duplicate_keep
        FROM (
            SELECT
                *,
                row_number() OVER (
                    PARTITION BY duplicate_removal_reason
                    ORDER BY trd_exctn_dt, trd_exctn_tm, duplicate_row_id
                ) AS sample_rank
            FROM working_rows
            WHERE NOT duplicate_keep
        )
        WHERE sample_rank <= 100
        ORDER BY removal_reason, sample_rank
        """
    )


def write_final_parquet(
    con: duckdb.DuckDBPyConnection,
    input_columns: list[str],
    output_parquet: Path,
) -> None:
    select_columns = [qident(column) for column in input_columns] + [
        "agency_capacity_for_cleaning",
        "rpt_side_cd_clean",
        "duplicate_stage_removed",
        "duplicate_removal_reason",
        "duplicate_keep",
    ]
    con.execute(
        f"""
        COPY (
            SELECT {", ".join(select_columns)}
            FROM working_rows
            WHERE duplicate_keep
        )
        TO {sql_literal(output_parquet)}
        (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )


def copy_csv(con: duckdb.DuckDBPyConnection, table_name: str, path: Path) -> None:
    con.execute(
        f"""
        COPY (SELECT * FROM {qident(table_name)})
        TO {sql_literal(path)}
        (HEADER, DELIMITER ',')
        """
    )


def write_audit_csvs(con: duckdb.DuckDBPyConnection, target_dir: Path) -> None:
    tables = [
        "agency_interdealer_stage_counts",
        "agency_interdealer_removed_counts_by_reason",
        "agency_interdealer_code_frequencies_before_after",
        "agency_interdealer_optional_filter_audit",
        "agency_interdealer_removed_sample",
    ]
    for table_name in tables:
        copy_csv(con, table_name, target_dir / f"{table_name}.csv")


def run(args: argparse.Namespace) -> dict[str, int | str]:
    target_dir, default_input, output_parquet = paths_for_target(
        args.out_dir, args.target_year, args.target_month
    )
    input_parquet = args.input_parquet or default_input
    if not input_parquet.exists():
        raise FileNotFoundError(f"Input Parquet not found: {input_parquet}")
    fail_if_outputs_exist(target_dir, output_parquet, args.overwrite)
    target_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    try:
        input_columns = create_input_and_working_tables(con, input_parquet)
        create_stage_counts(con)
        create_removed_counts(con)
        create_code_frequencies(con)
        create_optional_filter_audit(con)
        create_removed_sample(con)
        write_final_parquet(con, input_columns, output_parquet)
        write_audit_csvs(con, target_dir)

        summary = {
            "input_rows": scalar(con, "SELECT count(*) FROM input_rows"),
            "final_rows": scalar(con, "SELECT count(*) FROM working_rows WHERE duplicate_keep"),
            "agency_removed": scalar(
                con,
                """
                SELECT count(*)
                FROM working_rows
                WHERE duplicate_removal_reason = 'agency_customer_no_commission'
                """,
            ),
            "interdealer_removed": scalar(
                con,
                """
                SELECT count(*)
                FROM working_rows
                WHERE duplicate_removal_reason = 'interdealer_buy_side_duplicate'
                """,
            ),
            "output_path": str(output_parquet),
            "output_file_size": output_parquet.stat().st_size
            if output_parquet.exists()
            else 0,
        }
        return summary
    finally:
        con.close()


def main() -> int:
    args = parse_args()
    try:
        summary = run(args)
    except Exception as exc:
        print(f"agency/interdealer stage failed: {exc}", file=sys.stderr)
        return 1

    print(f"input rows: {summary['input_rows']}")
    print(f"agency removals: {summary['agency_removed']}")
    print(f"interdealer buy-side removals: {summary['interdealer_removed']}")
    print(f"final rows: {summary['final_rows']}")
    print(f"output file size: {summary['output_file_size']}")
    print(f"output path: {summary['output_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
