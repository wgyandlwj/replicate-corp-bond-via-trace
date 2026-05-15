#!/usr/bin/env python3
"""Memory-safe pre-2012 C/W stage for TRACE.

Implements only:
1. blank/null CUSIP removal
2. Dick-Nielsen 2014 pre-2012 same-day C cancellation handling
3. Dick-Nielsen 2014 pre-2012 W correction handling

No pre-2012 reversals, post-2012 changes, agency/interdealer cleaning,
regular-way filters, returns, or master-data merging are implemented here.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from datetime import date
from pathlib import Path

import duckdb


SPLIT_DATE = date(2012, 2, 6)
BTDS_PARQUET_RE = re.compile(r"^trace_enhanced_btds_(\d{4})_raw\.parquet$")

RAW_COLUMNS = [
    "cusip_id",
    "bond_sym_id",
    "company_symbol",
    "trd_exctn_dt",
    "trd_exctn_tm",
    "trd_rpt_dt",
    "trd_rpt_tm",
    "msg_seq_nb",
    "trc_st",
    "scrty_type_cd",
    "wis_fl",
    "cmsn_trd",
    "entrd_vol_qt",
    "rptd_pr",
    "yld_sign_cd",
    "yld_pt",
    "asof_cd",
    "days_to_sttl_ct",
    "sale_cndtn_cd",
    "sale_cndtn2_cd",
    "rpt_side_cd",
    "buy_cmsn_rt",
    "buy_cpcty_cd",
    "sell_cmsn_rt",
    "sell_cpcty_cd",
    "cntra_mp_id",
    "agu_qsr_id",
    "spcl_trd_fl",
    "trdg_mkt_cd",
    "dissem_fl",
    "orig_msg_seq_nb",
    "bloomberg_identifier",
    "sub_prdct",
    "stlmnt_dt",
    "trd_mod_3",
    "trd_mod_4",
    "rptg_party_type",
    "lckd_in_ind",
    "ats_indicator",
    "pr_trd_dt",
    "first_trade_ctrl_date",
    "first_trade_ctrl_num",
]

WORK_COLUMNS = [
    "row_id",
    "cusip_id",
    "bond_sym_id",
    "trd_exctn_dt",
    "trd_exctn_tm",
    "trd_rpt_dt",
    "trd_rpt_tm",
    "stlmnt_dt",
    "rptd_pr",
    "entrd_vol_qt",
    "yld_pt",
    "msg_seq_nb",
    "orig_msg_seq_nb",
    "trc_st",
    "asof_cd",
    "rpt_side_cd",
    "cntra_mp_id",
    "buy_cpcty_cd",
    "sell_cpcty_cd",
    "cmsn_trd",
    "wis_fl",
    "spcl_trd_fl",
    "sale_cndtn_cd",
    "sale_cndtn2_cd",
    "days_to_sttl_ct",
    "scrty_type_cd",
    "trdg_mkt_cd",
    "agu_qsr_id",
    "source_year",
    "source_file",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run only the pre-2012 C/W TRACE cleaning stage."
    )
    parser.add_argument(
        "--btds-parquet-dir",
        type=Path,
        default=Path("data/parquet_raw/btds"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/cleaning_pilot/btds"),
    )
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    parser.add_argument(
        "--work-db",
        type=Path,
        default=Path("data/cleaning_pilot/btds/pre2012_cw_work.duckdb"),
    )
    parser.add_argument(
        "--temp-dir",
        type=Path,
        default=Path("/tmp/trace_pre2012_cw_duckdb"),
    )
    parser.add_argument("--memory-limit", default="8GB")
    parser.add_argument("--target-year", type=int, required=True)
    parser.add_argument("--target-month", type=int, default=None)
    parser.add_argument("--buffer-months", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def setup_logging(log_dir: Path, target_year: int, target_month: int | None) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("trace_pre2012_cw")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    suffix = f"{target_year}_{target_month:02d}" if target_month else str(target_year)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(
        log_dir / f"08_clean_trace_stage_pre2012_cw_{suffix}.log",
        mode="w",
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def add_months(value: date, months: int) -> date:
    month_index = value.month - 1 + months
    year = value.year + month_index // 12
    month = month_index % 12 + 1
    return date(year, month, 1)


def output_and_load_windows(
    target_year: int, target_month: int | None, buffer_months: int
) -> tuple[date, date, date, date]:
    if target_month is not None:
        if target_month < 1 or target_month > 12:
            raise ValueError("--target-month must be between 1 and 12")
        output_start = date(target_year, target_month, 1)
        output_end = add_months(output_start, 1)
    else:
        output_start = date(target_year, 1, 1)
        output_end = date(target_year + 1, 1, 1)
    load_start = add_months(output_start, -buffer_months)
    load_end = add_months(output_end, buffer_months)
    return output_start, output_end, load_start, load_end


def parse_year_from_path(path: Path) -> int:
    match = BTDS_PARQUET_RE.match(path.name)
    if match is None:
        raise ValueError(f"Unexpected BTDS Parquet filename: {path}")
    return int(match.group(1))


def discover_source_files(parquet_dir: Path, load_start: date, load_end: date) -> list[Path]:
    needed_years = set(range(load_start.year, load_end.year + 1))
    paths = []
    for path in parquet_dir.glob("year=*/trace_enhanced_btds_*_raw.parquet"):
        source_year = parse_year_from_path(path)
        if source_year in needed_years:
            paths.append(path)
    paths.sort(key=parse_year_from_path)
    if not paths:
        raise FileNotFoundError(f"No source BTDS Parquet files found in {parquet_dir}")
    return paths


def sql_literal(value: str | Path) -> str:
    text = str(value)
    return "'" + text.replace("'", "''") + "'"


def parquet_list_literal(paths: list[Path]) -> str:
    return "[" + ", ".join(sql_literal(path) for path in paths) + "]"


def qident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def output_paths(out_dir: Path, target_year: int, target_month: int | None) -> tuple[Path, Path]:
    if target_month is None:
        out_path = out_dir / f"year={target_year}"
        filename = f"trace_enhanced_btds_{target_year}_clean_pre2012_cw.parquet"
    else:
        out_path = out_dir / f"year={target_year}" / f"month={target_month:02d}"
        filename = (
            f"trace_enhanced_btds_{target_year}_{target_month:02d}"
            "_clean_pre2012_cw.parquet"
        )
    return out_path, out_path / filename


def fail_if_outputs_exist(out_path: Path, parquet_path: Path, overwrite: bool) -> None:
    outputs = [
        parquet_path,
        out_path / "pre2012_cw_stage_counts.csv",
        out_path / "pre2012_cw_removed_counts_by_reason.csv",
        out_path / "pre2012_c_match_quality.csv",
        out_path / "pre2012_w_match_quality.csv",
        out_path / "pre2012_w_chain_diagnostics.csv",
        out_path / "pre2012_cw_unmatched_reports_sample.csv",
    ]
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        joined = "\n  ".join(str(path) for path in existing)
        raise FileExistsError(f"Output exists. Use --overwrite to replace:\n  {joined}")


def connect_duckdb(args: argparse.Namespace) -> duckdb.DuckDBPyConnection:
    args.work_db.parent.mkdir(parents=True, exist_ok=True)
    args.temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(args.work_db))
    con.execute(f"SET memory_limit={sql_literal(args.memory_limit)}")
    con.execute(f"SET temp_directory={sql_literal(args.temp_dir)}")
    con.execute("SET preserve_insertion_order=false")
    return con


def scalar(con: duckdb.DuckDBPyConnection, query: str) -> int:
    value = con.execute(query).fetchone()[0]
    return int(value or 0)


def create_raw_window(
    con: duckdb.DuckDBPyConnection,
    paths: list[Path],
    load_start: date,
    load_end: date,
) -> None:
    raw_cols = ",\n        ".join(f"p.{qident(column)}" for column in RAW_COLUMNS)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE raw_window AS
        SELECT
            row_number() OVER () AS row_id,
            regexp_extract(filename, 'year=(\\d{{4}})', 1) AS source_year,
            filename AS source_file,
            {raw_cols}
        FROM read_parquet({parquet_list_literal(paths)}, filename=true) AS p
        WHERE p.trd_exctn_dt >= {sql_literal(load_start.isoformat())}
          AND p.trd_exctn_dt < {sql_literal(load_end.isoformat())}
        """
    )


def create_work_window(con: duckdb.DuckDBPyConnection) -> None:
    select_cols = ",\n            ".join(qident(column) for column in WORK_COLUMNS)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE work_window AS
        SELECT
            {select_cols},
            try_cast(trd_exctn_dt AS DATE) AS exec_date,
            try_cast(trd_rpt_dt AS DATE) AS report_date,
            try_cast(stlmnt_dt AS DATE) AS settlement_date
        FROM raw_window
        """
    )


def create_blank_cusip_stage(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE OR REPLACE TABLE removed_blank_cusip AS
        SELECT
            row_id,
            'blank_or_null_cusip_id' AS removal_reason,
            10 AS reason_priority
        FROM work_window
        WHERE cusip_id IS NULL OR cusip_id = ''
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE removed_ids_after_blank AS
        SELECT row_id, removal_reason
        FROM removed_blank_cusip
        """
    )


def deduplicate_removed_ids(
    con: duckdb.DuckDBPyConnection, output_table: str, union_query: str
) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TABLE {qident(output_table)} AS
        SELECT row_id, removal_reason
        FROM (
            SELECT
                row_id,
                removal_reason,
                row_number() OVER (
                    PARTITION BY row_id
                    ORDER BY reason_priority, removal_reason
                ) AS rn
            FROM ({union_query})
        )
        WHERE rn = 1
        """
    )


def create_pre2012_c_stage(con: duckdb.DuckDBPyConnection) -> None:
    split = sql_literal(SPLIT_DATE.isoformat())
    con.execute(
        f"""
        CREATE OR REPLACE TABLE pre2012_c_reports AS
        SELECT
            row_id AS c_row_id,
            trd_rpt_dt,
            orig_msg_seq_nb
        FROM work_window
        WHERE report_date < DATE {split}
          AND trc_st = 'C'
          AND row_id NOT IN (SELECT row_id FROM removed_ids_after_blank)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE removed_pre2012_c_reports AS
        SELECT
            c_row_id AS row_id,
            'pre2012_c_report' AS removal_reason,
            20 AS reason_priority
        FROM pre2012_c_reports
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE pre2012_c_match_pairs AS
        SELECT
            c.c_row_id,
            w.row_id AS original_row_id
        FROM pre2012_c_reports c
        JOIN work_window w
          ON w.trd_rpt_dt = c.trd_rpt_dt
         AND w.msg_seq_nb = c.orig_msg_seq_nb
        WHERE w.report_date < DATE {split}
          AND (w.trc_st IS NULL OR w.trc_st <> 'C')
          AND w.row_id NOT IN (SELECT row_id FROM removed_ids_after_blank)
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE removed_pre2012_w_reports_cancelled_by_c AS
        SELECT DISTINCT
            p.original_row_id AS row_id,
            'pre2012_w_report_removed_if_later_corrected_or_cancelled'
                AS removal_reason,
            30 AS reason_priority
        FROM pre2012_c_match_pairs p
        JOIN work_window w
          ON w.row_id = p.original_row_id
        WHERE w.trc_st = 'W'
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE removed_pre2012_c_matched_originals AS
        SELECT DISTINCT
            p.original_row_id AS row_id,
            'pre2012_c_matched_original' AS removal_reason,
            40 AS reason_priority
        FROM pre2012_c_match_pairs p
        JOIN work_window w
          ON w.row_id = p.original_row_id
        WHERE w.trc_st IS NULL OR w.trc_st <> 'W'
        """
    )
    deduplicate_removed_ids(
        con,
        "removed_ids_after_c",
        """
        SELECT row_id, removal_reason, 10 AS reason_priority FROM removed_blank_cusip
        UNION ALL
        SELECT row_id, removal_reason, reason_priority FROM removed_pre2012_c_reports
        UNION ALL
        SELECT row_id, removal_reason, reason_priority
        FROM removed_pre2012_w_reports_cancelled_by_c
        UNION ALL
        SELECT row_id, removal_reason, reason_priority
        FROM removed_pre2012_c_matched_originals
        """,
    )


def create_pre2012_w_stage(con: duckdb.DuckDBPyConnection) -> None:
    split = sql_literal(SPLIT_DATE.isoformat())
    con.execute(
        f"""
        CREATE OR REPLACE TABLE pre2012_w_reports AS
        SELECT
            row_id AS w_row_id,
            trd_rpt_dt,
            orig_msg_seq_nb
        FROM work_window
        WHERE report_date < DATE {split}
          AND trc_st = 'W'
          AND row_id NOT IN (SELECT row_id FROM removed_ids_after_blank)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE pre2012_w_match_pairs AS
        SELECT
            wrep.w_row_id,
            w.row_id AS original_row_id
        FROM pre2012_w_reports wrep
        JOIN work_window w
          ON w.trd_rpt_dt = wrep.trd_rpt_dt
         AND w.msg_seq_nb = wrep.orig_msg_seq_nb
        WHERE w.report_date < DATE {split}
          AND (w.trc_st IS NULL OR w.trc_st <> 'C')
          AND w.row_id NOT IN (SELECT row_id FROM removed_ids_after_blank)
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE removed_pre2012_w_reports_corrected_by_w AS
        SELECT DISTINCT
            p.original_row_id AS row_id,
            'pre2012_w_report_removed_if_later_corrected_or_cancelled'
                AS removal_reason,
            30 AS reason_priority
        FROM pre2012_w_match_pairs p
        JOIN work_window w
          ON w.row_id = p.original_row_id
        WHERE w.trc_st = 'W'
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE removed_pre2012_w_matched_originals AS
        SELECT DISTINCT
            p.original_row_id AS row_id,
            'pre2012_w_matched_original' AS removal_reason,
            50 AS reason_priority
        FROM pre2012_w_match_pairs p
        JOIN work_window w
          ON w.row_id = p.original_row_id
        WHERE w.trc_st IS NULL OR w.trc_st <> 'W'
        """
    )
    deduplicate_removed_ids(
        con,
        "removed_ids",
        """
        SELECT r.row_id, r.removal_reason, 10 AS reason_priority
        FROM removed_ids_after_c r
        WHERE r.removal_reason = 'blank_or_null_cusip_id'
        UNION ALL
        SELECT r.row_id, r.removal_reason, 20 AS reason_priority
        FROM removed_ids_after_c r
        WHERE r.removal_reason = 'pre2012_c_report'
        UNION ALL
        SELECT r.row_id, r.removal_reason, 30 AS reason_priority
        FROM removed_ids_after_c r
        WHERE r.removal_reason = 'pre2012_w_report_removed_if_later_corrected_or_cancelled'
        UNION ALL
        SELECT r.row_id, r.removal_reason, 40 AS reason_priority
        FROM removed_ids_after_c r
        WHERE r.removal_reason = 'pre2012_c_matched_original'
        UNION ALL
        SELECT row_id, removal_reason, reason_priority
        FROM removed_pre2012_w_reports_corrected_by_w
        UNION ALL
        SELECT row_id, removal_reason, reason_priority
        FROM removed_pre2012_w_matched_originals
        """,
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE keep_ids AS
        SELECT row_id
        FROM work_window
        EXCEPT
        SELECT row_id
        FROM removed_ids
        """
    )


def create_one_stage_count(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    stage_name: str,
    before_table: str,
    after_removed_table: str,
    load_start: date,
    load_end: date,
    output_start: date,
    output_end: date,
) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TABLE {qident(table_name)} AS
        WITH before_rows AS (
            SELECT w.*
            FROM work_window w
            WHERE w.row_id NOT IN (SELECT row_id FROM {qident(before_table)})
        ),
        after_rows AS (
            SELECT w.*
            FROM work_window w
            WHERE w.row_id NOT IN (SELECT row_id FROM {qident(after_removed_table)})
        ),
        before_counts AS (
            SELECT
                count(*) AS n_rows_before,
                count(DISTINCT nullif(cusip_id, '')) AS n_unique_cusip_id_before,
                count(DISTINCT nullif(bond_sym_id, '')) AS n_unique_bond_sym_id_before
            FROM before_rows
        ),
        after_counts AS (
            SELECT
                count(*) AS n_rows_after,
                count(DISTINCT nullif(cusip_id, '')) AS n_unique_cusip_id_after,
                count(DISTINCT nullif(bond_sym_id, '')) AS n_unique_bond_sym_id_after
            FROM after_rows
        ),
        target_before_counts AS (
            SELECT count(*) AS target_window_rows_before_cleaning
            FROM before_rows
            WHERE trd_exctn_dt >= {sql_literal(output_start.isoformat())}
              AND trd_exctn_dt < {sql_literal(output_end.isoformat())}
        ),
        target_after_counts AS (
            SELECT count(*) AS target_window_rows_after_cleaning
            FROM after_rows
            WHERE trd_exctn_dt >= {sql_literal(output_start.isoformat())}
              AND trd_exctn_dt < {sql_literal(output_end.isoformat())}
        )
        SELECT
            {sql_literal(stage_name)} AS stage_name,
            {sql_literal(load_start.isoformat())} AS buffer_start_date,
            {sql_literal(load_end.isoformat())} AS buffer_end_date,
            {sql_literal(output_start.isoformat())} AS target_start_date,
            {sql_literal(output_end.isoformat())} AS target_end_date,
            n_rows_before AS loaded_buffer_rows,
            target_window_rows_before_cleaning,
            n_rows_before - n_rows_after AS rows_removed_in_loaded_buffer,
            target_window_rows_before_cleaning - target_window_rows_after_cleaning
                AS rows_removed_in_target_window,
            target_window_rows_after_cleaning,
            n_rows_before,
            n_rows_after,
            n_rows_before - n_rows_after AS n_rows_removed,
            n_unique_cusip_id_before,
            n_unique_cusip_id_after,
            n_unique_bond_sym_id_before,
            n_unique_bond_sym_id_after
        FROM before_counts, after_counts, target_before_counts, target_after_counts
        """
    )


def create_stage_counts(
    con: duckdb.DuckDBPyConnection,
    load_start: date,
    load_end: date,
    output_start: date,
    output_end: date,
) -> None:
    con.execute("CREATE OR REPLACE TABLE no_removed_ids(row_id BIGINT, removal_reason VARCHAR)")
    create_one_stage_count(
        con,
        "stage_count_blank",
        "remove_blank_cusip_id",
        "no_removed_ids",
        "removed_ids_after_blank",
        load_start,
        load_end,
        output_start,
        output_end,
    )
    create_one_stage_count(
        con,
        "stage_count_c",
        "pre2012_c_cancellation",
        "removed_ids_after_blank",
        "removed_ids_after_c",
        load_start,
        load_end,
        output_start,
        output_end,
    )
    create_one_stage_count(
        con,
        "stage_count_w",
        "pre2012_w_correction_loop",
        "removed_ids_after_c",
        "removed_ids",
        load_start,
        load_end,
        output_start,
        output_end,
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_cw_stage_counts AS
        SELECT * FROM stage_count_blank
        UNION ALL
        SELECT * FROM stage_count_c
        UNION ALL
        SELECT * FROM stage_count_w
        """
    )


def create_removed_counts(
    con: duckdb.DuckDBPyConnection, output_start: date, output_end: date
) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TABLE pre2012_cw_removed_counts_by_reason AS
        SELECT
            r.removal_reason,
            count(*) AS rows_removed_in_loaded_buffer,
            count(*) FILTER (
                WHERE w.trd_exctn_dt >= {sql_literal(output_start.isoformat())}
                  AND w.trd_exctn_dt < {sql_literal(output_end.isoformat())}
            ) AS rows_removed_in_target_window,
            count(DISTINCT nullif(w.cusip_id, '')) FILTER (
                WHERE w.trd_exctn_dt >= {sql_literal(output_start.isoformat())}
                  AND w.trd_exctn_dt < {sql_literal(output_end.isoformat())}
            ) AS unique_cusip_id_removed_in_target_window,
            count(DISTINCT nullif(w.bond_sym_id, '')) FILTER (
                WHERE w.trd_exctn_dt >= {sql_literal(output_start.isoformat())}
                  AND w.trd_exctn_dt < {sql_literal(output_end.isoformat())}
            ) AS unique_bond_sym_id_removed_in_target_window
        FROM removed_ids r
        JOIN work_window w USING (row_id)
        GROUP BY r.removal_reason
        ORDER BY r.removal_reason
        """
    )


def create_match_quality_for_stage(
    con: duckdb.DuckDBPyConnection,
    output_start: date,
    output_end: date,
    prefix: str,
    report_table: str,
    match_pair_table: str,
    report_id_column: str,
    output_table: str,
) -> None:
    target_start = sql_literal(output_start.isoformat())
    target_end = sql_literal(output_end.isoformat())
    x_target_filter = f"x.trd_exctn_dt >= {target_start} AND x.trd_exctn_dt < {target_end}"
    con.execute(
        f"""
        CREATE OR REPLACE TABLE {qident(prefix + '_report_match_counts')} AS
        SELECT
            x.row_id AS report_row_id,
            x.trd_exctn_dt,
            count(p.original_row_id) AS n_matched_original_rows
        FROM work_window x
        LEFT JOIN {qident(match_pair_table)} p
          ON x.row_id = p.{qident(report_id_column)}
        WHERE x.row_id IN (SELECT {qident(report_id_column)} FROM {qident(report_table)})
        GROUP BY x.row_id, x.trd_exctn_dt
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE {qident(prefix + '_original_match_counts')} AS
        SELECT
            original_row_id,
            count(*) AS n_reports_matching_original
        FROM {qident(match_pair_table)}
        GROUP BY original_row_id
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE {qident(output_table)} AS
        WITH samples(sample_name) AS (
            VALUES ('loaded_buffer'), ('target_window')
        ),
        report_counts AS (
            SELECT
                sample_name,
                count(x.report_row_id) AS n_report_rows,
                count(*) FILTER (WHERE n_matched_original_rows > 0)
                    AS n_report_rows_with_matched_original,
                count(*) FILTER (WHERE n_matched_original_rows = 0)
                    AS n_report_rows_without_matched_original,
                count(*) FILTER (WHERE n_matched_original_rows > 1)
                    AS n_report_row_ids_matched_more_than_once
            FROM samples s
            LEFT JOIN {qident(prefix + '_report_match_counts')} x
              ON s.sample_name = 'loaded_buffer'
              OR (s.sample_name = 'target_window' AND {x_target_filter})
            GROUP BY sample_name
        ),
        pair_counts AS (
            SELECT
                sample_name,
                count(p.original_row_id) AS n_matched_original_rows,
                count(DISTINCT p.original_row_id) AS n_distinct_matched_original_row_ids
            FROM samples s
            LEFT JOIN {qident(match_pair_table)} p
              ON TRUE
            LEFT JOIN work_window x
              ON x.row_id = p.{qident(report_id_column)}
            WHERE s.sample_name = 'loaded_buffer'
               OR (s.sample_name = 'target_window' AND {x_target_filter})
            GROUP BY sample_name
        ),
        multi_original_counts AS (
            SELECT
                sample_name,
                count(m.original_row_id) AS n_original_row_ids_matched_more_than_once
            FROM samples s
            LEFT JOIN (
                SELECT
                    p.original_row_id,
                    count(*) AS n_matches,
                    bool_or({x_target_filter}) AS in_target_window
                FROM {qident(match_pair_table)} p
                JOIN work_window x
                  ON x.row_id = p.{qident(report_id_column)}
                GROUP BY p.original_row_id
            ) m
              ON m.n_matches > 1
             AND (s.sample_name = 'loaded_buffer'
                  OR (s.sample_name = 'target_window' AND m.in_target_window))
            GROUP BY sample_name
        )
        SELECT
            r.sample_name,
            coalesce(r.n_report_rows, 0) AS n_{prefix}_report_rows,
            coalesce(r.n_report_rows_with_matched_original, 0)
                AS n_{prefix}_report_rows_with_matched_original,
            coalesce(r.n_report_rows_without_matched_original, 0)
                AS n_{prefix}_report_rows_without_matched_original,
            coalesce(p.n_matched_original_rows, 0) AS n_matched_original_rows,
            coalesce(p.n_distinct_matched_original_row_ids, 0)
                AS n_distinct_matched_original_row_ids,
            coalesce(m.n_original_row_ids_matched_more_than_once, 0)
                AS n_original_row_ids_matched_more_than_once,
            coalesce(r.n_report_row_ids_matched_more_than_once, 0)
                AS n_{prefix}_report_row_ids_matched_more_than_once
        FROM report_counts r
        JOIN pair_counts p USING (sample_name)
        JOIN multi_original_counts m USING (sample_name)
        ORDER BY sample_name
        """
    )


def create_w_chain_diagnostics(
    con: duckdb.DuckDBPyConnection, output_start: date, output_end: date
) -> None:
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_w_reports_dated AS
        SELECT
            reports.w_row_id,
            w.trd_exctn_dt
        FROM pre2012_w_reports reports
        JOIN work_window w
          ON w.row_id = reports.w_row_id
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_w_to_w_edges AS
        SELECT
            p.w_row_id AS child_w_row_id,
            p.original_row_id AS parent_w_row_id
        FROM pre2012_w_match_pairs p
        JOIN work_window original
          ON original.row_id = p.original_row_id
        WHERE original.trc_st = 'W'
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_w_chain_lengths AS
        WITH RECURSIVE chain(root_w_row_id, current_w_row_id, depth) AS (
            SELECT w_row_id, w_row_id, 1
            FROM pre2012_w_reports
            UNION ALL
            SELECT
                chain.root_w_row_id,
                edges.parent_w_row_id,
                chain.depth + 1
            FROM chain
            JOIN pre2012_w_to_w_edges edges
              ON edges.child_w_row_id = chain.current_w_row_id
            WHERE chain.depth < 25
        )
        SELECT
            root_w_row_id,
            max(depth) AS w_correction_chain_length
        FROM chain
        GROUP BY root_w_row_id
        """
    )
    target_start = sql_literal(output_start.isoformat())
    target_end = sql_literal(output_end.isoformat())
    con.execute(
        f"""
        CREATE OR REPLACE TABLE pre2012_w_chain_diagnostics AS
        WITH samples(sample_name) AS (
            VALUES ('loaded_buffer'), ('target_window')
        ),
        w_report_counts AS (
            SELECT
                s.sample_name,
                count(w.w_row_id) AS number_of_w_reports,
                count(DISTINCT p.w_row_id) FILTER (
                    WHERE original.trc_st = 'T'
                ) AS number_of_w_reports_correcting_t,
                count(DISTINCT p.w_row_id) FILTER (
                    WHERE original.trc_st = 'W'
                ) AS number_of_w_reports_correcting_w,
                coalesce(max(lengths.w_correction_chain_length), 0)
                    AS maximum_w_correction_chain_length
            FROM samples s
            LEFT JOIN pre2012_w_reports_dated w
              ON s.sample_name = 'loaded_buffer'
              OR (
                  s.sample_name = 'target_window'
                  AND w.trd_exctn_dt >= {target_start}
                  AND w.trd_exctn_dt < {target_end}
              )
            LEFT JOIN pre2012_w_match_pairs p
              ON p.w_row_id = w.w_row_id
            LEFT JOIN work_window original
              ON original.row_id = p.original_row_id
            LEFT JOIN pre2012_w_chain_lengths lengths
              ON lengths.root_w_row_id = w.w_row_id
            GROUP BY s.sample_name
        ),
        later_corrected AS (
            SELECT
                s.sample_name,
                count(DISTINCT target_w.row_id)
                    AS number_of_w_reports_later_corrected_by_another_w
            FROM samples s
            LEFT JOIN work_window target_w
              ON target_w.trc_st = 'W'
             AND (
                  s.sample_name = 'loaded_buffer'
                  OR (
                      s.sample_name = 'target_window'
                      AND target_w.trd_exctn_dt >= {target_start}
                      AND target_w.trd_exctn_dt < {target_end}
                  )
             )
            LEFT JOIN pre2012_w_match_pairs p
              ON p.original_row_id = target_w.row_id
            WHERE p.original_row_id IS NOT NULL
            GROUP BY s.sample_name
        ),
        later_canceled AS (
            SELECT
                s.sample_name,
                count(DISTINCT target_w.row_id)
                    AS number_of_w_reports_later_canceled_by_c
            FROM samples s
            LEFT JOIN work_window target_w
              ON target_w.trc_st = 'W'
             AND (
                  s.sample_name = 'loaded_buffer'
                  OR (
                      s.sample_name = 'target_window'
                      AND target_w.trd_exctn_dt >= {target_start}
                      AND target_w.trd_exctn_dt < {target_end}
                  )
             )
            LEFT JOIN pre2012_c_match_pairs p
              ON p.original_row_id = target_w.row_id
            WHERE p.original_row_id IS NOT NULL
            GROUP BY s.sample_name
        )
        SELECT
            counts.sample_name,
            coalesce(counts.number_of_w_reports, 0) AS number_of_w_reports,
            coalesce(counts.number_of_w_reports_correcting_t, 0)
                AS number_of_w_reports_correcting_t,
            coalesce(counts.number_of_w_reports_correcting_w, 0)
                AS number_of_w_reports_correcting_w,
            coalesce(counts.maximum_w_correction_chain_length, 0)
                AS maximum_w_correction_chain_length,
            coalesce(corrected.number_of_w_reports_later_corrected_by_another_w, 0)
                AS number_of_w_reports_later_corrected_by_another_w,
            coalesce(canceled.number_of_w_reports_later_canceled_by_c, 0)
                AS number_of_w_reports_later_canceled_by_c
        FROM w_report_counts counts
        LEFT JOIN later_corrected corrected USING (sample_name)
        LEFT JOIN later_canceled canceled USING (sample_name)
        ORDER BY counts.sample_name
        """
    )


def create_unmatched_reports_sample(
    con: duckdb.DuckDBPyConnection, output_start: date, output_end: date
) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TABLE pre2012_cw_unmatched_reports_sample AS
        SELECT *
        FROM (
            SELECT
                'C' AS report_type,
                w.row_id,
                w.cusip_id,
                w.bond_sym_id,
                w.trd_exctn_dt,
                w.trd_exctn_tm,
                w.trd_rpt_dt,
                w.trd_rpt_tm,
                w.trc_st,
                w.msg_seq_nb,
                w.orig_msg_seq_nb,
                w.entrd_vol_qt,
                w.rptd_pr,
                w.rpt_side_cd,
                w.cntra_mp_id
            FROM work_window w
            JOIN c_report_match_counts m
              ON w.row_id = m.report_row_id
            WHERE m.n_matched_original_rows = 0
              AND w.trd_exctn_dt >= {sql_literal(output_start.isoformat())}
              AND w.trd_exctn_dt < {sql_literal(output_end.isoformat())}
            UNION ALL
            SELECT
                'W' AS report_type,
                w.row_id,
                w.cusip_id,
                w.bond_sym_id,
                w.trd_exctn_dt,
                w.trd_exctn_tm,
                w.trd_rpt_dt,
                w.trd_rpt_tm,
                w.trc_st,
                w.msg_seq_nb,
                w.orig_msg_seq_nb,
                w.entrd_vol_qt,
                w.rptd_pr,
                w.rpt_side_cd,
                w.cntra_mp_id
            FROM work_window w
            JOIN w_report_match_counts m
              ON w.row_id = m.report_row_id
            WHERE m.n_matched_original_rows = 0
              AND w.trd_exctn_dt >= {sql_literal(output_start.isoformat())}
              AND w.trd_exctn_dt < {sql_literal(output_end.isoformat())}
        )
        ORDER BY report_type, trd_exctn_dt, trd_exctn_tm, row_id
        LIMIT 100
        """
    )


def create_audit_tables(
    con: duckdb.DuckDBPyConnection,
    output_start: date,
    output_end: date,
) -> None:
    create_match_quality_for_stage(
        con,
        output_start,
        output_end,
        prefix="c",
        report_table="pre2012_c_reports",
        match_pair_table="pre2012_c_match_pairs",
        report_id_column="c_row_id",
        output_table="pre2012_c_match_quality",
    )
    create_match_quality_for_stage(
        con,
        output_start,
        output_end,
        prefix="w",
        report_table="pre2012_w_reports",
        match_pair_table="pre2012_w_match_pairs",
        report_id_column="w_row_id",
        output_table="pre2012_w_match_quality",
    )
    create_w_chain_diagnostics(con, output_start, output_end)
    create_unmatched_reports_sample(con, output_start, output_end)


def copy_csv(con: duckdb.DuckDBPyConnection, table_name: str, path: Path) -> None:
    con.execute(
        f"""
        COPY (SELECT * FROM {qident(table_name)})
        TO {sql_literal(path)}
        (HEADER, DELIMITER ',')
        """
    )


def write_final_output(
    con: duckdb.DuckDBPyConnection,
    parquet_path: Path,
    output_start: date,
    output_end: date,
) -> None:
    raw_cols = ",\n            ".join(f"r.{qident(column)}" for column in RAW_COLUMNS)
    con.execute(
        f"""
        COPY (
            SELECT
                {raw_cols},
                w.source_year,
                w.source_file,
                w.exec_date,
                w.report_date,
                w.settlement_date,
                TRUE AS clean_keep,
                NULL::VARCHAR AS clean_stage_removed,
                NULL::VARCHAR AS removal_reason
            FROM keep_ids k
            JOIN raw_window r USING (row_id)
            JOIN work_window w USING (row_id)
            WHERE w.trd_exctn_dt >= {sql_literal(output_start.isoformat())}
              AND w.trd_exctn_dt < {sql_literal(output_end.isoformat())}
        )
        TO {sql_literal(parquet_path)}
        (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )


def summary_totals(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    row = con.execute(
        """
        SELECT
            max(loaded_buffer_rows) AS loaded_buffer_rows,
            max(target_window_rows_before_cleaning)
                FILTER (WHERE stage_name = 'remove_blank_cusip_id')
                AS target_window_rows_before_cleaning,
            sum(rows_removed_in_loaded_buffer)
                AS rows_removed_in_loaded_buffer_total,
            sum(rows_removed_in_target_window)
                AS rows_removed_in_target_window_total,
            max(target_window_rows_after_cleaning)
                FILTER (WHERE stage_name = 'pre2012_w_correction_loop')
                AS target_window_rows_after_cleaning
        FROM pre2012_cw_stage_counts
        """
    ).fetchone()
    keys = [
        "loaded_buffer_rows",
        "target_window_rows_before_cleaning",
        "rows_removed_in_loaded_buffer_total",
        "rows_removed_in_target_window_total",
        "target_window_rows_after_cleaning",
    ]
    return {key: int(value or 0) for key, value in zip(keys, row)}


def output_audit_csvs(con: duckdb.DuckDBPyConnection, out_path: Path) -> None:
    outputs = [
        ("pre2012_cw_stage_counts", "pre2012_cw_stage_counts.csv"),
        ("pre2012_cw_removed_counts_by_reason", "pre2012_cw_removed_counts_by_reason.csv"),
        ("pre2012_c_match_quality", "pre2012_c_match_quality.csv"),
        ("pre2012_w_match_quality", "pre2012_w_match_quality.csv"),
        ("pre2012_w_chain_diagnostics", "pre2012_w_chain_diagnostics.csv"),
        ("pre2012_cw_unmatched_reports_sample", "pre2012_cw_unmatched_reports_sample.csv"),
    ]
    for table_name, filename in outputs:
        copy_csv(con, table_name, out_path / filename)


def run(args: argparse.Namespace, logger: logging.Logger) -> None:
    started = time.perf_counter()
    output_start, output_end, load_start, load_end = output_and_load_windows(
        args.target_year, args.target_month, args.buffer_months
    )
    paths = discover_source_files(args.btds_parquet_dir, load_start, load_end)
    out_path, parquet_path = output_paths(args.out_dir, args.target_year, args.target_month)
    fail_if_outputs_exist(out_path, parquet_path, args.overwrite)
    out_path.mkdir(parents=True, exist_ok=True)

    logger.info("Target output window: [%s, %s)", output_start, output_end)
    logger.info("Loaded buffer window: [%s, %s)", load_start, load_end)
    logger.info("Source files: %s", ", ".join(str(path) for path in paths))
    logger.info("DuckDB work DB: %s", args.work_db)
    logger.info("DuckDB temp dir: %s", args.temp_dir)
    logger.info("DuckDB memory limit: %s", args.memory_limit)
    logger.info("Pre-2012 split uses report_date < 2012-02-06.")
    logger.info("C/W same-day matching uses trd_rpt_dt and msg_seq_nb/orig_msg_seq_nb.")

    con = connect_duckdb(args)
    try:
        create_raw_window(con, paths, load_start, load_end)
        raw_count = scalar(con, "SELECT count(*) FROM raw_window")
        logger.info("raw_window row count: %s", raw_count)

        create_work_window(con)
        work_count = scalar(con, "SELECT count(*) FROM work_window")
        logger.info("work_window row count: %s", work_count)

        create_blank_cusip_stage(con)
        create_pre2012_c_stage(con)
        create_pre2012_w_stage(con)
        create_stage_counts(con, load_start, load_end, output_start, output_end)
        create_removed_counts(con, output_start, output_end)
        create_audit_tables(con, output_start, output_end)

        write_final_output(con, parquet_path, output_start, output_end)
        output_audit_csvs(con, out_path)

        runtime = time.perf_counter() - started
        output_size = parquet_path.stat().st_size if parquet_path.exists() else 0
        work_db_size = args.work_db.stat().st_size if args.work_db.exists() else 0
        totals = summary_totals(con)

        print(f"buffer_start_date: {load_start}")
        print(f"buffer_end_date: {load_end}")
        print(f"target_start_date: {output_start}")
        print(f"target_end_date: {output_end}")
        print(f"loaded_buffer_rows: {totals['loaded_buffer_rows']}")
        print(
            "target_window_rows_before_cleaning: "
            f"{totals['target_window_rows_before_cleaning']}"
        )
        print(
            "rows_removed_in_loaded_buffer_total: "
            f"{totals['rows_removed_in_loaded_buffer_total']}"
        )
        print(
            "rows_removed_in_target_window_total: "
            f"{totals['rows_removed_in_target_window_total']}"
        )
        print(
            "target_window_rows_after_cleaning: "
            f"{totals['target_window_rows_after_cleaning']}"
        )
        print(f"runtime seconds: {runtime:.2f}")
        print(f"output file size: {output_size}")
        print(f"work DB size: {work_db_size}")
        print(f"output path: {parquet_path}")

        logger.info("Loaded buffer rows: %s", totals["loaded_buffer_rows"])
        logger.info(
            "Target window rows before cleaning: %s",
            totals["target_window_rows_before_cleaning"],
        )
        logger.info(
            "Rows removed in loaded buffer total: %s",
            totals["rows_removed_in_loaded_buffer_total"],
        )
        logger.info(
            "Rows removed in target window total: %s",
            totals["rows_removed_in_target_window_total"],
        )
        logger.info(
            "Target window rows after cleaning: %s",
            totals["target_window_rows_after_cleaning"],
        )
        logger.info("Runtime seconds: %.2f", runtime)
        logger.info("Output file size: %s", output_size)
        logger.info("DuckDB work DB size: %s", work_db_size)
        logger.info("Output Parquet: %s", parquet_path)
    finally:
        con.close()


def main() -> int:
    args = parse_args()
    logger = setup_logging(args.log_dir, args.target_year, args.target_month)
    try:
        run(args, logger)
        return 0
    except Exception as exc:
        logger.exception("Pre-2012 C/W stage failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
