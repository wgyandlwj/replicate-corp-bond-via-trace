#!/usr/bin/env python3
"""Memory-safe post-2012 X/C and Y stages for TRACE.

Implements only:
1. blank/null CUSIP removal
2. Dick-Nielsen 2014 post-2012 X/C cancellation-correction handling
3. Dick-Nielsen 2014 post-2012 Y reversal handling

No pre-2012 logic, agency/interdealer cleaning, regular-way filters, returns,
or master-data merging are implemented here.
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
        description="Run blank-CUSIP, post-2012 X/C, and post-2012 Y TRACE stages."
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
        default=Path("data/cleaning_pilot/btds/post2012_xc_y_work.duckdb"),
    )
    parser.add_argument(
        "--temp-dir",
        type=Path,
        default=Path("/tmp/trace_post2012_xc_y_duckdb"),
    )
    parser.add_argument("--memory-limit", default="8GB")
    parser.add_argument("--target-year", type=int, required=True)
    parser.add_argument("--target-month", type=int, default=None)
    parser.add_argument("--buffer-months", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def setup_logging(log_dir: Path, target_year: int, target_month: int | None) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("trace_post2012_xc_y")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    suffix = f"{target_year}_{target_month:02d}" if target_month else str(target_year)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(
        log_dir / f"07_clean_trace_stage_post2012_xc_y_{suffix}.log",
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
        filename = f"trace_enhanced_btds_{target_year}_clean_post2012_xc_y.parquet"
    else:
        out_path = out_dir / f"year={target_year}" / f"month={target_month:02d}"
        filename = (
            f"trace_enhanced_btds_{target_year}_{target_month:02d}"
            "_clean_post2012_xc_y.parquet"
        )
    return out_path, out_path / filename


def fail_if_outputs_exist(out_path: Path, parquet_path: Path, overwrite: bool) -> None:
    outputs = [
        parquet_path,
        out_path / "post2012_xc_y_stage_counts.csv",
        out_path / "post2012_xc_y_removed_counts_by_reason.csv",
        out_path / "post2012_xc_match_quality.csv",
        out_path / "post2012_y_match_quality.csv",
        out_path / "post2012_y_unmatched_reports_sample.csv",
        out_path / "post2012_y_unmatched_diagnostics.csv",
        out_path / "post2012_y_unmatched_diagnostics_summary.csv",
        out_path / "post2012_y_sas_rule_summary.txt",
        out_path / "post2012_y_unmatched_mismatch_detail.csv",
        out_path / "post2012_y_unmatched_mismatch_summary.csv",
        out_path / "post2012_y_unmatched_candidate_trc_st_distribution.csv",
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
            'blank_or_null_cusip_id' AS removal_reason
        FROM work_window
        WHERE cusip_id IS NULL OR cusip_id = ''
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE removed_ids_after_blank AS
        SELECT row_id, min(removal_reason) AS removal_reason
        FROM removed_blank_cusip
        GROUP BY row_id
        """
    )


def create_post2012_xc_stage(con: duckdb.DuckDBPyConnection) -> None:
    split = sql_literal(SPLIT_DATE.isoformat())
    con.execute(
        f"""
        CREATE OR REPLACE TABLE removed_post2012_xc_reports AS
        SELECT
            row_id,
            'post2012_xc_report' AS removal_reason
        FROM work_window
        WHERE report_date >= DATE {split}
          AND trc_st IN ('X', 'C')
          AND row_id NOT IN (SELECT row_id FROM removed_ids_after_blank)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE post2012_xc_delete_keys AS
        SELECT DISTINCT
            row_id AS xc_row_id,
            cusip_id,
            entrd_vol_qt,
            rptd_pr,
            trd_exctn_dt,
            trd_exctn_tm,
            rpt_side_cd,
            cntra_mp_id,
            msg_seq_nb
        FROM work_window
        WHERE report_date >= DATE {split}
          AND trc_st IN ('X', 'C')
          AND row_id NOT IN (SELECT row_id FROM removed_ids_after_blank)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE post2012_xc_match_pairs AS
        SELECT
            k.xc_row_id,
            w.row_id AS original_row_id
        FROM work_window w
        JOIN post2012_xc_delete_keys k
          ON w.cusip_id = k.cusip_id
         AND w.entrd_vol_qt = k.entrd_vol_qt
         AND w.rptd_pr = k.rptd_pr
         AND w.trd_exctn_dt = k.trd_exctn_dt
         AND w.trd_exctn_tm = k.trd_exctn_tm
         AND w.rpt_side_cd = k.rpt_side_cd
         AND w.cntra_mp_id = k.cntra_mp_id
         AND w.msg_seq_nb = k.msg_seq_nb
        WHERE w.report_date >= DATE {split}
          AND (w.trc_st IS NULL OR w.trc_st NOT IN ('X', 'C', 'Y'))
          AND w.row_id NOT IN (SELECT row_id FROM removed_ids_after_blank)
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE removed_post2012_xc_matched_originals AS
        SELECT DISTINCT
            original_row_id AS row_id,
            'post2012_xc_matched_original' AS removal_reason
        FROM post2012_xc_match_pairs
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE removed_ids_after_xc AS
        SELECT row_id, min(removal_reason) AS removal_reason
        FROM (
            SELECT * FROM removed_ids_after_blank
            UNION ALL
            SELECT row_id, removal_reason FROM removed_post2012_xc_reports
            UNION ALL
            SELECT row_id, removal_reason FROM removed_post2012_xc_matched_originals
        )
        GROUP BY row_id
        """
    )


def create_post2012_y_stage(con: duckdb.DuckDBPyConnection) -> None:
    split = sql_literal(SPLIT_DATE.isoformat())
    con.execute(
        f"""
        CREATE OR REPLACE TABLE removed_post2012_y_reports AS
        SELECT
            row_id,
            'post2012_y_report' AS removal_reason
        FROM work_window
        WHERE report_date >= DATE {split}
          AND trc_st = 'Y'
          AND row_id NOT IN (SELECT row_id FROM removed_ids_after_xc)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE post2012_y_delete_keys AS
        SELECT DISTINCT
            row_id AS y_row_id,
            cusip_id,
            entrd_vol_qt,
            rptd_pr,
            trd_exctn_dt,
            trd_exctn_tm,
            rpt_side_cd,
            cntra_mp_id,
            orig_msg_seq_nb AS msg_seq_nb
        FROM work_window
        WHERE report_date >= DATE {split}
          AND trc_st = 'Y'
          AND row_id NOT IN (SELECT row_id FROM removed_ids_after_xc)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE post2012_y_match_pairs AS
        SELECT
            k.y_row_id,
            w.row_id AS original_row_id
        FROM work_window w
        JOIN post2012_y_delete_keys k
          ON w.cusip_id = k.cusip_id
         AND w.entrd_vol_qt = k.entrd_vol_qt
         AND w.rptd_pr = k.rptd_pr
         AND w.trd_exctn_dt = k.trd_exctn_dt
         AND w.trd_exctn_tm = k.trd_exctn_tm
         AND w.rpt_side_cd = k.rpt_side_cd
         AND w.cntra_mp_id = k.cntra_mp_id
         AND w.msg_seq_nb = k.msg_seq_nb
        WHERE w.report_date >= DATE {split}
          AND (w.trc_st IS NULL OR w.trc_st <> 'Y')
          AND w.row_id NOT IN (SELECT row_id FROM removed_ids_after_xc)
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE removed_post2012_y_matched_originals AS
        SELECT DISTINCT
            original_row_id AS row_id,
            'post2012_y_matched_original' AS removal_reason
        FROM post2012_y_match_pairs
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE removed_ids AS
        SELECT row_id, min(removal_reason) AS removal_reason
        FROM (
            SELECT * FROM removed_ids_after_xc
            UNION ALL
            SELECT row_id, removal_reason FROM removed_post2012_y_reports
            UNION ALL
            SELECT row_id, removal_reason FROM removed_post2012_y_matched_originals
        )
        GROUP BY row_id
        """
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
        "stage_count_xc",
        "post2012_xc_cancellation_correction",
        "removed_ids_after_blank",
        "removed_ids_after_xc",
        load_start,
        load_end,
        output_start,
        output_end,
    )
    create_one_stage_count(
        con,
        "stage_count_y",
        "post2012_y_reversal",
        "removed_ids_after_xc",
        "removed_ids",
        load_start,
        load_end,
        output_start,
        output_end,
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE post2012_xc_y_stage_counts AS
        SELECT * FROM stage_count_blank
        UNION ALL
        SELECT * FROM stage_count_xc
        UNION ALL
        SELECT * FROM stage_count_y
        """
    )


def create_removed_counts(
    con: duckdb.DuckDBPyConnection, output_start: date, output_end: date
) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TABLE post2012_xc_y_removed_counts_by_reason AS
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
        WHERE x.row_id IN (SELECT row_id FROM {qident(report_table)})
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


def create_y_unmatched_reports_sample(
    con: duckdb.DuckDBPyConnection, output_start: date, output_end: date
) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TABLE post2012_y_unmatched_reports_sample AS
        SELECT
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
        JOIN y_report_match_counts m
          ON w.row_id = m.report_row_id
        WHERE m.n_matched_original_rows = 0
          AND w.trd_exctn_dt >= {sql_literal(output_start.isoformat())}
          AND w.trd_exctn_dt < {sql_literal(output_end.isoformat())}
        ORDER BY w.trd_exctn_dt, w.trd_exctn_tm, w.row_id
        LIMIT 100
        """
    )


def create_y_unmatched_diagnostics(
    con: duckdb.DuckDBPyConnection, output_start: date, output_end: date
) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TABLE post2012_y_unmatched_diagnostics AS
        SELECT
            y.row_id AS y_row_id,
            y.cusip_id,
            y.bond_sym_id,
            y.trd_exctn_dt,
            y.trd_exctn_tm,
            y.trd_rpt_dt,
            y.trd_rpt_tm,
            y.trc_st,
            y.msg_seq_nb,
            y.orig_msg_seq_nb,
            y.entrd_vol_qt,
            y.rptd_pr,
            y.rpt_side_cd,
            y.cntra_mp_id,
            EXISTS (
                SELECT 1
                FROM work_window o
                WHERE o.row_id <> y.row_id
                  AND o.cusip_id = y.cusip_id
                  AND o.msg_seq_nb = y.orig_msg_seq_nb
            ) AS candidate_on_cusip_origseq,
            EXISTS (
                SELECT 1
                FROM work_window o
                WHERE o.row_id <> y.row_id
                  AND o.cusip_id = y.cusip_id
                  AND o.msg_seq_nb = y.orig_msg_seq_nb
                  AND o.trd_exctn_dt = y.trd_exctn_dt
            ) AS candidate_on_cusip_origseq_date,
            EXISTS (
                SELECT 1
                FROM work_window o
                WHERE o.row_id <> y.row_id
                  AND o.cusip_id = y.cusip_id
                  AND o.msg_seq_nb = y.orig_msg_seq_nb
                  AND o.trd_exctn_dt = y.trd_exctn_dt
                  AND o.trd_exctn_tm = y.trd_exctn_tm
            ) AS candidate_on_cusip_origseq_date_time,
            EXISTS (
                SELECT 1
                FROM work_window o
                WHERE o.row_id <> y.row_id
                  AND o.cusip_id = y.cusip_id
                  AND o.msg_seq_nb = y.orig_msg_seq_nb
                  AND o.entrd_vol_qt = y.entrd_vol_qt
                  AND o.rptd_pr = y.rptd_pr
                  AND o.trd_exctn_dt = y.trd_exctn_dt
                  AND o.trd_exctn_tm = y.trd_exctn_tm
                  AND o.rpt_side_cd = y.rpt_side_cd
                  AND o.cntra_mp_id = y.cntra_mp_id
            ) AS candidate_on_full_canonical_keys,
            EXISTS (
                SELECT 1
                FROM work_window o
                JOIN removed_ids_after_xc r
                  ON o.row_id = r.row_id
                WHERE o.row_id <> y.row_id
                  AND o.cusip_id = y.cusip_id
                  AND o.msg_seq_nb = y.orig_msg_seq_nb
                  AND o.entrd_vol_qt = y.entrd_vol_qt
                  AND o.rptd_pr = y.rptd_pr
                  AND o.trd_exctn_dt = y.trd_exctn_dt
                  AND o.trd_exctn_tm = y.trd_exctn_tm
                  AND o.rpt_side_cd = y.rpt_side_cd
                  AND o.cntra_mp_id = y.cntra_mp_id
            ) AS candidate_removed_by_prior_stage
        FROM work_window y
        JOIN y_report_match_counts m
          ON y.row_id = m.report_row_id
        WHERE m.n_matched_original_rows = 0
          AND y.trd_exctn_dt >= {sql_literal(output_start.isoformat())}
          AND y.trd_exctn_dt < {sql_literal(output_end.isoformat())}
        ORDER BY y.trd_exctn_dt, y.trd_exctn_tm, y.row_id
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE post2012_y_unmatched_diagnostics_summary AS
        SELECT
            count(*) AS unmatched_y_reports,
            count(*) FILTER (
                WHERE orig_msg_seq_nb IS NULL OR orig_msg_seq_nb = ''
            ) AS unmatched_with_blank_orig_msg_seq_nb,
            count(*) FILTER (
                WHERE candidate_on_cusip_origseq
            ) AS unmatched_with_candidate_on_cusip_origseq,
            count(*) FILTER (
                WHERE candidate_on_cusip_origseq_date
            ) AS unmatched_with_candidate_on_cusip_origseq_date,
            count(*) FILTER (
                WHERE candidate_on_cusip_origseq_date_time
            ) AS unmatched_with_candidate_on_cusip_origseq_date_time,
            count(*) FILTER (
                WHERE candidate_on_full_canonical_keys
            ) AS unmatched_with_candidate_on_full_canonical_keys,
            count(*) FILTER (
                WHERE candidate_removed_by_prior_stage
            ) AS unmatched_where_candidate_was_removed_by_prior_stage,
            count(*) FILTER (
                WHERE NOT candidate_on_cusip_origseq
            ) AS unmatched_with_no_candidate_found_in_loaded_buffer
        FROM post2012_y_unmatched_diagnostics
        """
    )


def create_y_unmatched_mismatch_diagnostics(
    con: duckdb.DuckDBPyConnection, output_start: date, output_end: date
) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TABLE post2012_y_unmatched_mismatch_detail AS
        SELECT
            y.row_id AS y_row_id,
            y.cusip_id AS y_cusip_id,
            y.bond_sym_id AS y_bond_sym_id,
            y.trd_exctn_dt AS y_trd_exctn_dt,
            y.trd_exctn_tm AS y_trd_exctn_tm,
            y.trd_rpt_dt AS y_trd_rpt_dt,
            y.trd_rpt_tm AS y_trd_rpt_tm,
            y.trc_st AS y_trc_st,
            y.msg_seq_nb AS y_msg_seq_nb,
            y.orig_msg_seq_nb AS y_orig_msg_seq_nb,
            y.entrd_vol_qt AS y_entrd_vol_qt,
            y.rptd_pr AS y_rptd_pr,
            y.rpt_side_cd AS y_rpt_side_cd,
            y.cntra_mp_id AS y_cntra_mp_id,
            o.row_id AS orig_row_id,
            o.cusip_id AS orig_cusip_id,
            o.bond_sym_id AS orig_bond_sym_id,
            o.trd_exctn_dt AS orig_trd_exctn_dt,
            o.trd_exctn_tm AS orig_trd_exctn_tm,
            o.trd_rpt_dt AS orig_trd_rpt_dt,
            o.trd_rpt_tm AS orig_trd_rpt_tm,
            o.trc_st AS orig_trc_st,
            o.msg_seq_nb AS orig_msg_seq_nb,
            o.orig_msg_seq_nb AS orig_orig_msg_seq_nb,
            o.entrd_vol_qt AS orig_entrd_vol_qt,
            o.rptd_pr AS orig_rptd_pr,
            o.rpt_side_cd AS orig_rpt_side_cd,
            o.cntra_mp_id AS orig_cntra_mp_id,
            y.bond_sym_id IS NOT DISTINCT FROM o.bond_sym_id
                AS bond_sym_id_exact_match,
            y.entrd_vol_qt IS NOT DISTINCT FROM o.entrd_vol_qt
                AS entrd_vol_qt_exact_match,
            y.rptd_pr IS NOT DISTINCT FROM o.rptd_pr
                AS rptd_pr_exact_match,
            y.rpt_side_cd IS NOT DISTINCT FROM o.rpt_side_cd
                AS rpt_side_cd_exact_match,
            y.cntra_mp_id IS NOT DISTINCT FROM o.cntra_mp_id
                AS cntra_mp_id_exact_match,
            coalesce(
                try_cast(nullif(y.entrd_vol_qt, '') AS DOUBLE)
                = try_cast(nullif(o.entrd_vol_qt, '') AS DOUBLE),
                FALSE
            ) AS entrd_vol_qt_numeric_match,
            coalesce(
                try_cast(nullif(y.rptd_pr, '') AS DOUBLE)
                = try_cast(nullif(o.rptd_pr, '') AS DOUBLE),
                FALSE
            ) AS rptd_pr_numeric_match,
            coalesce(
                upper(trim(y.rpt_side_cd)) = upper(trim(o.rpt_side_cd)),
                FALSE
            ) AS rpt_side_cd_trim_upper_match,
            coalesce(
                upper(trim(y.cntra_mp_id)) = upper(trim(o.cntra_mp_id)),
                FALSE
            ) AS cntra_mp_id_trim_upper_match
        FROM work_window y
        JOIN y_report_match_counts m
          ON y.row_id = m.report_row_id
        JOIN work_window o
          ON o.row_id <> y.row_id
         AND o.cusip_id = y.cusip_id
         AND o.msg_seq_nb = y.orig_msg_seq_nb
         AND o.trd_exctn_dt = y.trd_exctn_dt
         AND o.trd_exctn_tm = y.trd_exctn_tm
        WHERE m.n_matched_original_rows = 0
          AND y.trd_exctn_dt >= {sql_literal(output_start.isoformat())}
          AND y.trd_exctn_dt < {sql_literal(output_end.isoformat())}
        ORDER BY y.trd_exctn_dt, y.trd_exctn_tm, y.row_id, o.row_id
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE post2012_y_unmatched_mismatch_summary AS
        WITH classified AS (
            SELECT
                y_row_id,
                CASE
                    WHEN entrd_vol_qt_numeric_match
                     AND rptd_pr_numeric_match
                     AND rpt_side_cd_trim_upper_match
                     AND cntra_mp_id_trim_upper_match
                        THEN 'no mismatch after numeric/string normalization'
                    WHEN entrd_vol_qt_numeric_match
                     AND NOT rptd_pr_numeric_match
                     AND rpt_side_cd_trim_upper_match
                     AND cntra_mp_id_trim_upper_match
                        THEN 'only price mismatch'
                    WHEN NOT entrd_vol_qt_numeric_match
                     AND rptd_pr_numeric_match
                     AND rpt_side_cd_trim_upper_match
                     AND cntra_mp_id_trim_upper_match
                        THEN 'only volume mismatch'
                    WHEN entrd_vol_qt_numeric_match
                     AND rptd_pr_numeric_match
                     AND NOT rpt_side_cd_trim_upper_match
                     AND cntra_mp_id_trim_upper_match
                        THEN 'only side mismatch'
                    WHEN entrd_vol_qt_numeric_match
                     AND rptd_pr_numeric_match
                     AND rpt_side_cd_trim_upper_match
                     AND NOT cntra_mp_id_trim_upper_match
                        THEN 'only contra-party mismatch'
                    WHEN NOT entrd_vol_qt_numeric_match
                     AND NOT rptd_pr_numeric_match
                     AND rpt_side_cd_trim_upper_match
                     AND cntra_mp_id_trim_upper_match
                        THEN 'price + volume mismatch'
                    WHEN entrd_vol_qt_numeric_match
                     AND rptd_pr_numeric_match
                     AND NOT rpt_side_cd_trim_upper_match
                     AND NOT cntra_mp_id_trim_upper_match
                        THEN 'side + contra mismatch'
                    ELSE 'multiple mismatches'
                END AS mismatch_pattern
            FROM post2012_y_unmatched_mismatch_detail
        )
        SELECT
            mismatch_pattern,
            count(*) AS n_candidate_pairs,
            count(DISTINCT y_row_id) AS n_y_reports
        FROM classified
        GROUP BY mismatch_pattern
        ORDER BY n_candidate_pairs DESC, mismatch_pattern
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE post2012_y_unmatched_candidate_trc_st_distribution AS
        SELECT
            coalesce(nullif(orig_trc_st, ''), '<blank_or_null>') AS orig_trc_st,
            count(*) AS n_candidate_pairs,
            count(DISTINCT orig_row_id) AS n_candidate_rows,
            count(DISTINCT y_row_id) AS n_y_reports
        FROM post2012_y_unmatched_mismatch_detail
        GROUP BY orig_trc_st
        ORDER BY n_candidate_pairs DESC, orig_trc_st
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
        prefix="xc",
        report_table="removed_post2012_xc_reports",
        match_pair_table="post2012_xc_match_pairs",
        report_id_column="xc_row_id",
        output_table="post2012_xc_match_quality",
    )
    create_match_quality_for_stage(
        con,
        output_start,
        output_end,
        prefix="y",
        report_table="removed_post2012_y_reports",
        match_pair_table="post2012_y_match_pairs",
        report_id_column="y_row_id",
        output_table="post2012_y_match_quality",
    )
    create_y_unmatched_reports_sample(con, output_start, output_end)
    create_y_unmatched_diagnostics(con, output_start, output_end)
    create_y_unmatched_mismatch_diagnostics(con, output_start, output_end)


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
                FILTER (WHERE stage_name = 'post2012_y_reversal')
                AS target_window_rows_after_cleaning
        FROM post2012_xc_y_stage_counts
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
        ("post2012_xc_y_stage_counts", "post2012_xc_y_stage_counts.csv"),
        ("post2012_xc_y_removed_counts_by_reason", "post2012_xc_y_removed_counts_by_reason.csv"),
        ("post2012_xc_match_quality", "post2012_xc_match_quality.csv"),
        ("post2012_y_match_quality", "post2012_y_match_quality.csv"),
        ("post2012_y_unmatched_reports_sample", "post2012_y_unmatched_reports_sample.csv"),
        ("post2012_y_unmatched_diagnostics", "post2012_y_unmatched_diagnostics.csv"),
        (
            "post2012_y_unmatched_diagnostics_summary",
            "post2012_y_unmatched_diagnostics_summary.csv",
        ),
        ("post2012_y_unmatched_mismatch_detail", "post2012_y_unmatched_mismatch_detail.csv"),
        ("post2012_y_unmatched_mismatch_summary", "post2012_y_unmatched_mismatch_summary.csv"),
        (
            "post2012_y_unmatched_candidate_trc_st_distribution",
            "post2012_y_unmatched_candidate_trc_st_distribution.csv",
        ),
    ]
    for table_name, filename in outputs:
        copy_csv(con, table_name, out_path / filename)


def write_y_sas_rule_summary(out_path: Path) -> None:
    text = """Dick-Nielsen 2014 Enhanced TRACE post-2012 Y reversal matching

Canonical source:
Jens Dick-Nielsen, "How to Clean Enhanced TRACE Data", December 3, 2014.

Post-2012 split:
This script applies the post-2012 rule where report_date >= 2012-02-06.

Y reversal report rows:
Rows with trc_st = 'Y' are reversal reports and are removed as reports.

Matched original rows:
The SAS code builds the Y delete key from temp_deleteII_NEW using:
- cusip_id
- entrd_vol_qt
- rptd_pr
- trd_exctn_dt
- trd_exctn_tm
- rpt_side_cd
- cntra_mp_id
- orig_msg_seq_nb

The candidate original side uses the same fields from temp_raw2, except the
candidate original field is msg_seq_nb. Therefore the canonical Y reversal
match condition is:
- original.cusip_id = y.cusip_id
- original.entrd_vol_qt = y.entrd_vol_qt
- original.rptd_pr = y.rptd_pr
- original.trd_exctn_dt = y.trd_exctn_dt
- original.trd_exctn_tm = y.trd_exctn_tm
- original.rpt_side_cd = y.rpt_side_cd
- original.cntra_mp_id = y.cntra_mp_id
- original.msg_seq_nb = y.orig_msg_seq_nb

This diagnostic file is descriptive only. It does not change the cleaning keys.
"""
    (out_path / "post2012_y_sas_rule_summary.txt").write_text(text, encoding="utf-8")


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
    logger.info("Post-2012 split uses report_date >= 2012-02-06.")
    logger.info("Y stage matches original msg_seq_nb to Y orig_msg_seq_nb per Dick-Nielsen 2014 SAS.")

    con = connect_duckdb(args)
    try:
        create_raw_window(con, paths, load_start, load_end)
        raw_count = scalar(con, "SELECT count(*) FROM raw_window")
        logger.info("raw_window row count: %s", raw_count)

        create_work_window(con)
        work_count = scalar(con, "SELECT count(*) FROM work_window")
        logger.info("work_window row count: %s", work_count)

        create_blank_cusip_stage(con)
        create_post2012_xc_stage(con)
        create_post2012_y_stage(con)
        create_stage_counts(con, load_start, load_end, output_start, output_end)
        create_removed_counts(con, output_start, output_end)
        create_audit_tables(con, output_start, output_end)

        write_final_output(con, parquet_path, output_start, output_end)
        output_audit_csvs(con, out_path)
        write_y_sas_rule_summary(out_path)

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
        logger.exception("Post-2012 X/C+Y stage failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
