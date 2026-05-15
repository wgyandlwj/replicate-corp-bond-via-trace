#!/usr/bin/env python3
"""Memory-safe unified Dick-Nielsen TRACE error filters.

Implements only the approved error-filter stages:
1. blank/null CUSIP removal
2. Dick-Nielsen 2014 pre-2012 same-day C cancellation handling
3. Dick-Nielsen 2014 pre-2012 W correction handling
4. Dick-Nielsen 2014 pre-2012 reversal handling
5. Dick-Nielsen 2014 post-2012 X/C cancellation-correction handling
6. Dick-Nielsen 2014 post-2012 Y reversal handling

No agency/interdealer cleaning, regular-way filters, returns, or master-data
merging are implemented here.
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
        description="Run the unified Dick-Nielsen TRACE error filters."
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
        default=Path("data/cleaning_pilot/btds/error_filters_work.duckdb"),
    )
    parser.add_argument(
        "--temp-dir",
        type=Path,
        default=Path("/tmp/trace_error_filters_duckdb"),
    )
    parser.add_argument("--memory-limit", default="8GB")
    parser.add_argument("--target-year", type=int, required=True)
    parser.add_argument("--target-month", type=int, default=None)
    parser.add_argument("--buffer-months", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def setup_logging(log_dir: Path, target_year: int, target_month: int | None) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("trace_error_filters_unified")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    suffix = f"{target_year}_{target_month:02d}" if target_month else str(target_year)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(
        log_dir / f"10_clean_trace_error_filters_unified_{suffix}.log",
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
        filename = f"trace_enhanced_btds_{target_year}_clean_error_filters.parquet"
    else:
        out_path = out_dir / f"year={target_year}" / f"month={target_month:02d}"
        filename = (
            f"trace_enhanced_btds_{target_year}_{target_month:02d}"
            "_clean_error_filters.parquet"
        )
    return out_path, out_path / filename


def fail_if_outputs_exist(out_path: Path, parquet_path: Path, overwrite: bool) -> None:
    outputs = [
        parquet_path,
        out_path / "unified_error_filter_stage_counts.csv",
        out_path / "unified_error_filter_removed_counts_by_reason.csv",
        out_path / "pre2012_c_match_quality.csv",
        out_path / "pre2012_w_match_quality.csv",
        out_path / "pre2012_w_chain_diagnostics.csv",
        out_path / "pre2012_reversal_match_quality.csv",
        out_path / "pre2012_reversal_old_vs_sasmerge.csv",
        out_path / "post2012_xc_match_quality.csv",
        out_path / "post2012_y_match_quality.csv",
        out_path / "post2012_y_unmatched_diagnostics_summary.csv",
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
        "removed_ids_after_w",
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
 

def create_pre2012_reversal_stage(
    con: duckdb.DuckDBPyConnection, output_start: date, output_end: date
) -> None:
    split = sql_literal(SPLIT_DATE.isoformat())
    con.execute(
        f"""
        CREATE OR REPLACE TABLE pre2012_reversal_reports AS
        SELECT
            row_id AS reversal_row_id,
            cusip_id,
            bond_sym_id,
            trd_exctn_dt,
            trd_exctn_tm,
            trd_rpt_dt,
            trd_rpt_tm,
            rptd_pr,
            entrd_vol_qt,
            rpt_side_cd,
            cntra_mp_id,
            msg_seq_nb
        FROM work_window
        WHERE report_date < DATE {split}
          AND asof_cd = 'R'
          AND row_id NOT IN (SELECT row_id FROM removed_ids_after_w)
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE removed_pre2012_reversal_reports AS
        SELECT
            reversal_row_id AS row_id,
            'pre2012_reversal_report' AS removal_reason,
            60 AS reason_priority
        FROM pre2012_reversal_reports
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_reversal_reports_dedup AS
        SELECT *
        FROM (
            SELECT
                *,
                row_number() OVER (
                    PARTITION BY
                        trd_exctn_dt,
                        cusip_id,
                        trd_exctn_tm,
                        rptd_pr,
                        entrd_vol_qt,
                        rpt_side_cd,
                        cntra_mp_id,
                        trd_rpt_dt,
                        trd_rpt_tm,
                        msg_seq_nb
                    ORDER BY reversal_row_id
                ) AS rn
            FROM pre2012_reversal_reports
        )
        WHERE rn = 1
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE pre2012_reversal_candidate_pool AS
        SELECT w.*
        FROM work_window w
        WHERE w.report_date < DATE {split}
          AND w.row_id NOT IN (SELECT row_id FROM removed_ids_after_w)
          AND (w.asof_cd IS NULL OR w.asof_cd <> 'R')
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE pre2012_reversal_candidate_pairs_old_raw AS
        SELECT
            r.reversal_row_id,
            w.row_id AS original_row_id,
            r.bond_sym_id AS reversal_bond_sym_id,
            row_number() OVER (
                PARTITION BY r.reversal_row_id
                ORDER BY w.row_id
            ) AS rn_for_reversal
        FROM pre2012_reversal_reports_dedup r
        JOIN pre2012_reversal_candidate_pool w
          ON w.trd_exctn_dt = r.trd_exctn_dt
         AND w.cusip_id = r.cusip_id
         AND w.trd_exctn_tm = r.trd_exctn_tm
         AND w.rptd_pr = r.rptd_pr
         AND w.entrd_vol_qt = r.entrd_vol_qt
         AND w.rpt_side_cd = r.rpt_side_cd
         AND w.cntra_mp_id = r.cntra_mp_id
        WHERE w.trd_exctn_dt < r.trd_rpt_dt
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_reversal_candidate_pairs_old_one_per_report AS
        SELECT
            reversal_row_id,
            original_row_id,
            reversal_bond_sym_id
        FROM pre2012_reversal_candidate_pairs_old_raw
        WHERE rn_for_reversal = 1
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_reversal_match_pairs_old AS
        SELECT
            reversal_row_id,
            original_row_id
        FROM (
            SELECT
                p.reversal_row_id,
                p.original_row_id,
                row_number() OVER (
                    PARTITION BY
                        original.trd_exctn_dt,
                        p.reversal_bond_sym_id,
                        original.trd_exctn_tm,
                        original.rptd_pr,
                        original.entrd_vol_qt
                    ORDER BY original.row_id, p.reversal_row_id
                ) AS rn_nodupkey
            FROM pre2012_reversal_candidate_pairs_old_one_per_report p
            JOIN work_window original
              ON original.row_id = p.original_row_id
        )
        WHERE rn_nodupkey = 1
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_reversal_reports_sas_sorted AS
        SELECT
            *,
            row_number() OVER (
                PARTITION BY
                    trd_exctn_dt,
                    cusip_id,
                    trd_exctn_tm,
                    rptd_pr,
                    entrd_vol_qt,
                    rpt_side_cd,
                    cntra_mp_id
                ORDER BY
                    trd_rpt_dt,
                    trd_rpt_tm,
                    msg_seq_nb,
                    reversal_row_id
            ) AS sas_merge_sequence_number
        FROM pre2012_reversal_reports_dedup
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_reversal_candidate_pool_sas_sorted AS
        SELECT
            *,
            row_number() OVER (
                PARTITION BY
                    trd_exctn_dt,
                    cusip_id,
                    trd_exctn_tm,
                    rptd_pr,
                    entrd_vol_qt,
                    rpt_side_cd,
                    cntra_mp_id
                ORDER BY row_id
            ) AS sas_merge_sequence_number
        FROM pre2012_reversal_candidate_pool
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_reversal_sasmerge_pairs_before_nodup AS
        SELECT
            r.reversal_row_id,
            o.row_id AS original_row_id,
            r.bond_sym_id AS reversal_bond_sym_id,
            r.sas_merge_sequence_number,
            r.trd_exctn_dt,
            r.cusip_id,
            r.trd_exctn_tm,
            r.rptd_pr,
            r.entrd_vol_qt,
            r.rpt_side_cd,
            r.cntra_mp_id
        FROM pre2012_reversal_reports_sas_sorted r
        JOIN pre2012_reversal_candidate_pool_sas_sorted o
          ON o.trd_exctn_dt = r.trd_exctn_dt
         AND o.cusip_id = r.cusip_id
         AND o.trd_exctn_tm = r.trd_exctn_tm
         AND o.rptd_pr = r.rptd_pr
         AND o.entrd_vol_qt = r.entrd_vol_qt
         AND o.rpt_side_cd = r.rpt_side_cd
         AND o.cntra_mp_id = r.cntra_mp_id
         AND o.sas_merge_sequence_number = r.sas_merge_sequence_number
        WHERE o.trd_exctn_dt < r.trd_rpt_dt
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_reversal_match_pairs AS
        SELECT
            reversal_row_id,
            original_row_id
        FROM (
            SELECT
                p.reversal_row_id,
                p.original_row_id,
                row_number() OVER (
                    PARTITION BY
                        p.trd_exctn_dt,
                        p.reversal_bond_sym_id,
                        p.trd_exctn_tm,
                        p.rptd_pr,
                        p.entrd_vol_qt
                    ORDER BY
                        p.cusip_id,
                        p.rpt_side_cd,
                        p.cntra_mp_id,
                        p.sas_merge_sequence_number,
                        p.reversal_row_id,
                        p.original_row_id
                ) AS rn_nodupkey
            FROM pre2012_reversal_sasmerge_pairs_before_nodup p
        )
        WHERE rn_nodupkey = 1
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE pre2012_reversal_selection_old_vs_sasmerge AS
        WITH pair_counts AS (
            SELECT
                (SELECT count(*) FROM pre2012_reversal_match_pairs_old)
                    AS old_selected_pairs,
                (SELECT count(*) FROM pre2012_reversal_match_pairs)
                    AS sasmerge_selected_pairs,
                (
                    SELECT count(*)
                    FROM pre2012_reversal_match_pairs_old old
                    JOIN pre2012_reversal_match_pairs sas
                      ON sas.reversal_row_id = old.reversal_row_id
                     AND sas.original_row_id = old.original_row_id
                ) AS pairs_selected_by_both,
                (
                    SELECT count(*)
                    FROM pre2012_reversal_match_pairs_old old
                    ANTI JOIN pre2012_reversal_match_pairs sas
                      ON sas.reversal_row_id = old.reversal_row_id
                     AND sas.original_row_id = old.original_row_id
                ) AS pairs_selected_only_old,
                (
                    SELECT count(*)
                    FROM pre2012_reversal_match_pairs sas
                    ANTI JOIN pre2012_reversal_match_pairs_old old
                      ON sas.reversal_row_id = old.reversal_row_id
                     AND sas.original_row_id = old.original_row_id
                ) AS pairs_selected_only_sasmerge
        ),
        target_counts AS (
            SELECT
                (
                    SELECT count(DISTINCT old.reversal_row_id)
                    FROM pre2012_reversal_match_pairs_old old
                    JOIN work_window reversal
                      ON reversal.row_id = old.reversal_row_id
                    WHERE reversal.trd_exctn_dt >= {sql_literal(output_start.isoformat())}
                      AND reversal.trd_exctn_dt < {sql_literal(output_end.isoformat())}
                ) AS target_reversal_reports_matched_under_old,
                (
                    SELECT count(DISTINCT sas.reversal_row_id)
                    FROM pre2012_reversal_match_pairs sas
                    JOIN work_window reversal
                      ON reversal.row_id = sas.reversal_row_id
                    WHERE reversal.trd_exctn_dt >= {sql_literal(output_start.isoformat())}
                      AND reversal.trd_exctn_dt < {sql_literal(output_end.isoformat())}
                ) AS target_reversal_reports_matched_under_sasmerge,
                (
                    SELECT count(DISTINCT old.original_row_id)
                    FROM pre2012_reversal_match_pairs_old old
                    JOIN work_window original
                      ON original.row_id = old.original_row_id
                    WHERE original.trd_exctn_dt >= {sql_literal(output_start.isoformat())}
                      AND original.trd_exctn_dt < {sql_literal(output_end.isoformat())}
                ) AS target_originals_removed_under_old,
                (
                    SELECT count(DISTINCT sas.original_row_id)
                    FROM pre2012_reversal_match_pairs sas
                    JOIN work_window original
                      ON original.row_id = sas.original_row_id
                    WHERE original.trd_exctn_dt >= {sql_literal(output_start.isoformat())}
                      AND original.trd_exctn_dt < {sql_literal(output_end.isoformat())}
                ) AS target_originals_removed_under_sasmerge
        )
        SELECT *
        FROM pair_counts, target_counts
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE removed_pre2012_reversal_matched_originals AS
        SELECT DISTINCT
            original_row_id AS row_id,
            'pre2012_reversal_matched_original' AS removal_reason,
            70 AS reason_priority
        FROM pre2012_reversal_match_pairs
        """
    )
    deduplicate_removed_ids(
        con,
        "removed_ids",
        """
        SELECT r.row_id, r.removal_reason, 10 AS reason_priority
        FROM removed_ids_after_w r
        WHERE r.removal_reason = 'blank_or_null_cusip_id'
        UNION ALL
        SELECT r.row_id, r.removal_reason, 20 AS reason_priority
        FROM removed_ids_after_w r
        WHERE r.removal_reason = 'pre2012_c_report'
        UNION ALL
        SELECT r.row_id, r.removal_reason, 30 AS reason_priority
        FROM removed_ids_after_w r
        WHERE r.removal_reason = 'pre2012_w_report_removed_if_later_corrected_or_cancelled'
        UNION ALL
        SELECT r.row_id, r.removal_reason, 40 AS reason_priority
        FROM removed_ids_after_w r
        WHERE r.removal_reason = 'pre2012_c_matched_original'
        UNION ALL
        SELECT r.row_id, r.removal_reason, 50 AS reason_priority
        FROM removed_ids_after_w r
        WHERE r.removal_reason = 'pre2012_w_matched_original'
        UNION ALL
        SELECT row_id, removal_reason, reason_priority
        FROM removed_pre2012_reversal_reports
        UNION ALL
        SELECT row_id, removal_reason, reason_priority
        FROM removed_pre2012_reversal_matched_originals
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
    con.execute(
        """
        CREATE OR REPLACE TABLE removed_ids_after_pre_rev AS
        SELECT row_id, removal_reason
        FROM removed_ids
        """
    )


def create_post2012_xc_stage(con: duckdb.DuckDBPyConnection) -> None:
    split = sql_literal(SPLIT_DATE.isoformat())
    con.execute(
        f"""
        CREATE OR REPLACE TABLE removed_post2012_xc_reports AS
        SELECT
            row_id,
            'post2012_xc_report' AS removal_reason,
            80 AS reason_priority
        FROM work_window
        WHERE report_date >= DATE {split}
          AND trc_st IN ('X', 'C')
          AND row_id NOT IN (SELECT row_id FROM removed_ids_after_pre_rev)
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE post2012_xc_reports AS
        SELECT row_id AS xc_row_id
        FROM removed_post2012_xc_reports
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
          AND row_id NOT IN (SELECT row_id FROM removed_ids_after_pre_rev)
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
          AND w.row_id NOT IN (SELECT row_id FROM removed_ids_after_pre_rev)
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE removed_post2012_xc_matched_originals AS
        SELECT DISTINCT
            original_row_id AS row_id,
            'post2012_xc_matched_original' AS removal_reason,
            90 AS reason_priority
        FROM post2012_xc_match_pairs
        """
    )
    deduplicate_removed_ids(
        con,
        "removed_ids_after_post_xc",
        """
        SELECT r.row_id, r.removal_reason, 10 AS reason_priority
        FROM removed_ids_after_pre_rev r
        WHERE r.removal_reason = 'blank_or_null_cusip_id'
        UNION ALL
        SELECT r.row_id, r.removal_reason, 20 AS reason_priority
        FROM removed_ids_after_pre_rev r
        WHERE r.removal_reason = 'pre2012_c_report'
        UNION ALL
        SELECT r.row_id, r.removal_reason, 30 AS reason_priority
        FROM removed_ids_after_pre_rev r
        WHERE r.removal_reason = 'pre2012_w_report_removed_if_later_corrected_or_cancelled'
        UNION ALL
        SELECT r.row_id, r.removal_reason, 40 AS reason_priority
        FROM removed_ids_after_pre_rev r
        WHERE r.removal_reason = 'pre2012_c_matched_original'
        UNION ALL
        SELECT r.row_id, r.removal_reason, 50 AS reason_priority
        FROM removed_ids_after_pre_rev r
        WHERE r.removal_reason = 'pre2012_w_matched_original'
        UNION ALL
        SELECT r.row_id, r.removal_reason, 60 AS reason_priority
        FROM removed_ids_after_pre_rev r
        WHERE r.removal_reason = 'pre2012_reversal_report'
        UNION ALL
        SELECT r.row_id, r.removal_reason, 70 AS reason_priority
        FROM removed_ids_after_pre_rev r
        WHERE r.removal_reason = 'pre2012_reversal_matched_original'
        UNION ALL
        SELECT row_id, removal_reason, reason_priority
        FROM removed_post2012_xc_reports
        UNION ALL
        SELECT row_id, removal_reason, reason_priority
        FROM removed_post2012_xc_matched_originals
        """,
    )


def create_post2012_y_stage(con: duckdb.DuckDBPyConnection) -> None:
    split = sql_literal(SPLIT_DATE.isoformat())
    con.execute(
        f"""
        CREATE OR REPLACE TABLE removed_post2012_y_reports AS
        SELECT
            row_id,
            'post2012_y_report' AS removal_reason,
            100 AS reason_priority
        FROM work_window
        WHERE report_date >= DATE {split}
          AND trc_st = 'Y'
          AND row_id NOT IN (SELECT row_id FROM removed_ids_after_post_xc)
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE post2012_y_reports AS
        SELECT row_id AS y_row_id
        FROM removed_post2012_y_reports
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
          AND row_id NOT IN (SELECT row_id FROM removed_ids_after_post_xc)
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
          AND w.row_id NOT IN (SELECT row_id FROM removed_ids_after_post_xc)
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE removed_post2012_y_matched_originals AS
        SELECT DISTINCT
            original_row_id AS row_id,
            'post2012_y_matched_original' AS removal_reason,
            110 AS reason_priority
        FROM post2012_y_match_pairs
        """
    )
    deduplicate_removed_ids(
        con,
        "removed_ids",
        """
        SELECT r.row_id, r.removal_reason, 10 AS reason_priority
        FROM removed_ids_after_post_xc r
        WHERE r.removal_reason = 'blank_or_null_cusip_id'
        UNION ALL
        SELECT r.row_id, r.removal_reason, 20 AS reason_priority
        FROM removed_ids_after_post_xc r
        WHERE r.removal_reason = 'pre2012_c_report'
        UNION ALL
        SELECT r.row_id, r.removal_reason, 30 AS reason_priority
        FROM removed_ids_after_post_xc r
        WHERE r.removal_reason = 'pre2012_w_report_removed_if_later_corrected_or_cancelled'
        UNION ALL
        SELECT r.row_id, r.removal_reason, 40 AS reason_priority
        FROM removed_ids_after_post_xc r
        WHERE r.removal_reason = 'pre2012_c_matched_original'
        UNION ALL
        SELECT r.row_id, r.removal_reason, 50 AS reason_priority
        FROM removed_ids_after_post_xc r
        WHERE r.removal_reason = 'pre2012_w_matched_original'
        UNION ALL
        SELECT r.row_id, r.removal_reason, 60 AS reason_priority
        FROM removed_ids_after_post_xc r
        WHERE r.removal_reason = 'pre2012_reversal_report'
        UNION ALL
        SELECT r.row_id, r.removal_reason, 70 AS reason_priority
        FROM removed_ids_after_post_xc r
        WHERE r.removal_reason = 'pre2012_reversal_matched_original'
        UNION ALL
        SELECT r.row_id, r.removal_reason, 80 AS reason_priority
        FROM removed_ids_after_post_xc r
        WHERE r.removal_reason = 'post2012_xc_report'
        UNION ALL
        SELECT r.row_id, r.removal_reason, 90 AS reason_priority
        FROM removed_ids_after_post_xc r
        WHERE r.removal_reason = 'post2012_xc_matched_original'
        UNION ALL
        SELECT row_id, removal_reason, reason_priority
        FROM removed_post2012_y_reports
        UNION ALL
        SELECT row_id, removal_reason, reason_priority
        FROM removed_post2012_y_matched_originals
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
        "removed_ids_after_w",
        load_start,
        load_end,
        output_start,
        output_end,
    )
    create_one_stage_count(
        con,
        "stage_count_reversal",
        "pre2012_reversal",
        "removed_ids_after_w",
        "removed_ids_after_pre_rev",
        load_start,
        load_end,
        output_start,
        output_end,
    )
    create_one_stage_count(
        con,
        "stage_count_xc",
        "post2012_xc_cancellation_correction",
        "removed_ids_after_pre_rev",
        "removed_ids_after_post_xc",
        load_start,
        load_end,
        output_start,
        output_end,
    )
    create_one_stage_count(
        con,
        "stage_count_y",
        "post2012_y_reversal",
        "removed_ids_after_post_xc",
        "removed_ids",
        load_start,
        load_end,
        output_start,
        output_end,
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE unified_error_filter_stage_counts AS
        SELECT * FROM stage_count_blank
        UNION ALL
        SELECT * FROM stage_count_c
        UNION ALL
        SELECT * FROM stage_count_w
        UNION ALL
        SELECT * FROM stage_count_reversal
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
        CREATE OR REPLACE TABLE unified_error_filter_removed_counts_by_reason AS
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
                count(p.original_row_id) FILTER (
                    WHERE s.sample_name = 'loaded_buffer' OR {x_target_filter}
                ) AS n_matched_original_rows,
                count(DISTINCT p.original_row_id) FILTER (
                    WHERE s.sample_name = 'loaded_buffer' OR {x_target_filter}
                ) AS n_distinct_matched_original_row_ids
            FROM samples s
            LEFT JOIN {qident(match_pair_table)} p
              ON TRUE
            LEFT JOIN work_window x
              ON x.row_id = p.{qident(report_id_column)}
            GROUP BY sample_name
        ),
        multi_original_counts AS (
            SELECT
                sample_name,
                count(m.original_row_id) FILTER (
                    WHERE s.sample_name = 'loaded_buffer'
                       OR (s.sample_name = 'target_window' AND m.in_target_window)
                ) AS n_original_row_ids_matched_more_than_once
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


def create_reversal_unmatched_diagnostics(
    con: duckdb.DuckDBPyConnection, output_start: date, output_end: date
) -> None:
    target_start = sql_literal(output_start.isoformat())
    target_end = sql_literal(output_end.isoformat())
    con.execute(
        f"""
        CREATE OR REPLACE TABLE pre2012_reversal_unmatched_reports AS
        SELECT
            w.row_id AS reversal_row_id,
            w.cusip_id,
            w.bond_sym_id,
            w.trd_exctn_dt,
            w.trd_exctn_tm,
            w.trd_rpt_dt,
            w.trd_rpt_tm,
            w.asof_cd,
            w.trc_st,
            w.msg_seq_nb,
            w.orig_msg_seq_nb,
            w.entrd_vol_qt,
            w.rptd_pr,
            w.rpt_side_cd,
            w.cntra_mp_id
        FROM work_window w
        JOIN reversal_report_match_counts m
          ON w.row_id = m.report_row_id
        WHERE m.n_matched_original_rows = 0
          AND w.trd_exctn_dt >= {target_start}
          AND w.trd_exctn_dt < {target_end}
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_reversal_unmatched_diagnostics AS
        SELECT
            r.reversal_row_id,
            r.cusip_id,
            r.bond_sym_id,
            r.trd_exctn_dt,
            r.trd_exctn_tm,
            r.trd_rpt_dt,
            r.trd_rpt_tm,
            r.asof_cd,
            r.trc_st,
            r.msg_seq_nb,
            r.orig_msg_seq_nb,
            r.entrd_vol_qt,
            r.rptd_pr,
            r.rpt_side_cd,
            r.cntra_mp_id,
            EXISTS (
                SELECT 1
                FROM pre2012_reversal_candidate_pool o
                WHERE o.cusip_id = r.cusip_id
                  AND o.trd_exctn_dt = r.trd_exctn_dt
                  AND o.trd_exctn_dt < r.trd_rpt_dt
            ) AS candidate_on_cusip_id_date,
            EXISTS (
                SELECT 1
                FROM pre2012_reversal_candidate_pool o
                WHERE o.cusip_id = r.cusip_id
                  AND o.trd_exctn_dt = r.trd_exctn_dt
                  AND o.trd_exctn_tm = r.trd_exctn_tm
                  AND o.trd_exctn_dt < r.trd_rpt_dt
            ) AS candidate_on_cusip_id_date_time,
            EXISTS (
                SELECT 1
                FROM pre2012_reversal_candidate_pool o
                WHERE o.cusip_id = r.cusip_id
                  AND o.trd_exctn_dt = r.trd_exctn_dt
                  AND o.trd_exctn_tm = r.trd_exctn_tm
                  AND o.rptd_pr = r.rptd_pr
                  AND o.trd_exctn_dt < r.trd_rpt_dt
            ) AS candidate_on_cusip_id_date_time_price,
            EXISTS (
                SELECT 1
                FROM pre2012_reversal_candidate_pool o
                WHERE o.cusip_id = r.cusip_id
                  AND o.trd_exctn_dt = r.trd_exctn_dt
                  AND o.trd_exctn_tm = r.trd_exctn_tm
                  AND o.rptd_pr = r.rptd_pr
                  AND o.entrd_vol_qt = r.entrd_vol_qt
                  AND o.trd_exctn_dt < r.trd_rpt_dt
            ) AS candidate_on_cusip_id_date_time_price_volume,
            EXISTS (
                SELECT 1
                FROM pre2012_reversal_candidate_pool o
                WHERE o.cusip_id = r.cusip_id
                  AND o.trd_exctn_dt = r.trd_exctn_dt
                  AND o.trd_exctn_tm = r.trd_exctn_tm
                  AND o.rptd_pr = r.rptd_pr
                  AND o.entrd_vol_qt = r.entrd_vol_qt
                  AND o.rpt_side_cd = r.rpt_side_cd
                  AND o.cntra_mp_id = r.cntra_mp_id
                  AND o.trd_exctn_dt < r.trd_rpt_dt
            ) AS candidate_on_full_canonical_sas_keys,
            EXISTS (
                SELECT 1
                FROM work_window o
                JOIN removed_ids_after_w prior
                  ON prior.row_id = o.row_id
                WHERE o.cusip_id = r.cusip_id
                  AND o.trd_exctn_dt = r.trd_exctn_dt
                  AND o.trd_exctn_tm = r.trd_exctn_tm
                  AND o.rptd_pr = r.rptd_pr
                  AND o.entrd_vol_qt = r.entrd_vol_qt
                  AND o.rpt_side_cd = r.rpt_side_cd
                  AND o.cntra_mp_id = r.cntra_mp_id
                  AND o.trd_exctn_dt < r.trd_rpt_dt
            ) AS candidate_removed_by_prior_cw_stage
        FROM pre2012_reversal_unmatched_reports r
        ORDER BY r.trd_exctn_dt, r.trd_exctn_tm, r.reversal_row_id
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_reversal_unmatched_mismatch_detail AS
        SELECT
            r.reversal_row_id,
            o.row_id AS candidate_row_id,
            r.rptd_pr AS reversal_rptd_pr,
            o.rptd_pr AS candidate_rptd_pr,
            r.entrd_vol_qt AS reversal_entrd_vol_qt,
            o.entrd_vol_qt AS candidate_entrd_vol_qt,
            r.rpt_side_cd AS reversal_rpt_side_cd,
            o.rpt_side_cd AS candidate_rpt_side_cd,
            r.cntra_mp_id AS reversal_cntra_mp_id,
            o.cntra_mp_id AS candidate_cntra_mp_id,
            r.rptd_pr IS NOT DISTINCT FROM o.rptd_pr AS rptd_pr_exact_match,
            r.entrd_vol_qt IS NOT DISTINCT FROM o.entrd_vol_qt
                AS entrd_vol_qt_exact_match,
            r.rpt_side_cd IS NOT DISTINCT FROM o.rpt_side_cd
                AS rpt_side_cd_exact_match,
            r.cntra_mp_id IS NOT DISTINCT FROM o.cntra_mp_id
                AS cntra_mp_id_exact_match,
            coalesce(
                try_cast(nullif(r.rptd_pr, '') AS DOUBLE)
                = try_cast(nullif(o.rptd_pr, '') AS DOUBLE),
                FALSE
            ) AS rptd_pr_numeric_match,
            coalesce(
                try_cast(nullif(r.entrd_vol_qt, '') AS DOUBLE)
                = try_cast(nullif(o.entrd_vol_qt, '') AS DOUBLE),
                FALSE
            ) AS entrd_vol_qt_numeric_match,
            coalesce(
                upper(trim(r.rpt_side_cd)) = upper(trim(o.rpt_side_cd)),
                FALSE
            ) AS rpt_side_cd_trim_upper_match,
            coalesce(
                upper(trim(r.cntra_mp_id)) = upper(trim(o.cntra_mp_id)),
                FALSE
            ) AS cntra_mp_id_trim_upper_match
        FROM pre2012_reversal_unmatched_reports r
        JOIN pre2012_reversal_candidate_pool o
          ON o.cusip_id = r.cusip_id
         AND o.trd_exctn_dt = r.trd_exctn_dt
         AND o.trd_exctn_tm = r.trd_exctn_tm
         AND o.trd_exctn_dt < r.trd_rpt_dt
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_reversal_unmatched_diagnostics_summary AS
        WITH mismatch_patterns AS (
            SELECT
                CASE
                    WHEN rptd_pr_numeric_match
                     AND entrd_vol_qt_numeric_match
                     AND rpt_side_cd_trim_upper_match
                     AND cntra_mp_id_trim_upper_match
                        THEN 'no mismatch after numeric/string normalization'
                    WHEN NOT rptd_pr_numeric_match
                     AND entrd_vol_qt_numeric_match
                     AND rpt_side_cd_trim_upper_match
                     AND cntra_mp_id_trim_upper_match
                        THEN 'price mismatch'
                    WHEN rptd_pr_numeric_match
                     AND NOT entrd_vol_qt_numeric_match
                     AND rpt_side_cd_trim_upper_match
                     AND cntra_mp_id_trim_upper_match
                        THEN 'volume mismatch'
                    WHEN rptd_pr_numeric_match
                     AND entrd_vol_qt_numeric_match
                     AND NOT rpt_side_cd_trim_upper_match
                     AND cntra_mp_id_trim_upper_match
                        THEN 'side mismatch'
                    WHEN rptd_pr_numeric_match
                     AND entrd_vol_qt_numeric_match
                     AND rpt_side_cd_trim_upper_match
                     AND NOT cntra_mp_id_trim_upper_match
                        THEN 'contra-party mismatch'
                    ELSE 'multiple mismatches'
                END AS metric,
                reversal_row_id
            FROM pre2012_reversal_unmatched_mismatch_detail
        )
        SELECT
            metric,
            n_reports,
            n_candidate_pairs
        FROM (
            SELECT
                'unmatched_reversal_reports' AS metric,
                count(*) AS n_reports,
                NULL::BIGINT AS n_candidate_pairs
            FROM pre2012_reversal_unmatched_diagnostics
            UNION ALL
            SELECT
                'unmatched_with_candidate_on_cusip_id_date',
                count(*) FILTER (WHERE candidate_on_cusip_id_date),
                NULL::BIGINT
            FROM pre2012_reversal_unmatched_diagnostics
            UNION ALL
            SELECT
                'unmatched_with_candidate_on_cusip_id_date_time',
                count(*) FILTER (WHERE candidate_on_cusip_id_date_time),
                NULL::BIGINT
            FROM pre2012_reversal_unmatched_diagnostics
            UNION ALL
            SELECT
                'unmatched_with_candidate_on_cusip_id_date_time_price',
                count(*) FILTER (WHERE candidate_on_cusip_id_date_time_price),
                NULL::BIGINT
            FROM pre2012_reversal_unmatched_diagnostics
            UNION ALL
            SELECT
                'unmatched_with_candidate_on_cusip_id_date_time_price_volume',
                count(*) FILTER (WHERE candidate_on_cusip_id_date_time_price_volume),
                NULL::BIGINT
            FROM pre2012_reversal_unmatched_diagnostics
            UNION ALL
            SELECT
                'unmatched_with_candidate_on_full_canonical_sas_keys',
                count(*) FILTER (WHERE candidate_on_full_canonical_sas_keys),
                NULL::BIGINT
            FROM pre2012_reversal_unmatched_diagnostics
            UNION ALL
            SELECT
                'unmatched_where_candidate_removed_by_prior_cw_stage',
                count(*) FILTER (WHERE candidate_removed_by_prior_cw_stage),
                NULL::BIGINT
            FROM pre2012_reversal_unmatched_diagnostics
            UNION ALL
            SELECT
                'unmatched_with_no_candidate_on_cusip_id_date',
                count(*) FILTER (WHERE NOT candidate_on_cusip_id_date),
                NULL::BIGINT
            FROM pre2012_reversal_unmatched_diagnostics
            UNION ALL
            SELECT
                'mismatch_pattern_' || metric,
                count(DISTINCT reversal_row_id),
                count(*)
            FROM mismatch_patterns
            GROUP BY metric
        )
        ORDER BY metric
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_reversal_unmatched_mismatch_summary AS
        SELECT *
        FROM pre2012_reversal_unmatched_diagnostics_summary
        WHERE starts_with(metric, 'mismatch_pattern_')
        ORDER BY n_candidate_pairs DESC NULLS LAST, metric
        """
    )


def create_reversal_unmatched_reports_sample(
    con: duckdb.DuckDBPyConnection,
) -> None:
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_reversal_unmatched_reports_sample AS
        SELECT
            reversal_row_id AS row_id,
            cusip_id,
            bond_sym_id,
            trd_exctn_dt,
            trd_exctn_tm,
            trd_rpt_dt,
            trd_rpt_tm,
            asof_cd,
            trc_st,
            msg_seq_nb,
            orig_msg_seq_nb,
            entrd_vol_qt,
            rptd_pr,
            rpt_side_cd,
            cntra_mp_id
        FROM pre2012_reversal_unmatched_reports
        ORDER BY trd_exctn_dt, trd_exctn_tm, reversal_row_id
        LIMIT 100
        """
    )


def create_reversal_full_key_unselected_diagnostics(
    con: duckdb.DuckDBPyConnection, output_start: date, output_end: date
) -> None:
    target_start = sql_literal(output_start.isoformat())
    target_end = sql_literal(output_end.isoformat())
    group_expr_r = (
        "coalesce(r.cusip_id, '<null>') || '|' || "
        "coalesce(r.trd_exctn_dt, '<null>') || '|' || "
        "coalesce(r.trd_exctn_tm, '<null>') || '|' || "
        "coalesce(r.rptd_pr, '<null>') || '|' || "
        "coalesce(r.entrd_vol_qt, '<null>') || '|' || "
        "coalesce(r.rpt_side_cd, '<null>') || '|' || "
        "coalesce(r.cntra_mp_id, '<null>')"
    )
    group_expr_o = (
        "coalesce(o.cusip_id, '<null>') || '|' || "
        "coalesce(o.trd_exctn_dt, '<null>') || '|' || "
        "coalesce(o.trd_exctn_tm, '<null>') || '|' || "
        "coalesce(o.rptd_pr, '<null>') || '|' || "
        "coalesce(o.entrd_vol_qt, '<null>') || '|' || "
        "coalesce(o.rpt_side_cd, '<null>') || '|' || "
        "coalesce(o.cntra_mp_id, '<null>')"
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE pre2012_reversal_target_reversal_rank AS
        SELECT
            r.reversal_row_id,
            {group_expr_r} AS reversal_group_key,
            row_number() OVER (
                PARTITION BY
                    r.cusip_id,
                    r.trd_exctn_dt,
                    r.trd_exctn_tm,
                    r.rptd_pr,
                    r.entrd_vol_qt,
                    r.rpt_side_cd,
                    r.cntra_mp_id
                ORDER BY r.reversal_row_id
            ) AS selection_rank_of_this_reversal
        FROM pre2012_reversal_reports r
        WHERE r.trd_exctn_dt >= {target_start}
          AND r.trd_exctn_dt < {target_end}
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE pre2012_reversal_all_candidate_rank AS
        SELECT
            o.row_id AS candidate_original_row_id,
            {group_expr_o} AS reversal_group_key,
            row_number() OVER (
                PARTITION BY
                    o.cusip_id,
                    o.trd_exctn_dt,
                    o.trd_exctn_tm,
                    o.rptd_pr,
                    o.entrd_vol_qt,
                    o.rpt_side_cd,
                    o.cntra_mp_id
                ORDER BY o.row_id
            ) AS selection_rank_of_this_candidate
        FROM work_window o
        WHERE o.report_date < DATE {sql_literal(SPLIT_DATE.isoformat())}
          AND (o.asof_cd IS NULL OR o.asof_cd <> 'R')
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE pre2012_reversal_group_reversal_counts AS
        SELECT
            {group_expr_r} AS group_key,
            count(DISTINCT r.reversal_row_id) AS n_reversal_reports,
            min(r.trd_rpt_dt) AS min_reversal_report_date,
            max(r.trd_rpt_dt) AS max_reversal_report_date
        FROM pre2012_reversal_reports r
        WHERE r.trd_exctn_dt >= {target_start}
          AND r.trd_exctn_dt < {target_end}
        GROUP BY group_key
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE pre2012_reversal_group_candidate_counts AS
        SELECT
            {group_expr_o} AS group_key,
            count(DISTINCT o.row_id) AS n_original_candidates
        FROM pre2012_reversal_candidate_pool o
        GROUP BY group_key
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_reversal_group_selected_counts AS
        SELECT
            ranks.reversal_group_key AS group_key,
            count(*) AS n_selected_pairs
        FROM pre2012_reversal_match_pairs p
        JOIN pre2012_reversal_target_reversal_rank ranks
          ON ranks.reversal_row_id = p.reversal_row_id
        GROUP BY ranks.reversal_group_key
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_reversal_group_unmatched_counts AS
        SELECT
            ranks.reversal_group_key AS group_key,
            count(DISTINCT unmatched.reversal_row_id)
                AS n_unmatched_reversal_reports
        FROM pre2012_reversal_unmatched_reports unmatched
        JOIN pre2012_reversal_target_reversal_rank ranks
          ON ranks.reversal_row_id = unmatched.reversal_row_id
        GROUP BY ranks.reversal_group_key
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_reversal_nodupkey_group_summary_base AS
        SELECT
            reversals.group_key,
            reversals.n_reversal_reports,
            coalesce(candidates.n_original_candidates, 0) AS n_original_candidates,
            coalesce(selected.n_selected_pairs, 0) AS n_selected_pairs,
            coalesce(unmatched.n_unmatched_reversal_reports, 0)
                AS n_unmatched_reversal_reports,
            0::BIGINT AS n_unselected_full_key_candidates,
            reversals.min_reversal_report_date,
            reversals.max_reversal_report_date
        FROM pre2012_reversal_group_reversal_counts reversals
        LEFT JOIN pre2012_reversal_group_candidate_counts candidates
          ON candidates.group_key = reversals.group_key
        LEFT JOIN pre2012_reversal_group_selected_counts selected
          ON selected.group_key = reversals.group_key
        LEFT JOIN pre2012_reversal_group_unmatched_counts unmatched
          ON unmatched.group_key = reversals.group_key
        WHERE coalesce(unmatched.n_unmatched_reversal_reports, 0) > 0
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE pre2012_reversal_full_key_unselected_detail AS
        WITH candidate_pairs AS (
            SELECT
                r.reversal_row_id,
                r.cusip_id,
                r.bond_sym_id,
                r.trd_exctn_dt,
                r.trd_exctn_tm,
                r.trd_rpt_dt,
                r.trd_rpt_tm,
                r.asof_cd,
                r.msg_seq_nb,
                r.orig_msg_seq_nb,
                r.rptd_pr,
                r.entrd_vol_qt,
                r.rpt_side_cd,
                r.cntra_mp_id,
                o.row_id AS candidate_original_row_id,
                o.trc_st AS candidate_original_trc_st,
                o.asof_cd AS candidate_original_asof_cd,
                o.msg_seq_nb AS candidate_original_msg_seq_nb,
                o.orig_msg_seq_nb AS candidate_original_orig_msg_seq_nb,
                o.trd_exctn_dt AS candidate_original_trd_exctn_dt,
                o.trd_exctn_tm AS candidate_original_trd_exctn_tm,
                o.trd_rpt_dt AS candidate_original_trd_rpt_dt,
                o.trd_rpt_tm AS candidate_original_trd_rpt_tm,
                o.rptd_pr AS candidate_original_rptd_pr,
                o.entrd_vol_qt AS candidate_original_entrd_vol_qt,
                o.rpt_side_cd AS candidate_original_rpt_side_cd,
                o.cntra_mp_id AS candidate_original_cntra_mp_id
            FROM pre2012_reversal_unmatched_reports r
            JOIN work_window o
              ON o.cusip_id = r.cusip_id
             AND o.trd_exctn_dt = r.trd_exctn_dt
             AND o.trd_exctn_tm = r.trd_exctn_tm
             AND o.rptd_pr = r.rptd_pr
             AND o.entrd_vol_qt = r.entrd_vol_qt
             AND o.rpt_side_cd = r.rpt_side_cd
             AND o.cntra_mp_id = r.cntra_mp_id
             AND o.trd_exctn_dt < r.trd_rpt_dt
            WHERE o.report_date < DATE {sql_literal(SPLIT_DATE.isoformat())}
              AND (o.asof_cd IS NULL OR o.asof_cd <> 'R')
              AND EXISTS (
                  SELECT 1
                  FROM pre2012_reversal_candidate_pool available
                  WHERE available.cusip_id = r.cusip_id
                    AND available.trd_exctn_dt = r.trd_exctn_dt
                    AND available.trd_exctn_tm = r.trd_exctn_tm
                    AND available.rptd_pr = r.rptd_pr
                    AND available.entrd_vol_qt = r.entrd_vol_qt
                    AND available.rpt_side_cd = r.rpt_side_cd
                    AND available.cntra_mp_id = r.cntra_mp_id
                    AND available.trd_exctn_dt < r.trd_rpt_dt
              )
        ),
        selected_for_candidate AS (
            SELECT
                original_row_id AS candidate_original_row_id,
                min(reversal_row_id) AS selected_reversal_row_id_if_any
            FROM pre2012_reversal_match_pairs
            GROUP BY original_row_id
        )
        SELECT
            pairs.reversal_row_id,
            pairs.cusip_id,
            pairs.bond_sym_id,
            pairs.trd_exctn_dt,
            pairs.trd_exctn_tm,
            pairs.trd_rpt_dt,
            pairs.trd_rpt_tm,
            pairs.asof_cd,
            pairs.msg_seq_nb,
            pairs.orig_msg_seq_nb,
            pairs.rptd_pr,
            pairs.entrd_vol_qt,
            pairs.rpt_side_cd,
            pairs.cntra_mp_id,
            pairs.candidate_original_row_id,
            pairs.candidate_original_trc_st,
            pairs.candidate_original_asof_cd,
            pairs.candidate_original_msg_seq_nb,
            pairs.candidate_original_orig_msg_seq_nb,
            pairs.candidate_original_trd_exctn_dt,
            pairs.candidate_original_trd_exctn_tm,
            pairs.candidate_original_trd_rpt_dt,
            pairs.candidate_original_trd_rpt_tm,
            pairs.candidate_original_rptd_pr,
            pairs.candidate_original_entrd_vol_qt,
            pairs.candidate_original_rpt_side_cd,
            pairs.candidate_original_cntra_mp_id,
            selected.selected_reversal_row_id_if_any IS NOT NULL
              AND selected.selected_reversal_row_id_if_any <> pairs.reversal_row_id
                AS candidate_was_selected_by_another_reversal,
            selected.selected_reversal_row_id_if_any,
            prior.row_id IS NOT NULL AS candidate_removed_by_prior_cw_stage,
            reversal_rank.reversal_group_key,
            group_summary.n_reversal_reports AS n_reversal_reports_in_group,
            group_summary.n_original_candidates AS n_original_candidates_in_group,
            group_summary.n_selected_pairs AS n_selected_pairs_in_group,
            reversal_rank.selection_rank_of_this_reversal,
            candidate_rank.selection_rank_of_this_candidate,
            CASE
                WHEN prior.row_id IS NOT NULL
                    THEN 'candidate removed by prior C/W stage'
                WHEN selected.selected_reversal_row_id_if_any IS NOT NULL
                 AND selected.selected_reversal_row_id_if_any <> pairs.reversal_row_id
                    THEN 'candidate already selected by another reversal'
                WHEN group_summary.n_reversal_reports > group_summary.n_original_candidates
                    THEN 'group has more reversals than available originals'
                WHEN prior.row_id IS NULL
                 AND selected.selected_reversal_row_id_if_any IS NULL
                    THEN 'excluded by SAS sort/nodupkey order'
                ELSE 'other/unknown'
            END AS reason_not_selected
        FROM candidate_pairs pairs
        JOIN pre2012_reversal_target_reversal_rank reversal_rank
          ON reversal_rank.reversal_row_id = pairs.reversal_row_id
        JOIN pre2012_reversal_all_candidate_rank candidate_rank
          ON candidate_rank.candidate_original_row_id = pairs.candidate_original_row_id
        JOIN pre2012_reversal_nodupkey_group_summary_base group_summary
          ON group_summary.group_key = reversal_rank.reversal_group_key
        LEFT JOIN selected_for_candidate selected
          ON selected.candidate_original_row_id = pairs.candidate_original_row_id
        LEFT JOIN removed_ids_after_w prior
          ON prior.row_id = pairs.candidate_original_row_id
        ORDER BY
            pairs.trd_exctn_dt,
            pairs.trd_exctn_tm,
            pairs.reversal_row_id,
            pairs.candidate_original_row_id
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_reversal_nodupkey_group_summary AS
        SELECT
            group_summary.group_key,
            group_summary.n_reversal_reports,
            group_summary.n_original_candidates,
            group_summary.n_selected_pairs,
            group_summary.n_unmatched_reversal_reports,
            coalesce(unselected.n_unselected_full_key_candidates, 0)
                AS n_unselected_full_key_candidates,
            group_summary.min_reversal_report_date,
            group_summary.max_reversal_report_date
        FROM pre2012_reversal_nodupkey_group_summary_base group_summary
        LEFT JOIN (
            SELECT
                reversal_group_key AS group_key,
                count(DISTINCT candidate_original_row_id)
                    AS n_unselected_full_key_candidates
            FROM pre2012_reversal_full_key_unselected_detail
            GROUP BY reversal_group_key
        ) unselected
          ON unselected.group_key = group_summary.group_key
        ORDER BY
            n_unmatched_reversal_reports DESC,
            n_unselected_full_key_candidates DESC,
            group_key
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_reversal_unselected_reason_summary AS
        SELECT
            reason_not_selected,
            count(*) AS n_candidate_pairs,
            count(DISTINCT reversal_row_id) AS n_reversal_reports,
            count(DISTINCT candidate_original_row_id) AS n_candidate_original_rows
        FROM pre2012_reversal_full_key_unselected_detail
        GROUP BY reason_not_selected
        ORDER BY n_candidate_pairs DESC, reason_not_selected
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE pre2012_reversal_group_cardinality_summary AS
        WITH target_reversal_groups AS (
            SELECT
                {group_expr_r} AS group_key,
                count(DISTINCT r.reversal_row_id) AS n_reversal_reports,
                min(r.trd_rpt_dt) AS min_reversal_report_date,
                max(r.trd_rpt_dt) AS max_reversal_report_date
            FROM pre2012_reversal_reports r
            WHERE r.trd_exctn_dt >= {target_start}
              AND r.trd_exctn_dt < {target_end}
            GROUP BY group_key
        ),
        all_candidate_counts AS (
            SELECT
                {group_expr_r} AS group_key,
                count(DISTINCT o.row_id) AS n_original_candidates
            FROM pre2012_reversal_reports r
            JOIN work_window o
              ON o.cusip_id = r.cusip_id
             AND o.trd_exctn_dt = r.trd_exctn_dt
             AND o.trd_exctn_tm = r.trd_exctn_tm
             AND o.rptd_pr = r.rptd_pr
             AND o.entrd_vol_qt = r.entrd_vol_qt
             AND o.rpt_side_cd = r.rpt_side_cd
             AND o.cntra_mp_id = r.cntra_mp_id
             AND o.trd_exctn_dt < r.trd_rpt_dt
            WHERE r.trd_exctn_dt >= {target_start}
              AND r.trd_exctn_dt < {target_end}
              AND o.report_date < DATE {sql_literal(SPLIT_DATE.isoformat())}
              AND (o.asof_cd IS NULL OR o.asof_cd <> 'R')
            GROUP BY group_key
        ),
        prior_removed_counts AS (
            SELECT
                {group_expr_r} AS group_key,
                count(DISTINCT o.row_id) AS n_candidates_removed_by_prior_cw
            FROM pre2012_reversal_reports r
            JOIN work_window o
              ON o.cusip_id = r.cusip_id
             AND o.trd_exctn_dt = r.trd_exctn_dt
             AND o.trd_exctn_tm = r.trd_exctn_tm
             AND o.rptd_pr = r.rptd_pr
             AND o.entrd_vol_qt = r.entrd_vol_qt
             AND o.rpt_side_cd = r.rpt_side_cd
             AND o.cntra_mp_id = r.cntra_mp_id
             AND o.trd_exctn_dt < r.trd_rpt_dt
            JOIN removed_ids_after_w prior
              ON prior.row_id = o.row_id
            WHERE r.trd_exctn_dt >= {target_start}
              AND r.trd_exctn_dt < {target_end}
              AND o.report_date < DATE {sql_literal(SPLIT_DATE.isoformat())}
              AND (o.asof_cd IS NULL OR o.asof_cd <> 'R')
            GROUP BY group_key
        ),
        available_counts AS (
            SELECT
                {group_expr_r} AS group_key,
                count(DISTINCT o.row_id)
                    AS n_available_original_candidates_after_prior_cw
            FROM pre2012_reversal_reports r
            JOIN pre2012_reversal_candidate_pool o
              ON o.cusip_id = r.cusip_id
             AND o.trd_exctn_dt = r.trd_exctn_dt
             AND o.trd_exctn_tm = r.trd_exctn_tm
             AND o.rptd_pr = r.rptd_pr
             AND o.entrd_vol_qt = r.entrd_vol_qt
             AND o.rpt_side_cd = r.rpt_side_cd
             AND o.cntra_mp_id = r.cntra_mp_id
             AND o.trd_exctn_dt < r.trd_rpt_dt
            WHERE r.trd_exctn_dt >= {target_start}
              AND r.trd_exctn_dt < {target_end}
            GROUP BY group_key
        ),
        selected_counts AS (
            SELECT
                ranks.reversal_group_key AS group_key,
                count(*) AS n_selected_pairs
            FROM pre2012_reversal_match_pairs p
            JOIN pre2012_reversal_target_reversal_rank ranks
              ON ranks.reversal_row_id = p.reversal_row_id
            GROUP BY ranks.reversal_group_key
        ),
        unmatched_counts AS (
            SELECT
                ranks.reversal_group_key AS group_key,
                count(DISTINCT unmatched.reversal_row_id)
                    AS n_unmatched_reversal_reports
            FROM pre2012_reversal_unmatched_reports unmatched
            JOIN pre2012_reversal_target_reversal_rank ranks
              ON ranks.reversal_row_id = unmatched.reversal_row_id
            GROUP BY ranks.reversal_group_key
        ),
        unselected_counts AS (
            SELECT
                reversal_group_key AS group_key,
                count(*) AS n_full_key_unselected_candidate_pairs
            FROM pre2012_reversal_full_key_unselected_detail
            GROUP BY reversal_group_key
        )
        SELECT
            groups.group_key,
            groups.n_reversal_reports,
            coalesce(all_candidates.n_original_candidates, 0)
                AS n_original_candidates,
            coalesce(prior_removed.n_candidates_removed_by_prior_cw, 0)
                AS n_candidates_removed_by_prior_cw,
            coalesce(available.n_available_original_candidates_after_prior_cw, 0)
                AS n_available_original_candidates_after_prior_cw,
            coalesce(selected.n_selected_pairs, 0) AS n_selected_pairs,
            coalesce(unmatched.n_unmatched_reversal_reports, 0)
                AS n_unmatched_reversal_reports,
            coalesce(unselected.n_full_key_unselected_candidate_pairs, 0)
                AS n_full_key_unselected_candidate_pairs,
            groups.min_reversal_report_date,
            groups.max_reversal_report_date
        FROM target_reversal_groups groups
        LEFT JOIN all_candidate_counts all_candidates
          ON all_candidates.group_key = groups.group_key
        LEFT JOIN prior_removed_counts prior_removed
          ON prior_removed.group_key = groups.group_key
        LEFT JOIN available_counts available
          ON available.group_key = groups.group_key
        LEFT JOIN selected_counts selected
          ON selected.group_key = groups.group_key
        LEFT JOIN unmatched_counts unmatched
          ON unmatched.group_key = groups.group_key
        LEFT JOIN unselected_counts unselected
          ON unselected.group_key = groups.group_key
        ORDER BY
            n_unmatched_reversal_reports DESC,
            n_full_key_unselected_candidate_pairs DESC,
            groups.group_key
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_reversal_selection_problem_summary AS
        WITH unmatched_full_key AS (
            SELECT DISTINCT
                detail.reversal_row_id,
                detail.reversal_group_key
            FROM pre2012_reversal_full_key_unselected_detail detail
        ),
        joined AS (
            SELECT
                u.reversal_row_id,
                groups.group_key,
                groups.n_reversal_reports,
                groups.n_available_original_candidates_after_prior_cw,
                groups.n_selected_pairs,
                CASE
                    WHEN groups.n_reversal_reports
                       < groups.n_available_original_candidates_after_prior_cw
                        THEN groups.n_reversal_reports
                    ELSE groups.n_available_original_candidates_after_prior_cw
                END AS min_reversals_available_originals
            FROM unmatched_full_key u
            JOIN pre2012_reversal_group_cardinality_summary groups
              ON groups.group_key = u.reversal_group_key
        )
        SELECT *
        FROM (
            SELECT
                'n_reversal_reports = 1 and n_available_original_candidates_after_prior_cw = 1'
                    AS group_type,
                count(DISTINCT reversal_row_id) AS n_unmatched_reversal_reports,
                count(DISTINCT group_key) AS n_groups
            FROM joined
            WHERE n_reversal_reports = 1
              AND n_available_original_candidates_after_prior_cw = 1
            UNION ALL
            SELECT
                'n_reversal_reports = 1 and n_available_original_candidates_after_prior_cw > 1',
                count(DISTINCT reversal_row_id),
                count(DISTINCT group_key)
            FROM joined
            WHERE n_reversal_reports = 1
              AND n_available_original_candidates_after_prior_cw > 1
            UNION ALL
            SELECT
                'n_reversal_reports > 1 and n_available_original_candidates_after_prior_cw = 1',
                count(DISTINCT reversal_row_id),
                count(DISTINCT group_key)
            FROM joined
            WHERE n_reversal_reports > 1
              AND n_available_original_candidates_after_prior_cw = 1
            UNION ALL
            SELECT
                'n_reversal_reports > 1 and n_available_original_candidates_after_prior_cw > 1',
                count(DISTINCT reversal_row_id),
                count(DISTINCT group_key)
            FROM joined
            WHERE n_reversal_reports > 1
              AND n_available_original_candidates_after_prior_cw > 1
            UNION ALL
            SELECT
                'n_selected_pairs < min(n_reversal_reports, n_available_original_candidates_after_prior_cw)',
                count(DISTINCT reversal_row_id),
                count(DISTINCT group_key)
            FROM joined
            WHERE n_selected_pairs < min_reversals_available_originals
            UNION ALL
            SELECT
                'n_selected_pairs = min(n_reversal_reports, n_available_original_candidates_after_prior_cw)',
                count(DISTINCT reversal_row_id),
                count(DISTINCT group_key)
            FROM joined
            WHERE n_selected_pairs = min_reversals_available_originals
        )
        ORDER BY group_type
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE pre2012_reversal_red_flag_one_to_one_sample AS
        WITH selected_final_nodupkey_groups AS (
            SELECT
                original.trd_exctn_dt,
                reversal.bond_sym_id,
                original.trd_exctn_tm,
                original.rptd_pr,
                original.entrd_vol_qt,
                count(*) AS n_selected_pairs_in_final_nodupkey_group
            FROM pre2012_reversal_match_pairs selected
            JOIN work_window original
              ON original.row_id = selected.original_row_id
            JOIN work_window reversal
              ON reversal.row_id = selected.reversal_row_id
            GROUP BY
                original.trd_exctn_dt,
                reversal.bond_sym_id,
                original.trd_exctn_tm,
                original.rptd_pr,
                original.entrd_vol_qt
        )
        SELECT
            detail.*
        FROM pre2012_reversal_full_key_unselected_detail detail
        JOIN pre2012_reversal_group_cardinality_summary groups
          ON groups.group_key = detail.reversal_group_key
        LEFT JOIN selected_final_nodupkey_groups selected_final
          ON selected_final.trd_exctn_dt = detail.trd_exctn_dt
         AND selected_final.bond_sym_id = detail.bond_sym_id
         AND selected_final.trd_exctn_tm = detail.trd_exctn_tm
         AND selected_final.rptd_pr = detail.rptd_pr
         AND selected_final.entrd_vol_qt = detail.entrd_vol_qt
        WHERE groups.n_reversal_reports = 1
          AND groups.n_available_original_candidates_after_prior_cw = 1
          AND NOT detail.candidate_removed_by_prior_cw_stage
          AND NOT detail.candidate_was_selected_by_another_reversal
          AND coalesce(selected_final.n_selected_pairs_in_final_nodupkey_group, 0) = 0
        ORDER BY detail.trd_exctn_dt, detail.trd_exctn_tm, detail.reversal_row_id
        LIMIT 100
        """
    )


def create_post2012_y_unmatched_diagnostics(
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
                JOIN removed_ids_after_post_xc r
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


def create_2007_cross_regime_removal_audits(
    con: duckdb.DuckDBPyConnection, output_start: date, output_end: date
) -> None:
    target_start = sql_literal(output_start.isoformat())
    target_end = sql_literal(output_end.isoformat())
    split = sql_literal(SPLIT_DATE.isoformat())
    con.execute(
        f"""
        CREATE OR REPLACE TABLE unified_2007_cross_regime_removal_audit AS
        SELECT
            r.removal_reason,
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
            w.cntra_mp_id,
            CASE
                WHEN w.report_date < DATE {split} THEN 'pre2012'
                ELSE 'post2012'
            END AS report_date_regime
        FROM removed_ids r
        JOIN work_window w USING (row_id)
        WHERE w.trd_exctn_dt >= {target_start}
          AND w.trd_exctn_dt < {target_end}
          AND r.removal_reason IN (
              'post2012_xc_report',
              'post2012_xc_matched_original',
              'post2012_y_report',
              'post2012_y_matched_original'
          )
        ORDER BY r.removal_reason, w.trd_exctn_dt, w.trd_exctn_tm, w.row_id
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE unified_2007_post2012_xc_pair_audit AS
        SELECT
            xc.row_id AS xc_row_id,
            xc.cusip_id AS xc_cusip_id,
            xc.bond_sym_id AS xc_bond_sym_id,
            xc.trd_exctn_dt AS xc_trd_exctn_dt,
            xc.trd_exctn_tm AS xc_trd_exctn_tm,
            xc.trd_rpt_dt AS xc_trd_rpt_dt,
            xc.trd_rpt_tm AS xc_trd_rpt_tm,
            xc.trc_st AS xc_trc_st,
            xc.msg_seq_nb AS xc_msg_seq_nb,
            xc.orig_msg_seq_nb AS xc_orig_msg_seq_nb,
            xc.entrd_vol_qt AS xc_entrd_vol_qt,
            xc.rptd_pr AS xc_rptd_pr,
            xc.rpt_side_cd AS xc_rpt_side_cd,
            xc.cntra_mp_id AS xc_cntra_mp_id,
            CASE
                WHEN xc.report_date < DATE {split} THEN 'pre2012'
                ELSE 'post2012'
            END AS xc_report_date_regime,
            orig.row_id AS orig_row_id,
            orig.cusip_id AS orig_cusip_id,
            orig.bond_sym_id AS orig_bond_sym_id,
            orig.trd_exctn_dt AS orig_trd_exctn_dt,
            orig.trd_exctn_tm AS orig_trd_exctn_tm,
            orig.trd_rpt_dt AS orig_trd_rpt_dt,
            orig.trd_rpt_tm AS orig_trd_rpt_tm,
            orig.trc_st AS orig_trc_st,
            orig.msg_seq_nb AS orig_msg_seq_nb,
            orig.orig_msg_seq_nb AS orig_orig_msg_seq_nb,
            orig.entrd_vol_qt AS orig_entrd_vol_qt,
            orig.rptd_pr AS orig_rptd_pr,
            orig.rpt_side_cd AS orig_rpt_side_cd,
            orig.cntra_mp_id AS orig_cntra_mp_id,
            CASE
                WHEN orig.report_date < DATE {split} THEN 'pre2012'
                ELSE 'post2012'
            END AS orig_report_date_regime
        FROM post2012_xc_match_pairs p
        JOIN work_window xc
          ON xc.row_id = p.xc_row_id
        JOIN work_window orig
          ON orig.row_id = p.original_row_id
        JOIN removed_ids xc_removed
          ON xc_removed.row_id = xc.row_id
         AND xc_removed.removal_reason = 'post2012_xc_report'
        JOIN removed_ids orig_removed
          ON orig_removed.row_id = orig.row_id
         AND orig_removed.removal_reason = 'post2012_xc_matched_original'
        WHERE xc.trd_exctn_dt >= {target_start}
          AND xc.trd_exctn_dt < {target_end}
        ORDER BY xc.trd_exctn_dt, xc.trd_exctn_tm, xc.row_id, orig.row_id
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
    create_match_quality_for_stage(
        con,
        output_start,
        output_end,
        prefix="reversal",
        report_table="pre2012_reversal_reports",
        match_pair_table="pre2012_reversal_match_pairs",
        report_id_column="reversal_row_id",
        output_table="pre2012_reversal_match_quality",
    )
    create_reversal_unmatched_diagnostics(con, output_start, output_end)
    create_reversal_unmatched_reports_sample(con)
    create_reversal_full_key_unselected_diagnostics(con, output_start, output_end)
    create_match_quality_for_stage(
        con,
        output_start,
        output_end,
        prefix="xc",
        report_table="post2012_xc_reports",
        match_pair_table="post2012_xc_match_pairs",
        report_id_column="xc_row_id",
        output_table="post2012_xc_match_quality",
    )
    create_match_quality_for_stage(
        con,
        output_start,
        output_end,
        prefix="y",
        report_table="post2012_y_reports",
        match_pair_table="post2012_y_match_pairs",
        report_id_column="y_row_id",
        output_table="post2012_y_match_quality",
    )
    create_post2012_y_unmatched_diagnostics(con, output_start, output_end)
    create_2007_cross_regime_removal_audits(con, output_start, output_end)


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
        FROM unified_error_filter_stage_counts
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
        ("unified_error_filter_stage_counts", "unified_error_filter_stage_counts.csv"),
        (
            "unified_error_filter_removed_counts_by_reason",
            "unified_error_filter_removed_counts_by_reason.csv",
        ),
        ("pre2012_c_match_quality", "pre2012_c_match_quality.csv"),
        ("pre2012_w_match_quality", "pre2012_w_match_quality.csv"),
        ("pre2012_w_chain_diagnostics", "pre2012_w_chain_diagnostics.csv"),
        ("pre2012_reversal_match_quality", "pre2012_reversal_match_quality.csv"),
        (
            "pre2012_reversal_selection_old_vs_sasmerge",
            "pre2012_reversal_old_vs_sasmerge.csv",
        ),
        ("post2012_xc_match_quality", "post2012_xc_match_quality.csv"),
        ("post2012_y_match_quality", "post2012_y_match_quality.csv"),
        (
            "post2012_y_unmatched_diagnostics_summary",
            "post2012_y_unmatched_diagnostics_summary.csv",
        ),
        (
            "unified_2007_cross_regime_removal_audit",
            "unified_2007_cross_regime_removal_audit.csv",
        ),
        (
            "unified_2007_post2012_xc_pair_audit",
            "unified_2007_post2012_xc_pair_audit.csv",
        ),
    ]
    for table_name, filename in outputs:
        copy_csv(con, table_name, out_path / filename)


def write_reversal_sas_nodupkey_rule_summary(out_path: Path) -> None:
    text = """Dick-Nielsen 2014 Enhanced TRACE pre-2012 reversal nodupkey rule

Canonical source:
Jens Dick-Nielsen, "How to Clean Enhanced TRACE Data", December 3, 2014.

The pre-2012 branch first applies same-day C/W handling, producing temp_raw2.
Then reversals are identified from temp_raw2 as rows with asof_cd = 'R'; all
other rows become the candidate original pool temp_raw3.

SAS reversal report de-duplication:
proc sort data=reversal (drop = N) nodupkey;
  by trd_exctn_dt cusip_id trd_exctn_tm rptd_pr entrd_vol_qt
     rpt_side_cd cntra_mp_id trd_rpt_dt trd_rpt_tm MSG_SEQ_NB;
run;

SAS candidate sort and merge keys:
proc sort data=temp_raw3;
  by trd_exctn_dt cusip_id trd_exctn_tm rptd_pr entrd_vol_qt
     rpt_side_cd cntra_mp_id;
run;

data reversal2;
  merge temp_raw3 (in=qqq) reversal (in=qq);
  by trd_exctn_dt cusip_id trd_exctn_tm rptd_pr entrd_vol_qt
     rpt_side_cd cntra_mp_id;
  if qq=1;
  if qqq=1;
  if trd_exctn_dt < trd_rpt_dt;
run;

SAS one-to-one selection:
proc sort data=reversal2 nodupkey;
  by trd_exctn_dt bond_sym_id trd_exctn_tm rptd_pr entrd_vol_qt;
run;

The selected reversal2 rows are sorted by N and merged back to temp_raw3 by N;
matching candidate-original rows are deleted. This means a full-key candidate
may exist for an unmatched reversal but still not be selected because another
row wins the SAS sort/nodupkey ordering.

This diagnostic file is descriptive only. It does not change cleaning keys or
the selected reversal pairs.
"""
    (out_path / "pre2012_reversal_sas_nodupkey_rule_summary.txt").write_text(
        text, encoding="utf-8"
    )


def write_reversal_sas_sort_order_check(out_path: Path) -> None:
    text = """Pre-2012 reversal SAS sort/nodupkey order check

Exact SAS sort before matching reversals:
1. reversal reports:
   proc sort data=reversal (drop = N) nodupkey;
     by trd_exctn_dt cusip_id trd_exctn_tm rptd_pr entrd_vol_qt
        rpt_side_cd cntra_mp_id trd_rpt_dt trd_rpt_tm MSG_SEQ_NB;
   run;

2. candidate original rows:
   proc sort data=temp_raw3;
     by trd_exctn_dt cusip_id trd_exctn_tm rptd_pr entrd_vol_qt
        rpt_side_cd cntra_mp_id;
   run;

Exact SAS nodupkey selection after reversal merge:
   proc sort data=reversal2 nodupkey;
     by trd_exctn_dt bond_sym_id trd_exctn_tm rptd_pr entrd_vol_qt;
   run;

DuckDB implementation status:
The DuckDB code uses the same canonical matching fields, the same reversal
deduplication sort key, and the same final nodupkey BY variables.

The SAS DATA-step MERGE is represented by assigning a sequence number within
each canonical BY group after sorting reversal rows and original candidate
rows separately. Candidate originals and reversal reports are paired on:
  canonical BY variables + within-group sequence number.

The condition trd_exctn_dt < reversal.trd_rpt_dt is applied after this
sequence-based merge pair is created, matching the SAS data step.

Selection basis in the current DuckDB code:
- first rank: SAS merge sequence within canonical BY group
- second rank: SAS final nodupkey BY group:
  trd_exctn_dt, reversal bond_sym_id, trd_exctn_tm, rptd_pr, entrd_vol_qt

Tie-breaking:
- exact duplicate reversal reports are broken by reversal_row_id as a proxy for
  SAS input order
- original candidate sequence ties are broken by candidate original row_id as a
  proxy for SAS input order after sorting temp_raw3 by the canonical BY keys
- final nodupkey ties are broken by canonical merge order:
  cusip_id, rpt_side_cd, cntra_mp_id, SAS merge sequence, reversal_row_id,
  candidate original row_id

This file is diagnostic only. It documents the current translation and does
not change cleaning keys or selected reversal pairs.
"""
    (out_path / "pre2012_reversal_sas_sort_order_check.txt").write_text(
        text, encoding="utf-8"
    )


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
    logger.info(
        "Reversal matching uses trd_exctn_dt, cusip_id, trd_exctn_tm, "
        "rptd_pr, entrd_vol_qt, rpt_side_cd, cntra_mp_id, plus "
        "trd_exctn_dt < reversal trd_rpt_dt."
    )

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
        create_pre2012_reversal_stage(con, output_start, output_end)
        create_post2012_xc_stage(con)
        create_post2012_y_stage(con)
        create_stage_counts(con, load_start, load_end, output_start, output_end)
        create_removed_counts(con, output_start, output_end)
        create_audit_tables(con, output_start, output_end)

        write_final_output(con, parquet_path, output_start, output_end)
        output_audit_csvs(con, out_path)
        write_reversal_sas_nodupkey_rule_summary(out_path)
        write_reversal_sas_sort_order_check(out_path)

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
        logger.exception("Unified TRACE error-filter stage failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
