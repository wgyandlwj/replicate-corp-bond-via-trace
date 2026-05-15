#!/usr/bin/env python3
"""Memory-safe post-2012 X/C cancellation-correction stage for TRACE.

This script implements only the Dick-Nielsen 2014 Enhanced TRACE post-2012
X/C cancellation-correction stage. It does not implement Y reversals,
pre-2012 C/W logic, agency/interdealer cleaning, regular-way filters, returns,
or master-data merging.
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
        description="Run only the post-2012 X/C TRACE cleaning stage."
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
        default=Path("data/cleaning_pilot/btds/post2012_xc_work.duckdb"),
    )
    parser.add_argument(
        "--temp-dir",
        type=Path,
        default=Path("/tmp/trace_post2012_xc_duckdb"),
    )
    parser.add_argument("--memory-limit", default="8GB")
    parser.add_argument("--target-year", type=int, required=True)
    parser.add_argument("--target-month", type=int, default=None)
    parser.add_argument("--buffer-months", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def setup_logging(log_dir: Path, target_year: int, target_month: int | None) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("trace_post2012_xc")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    suffix = f"{target_year}_{target_month:02d}" if target_month else str(target_year)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(
        log_dir / f"06_clean_trace_stage_post2012_xc_{suffix}.log",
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
        filename = f"trace_enhanced_btds_{target_year}_clean_post2012_xc.parquet"
    else:
        out_path = out_dir / f"year={target_year}" / f"month={target_month:02d}"
        filename = (
            f"trace_enhanced_btds_{target_year}_{target_month:02d}"
            "_clean_post2012_xc.parquet"
        )
    return out_path, out_path / filename


def fail_if_outputs_exist(out_path: Path, parquet_path: Path, overwrite: bool) -> None:
    outputs = [
        parquet_path,
        out_path / "post2012_xc_stage_counts.csv",
        out_path / "post2012_xc_removed_counts_by_reason.csv",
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


def create_post2012_xc_removed_tables(con: duckdb.DuckDBPyConnection) -> None:
    """Create removed row_id tables for Dick-Nielsen post-2012 X/C.

    Dick-Nielsen 2014 SAS, post-2012 block:
    - `trc_st in ('X','C')` goes to temp_deleteI_NEW.
    - temp_deleteI_NEW keeps `msg_seq_nb`, not `orig_msg_seq_nb`.
    - Originals are matched on CUSIP, volume, price, execution date/time,
      report side, contra party, and msg_seq_nb.
    """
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
        CREATE OR REPLACE TABLE removed_post2012_xc AS
        SELECT row_id, removal_reason FROM removed_post2012_xc_reports
        UNION ALL
        SELECT row_id, removal_reason FROM removed_post2012_xc_matched_originals
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE removed_ids AS
        SELECT row_id, min(removal_reason) AS removal_reason
        FROM removed_post2012_xc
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


def create_match_quality(
    con: duckdb.DuckDBPyConnection, output_start: date, output_end: date
) -> None:
    target_start = sql_literal(output_start.isoformat())
    target_end = sql_literal(output_end.isoformat())
    x_target_filter = f"x.trd_exctn_dt >= {target_start} AND x.trd_exctn_dt < {target_end}"
    w_target_filter = f"w.trd_exctn_dt >= {target_start} AND w.trd_exctn_dt < {target_end}"
    con.execute(
        f"""
        CREATE OR REPLACE TABLE post2012_xc_report_match_counts AS
        SELECT
            x.row_id AS xc_row_id,
            x.trd_exctn_dt,
            count(p.original_row_id) AS n_matched_original_rows
        FROM work_window x
        LEFT JOIN post2012_xc_match_pairs p
          ON x.row_id = p.xc_row_id
        WHERE x.report_date >= DATE {sql_literal(SPLIT_DATE.isoformat())}
          AND x.trc_st IN ('X', 'C')
        GROUP BY x.row_id, x.trd_exctn_dt
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE post2012_xc_original_match_counts AS
        SELECT
            original_row_id,
            count(*) AS n_xc_reports_matching_original
        FROM post2012_xc_match_pairs
        GROUP BY original_row_id
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE post2012_xc_match_quality AS
        WITH samples(sample_name) AS (
            VALUES ('loaded_buffer'), ('target_window')
        ),
        xc_counts AS (
            SELECT
                sample_name,
                count(*) AS n_xc_report_rows,
                count(*) FILTER (WHERE n_matched_original_rows > 0)
                    AS n_xc_report_rows_with_matched_original,
                count(*) FILTER (WHERE n_matched_original_rows = 0)
                    AS n_xc_report_rows_without_matched_original,
                count(*) FILTER (WHERE n_matched_original_rows > 1)
                    AS n_xc_report_row_ids_matched_more_than_once
            FROM samples s
            LEFT JOIN post2012_xc_report_match_counts x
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
            LEFT JOIN post2012_xc_match_pairs p
              ON TRUE
            LEFT JOIN work_window x
              ON x.row_id = p.xc_row_id
            WHERE s.sample_name = 'loaded_buffer'
               OR (s.sample_name = 'target_window' AND {x_target_filter})
            GROUP BY sample_name
        ),
        multi_original_counts AS (
            SELECT
                sample_name,
                count(*) AS n_original_row_ids_matched_more_than_once
            FROM samples s
            LEFT JOIN (
                SELECT
                    p.original_row_id,
                    count(*) AS n_matches,
                    bool_or({x_target_filter}) AS in_target_window
                FROM post2012_xc_match_pairs p
                JOIN work_window x
                  ON x.row_id = p.xc_row_id
                GROUP BY p.original_row_id
            ) m
              ON m.n_matches > 1
             AND (s.sample_name = 'loaded_buffer'
                  OR (s.sample_name = 'target_window' AND m.in_target_window))
            GROUP BY sample_name
        )
        SELECT
            x.sample_name,
            coalesce(x.n_xc_report_rows, 0) AS n_xc_report_rows,
            coalesce(x.n_xc_report_rows_with_matched_original, 0)
                AS n_xc_report_rows_with_matched_original,
            coalesce(x.n_xc_report_rows_without_matched_original, 0)
                AS n_xc_report_rows_without_matched_original,
            coalesce(p.n_matched_original_rows, 0) AS n_matched_original_rows,
            coalesce(p.n_distinct_matched_original_row_ids, 0)
                AS n_distinct_matched_original_row_ids,
            coalesce(m.n_original_row_ids_matched_more_than_once, 0)
                AS n_original_row_ids_matched_more_than_once,
            coalesce(x.n_xc_report_row_ids_matched_more_than_once, 0)
                AS n_xc_report_row_ids_matched_more_than_once
        FROM xc_counts x
        JOIN pair_counts p USING (sample_name)
        JOIN multi_original_counts m USING (sample_name)
        ORDER BY sample_name
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE post2012_xc_unmatched_reports_sample AS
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
        JOIN post2012_xc_report_match_counts m
          ON w.row_id = m.xc_row_id
        WHERE m.n_matched_original_rows = 0
          AND {w_target_filter}
        ORDER BY w.trd_exctn_dt, w.trd_exctn_tm, w.row_id
        LIMIT 100
        """
    )


def create_stage_counts(
    con: duckdb.DuckDBPyConnection,
    load_start: date,
    load_end: date,
    output_start: date,
    output_end: date,
) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TABLE post2012_xc_stage_counts AS
        WITH loaded_before_counts AS (
            SELECT
                count(*) AS n_rows_before,
                count(DISTINCT nullif(cusip_id, '')) AS n_unique_cusip_id_before,
                count(DISTINCT nullif(bond_sym_id, '')) AS n_unique_bond_sym_id_before
            FROM work_window
        ),
        loaded_after_counts AS (
            SELECT
                count(*) AS n_rows_after,
                count(DISTINCT nullif(w.cusip_id, '')) AS n_unique_cusip_id_after,
                count(DISTINCT nullif(w.bond_sym_id, '')) AS n_unique_bond_sym_id_after
            FROM work_window w
            JOIN keep_ids k USING (row_id)
        ),
        target_before_counts AS (
            SELECT count(*) AS target_window_rows_before_cleaning
            FROM work_window
            WHERE trd_exctn_dt >= {sql_literal(output_start.isoformat())}
              AND trd_exctn_dt < {sql_literal(output_end.isoformat())}
        ),
        target_after_counts AS (
            SELECT count(*) AS target_window_rows_after_cleaning
            FROM work_window w
            JOIN keep_ids k USING (row_id)
            WHERE w.trd_exctn_dt >= {sql_literal(output_start.isoformat())}
              AND w.trd_exctn_dt < {sql_literal(output_end.isoformat())}
        ),
        target_removed_counts AS (
            SELECT count(*) AS rows_removed_in_target_window
            FROM removed_ids r
            JOIN work_window w USING (row_id)
            WHERE w.trd_exctn_dt >= {sql_literal(output_start.isoformat())}
              AND w.trd_exctn_dt < {sql_literal(output_end.isoformat())}
        )
        SELECT
            'post2012_xc_cancellation_correction' AS stage_name,
            {sql_literal(load_start.isoformat())} AS buffer_start_date,
            {sql_literal(load_end.isoformat())} AS buffer_end_date,
            {sql_literal(output_start.isoformat())} AS target_start_date,
            {sql_literal(output_end.isoformat())} AS target_end_date,
            n_rows_before AS loaded_buffer_rows,
            target_window_rows_before_cleaning,
            n_rows_before - n_rows_after AS rows_removed_in_loaded_buffer_total,
            rows_removed_in_target_window AS rows_removed_in_target_window_total,
            target_window_rows_after_cleaning,
            n_rows_before,
            n_rows_after,
            n_rows_before - n_rows_after AS n_rows_removed,
            n_unique_cusip_id_before,
            n_unique_cusip_id_after,
            n_unique_bond_sym_id_before,
            n_unique_bond_sym_id_after
        FROM
            loaded_before_counts,
            loaded_after_counts,
            target_before_counts,
            target_after_counts,
            target_removed_counts
        """
    )


def create_removed_counts(
    con: duckdb.DuckDBPyConnection, output_start: date, output_end: date
) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TABLE post2012_xc_removed_counts_by_reason AS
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


def stage_summary(con: duckdb.DuckDBPyConnection) -> dict[str, object]:
    row = con.execute("SELECT * FROM post2012_xc_stage_counts").fetchone()
    columns = [description[0] for description in con.description]
    return dict(zip(columns, row))


def reason_summary(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    rows = con.execute(
        """
        SELECT removal_reason, rows_removed_in_target_window
        FROM post2012_xc_removed_counts_by_reason
        """
    ).fetchall()
    summary = {
        "post2012_xc_report": 0,
        "post2012_xc_matched_original": 0,
    }
    for reason, count in rows:
        summary[str(reason)] = int(count or 0)
    return summary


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
    logger.info(
        "Post-2012 X/C matching uses X/C msg_seq_nb, not orig_msg_seq_nb, per Dick-Nielsen 2014 SAS."
    )

    con = connect_duckdb(args)
    try:
        create_raw_window(con, paths, load_start, load_end)
        raw_count = scalar(con, "SELECT count(*) FROM raw_window")
        logger.info("raw_window row count: %s", raw_count)

        create_work_window(con)
        work_count = scalar(con, "SELECT count(*) FROM work_window")
        logger.info("work_window row count: %s", work_count)

        create_post2012_xc_removed_tables(con)
        create_match_quality(con, output_start, output_end)
        create_stage_counts(con, load_start, load_end, output_start, output_end)
        create_removed_counts(con, output_start, output_end)
        summary = stage_summary(con)
        reasons = reason_summary(con)

        write_final_output(con, parquet_path, output_start, output_end)
        copy_csv(
            con,
            "post2012_xc_stage_counts",
            out_path / "post2012_xc_stage_counts.csv",
        )
        copy_csv(
            con,
            "post2012_xc_removed_counts_by_reason",
            out_path / "post2012_xc_removed_counts_by_reason.csv",
        )
        copy_csv(
            con,
            "post2012_xc_match_quality",
            out_path / "post2012_xc_match_quality.csv",
        )
        copy_csv(
            con,
            "post2012_xc_unmatched_reports_sample",
            out_path / "post2012_xc_unmatched_reports_sample.csv",
        )

        runtime = time.perf_counter() - started
        output_size = parquet_path.stat().st_size if parquet_path.exists() else 0
        work_db_size = args.work_db.stat().st_size if args.work_db.exists() else 0

        print(f"loaded_buffer_rows: {summary['loaded_buffer_rows']}")
        print(
            "target_window_rows_before_cleaning: "
            f"{summary['target_window_rows_before_cleaning']}"
        )
        print(
            "post2012_xc_report removals in target window: "
            f"{reasons['post2012_xc_report']}"
        )
        print(
            "post2012_xc_matched_original removals in target window: "
            f"{reasons['post2012_xc_matched_original']}"
        )
        print(
            "total removals in target window: "
            f"{summary['rows_removed_in_target_window_total']}"
        )
        print(
            "target_window_rows_after_cleaning: "
            f"{summary['target_window_rows_after_cleaning']}"
        )
        print(f"runtime seconds: {runtime:.2f}")
        print(f"work DB size: {work_db_size}")
        print(f"output path: {parquet_path}")
        print(f"output file size: {output_size}")

        logger.info("Loaded buffer rows: %s", summary["loaded_buffer_rows"])
        logger.info(
            "Target window rows before cleaning: %s",
            summary["target_window_rows_before_cleaning"],
        )
        logger.info(
            "Rows removed in loaded buffer total: %s",
            summary["rows_removed_in_loaded_buffer_total"],
        )
        logger.info(
            "Rows removed in target window total: %s",
            summary["rows_removed_in_target_window_total"],
        )
        logger.info(
            "Target window rows after cleaning: %s",
            summary["target_window_rows_after_cleaning"],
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
        logger.exception("Post-2012 X/C stage failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
