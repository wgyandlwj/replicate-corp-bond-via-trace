#!/usr/bin/env python3
"""Dick-Nielsen 2014 Enhanced TRACE cleaning pilot for one target year.

This script implements a bounded pilot only. It does not clean all years, does
not construct prices/returns, and does not merge TRACE master data.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from datetime import date
from pathlib import Path
from typing import Iterable

import polars as pl


SPLIT_DATE = date(2012, 2, 6)
BTDS_PARQUET_RE = re.compile(r"^trace_enhanced_btds_(\d{4})_raw\.parquet$")

CODE_FREQUENCY_FIELDS = [
    "trc_st",
    "asof_cd",
    "wis_fl",
    "spcl_trd_fl",
    "sale_cndtn_cd",
    "sale_cndtn2_cd",
    "rpt_side_cd",
    "cntra_mp_id",
    "rptg_party_type",
    "buy_cpcty_cd",
    "sell_cpcty_cd",
    "cmsn_trd",
]

POST_MATCH_KEYS = [
    "cusip_id",
    "entrd_vol_qt",
    "rptd_pr",
    "trd_exctn_dt",
    "trd_exctn_tm",
    "rpt_side_cd",
    "cntra_mp_id",
]
POST_XC_KEYS = POST_MATCH_KEYS + ["msg_seq_nb"]
POST_REVERSAL_KEY_LEFT = POST_MATCH_KEYS + ["msg_seq_nb"]
POST_REVERSAL_KEY_RIGHT = POST_MATCH_KEYS + ["orig_msg_seq_nb"]

PRE_SAME_DAY_KEYS = ["msg_seq_nb", "trd_rpt_dt"]
PRE_REVERSAL_JOIN_KEYS = [
    "trd_exctn_dt",
    "cusip_id",
    "trd_exctn_tm",
    "rptd_pr",
    "entrd_vol_qt",
    "rpt_side_cd",
    "cntra_mp_id",
]
PRE_REVERSAL_UNIQUE_KEYS = PRE_REVERSAL_JOIN_KEYS + [
    "trd_rpt_dt",
    "trd_rpt_tm",
    "msg_seq_nb",
]
PRE_REVERSAL_ONE_TO_ONE_KEYS = [
    "trd_exctn_dt",
    "bond_sym_id",
    "trd_exctn_tm",
    "rptd_pr",
    "entrd_vol_qt",
]

ORIGINAL_OUTPUT_COLUMNS_ADDED = [
    "exec_date",
    "report_date",
    "settlement_date",
    "price",
    "volume",
    "yield",
    "rpt_side_cd_clean",
    "clean_stage_removed",
    "removal_reason",
    "clean_keep",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a one-year Dick-Nielsen Enhanced TRACE cleaning pilot."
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
    parser.add_argument("--target-year", type=int, required=False)
    parser.add_argument("--buffer-months", type=int, default=1)
    parser.add_argument(
        "--apply-regular-way-filters",
        action="store_true",
        help="Apply Dick-Nielsen's commented optional filters as final audited stages.",
    )
    parser.add_argument(
        "--removed-sample-per-reason",
        type=int,
        default=25,
        help="Rows sampled per removal reason.",
    )
    parser.add_argument(
        "--run-tests",
        action="store_true",
        help="Run synthetic stage tests and exit.",
    )
    return parser.parse_args()


def add_months(value: date, months: int) -> date:
    month_index = value.month - 1 + months
    year = value.year + month_index // 12
    month = month_index % 12 + 1
    return date(year, month, 1)


def pilot_window(target_year: int, buffer_months: int) -> tuple[date, date, date, date]:
    target_start = date(target_year, 1, 1)
    target_end = date(target_year + 1, 1, 1)
    window_start = add_months(target_start, -buffer_months)
    window_end = add_months(target_end, buffer_months)
    return window_start, window_end, target_start, target_end


def setup_logging(log_dir: Path, target_year: int | None) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("trace_cleaning_pilot")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if target_year is not None:
        file_handler = logging.FileHandler(
            log_dir / f"05_clean_trace_enhanced_pilot_{target_year}.log",
            mode="w",
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def parse_year_from_path(path: Path) -> int:
    match = BTDS_PARQUET_RE.match(path.name)
    if match is None:
        raise ValueError(f"Unexpected BTDS Parquet filename: {path}")
    return int(match.group(1))


def discover_source_files(
    parquet_dir: Path, window_start: date, window_end: date
) -> list[Path]:
    needed_years = set(range(window_start.year, window_end.year + 1))
    paths = []
    for path in parquet_dir.glob("year=*/trace_enhanced_btds_*_raw.parquet"):
        source_year = parse_year_from_path(path)
        if source_year in needed_years:
            paths.append(path)
    paths.sort(key=parse_year_from_path)
    if not paths:
        raise FileNotFoundError(f"No source BTDS Parquet files found in {parquet_dir}")
    return paths


def scan_source_files(paths: Iterable[Path]) -> pl.LazyFrame:
    frames = [pl.scan_parquet(path, hive_partitioning=False) for path in paths]
    return pl.concat(frames, how="vertical")


def is_nonblank(column: str) -> pl.Expr:
    return pl.col(column).is_not_null() & (pl.col(column) != "")


def is_blank_or_null(column: str) -> pl.Expr:
    return pl.col(column).is_null() | (pl.col(column) == "")


def explicit_value(column: str) -> pl.Expr:
    return (
        pl.when(pl.col(column).is_null())
        .then(pl.lit("<NULL>"))
        .when(pl.col(column) == "")
        .then(pl.lit("<BLANK>"))
        .otherwise(pl.col(column))
    )


def target_mask_expr(target_start: date, target_end: date) -> pl.Expr:
    return (pl.col("exec_date") >= target_start) & (pl.col("exec_date") < target_end)


def filter_target_frame(
    frame: pl.DataFrame, target_start: date, target_end: date
) -> pl.DataFrame:
    if "exec_date" in frame.columns:
        return frame.filter(target_mask_expr(target_start, target_end))
    return frame.filter(
        pl.col("trd_exctn_dt")
        .str.strptime(pl.Date, "%Y-%m-%d", strict=False)
        .is_between(target_start, target_end, closed="left")
    )


def count_unique_nonblank(frame: pl.DataFrame, column: str) -> int:
    if frame.is_empty():
        return 0
    return frame.filter(is_nonblank(column)).select(pl.col(column).n_unique()).item()


def stage_count_row(
    stage_name: str,
    before: pl.DataFrame,
    after: pl.DataFrame,
    target_start: date,
    target_end: date,
) -> dict[str, int | str]:
    before_target = filter_target_frame(before, target_start, target_end)
    after_target = filter_target_frame(after, target_start, target_end)
    return {
        "stage_name": stage_name,
        "n_rows_before": before_target.height,
        "n_rows_after": after_target.height,
        "n_rows_removed": before_target.height - after_target.height,
        "n_unique_cusip_id_before": count_unique_nonblank(before_target, "cusip_id"),
        "n_unique_cusip_id_after": count_unique_nonblank(after_target, "cusip_id"),
        "n_unique_bond_sym_id_before": count_unique_nonblank(before_target, "bond_sym_id"),
        "n_unique_bond_sym_id_after": count_unique_nonblank(after_target, "bond_sym_id"),
    }


def annotate_removed(
    frame: pl.DataFrame, stage_name: str, reason: str | pl.Expr
) -> pl.DataFrame:
    reason_expr = reason if isinstance(reason, pl.Expr) else pl.lit(reason)
    return frame.with_columns(
        pl.lit(False).alias("clean_keep"),
        pl.lit(stage_name).alias("clean_stage_removed"),
        reason_expr.alias("removal_reason"),
    )


def remove_by_row_ids(
    frame: pl.DataFrame,
    row_reasons: pl.DataFrame,
    stage_name: str,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    if row_reasons.is_empty():
        return frame, frame.head(0)

    reasons = (
        row_reasons.select(["__row_id", "removal_reason"])
        .unique(subset=["__row_id"], keep="first", maintain_order=True)
    )
    removed = (
        frame.drop("removal_reason")
        .join(reasons, on="__row_id", how="inner")
        .with_columns(
            pl.lit(False).alias("clean_keep"),
            pl.lit(stage_name).alias("clean_stage_removed"),
        )
    )
    kept = frame.join(reasons.select("__row_id"), on="__row_id", how="anti")
    return kept, removed


def normalize_raw_fields_for_cleaning(frame: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Create typed working columns and remove blank CUSIPs.

    Dick-Nielsen 2014 SAS code applies `if cusip_id = '' then delete;` in both
    the pre- and post-2012 branches before the error filter.
    """
    normalized = frame.with_columns(
        pl.col("trd_exctn_dt").str.strptime(pl.Date, "%Y-%m-%d", strict=False).alias("exec_date"),
        pl.col("trd_rpt_dt").str.strptime(pl.Date, "%Y-%m-%d", strict=False).alias("report_date"),
        pl.col("stlmnt_dt").str.strptime(pl.Date, "%Y-%m-%d", strict=False).alias("settlement_date"),
        pl.col("rptd_pr").cast(pl.Float64, strict=False).alias("price"),
        pl.col("entrd_vol_qt").cast(pl.Float64, strict=False).alias("volume"),
        pl.col("yld_pt").cast(pl.Float64, strict=False).alias("yield"),
        pl.col("rpt_side_cd").alias("rpt_side_cd_clean"),
        pl.lit(True).alias("clean_keep"),
        pl.lit(None, dtype=pl.String).alias("clean_stage_removed"),
        pl.lit(None, dtype=pl.String).alias("removal_reason"),
    )
    blank_cusip = normalized.filter(is_blank_or_null("cusip_id"))
    kept = normalized.filter(is_nonblank("cusip_id"))
    removed = annotate_removed(
        blank_cusip,
        "normalize_raw_fields_for_cleaning",
        "blank_cusip_id",
    )
    return kept, removed


def clean_post_2012_cancellations_corrections(
    frame: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Remove post-2012 X/C reports and their matched originals.

    SAS reference: `trc_st in ('X','C')` to temp_deleteI_NEW, then match on
    CUSIP, volume, price, execution date/time, side, contra party, msg_seq_nb.
    """
    delete_reports = frame.filter(pl.col("trc_st").is_in(["X", "C"]))
    report_reasons = delete_reports.select(
        "__row_id",
        pl.when(pl.col("trc_st") == "X")
        .then(pl.lit("post_2012_x_cancellation_report"))
        .otherwise(pl.lit("post_2012_c_correction_cancel_report"))
        .alias("removal_reason"),
    )

    delete_keys = delete_reports.select(POST_XC_KEYS).unique()
    candidates = frame.filter(~pl.col("trc_st").is_in(["X", "C", "Y"]))
    matched_originals = candidates.join(delete_keys, on=POST_XC_KEYS, how="semi").select(
        "__row_id",
        pl.lit("post_2012_xc_matched_original").alias("removal_reason"),
    )
    row_reasons = pl.concat([report_reasons, matched_originals], how="vertical")
    return remove_by_row_ids(
        frame, row_reasons, "clean_post_2012_cancellations_corrections"
    )


def clean_post_2012_reversals(frame: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Remove post-2012 Y reports and their matched originals.

    SAS reference: `trc_st in ('Y')` to temp_deleteII_NEW, matching original
    msg_seq_nb to reversal orig_msg_seq_nb on the same trade keys.
    """
    reversal_reports = frame.filter(pl.col("trc_st") == "Y")
    report_reasons = reversal_reports.select(
        "__row_id", pl.lit("post_2012_y_reversal_report").alias("removal_reason")
    )

    reversal_keys = (
        reversal_reports.select(POST_REVERSAL_KEY_RIGHT)
        .rename({"orig_msg_seq_nb": "msg_seq_nb"})
        .unique()
    )
    candidates = frame.filter(pl.col("trc_st") != "Y")
    matched_originals = candidates.join(
        reversal_keys, on=POST_REVERSAL_KEY_LEFT, how="semi"
    ).select(
        "__row_id",
        pl.lit("post_2012_y_reversal_matched_original").alias("removal_reason"),
    )
    row_reasons = pl.concat([report_reasons, matched_originals], how="vertical")
    return remove_by_row_ids(frame, row_reasons, "clean_post_2012_reversals")


def clean_pre_2012_cancellations(
    frame: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Remove pre-2012 C reports and retain their delete keys.

    SAS reference: `if trc_st = 'C' then output temp_delete;`. The C report is
    not output to temp_raw. Its target message is removed in the same-day
    delete-key step, implemented in clean_pre_2012_corrections_loop.
    """
    cancellation_reports = frame.filter(pl.col("trc_st") == "C")
    delete_keys = (
        cancellation_reports.select(
            pl.col("orig_msg_seq_nb").alias("msg_seq_nb"),
            "trd_rpt_dt",
            pl.lit("pre_2012_cancellation_target").alias("removal_reason"),
            pl.lit(0).alias("__reason_priority"),
        )
        .filter(is_nonblank("msg_seq_nb"))
        .unique()
    )
    removed = annotate_removed(
        cancellation_reports,
        "clean_pre_2012_cancellations",
        "pre_2012_cancellation_report",
    )
    kept = frame.filter(pl.col("trc_st") != "C")
    return kept, removed, delete_keys


def clean_pre_2012_corrections_loop(
    frame: pl.DataFrame, cancellation_delete_keys: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Apply pre-2012 C/W same-day delete keys.

    SAS reference: `trc_st='W'` is output to both temp_delete and temp_raw.
    Then rows in temp_raw whose `(msg_seq_nb, trd_rpt_dt)` match
    `(orig_msg_seq_nb, trd_rpt_dt)` from C/W delete records are removed.
    This lets W replace T and lets a later W replace an earlier W.
    """
    w_delete_keys = (
        frame.filter(pl.col("trc_st") == "W")
        .select(
            pl.col("orig_msg_seq_nb").alias("msg_seq_nb"),
            "trd_rpt_dt",
            pl.lit("pre_2012_correction_replaced_message").alias("removal_reason"),
            pl.lit(1).alias("__reason_priority"),
        )
        .filter(is_nonblank("msg_seq_nb"))
        .unique()
    )
    delete_keys = pl.concat([cancellation_delete_keys, w_delete_keys], how="vertical")
    if delete_keys.is_empty():
        return frame, frame.head(0)
    delete_keys = (
        delete_keys.sort(["msg_seq_nb", "trd_rpt_dt", "__reason_priority"])
        .unique(subset=PRE_SAME_DAY_KEYS, keep="first", maintain_order=True)
        .select(PRE_SAME_DAY_KEYS + ["removal_reason"])
    )
    matched = frame.join(delete_keys, on=PRE_SAME_DAY_KEYS, how="inner").select(
        "__row_id", "removal_reason"
    )
    return remove_by_row_ids(frame, matched, "clean_pre_2012_corrections_loop")


def clean_pre_2012_reversals(frame: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Remove pre-2012 as-of reversal reports and one matched original.

    SAS reference: `asof_cd='R'` is separated as reversal; merge by execution
    date, CUSIP, execution time, price, volume, side, contra party; require
    transaction date < reversal report date; then `nodupkey` by transaction
    date, bond symbol, execution time, price, volume before deleting matches.
    """
    reversal_reports = frame.filter(pl.col("asof_cd") == "R")
    reversal_removed = reversal_reports.select(
        "__row_id", pl.lit("pre_2012_reversal_report").alias("removal_reason")
    )

    candidates = frame.filter(pl.col("asof_cd") != "R")
    if reversal_reports.is_empty() or candidates.is_empty():
        return remove_by_row_ids(frame, reversal_removed, "clean_pre_2012_reversals")

    rev = (
        reversal_reports.sort(PRE_REVERSAL_UNIQUE_KEYS)
        .unique(subset=PRE_REVERSAL_UNIQUE_KEYS, keep="first", maintain_order=True)
        .select(
            PRE_REVERSAL_JOIN_KEYS
            + [pl.col("report_date").alias("__reversal_report_date")]
        )
    )
    matches = (
        candidates.join(rev, on=PRE_REVERSAL_JOIN_KEYS, how="inner")
        .filter(pl.col("exec_date") < pl.col("__reversal_report_date"))
        .sort(PRE_REVERSAL_ONE_TO_ONE_KEYS + ["__row_id"])
        .unique(
            subset=PRE_REVERSAL_ONE_TO_ONE_KEYS,
            keep="first",
            maintain_order=True,
        )
        .select(
            "__row_id",
            pl.lit("pre_2012_reversal_matched_original").alias("removal_reason"),
        )
    )
    row_reasons = pl.concat([reversal_removed, matches], how="vertical")
    return remove_by_row_ids(frame, row_reasons, "clean_pre_2012_reversals")


def remove_agency_duplicates_canonical_sas(
    frame: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Delete agency customer transactions without commission.

    SAS reference: agency is buy_cpcty_cd for B side, sell_cpcty_cd for S side;
    delete if agency='A' and cntra_mp_id='C' and CMSN_TRD='N'.
    """
    agency = (
        pl.when(pl.col("rpt_side_cd") == "B")
        .then(pl.col("buy_cpcty_cd"))
        .when(pl.col("rpt_side_cd") == "S")
        .then(pl.col("sell_cpcty_cd"))
        .otherwise(None)
    )
    remove_ids = frame.filter(
        (agency == "A") & (pl.col("cntra_mp_id") == "C") & (pl.col("cmsn_trd") == "N")
    ).select(
        "__row_id",
        pl.lit("agency_customer_without_commission").alias("removal_reason"),
    )
    return remove_by_row_ids(
        frame, remove_ids, "remove_agency_duplicates_canonical_sas"
    )


def remove_interdealer_duplicates_canonical_sas(
    frame: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Delete one interdealer side and classify retained sells as interdealer.

    SAS reference: delete `cntra_mp_id='D' and rpt_side_cd='B'`; recode
    `cntra_mp_id='D' and rpt_side_cd='S'` to side `D`. We preserve raw
    rpt_side_cd and write the recode to rpt_side_cd_clean.
    """
    remove_ids = frame.filter(
        (pl.col("cntra_mp_id") == "D") & (pl.col("rpt_side_cd") == "B")
    ).select(
        "__row_id", pl.lit("interdealer_buy_side_duplicate").alias("removal_reason")
    )
    kept, removed = remove_by_row_ids(
        frame, remove_ids, "remove_interdealer_duplicates_canonical_sas"
    )
    kept = kept.with_columns(
        pl.when((pl.col("cntra_mp_id") == "D") & (pl.col("rpt_side_cd") == "S"))
        .then(pl.lit("D"))
        .otherwise(pl.col("rpt_side_cd_clean"))
        .alias("rpt_side_cd_clean")
    )
    return kept, removed


def apply_single_regular_way_filter(
    frame: pl.DataFrame, stage_name: str, remove_mask: pl.Expr, reason: str
) -> tuple[pl.DataFrame, pl.DataFrame]:
    remove_ids = frame.filter(remove_mask).select(
        "__row_id", pl.lit(reason).alias("removal_reason")
    )
    return remove_by_row_ids(frame, remove_ids, stage_name)


def apply_regular_way_filters_optional(
    frame: pl.DataFrame,
) -> list[tuple[str, pl.DataFrame, pl.DataFrame, pl.DataFrame]]:
    """Apply Dick-Nielsen's commented optional regular-way filters.

    These are not part of the default core pilot. Each optional SAS rule is
    represented as a separate audited stage when the CLI flag is supplied.
    """
    stages: list[tuple[str, pl.DataFrame, pl.DataFrame, pl.DataFrame]] = []
    rules: list[tuple[str, pl.Expr, str]] = [
        ("optional_regular_way_wis_fl", pl.col("wis_fl") != "N", "optional_delete_wi_trade"),
        (
            "optional_regular_way_trading_market",
            pl.col("trdg_mkt_cd").is_in(["S2", "P1", "P2"]),
            "optional_delete_non_secondary_market",
        ),
        (
            "optional_regular_way_special_trade",
            pl.col("spcl_trd_fl") == "Y",
            "optional_delete_special_trade",
        ),
        (
            "optional_regular_way_security_type",
            pl.col("scrty_type_cd") != "C",
            "optional_keep_corporate_security_type_c",
        ),
        (
            "optional_regular_way_settlement_days",
            pl.col("days_to_sttl_ct").cast(pl.Int64, strict=False) >= 6,
            "optional_delete_nonstandard_settlement_days",
        ),
        (
            "optional_regular_way_cash_sale",
            pl.col("sale_cndtn_cd") == "C",
            "optional_delete_non_cash_sale",
        ),
        (
            "optional_regular_way_commissioned_trade",
            pl.col("cmsn_trd") != "N",
            "optional_keep_noncommissioned_trade",
        ),
        (
            "optional_regular_way_automatic_giveup",
            pl.col("agu_qsr_id").is_in(["A", "Q"]),
            "optional_delete_automatic_giveup",
        ),
    ]
    current = frame
    for stage_name, remove_mask, reason in rules:
        before = current
        current, removed = apply_single_regular_way_filter(
            current, stage_name, remove_mask, reason
        )
        stages.append((stage_name, before, current, removed))
    return stages


def code_frequencies_before_after(
    before: pl.DataFrame, after: pl.DataFrame, target_start: date, target_end: date
) -> pl.DataFrame:
    frames: list[pl.DataFrame] = []
    for label, frame in [
        ("before", before.filter(target_mask_expr(target_start, target_end))),
        ("after", after.filter(target_mask_expr(target_start, target_end))),
    ]:
        for field in CODE_FREQUENCY_FIELDS:
            frames.append(
                frame.select(explicit_value(field).alias("value"))
                .group_by("value")
                .agg(pl.len().cast(pl.Int64).alias("n"))
                .with_columns(
                    pl.lit(label).alias("sample"),
                    pl.lit(field).alias("variable"),
                )
                .select(["sample", "variable", "value", "n"])
            )
    return pl.concat(frames, how="vertical").sort(["sample", "variable", "value"])


def removed_counts_by_reason(
    removed: pl.DataFrame, target_start: date, target_end: date
) -> pl.DataFrame:
    target_removed = removed.filter(target_mask_expr(target_start, target_end))
    if target_removed.is_empty():
        return pl.DataFrame(
            schema={
                "clean_stage_removed": pl.String,
                "removal_reason": pl.String,
                "n_removed": pl.Int64,
            }
        )
    return (
        target_removed.group_by(["clean_stage_removed", "removal_reason"])
        .agg(pl.len().cast(pl.Int64).alias("n_removed"))
        .sort(["clean_stage_removed", "removal_reason"])
    )


def removed_rows_sample(
    removed: pl.DataFrame, target_start: date, target_end: date, per_reason: int
) -> pl.DataFrame:
    target_removed = removed.filter(target_mask_expr(target_start, target_end))
    if target_removed.is_empty():
        return target_removed
    samples = []
    reasons = (
        target_removed.filter(pl.col("removal_reason").is_not_null())
        .select("removal_reason")
        .unique()
        .sort("removal_reason")
        .get_column("removal_reason")
        .to_list()
    )
    for reason in reasons:
        samples.append(
            target_removed.filter(pl.col("removal_reason") == reason).head(per_reason)
        )
    return pl.concat(samples, how="vertical")


def ensure_output_columns(frame: pl.DataFrame) -> pl.DataFrame:
    drop_cols = [column for column in ["__row_id"] if column in frame.columns]
    return frame.drop(drop_cols)


def write_reports(
    out_year_dir: Path,
    cleaned_target: pl.DataFrame,
    stage_counts: list[dict[str, int | str]],
    removed: pl.DataFrame,
    before_for_freq: pl.DataFrame,
    target_start: date,
    target_end: date,
    output_name: str,
    removed_sample_per_reason: int,
) -> None:
    out_year_dir.mkdir(parents=True, exist_ok=True)
    cleaned_target.write_parquet(out_year_dir / output_name, compression="zstd")
    pl.DataFrame(stage_counts).write_csv(out_year_dir / "cleaning_stage_counts.csv")
    removed_counts_by_reason(removed, target_start, target_end).write_csv(
        out_year_dir / "removed_counts_by_reason.csv"
    )
    ensure_output_columns(
        removed_rows_sample(removed, target_start, target_end, removed_sample_per_reason)
    ).write_csv(out_year_dir / "removed_rows_sample.csv")
    code_frequencies_before_after(
        before_for_freq, cleaned_target, target_start, target_end
    ).write_csv(out_year_dir / "code_frequencies_before_after.csv")


def run_pipeline(args: argparse.Namespace, logger: logging.Logger) -> None:
    if args.target_year is None:
        raise ValueError("--target-year is required unless --run-tests is used")

    window_start, window_end, target_start, target_end = pilot_window(
        args.target_year, args.buffer_months
    )
    source_files = discover_source_files(args.btds_parquet_dir, window_start, window_end)
    logger.info("Target year: %s", args.target_year)
    logger.info("Execution-date load window: [%s, %s)", window_start, window_end)
    logger.info("Target output window: [%s, %s)", target_start, target_end)
    logger.info("Source files: %s", ", ".join(str(path) for path in source_files))

    lazy = scan_source_files(source_files).with_row_index("__row_id")
    lazy = lazy.with_columns(
        pl.col("trd_exctn_dt").str.strptime(pl.Date, "%Y-%m-%d", strict=False).alias("__exec_date_filter")
    ).filter(
        (pl.col("__exec_date_filter") >= window_start)
        & (pl.col("__exec_date_filter") < window_end)
    )
    raw_window = lazy.drop("__exec_date_filter").collect()
    logger.info("Loaded buffered rows: %s", raw_window.height)

    stage_counts: list[dict[str, int | str]] = []
    removed_frames: list[pl.DataFrame] = []

    normalized, removed = normalize_raw_fields_for_cleaning(raw_window)
    stage_counts.append(
        stage_count_row(
            "normalize_raw_fields_for_cleaning",
            raw_window,
            normalized,
            target_start,
            target_end,
        )
    )
    removed_frames.append(removed)
    before_for_freq = normalized
    logger.info("After normalize: %s rows", normalized.height)

    pre = normalized.filter(pl.col("report_date") < SPLIT_DATE)
    post = normalized.filter(pl.col("report_date") >= SPLIT_DATE)
    logger.info("Pre-2012 branch rows: %s", pre.height)
    logger.info("Post-2012 branch rows: %s", post.height)

    before = post
    post, removed = clean_post_2012_cancellations_corrections(post)
    stage_counts.append(
        stage_count_row(
            "clean_post_2012_cancellations_corrections",
            before,
            post,
            target_start,
            target_end,
        )
    )
    removed_frames.append(removed)

    before = post
    post, removed = clean_post_2012_reversals(post)
    stage_counts.append(
        stage_count_row(
            "clean_post_2012_reversals", before, post, target_start, target_end
        )
    )
    removed_frames.append(removed)

    before = pre
    pre, removed, cancellation_keys = clean_pre_2012_cancellations(pre)
    stage_counts.append(
        stage_count_row(
            "clean_pre_2012_cancellations", before, pre, target_start, target_end
        )
    )
    removed_frames.append(removed)

    before = pre
    pre, removed = clean_pre_2012_corrections_loop(pre, cancellation_keys)
    stage_counts.append(
        stage_count_row(
            "clean_pre_2012_corrections_loop", before, pre, target_start, target_end
        )
    )
    removed_frames.append(removed)

    before = pre
    pre, removed = clean_pre_2012_reversals(pre)
    stage_counts.append(
        stage_count_row(
            "clean_pre_2012_reversals", before, pre, target_start, target_end
        )
    )
    removed_frames.append(removed)

    current = pl.concat([pre, post], how="vertical")
    logger.info("After error filters: %s rows", current.height)

    before = current
    current, removed = remove_agency_duplicates_canonical_sas(current)
    stage_counts.append(
        stage_count_row(
            "remove_agency_duplicates_canonical_sas",
            before,
            current,
            target_start,
            target_end,
        )
    )
    removed_frames.append(removed)

    before = current
    current, removed = remove_interdealer_duplicates_canonical_sas(current)
    stage_counts.append(
        stage_count_row(
            "remove_interdealer_duplicates_canonical_sas",
            before,
            current,
            target_start,
            target_end,
        )
    )
    removed_frames.append(removed)

    output_name = (
        f"trace_enhanced_btds_{args.target_year}_clean_core.parquet"
    )
    if args.apply_regular_way_filters:
        for stage_name, before, after, removed in apply_regular_way_filters_optional(current):
            stage_counts.append(
                stage_count_row(stage_name, before, after, target_start, target_end)
            )
            removed_frames.append(removed)
            current = after
        output_name = (
            f"trace_enhanced_btds_{args.target_year}_clean_core_plus_regular_way.parquet"
        )
    else:
        before = current
        after = current
        stage_counts.append(
            stage_count_row(
                "apply_regular_way_filters_optional_not_applied",
                before,
                after,
                target_start,
                target_end,
            )
        )

    cleaned_target = (
        current.filter(target_mask_expr(target_start, target_end))
        .with_columns(
            pl.lit(True).alias("clean_keep"),
            pl.lit(None, dtype=pl.String).alias("clean_stage_removed"),
            pl.lit(None, dtype=pl.String).alias("removal_reason"),
        )
        .sort(["exec_date", "trd_exctn_tm", "cusip_id", "bond_sym_id", "msg_seq_nb"])
    )

    removed_all = pl.concat(removed_frames, how="vertical")
    out_year_dir = args.out_dir / f"year={args.target_year}"
    write_reports(
        out_year_dir=out_year_dir,
        cleaned_target=ensure_output_columns(cleaned_target),
        stage_counts=stage_counts,
        removed=removed_all,
        before_for_freq=before_for_freq,
        target_start=target_start,
        target_end=target_end,
        output_name=output_name,
        removed_sample_per_reason=args.removed_sample_per_reason,
    )
    logger.info("Wrote pilot outputs to %s", out_year_dir)
    logger.info("Cleaned target rows: %s", cleaned_target.height)


def _base_test_row(**overrides: str) -> dict[str, str]:
    row = {
        "cusip_id": "111111AA1",
        "bond_sym_id": "TEST.A",
        "company_symbol": "TEST",
        "trd_exctn_dt": "2013-03-01",
        "trd_exctn_tm": "10:00:00",
        "trd_rpt_dt": "2013-03-01",
        "trd_rpt_tm": "10:00:01",
        "msg_seq_nb": "000001",
        "trc_st": "T",
        "scrty_type_cd": "C",
        "wis_fl": "N",
        "cmsn_trd": "N",
        "entrd_vol_qt": "1000.00",
        "rptd_pr": "100.000000",
        "yld_sign_cd": "",
        "yld_pt": "",
        "asof_cd": "",
        "days_to_sttl_ct": "3",
        "sale_cndtn_cd": "",
        "sale_cndtn2_cd": "",
        "rpt_side_cd": "B",
        "buy_cmsn_rt": "",
        "buy_cpcty_cd": "P",
        "sell_cmsn_rt": "",
        "sell_cpcty_cd": "P",
        "cntra_mp_id": "C",
        "agu_qsr_id": "",
        "spcl_trd_fl": "N",
        "trdg_mkt_cd": "S1",
        "dissem_fl": "Y",
        "orig_msg_seq_nb": "",
        "bloomberg_identifier": "",
        "sub_prdct": "",
        "stlmnt_dt": "2013-03-04",
        "trd_mod_3": "",
        "trd_mod_4": "",
        "rptg_party_type": "D",
        "lckd_in_ind": "",
        "ats_indicator": "",
        "pr_trd_dt": "",
        "first_trade_ctrl_date": "",
        "first_trade_ctrl_num": "",
    }
    row.update(overrides)
    return row


def _prepare_test_frame(rows: list[dict[str, str]]) -> pl.DataFrame:
    frame = pl.DataFrame(rows).with_row_index("__row_id")
    normalized, removed = normalize_raw_fields_for_cleaning(frame)
    assert removed.is_empty()
    return normalized


def _assert_ids(frame: pl.DataFrame, expected: set[str], label: str) -> None:
    got = set(frame.get_column("msg_seq_nb").to_list()) if not frame.is_empty() else set()
    if got != expected:
        raise AssertionError(f"{label}: expected msg_seq_nb {expected}, got {got}")


def run_synthetic_tests() -> None:
    # Post-2012 X cancellation: X report and matched original are deleted.
    df = _prepare_test_frame(
        [
            _base_test_row(msg_seq_nb="100", trc_st="T"),
            _base_test_row(msg_seq_nb="100", trc_st="X", trd_rpt_tm="10:01:00"),
        ]
    )
    kept, removed = clean_post_2012_cancellations_corrections(df)
    _assert_ids(kept, set(), "post X cancellation kept")
    assert removed.height == 2

    # Post-2012 C cancellation-correction: R replacement is kept.
    df = _prepare_test_frame(
        [
            _base_test_row(msg_seq_nb="100", trc_st="T"),
            _base_test_row(msg_seq_nb="100", trc_st="C", trd_rpt_tm="10:01:00"),
            _base_test_row(msg_seq_nb="200", orig_msg_seq_nb="100", trc_st="R", rptd_pr="101.000000"),
        ]
    )
    kept, removed = clean_post_2012_cancellations_corrections(df)
    _assert_ids(kept, {"200"}, "post C correction kept")
    assert removed.height == 2

    # Post-2012 Y reversal: Y report and matched original are deleted.
    df = _prepare_test_frame(
        [
            _base_test_row(msg_seq_nb="100", trc_st="T"),
            _base_test_row(msg_seq_nb="300", orig_msg_seq_nb="100", trc_st="Y", asof_cd="R"),
        ]
    )
    kept, removed = clean_post_2012_reversals(df)
    _assert_ids(kept, set(), "post Y reversal kept")
    assert removed.height == 2

    # Pre-2012 C cancellation.
    df = _prepare_test_frame(
        [
            _base_test_row(msg_seq_nb="100", trc_st="T", trd_exctn_dt="2007-03-01", trd_rpt_dt="2007-03-01"),
            _base_test_row(msg_seq_nb="101", orig_msg_seq_nb="100", trc_st="C", trd_exctn_dt="2007-03-01", trd_rpt_dt="2007-03-01"),
        ]
    )
    kept, removed_c, c_keys = clean_pre_2012_cancellations(df)
    kept, removed_targets = clean_pre_2012_corrections_loop(kept, c_keys)
    _assert_ids(kept, set(), "pre C cancellation kept")
    assert removed_c.height == 1 and removed_targets.height == 1

    # Pre-2012 W correction replacing T.
    df = _prepare_test_frame(
        [
            _base_test_row(msg_seq_nb="100", trc_st="T", trd_exctn_dt="2007-03-01", trd_rpt_dt="2007-03-01"),
            _base_test_row(msg_seq_nb="200", orig_msg_seq_nb="100", trc_st="W", trd_exctn_dt="2007-03-01", trd_rpt_dt="2007-03-01", rptd_pr="101.000000"),
        ]
    )
    kept, removed_c, c_keys = clean_pre_2012_cancellations(df)
    kept, removed_targets = clean_pre_2012_corrections_loop(kept, c_keys)
    _assert_ids(kept, {"200"}, "pre W replaces T kept")
    assert removed_targets.height == 1

    # Pre-2012 W correcting W.
    df = _prepare_test_frame(
        [
            _base_test_row(msg_seq_nb="100", trc_st="T", trd_exctn_dt="2007-03-01", trd_rpt_dt="2007-03-01"),
            _base_test_row(msg_seq_nb="200", orig_msg_seq_nb="100", trc_st="W", trd_exctn_dt="2007-03-01", trd_rpt_dt="2007-03-01", rptd_pr="101.000000"),
            _base_test_row(msg_seq_nb="300", orig_msg_seq_nb="200", trc_st="W", trd_exctn_dt="2007-03-01", trd_rpt_dt="2007-03-01", rptd_pr="102.000000"),
        ]
    )
    kept, removed_c, c_keys = clean_pre_2012_cancellations(df)
    kept, removed_targets = clean_pre_2012_corrections_loop(kept, c_keys)
    _assert_ids(kept, {"300"}, "pre W corrects W kept")
    assert removed_targets.height == 2

    # Pre-2012 reversal one-to-one matching: one of two matching originals is removed.
    df = _prepare_test_frame(
        [
            _base_test_row(msg_seq_nb="100", trc_st="T", trd_exctn_dt="2007-03-01", trd_rpt_dt="2007-03-01", bond_sym_id="TEST.A"),
            _base_test_row(msg_seq_nb="101", trc_st="T", trd_exctn_dt="2007-03-01", trd_rpt_dt="2007-03-01", bond_sym_id="TEST.A"),
            _base_test_row(msg_seq_nb="900", trc_st="T", asof_cd="R", trd_exctn_dt="2007-03-01", trd_rpt_dt="2007-03-10", bond_sym_id="TEST.A"),
        ]
    )
    kept, removed = clean_pre_2012_reversals(df)
    assert kept.height == 1 and removed.height == 2

    # Interdealer duplicate removal.
    df = _prepare_test_frame(
        [
            _base_test_row(msg_seq_nb="100", cntra_mp_id="D", rpt_side_cd="B"),
            _base_test_row(msg_seq_nb="200", cntra_mp_id="D", rpt_side_cd="S"),
        ]
    )
    kept, removed = remove_interdealer_duplicates_canonical_sas(df)
    _assert_ids(kept, {"200"}, "interdealer kept")
    assert kept.select("rpt_side_cd_clean").item() == "D"
    assert removed.height == 1

    # Agency duplicate removal under canonical SAS rule.
    df = _prepare_test_frame(
        [
            _base_test_row(msg_seq_nb="100", rpt_side_cd="B", buy_cpcty_cd="A", cntra_mp_id="C", cmsn_trd="N"),
            _base_test_row(msg_seq_nb="200", rpt_side_cd="B", buy_cpcty_cd="A", cntra_mp_id="C", cmsn_trd="Y"),
        ]
    )
    kept, removed = remove_agency_duplicates_canonical_sas(df)
    _assert_ids(kept, {"200"}, "agency kept")
    assert removed.height == 1

    print("Synthetic Dick-Nielsen pilot tests passed.")


def main() -> int:
    args = parse_args()
    logger = setup_logging(args.log_dir, args.target_year)
    try:
        if args.run_tests:
            run_synthetic_tests()
            return 0
        run_pipeline(args, logger)
        return 0
    except Exception as exc:
        logger.exception("Pilot cleaning failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
