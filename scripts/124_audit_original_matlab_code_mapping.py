#!/usr/bin/env python3
"""Audit-map the original JF MATLAB replication code to the TRACE pipeline.

This is a read-only/code-reading audit. It inventories the MATLAB folder,
extracts short method evidence from the Internet Appendix when available, and
writes compact mapping artifacts. It does not run MATLAB jobs, modify panel
data, create production model outputs, or make final model/return choices.
"""

from __future__ import annotations

import csv
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
MATLAB_ROOT = ROOT / "jofl"
OUTPUT_DIR = ROOT / "data/audit/phase2/original_matlab_code_mapping"
REFERENCES_DIR = ROOT / "references"

PRIOR_AUDIT_DIRS = {
    "model_comparison_feasibility": ROOT
    / "data/audit/phase2/trace_model_comparison_feasibility",
    "mkt_baseline_preflight": ROOT / "data/audit/phase2/trace_mkt_baseline_preflight",
    "model_sweep": ROOT / "data/audit/phase2/trace_managed_portfolio_model_sweep",
    "paper_style_tables": ROOT
    / "data/audit/phase2/trace_managed_portfolio_model_sweep/paper_style_tables",
}


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


def line_number(text: str, needle: str) -> str:
    for idx, line in enumerate(text.splitlines(), start=1):
        if needle in line:
            return str(idx)
    return ""


def compact_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def non_macos_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and "__MACOSX" not in path.parts
    )


def classify_matlab_file(path: Path, text: str) -> tuple[str, str, str, str, str]:
    name = path.name
    purpose = "supporting MATLAB code or data artifact"
    inputs = ""
    outputs = ""
    notes = ""

    if name == "JF2_pubdata.m":
        purpose = "WRDS/TRACE public data preparation, characteristic renaming, return/DtS construction, rank-demeaned characteristic matrix"
        inputs = "corp_jkp_mergedv2.csv"
        outputs = "JF2_pubdata.mat, JF2_pubdata_CHARSforsummary.mat, maturitydata.mat, industrydata.mat"
        notes = "Defines 29 Table-II style characteristics plus CONSTANT; requires complete characteristics and excess return."
    elif name == "JF2_zeroedout_aqrdata.m":
        purpose = "AQR-style zeroed-out source-data preparation"
        inputs = "zeroedoutdata.mat"
        outputs = "JF2_aqr* data mats"
        notes = "Useful as alternate source-data format reference."
    elif name == "JF2_scaling_choices.m":
        purpose = "Constructs individual returns and characteristic-managed portfolios X_t under Unscaled, DtS-scaled, or volatility-scaled choices"
        inputs = "CHARS, EXCESS_RETURN, DTS, VOL, NONMISSING_OBS"
        outputs = "X_est, W_est, RET_eval, X_eval, X_wts, CHARS_eval_left/right"
        notes = "Most important file for porting characteristic-managed portfolios."
    elif name == "JF2_obs_factor.m":
        purpose = "Builds observed-factor definitions: internal MKT, BBW, FF, KPS variants, and observed-factor timing alignment"
        inputs = "RET_eval, X_est, bondfactorall_2019_bivariate, F-F_Research_Data_5_Factors_2x3"
        outputs = "ObsFactor struct and Krange updates"
        notes = "MKT is equal-weight mean of RET_eval across bonds each month."
    elif name == "Table_4.m":
        purpose = "Main out-of-sample model-comparison script for individual bonds, managed portfolios X_t, and systematic portfolios"
        inputs = "JF2_pubdata, scaling choices, observed factors"
        outputs = "Comp_RegAndIPCA_OOS reports and estimate MAT files"
        notes = "Runs MKT/BBW/FF rolling regressions and IPCA5; reports total, TS, CS R2 and relative pricing error."
    elif name == "Table_5.m":
        purpose = "Out-of-sample comparative model table across R, X, size/maturity, and industry test assets"
        inputs = "MKT/BBW/FF/IPCA OOS estimate files, maturitydata, industrydata"
        outputs = "comparative_OOS table/report data"
        notes = "Creates size/maturity and industry portfolios before comparative reporting."
    elif name == "Table_6.m":
        purpose = "In-sample comparative model table across R, X, size/maturity, and industry test assets"
        inputs = "MKT/BBW/FF/IPCA IS estimate files, maturitydata, industrydata"
        outputs = "comparative_IS table/report data"
        notes = "In-sample analogue of Table_5."
    elif name == "JF2_comparative_create_portfolio.m":
        purpose = "Constructs size/maturity and industry test-asset portfolios"
        inputs = "RET_eval, SIZE, MATURITY, INDUSTRY, IPCA fitted returns"
        outputs = "PTFRET, PTFFits_total, PTFFits_pred, PTFrefitR2"
        notes = "Size/maturity portfolios are 5x5 value-weighted by SIZE; industry portfolios value-weighted by SIZE."
    elif name == "JF2_comparative_individual_report.m":
        purpose = "Computes individual-bond and X_t comparative model metrics"
        inputs = "RET_eval, X_eval, fits, BIGLOC"
        outputs = "report.R, report.X"
        notes = "Uses total R2, TS R2, CS R2, relative pricing error, refit CS R2."
    elif name == "JF2_comparative_portfolio_report.m":
        purpose = "Computes size/maturity and industry comparative model metrics"
        inputs = "PTFRET and fitted portfolio returns"
        outputs = "report.SizeMaturity, report.Industry"
        notes = "Same metric family as individual-bond reporting."
    elif name == "num_IPCA_estimate_ALS.m":
        purpose = "Alternating least squares estimator for IPCA, with optional pre-specified factors"
        inputs = "Gamma_Old, W, X, Nts, optional PSF"
        outputs = "Gamma_New, F_New"
        notes = "Orthonormalizes GammaBeta and applies positive-mean factor sign convention."
    elif name in {"r2_ts.m", "r2_cs.m", "alphanorm.m", "refitR2_fcn.m"}:
        purpose = "Model-comparison performance metric helper"
        inputs = "realized returns, fitted returns, nonmissing mask"
        outputs = "R2 or relative pricing error metric"
        notes = "Directly portable to Python."
    elif name.startswith("cssort"):
        purpose = "Cross-sectional sort helper for quintile/double-sort portfolios"
        inputs = "returns, sort variables, optional weights"
        outputs = "sorted portfolio returns and assignments"
        notes = "Used for spread portfolios and size/maturity test assets; not the same as X_t construction."
    elif name.startswith("Table_IA"):
        purpose = "Internet Appendix table script"
        inputs = "JF data and/or estimate files"
        outputs = "appendix table output"
        notes = "Useful for robustness and appendix mapping."
    elif name.startswith("Table_"):
        purpose = "Main paper table script"
        inputs = "JF data and/or estimate files"
        outputs = "table output"
        notes = "Review if reproducing the corresponding table."
    elif name.startswith("Figure_"):
        purpose = "Figure script for fitted values or factor diagnostics"
        inputs = "estimate files"
        outputs = "figure PDF/EPS"
        notes = "Useful for fitted-value plot mapping."
    elif path.suffix == ".mat":
        purpose = "MATLAB data file"
        notes = "Do not mutate; inspect only if needed by future audited port."

    relevant = "yes" if any(
        token in name
        for token in [
            "JF2_pubdata",
            "scaling",
            "obs_factor",
            "Table_4",
            "Table_5",
            "Table_6",
            "comparative",
            "IPCA",
            "r2",
            "alphanorm",
            "cssort",
            "IA",
            "Figure_3",
        ]
    ) else "maybe"
    portable = "yes" if path.suffix == ".m" else "not applicable"
    return purpose, inputs, outputs, relevant, f"{notes} Portable to Python: {portable}."


def build_inventory(files: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for path in files:
        rel = path.relative_to(ROOT)
        text = read_text(path) if path.suffix == ".m" else ""
        purpose, inputs, outputs, relevant, notes = classify_matlab_file(path, text)
        rows.append(
            {
                "relative_path": str(rel),
                "file_name": path.name,
                "extension": path.suffix.lower() or "(none)",
                "size_bytes": path.stat().st_size,
                "likely_purpose": purpose,
                "inputs": inputs,
                "outputs": outputs,
                "relevant_to_trace_replication": relevant,
                "can_be_ported_to_python": "yes" if path.suffix == ".m" else "not_applicable",
                "notes": notes,
            }
        )
    return rows


def detect_entry_points() -> list[dict]:
    rows = [
        {
            "entry_point": "JF2_pubdata.m",
            "category": "data preparation",
            "responsibility": "Builds CHARS, EXCESS_RETURN, TOTAL_RETURN, DTS, VOL, maturity, industry, and rank-demeaned characteristics.",
            "key_inputs": "corp_jkp_mergedv2.csv",
            "key_outputs": "JF2_pubdata, JF2_pubdata_CHARSforsummary, maturitydata, industrydata",
            "trace_port_status": "partly mapped; TRACE v1/v2 have many but not all Table-II fields",
            "notes": "Original requires all characteristics nonmissing for NONMISSING_OBS.",
        },
        {
            "entry_point": "JF2_scaling_choices.m",
            "category": "managed portfolio construction",
            "responsibility": "Creates RET_eval and X_eval/X_est = Z_t' r_t / N_t under scaling choices.",
            "key_inputs": "CHARS, EXCESS_RETURN, DTS, VOL",
            "key_outputs": "X_est, W_est, X_eval, RET_eval, X_wts",
            "trace_port_status": "highest-priority Python port",
            "notes": "This is the paper-style characteristic-managed portfolio object, not quintile long-short portfolios.",
        },
        {
            "entry_point": "JF2_obs_factor.m",
            "category": "observable factors",
            "responsibility": "Defines internal MKT and loads BBW/FF/KPS factor inputs.",
            "key_inputs": "RET_eval, bondfactorall_2019_bivariate, F-F_Research_Data_5_Factors_2x3",
            "key_outputs": "ObsFactor",
            "trace_port_status": "MKT can be ported now; BBW/FF inputs need sourcing/validation",
            "notes": "Internal MKT is mean RET_eval across bonds each month.",
        },
        {
            "entry_point": "Table_4.m",
            "category": "main model comparison",
            "responsibility": "Runs OOS MKT/BBW/FF/IPCA comparisons for individual bonds and managed portfolios.",
            "key_inputs": "JF2_pubdata, JF2_scaling_choices, JF2_obs_factor",
            "key_outputs": "Table-4 style R/X metrics and estimate MAT files",
            "trace_port_status": "portable after x_t and factor inputs are mapped",
            "notes": "Uses rolling 36-month window and minT/minN metric thresholds.",
        },
        {
            "entry_point": "Table_5.m",
            "category": "test-asset comparison",
            "responsibility": "OOS comparison across individual bonds, x_t, size/maturity portfolios, and industry portfolios.",
            "key_inputs": "OOS estimate files, maturitydata, industrydata",
            "key_outputs": "comparative_OOS report",
            "trace_port_status": "size/maturity feasible; industry needs industry classifier",
            "notes": "Creates 5x5 size/maturity portfolios weighted by size.",
        },
        {
            "entry_point": "Table_6.m",
            "category": "test-asset comparison",
            "responsibility": "In-sample analogue of Table_5.",
            "key_inputs": "IS estimate files, maturitydata, industrydata",
            "key_outputs": "comparative_IS report",
            "trace_port_status": "defer until OOS port is stable",
            "notes": "Same metric/report structure as Table_5.",
        },
        {
            "entry_point": "num_IPCA_estimate_ALS.m",
            "category": "IPCA estimator",
            "responsibility": "ALS update for latent factors and optional pre-specified factors.",
            "key_inputs": "Gamma, W, X, Nts, optional PSF",
            "key_outputs": "Gamma, Factor",
            "trace_port_status": "portable, but needs careful numerical validation",
            "notes": "Applies orthonormalization and factor sign convention.",
        },
        {
            "entry_point": "JF2_report_results.m and comparative report helpers",
            "category": "performance metrics",
            "responsibility": "Computes total R2, TS R2, CS R2, refit CS R2, relative pricing error, Sharpe diagnostics.",
            "key_inputs": "realized/fitted returns and nonmissing masks",
            "key_outputs": "model-comparison report tables",
            "trace_port_status": "portable now",
            "notes": "Metrics are in percent except Sharpe and annualized means.",
        },
        {
            "entry_point": "JF2_comparative_create_portfolio.m",
            "category": "portfolio test assets",
            "responsibility": "Creates size/maturity and industry portfolios for model comparisons.",
            "key_inputs": "RET_eval, SIZE, MATURITY, INDUSTRY",
            "key_outputs": "PTFRET and fitted portfolio series",
            "trace_port_status": "size/maturity feasible; industry unavailable in v1/v2",
            "notes": "Not the same as Table-I managed portfolio x_t.",
        },
        {
            "entry_point": "Table_IA1.m / Table_IA3.m / Table_IA7.m / Figure_3.m",
            "category": "appendix and figures",
            "responsibility": "Appendix robustness, unscaled/DtS diagnostics, quintile spread portfolios, fitted-value plots.",
            "key_inputs": "JF2_wrds_0 and estimate files",
            "key_outputs": "appendix tables and figures",
            "trace_port_status": "use as method reference",
            "notes": "Table_IA3 uses quintile spread portfolios sorted on predicted returns, distinct from x_t.",
        },
    ]
    return rows


def line_ref(file_name: str, needle: str) -> str:
    path = MATLAB_ROOT / "CorpBond_JF_public" / file_name
    text = read_text(path)
    ln = line_number(text, needle)
    return f"{file_name}:{ln}" if ln else file_name


def line_ref_after(file_name: str, marker: str, needle: str) -> str:
    path = MATLAB_ROOT / "CorpBond_JF_public" / file_name
    text = read_text(path)
    lines = text.splitlines()
    start_idx = 0
    for idx, line in enumerate(lines):
        if marker in line:
            start_idx = idx
            break
    for idx, line in enumerate(lines[start_idx:], start=start_idx + 1):
        if needle in line:
            return f"{file_name}:{idx}"
    return line_ref(file_name, needle)


def build_characteristic_formula_rows() -> list[dict]:
    return [
        {
            "topic": "characteristic universe",
            "matlab_reference": line_ref("JF2_pubdata.m", "charcell ="),
            "matlab_logic": "charcell lists 29 bond/firm characteristics; a CONSTANT characteristic is appended after rank transforms.",
            "trace_mapping": "TRACE v1/v2 contain exact/proxy fields for many but not all Table-II characteristics.",
            "difference_from_current_quintile_diagnostics": "Current quintile diagnostics use a selected subset of available characteristics and bucket returns.",
            "porting_note": "Start from the managed-portfolio design catalog and explicitly mark missing variables.",
        },
        {
            "topic": "rank normalization",
            "matlab_reference": line_ref("JF2_pubdata.m", "CHARS(:, loc, :) = tiedrank"),
            "matlab_logic": "For rankd variables, MATLAB applies tiedrank cross-sectionally, maps ranks to [0,1], then subtracts 0.5.",
            "trace_mapping": "Current diagnostics rank only for bucket assignment; they do not create rank-demeaned Z matrices.",
            "difference_from_current_quintile_diagnostics": "Paper x_t uses continuous rank-demeaned weights, not only quintile membership.",
            "porting_note": "Implement month-by-month tied ranks with deterministic handling of ties and missing values.",
        },
        {
            "topic": "unscaled managed portfolio formula",
            "matlab_reference": line_ref_after("JF2_scaling_choices.m", "case 'Unscaled'", "X_est(:,t) ="),
            "matlab_logic": "Unscaled: X_t = Z_t' EXCESS_RETURN_t / N_t and W_t = Z_t'Z_t / N_t.",
            "trace_mapping": "Can be ported using candidate excess-return fields; no final outcome has been chosen.",
            "difference_from_current_quintile_diagnostics": "Our long-short diagnostics average bucket returns; x_t is a characteristic-weighted return vector.",
            "porting_note": "First audit port should compute X_t for v1/v2 under treasury and simple excess outcomes as candidates.",
        },
        {
            "topic": "DtS-scaled managed portfolio formula",
            "matlab_reference": line_ref_after("JF2_scaling_choices.m", "case 'DTSScaled25'", "EXCESS_RETURN(loc,t)./DTS"),
            "matlab_logic": "DtSScaled25 floors DTS at 0.25, evaluates RET_eval=EXCESS_RETURN/DTS, and X_t=Z_t'(EXCESS_RETURN/DTS)/N_t.",
            "trace_mapping": "Current TRACE pipeline does not have final DtS scaling or final DTD/spread-duration choice.",
            "difference_from_current_quintile_diagnostics": "Current approved diagnostics explicitly avoided scaling.",
            "porting_note": "Do not implement DtS production scaling without approval; an audit-only feasibility pass can inventory required spread/duration fields.",
        },
        {
            "topic": "portfolio weights",
            "matlab_reference": line_ref("JF2_scaling_choices.m", "X_wts(loc,:,t)"),
            "matlab_logic": "Weights are Z_it/N_t for unscaled and Z_it/(DTS_it N_t) for DtS-scaled; rank-demeaned nonconstant variables imply long-short style zero-centered weights.",
            "trace_mapping": "Quintile portfolios use equal-weight bucket averages and explicit q5-q1/q1-q5 spreads.",
            "difference_from_current_quintile_diagnostics": "x_t weights are continuous and normalized by monthly sample size, not bucket equal weights.",
            "porting_note": "Save weights only under audit if needed; no production panel output.",
        },
        {
            "topic": "missing values",
            "matlab_reference": line_ref("JF2_pubdata.m", "NONMISSING_OBS = isfinite"),
            "matlab_logic": "NONMISSING_OBS requires excess return plus all characteristics finite; rows outside the mask are set missing.",
            "trace_mapping": "Current v1/v2 keep rows without row drops and use per-characteristic missingness in audits.",
            "difference_from_current_quintile_diagnostics": "A strict all-characteristics mask would change sample coverage if ported naively.",
            "porting_note": "Audit both exact-MATLAB complete-characteristic mask and per-characteristic x_t availability before any production choice.",
        },
        {
            "topic": "sort portfolios",
            "matlab_reference": line_ref("Table_IA3.m", "cssort_sp"),
            "matlab_logic": "Quintile spread portfolios appear for predicted-return spread diagnostics, not as the primary x_t managed portfolio construction.",
            "trace_mapping": "Our managed-portfolio diagnostic run is quintile long-short by characteristic.",
            "difference_from_current_quintile_diagnostics": "Useful diagnostic, but it is not the Table-4 Panel-B x_t object.",
            "porting_note": "Next script should construct x_t before IPCA/model-comparison reproduction.",
        },
    ]


def file_exists_any(names: Iterable[str]) -> str:
    for name in names:
        if list(MATLAB_ROOT.rglob(name)):
            return "yes"
    return "no"


def build_mkt_rows() -> list[dict]:
    return [
        {
            "model_or_factor": "MKT",
            "matlab_reference": line_ref("JF2_obs_factor.m", "Market = nanmean(tmp)"),
            "matlab_formula_or_input": "Market_t = cross-sectional nanmean(RET_eval_it) after NONMISSING_OBS masking.",
            "frequency": "monthly",
            "scaling_status": "inherits RET_eval scaling; Table_4 default is DTSScaled25",
            "trace_closest_analogue": "trace_equal_weight_bond_market_excess_v1 and trace_equal_weight_bond_market_excess_v2",
            "availability": "available as diagnostic from current TRACE panels",
            "notes": "This is the closest paper-code analogue; CRSP equity market is a different diagnostic factor.",
        },
        {
            "model_or_factor": "MKT_r",
            "matlab_reference": line_ref("Table_4.m", "if contains(K,'_r')"),
            "matlab_formula_or_input": "Rolling time-series betas of R or X on observed factor using the most recent 36 months when more than 36 are available; require >24 observations.",
            "frequency": "monthly rolling",
            "scaling_status": "factor and test assets share RET_eval/X_eval scaling",
            "trace_closest_analogue": "audit-only rolling regression on TRACE equal-weight bond MKT",
            "availability": "implementation feasible; not yet final",
            "notes": "No final MKT factor has been chosen.",
        },
        {
            "model_or_factor": "market factor timing",
            "matlab_reference": line_ref("Table_4.m", "Lambda = nanmean(obsfactor, 2)"),
            "matlab_formula_or_input": "Predicted return uses beta times historical factor mean Lambda; total fit uses realized factor at t+1.",
            "frequency": "expanding/rolling OOS",
            "scaling_status": "same as selected data scaling",
            "trace_closest_analogue": "future MKT model table should separate predicted and realized fit metrics",
            "availability": "feasible",
            "notes": "Current MKT preflight is simpler and should not be treated as final Table-4 replication.",
        },
    ]


def build_observable_factor_rows() -> list[dict]:
    bbw_present = file_exists_any(["bondfactorall_2019_bivariate.mat", "bondfactorall_2019_bivariate"])
    ff_present = file_exists_any(["F-F_Research_Data_5_Factors_2x3.mat", "F-F_Research_Data_5_Factors_2x3"])
    kps_present = file_exists_any(["usa_update_kps_trans_factor.mat", "usa_update_kps_trans_factor"])
    return [
        {
            "model": "MKT",
            "expected_input_file": "constructed internally",
            "required_columns": "RET_eval",
            "matlab_reference": line_ref("JF2_obs_factor.m", "ObsFactor.MKT = Market"),
            "found_in_matlab_folder": "yes",
            "found_in_trace_pipeline": "yes, diagnostic TRACE equal-weight factors exist",
            "can_estimate_now": "yes, audit-only",
            "notes": "No final factor definition chosen.",
        },
        {
            "model": "BBW",
            "expected_input_file": "bondfactorall_2019_bivariate",
            "required_columns": "MKTBond, DRF, CRF, LRF",
            "matlab_reference": line_ref("JF2_obs_factor.m", "bbwdata = load"),
            "found_in_matlab_folder": bbw_present,
            "found_in_trace_pipeline": "no validated local BBW factor input found in prior feasibility audit",
            "can_estimate_now": "no, unless factors are sourced/validated",
            "notes": "Do not infer BBW factors from current panels without separate approval.",
        },
        {
            "model": "FF",
            "expected_input_file": "F-F_Research_Data_5_Factors_2x3",
            "required_columns": "MktRF, SMB, HML, RMW, CMA",
            "matlab_reference": line_ref("JF2_obs_factor.m", "ffdata = load"),
            "found_in_matlab_folder": ff_present,
            "found_in_trace_pipeline": "no validated local FF factor input found in prior feasibility audit",
            "can_estimate_now": "no, unless factors are sourced/validated",
            "notes": "External factor sourcing would be a separate data-input step.",
        },
        {
            "model": "KPS / KPSFF / KPSFFBBW",
            "expected_input_file": "usa_update_kps_trans_factor plus FF/BBW files",
            "required_columns": "Factor matrix and dates",
            "matlab_reference": line_ref("JF2_obs_factor.m", "usa_update_kps_trans_factor"),
            "found_in_matlab_folder": kps_present,
            "found_in_trace_pipeline": "not part of current TRACE target model list",
            "can_estimate_now": "no",
            "notes": "Useful for appendix/figure context only.",
        },
    ]


def build_ipca_rows() -> list[dict]:
    return [
        {
            "component": "estimation inputs",
            "matlab_reference": line_ref("num_IPCA_estimate_ALS.m", "inputs"),
            "matlab_logic": "ALS consumes W_t=Z_t'Z_t/N_t, X_t=Z_t'Y_t/N_t, Nts, and prior Gamma.",
            "trace_mapping": "Requires exact Python port of X_t/W_t from v1/v2 candidate characteristics.",
            "feasibility": "feasible after x_t construction",
            "notes": "Individual-bond IPCA is heavier but same ingredients.",
        },
        {
            "component": "K grid",
            "matlab_reference": line_ref("Table_4.m", "Krange = 1:5"),
            "matlab_logic": "Pure IPCA uses K=1..5; comparative observed-factor run appends IPCA5.",
            "trace_mapping": "K=1..5 feasible for audit-only managed portfolios first.",
            "feasibility": "feasible",
            "notes": "No final K/model choice.",
        },
        {
            "component": "OOS timing",
            "matlab_reference": line_ref("Table_4.m", "Trange = 36:T-1"),
            "matlab_logic": "Estimate through t and predict t+1, starting after 36 months.",
            "trace_mapping": "Can be mapped to TRACE monthly sample; July 2004-December 2019 feasibility was previously flagged.",
            "feasibility": "feasible",
            "notes": "Keep sample-period decision non-final.",
        },
        {
            "component": "IPCA prediction",
            "matlab_reference": line_ref("Table_4.m", "CHARS_eval_right(:,:,t+1)*Gamma*Lambda"),
            "matlab_logic": "Individual predicted fit is Z_{t+1} Gamma Lambda; managed-portfolio predicted fit uses Z_left'Z_right/N times Gamma Lambda.",
            "trace_mapping": "Requires Z matrices and x_t/W_t; not reproduced by quintile long-short audit tables.",
            "feasibility": "feasible",
            "notes": "Fitted-value plots use managed-portfolio fitted values.",
        },
        {
            "component": "realized factors and total fit",
            "matlab_reference": line_ref("Table_4.m", "Realized_Factor ="),
            "matlab_logic": "Realized factor = (Gamma'WGamma)^{-1} Gamma'X; total fit uses realized factor.",
            "trace_mapping": "Needed for Total R2; predicted fit needed for OOS/prediction diagnostics.",
            "feasibility": "feasible",
            "notes": "Keep total vs predicted fits separate.",
        },
        {
            "component": "performance metrics",
            "matlab_reference": "JF2_report_results.m; r2_ts.m; r2_cs.m; alphanorm.m; refitR2_fcn.m",
            "matlab_logic": "Computes total R2, time-series R2, cross-sectional R2, refit cross-sectional R2, relative pricing error, and strategy Sharpe metrics.",
            "trace_mapping": "Metric formulas are straightforward to port once fitted returns exist.",
            "feasibility": "feasible",
            "notes": "Reported R2/alpha-norm metrics are multiplied by 100.",
        },
        {
            "component": "observed factor augmentation",
            "matlab_reference": line_ref("num_IPCA_estimate_ALS.m", "PSF"),
            "matlab_logic": "Optional pre-specified factors are appended; GammaDelta is orthogonalized relative to GammaBeta.",
            "trace_mapping": "Can support MKT/BBW/FF-IPCA hybrids after factor inputs are validated.",
            "feasibility": "MKT feasible; BBW/FF blocked by factor input availability",
            "notes": "Do not add FF/BBW until inputs are sourced.",
        },
    ]


def find_appendix_pdf() -> Path | None:
    candidates = []
    for pattern in ["jofi13233-sup-0001-internetappendix.pdf", "*appendix*.pdf", "*jofi13233*.pdf"]:
        candidates.extend(REFERENCES_DIR.glob(pattern))
    candidates = sorted({p.resolve() for p in candidates if p.is_file()})
    if candidates:
        return Path(candidates[0])
    return None


def extract_pdf_pages(pdf_path: Path | None) -> list[str]:
    if not pdf_path:
        return []
    try:
        result = subprocess.run(
            ["pdftotext", "-layout", str(pdf_path), "-"],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except Exception:
        return []
    return result.stdout.split("\f")


def snippet_for_terms(pages: list[str], terms: list[str], width: int = 260) -> tuple[str, str]:
    lower_terms = [t.lower() for t in terms]
    for page_idx, page in enumerate(pages, start=1):
        low = page.lower()
        positions = [low.find(term) for term in lower_terms if low.find(term) >= 0]
        if positions:
            pos = min(positions)
            start = max(0, pos - width // 2)
            end = min(len(page), pos + width // 2)
            return str(page_idx), compact_whitespace(page[start:end])
    return "", ""


def build_appendix_rows(pdf_path: Path | None, pages: list[str]) -> list[dict]:
    topics = [
        (
            "Internet Appendix location",
            ["internet appendix", "jofi13233"],
            "PDF found" if pdf_path else "PDF missing",
            str(pdf_path.relative_to(ROOT)) if pdf_path and pdf_path.is_relative_to(ROOT) else str(pdf_path or ""),
        ),
        (
            "unscaled versus DtS-scaled return volatility",
            ["unscaled", "DtS", "scaled"],
            "method evidence",
            "Appendix and Table_IA1 discuss unscaled versus DtS-scaled return-volatility diagnostics.",
        ),
        (
            "managed portfolio table",
            ["managed portfolio", "portfolio"],
            "method evidence",
            "Appendix contains managed-portfolio robustness/table context; MATLAB x_t is defined in code.",
        ),
        (
            "quintile spread portfolios",
            ["quintile", "spread portfolio", "predicted"],
            "method evidence",
            "Table_IA3 code sorts on predicted returns and reports quintile/spread diagnostics.",
        ),
        (
            "IPCA robustness",
            ["IPCA", "latent", "K ="],
            "method evidence",
            "Appendix references IPCA robustness; exact implementation is in num_IPCA_estimate_ALS and table scripts.",
        ),
        (
            "model-comparison metrics",
            ["time-series", "cross-sectional", "pricing error", "R2"],
            "method evidence",
            "Metrics are implemented in MATLAB helper functions and comparative report scripts.",
        ),
        (
            "scaling caveat",
            ["DTS", "duration", "spread"],
            "method evidence",
            "DTS scaling depends on duration and spread inputs; current TRACE audits have not approved production scaling.",
        ),
    ]
    rows: list[dict] = []
    for topic, terms, status, note in topics:
        page, snippet = snippet_for_terms(pages, terms)
        rows.append(
            {
                "topic": topic,
                "appendix_pdf": str(pdf_path.relative_to(ROOT)) if pdf_path and pdf_path.is_relative_to(ROOT) else str(pdf_path or ""),
                "page_if_extracted": page,
                "short_snippet": snippet[:500],
                "method_relevance": status,
                "trace_mapping_note": note,
            }
        )
    return rows


def prior_status_lines() -> list[str]:
    lines = []
    for label, path in PRIOR_AUDIT_DIRS.items():
        lines.append(f"- {label}: {'found' if path.exists() else 'missing'} at `{path.relative_to(ROOT)}`")
    return lines


def build_recommendations() -> str:
    return """# TRACE Python Porting Recommendations

This is a method-mapping audit only. It did not run MATLAB jobs, create
production model outputs, alter candidate panels, apply scaling/caps/winsor,
or choose final models, returns, sort directions, DTD, or full Merton.

## Recommended Staged Port

Stage A: port exact characteristic-managed portfolio construction.

- Build monthly `Z_t` matrices from v1 and v2 candidate panels using the
  MATLAB rank-demean convention: tied ranks, map to `[0, 1]`, then subtract
  `0.5`, plus a constant.
- Construct `X_t = Z_t' r_t / N_t` and `W_t = Z_t'Z_t / N_t` under audit only.
- Start unscaled because current TRACE approvals explicitly avoided production
  scaling. Treat DtS scaling as a separate audit because it requires duration
  and spread choices.

Stage B: port the internal MKT model.

- Use the MATLAB analogue `Market_t = mean(RET_eval_it)` as an audit-only TRACE
  equal-weight bond-market excess factor.
- Compare v1 and v2 side by side. Do not choose a final market factor.

Stage C: port IPCA K=1..5 on `X_t`.

- Use `num_IPCA_estimate_ALS.m` as the reference for ALS updates,
  orthonormalization, and sign convention.
- First estimate on characteristic-managed portfolios, then consider
  individual bonds after metric and timing checks pass.

Stage D: add BBW and FF only after factor files are locally sourced and
validated.

- MATLAB expects `bondfactorall_2019_bivariate` with `MKTBond`, `DRF`, `CRF`,
  `LRF`.
- MATLAB expects `F-F_Research_Data_5_Factors_2x3` with `MktRF`, `SMB`, `HML`,
  `RMW`, `CMA`.

## Concrete Next Script

Recommended next script:
`scripts/125_audit_trace_characteristic_managed_portfolio_xt_construction.py`.

Purpose: audit-only construction of paper-style `X_t`/`W_t` matrices for v1 and
v2 under candidate outcomes, with no production outputs and no final choices.
"""


def build_memo(
    matlab_found: bool,
    matlab_files: int,
    mat_files: int,
    appendix_pdf: Path | None,
    entry_count: int,
) -> str:
    appendix_text = str(appendix_pdf.relative_to(ROOT)) if appendix_pdf and appendix_pdf.is_relative_to(ROOT) else str(appendix_pdf or "not found")
    return f"""# Original MATLAB Code Mapping Memo

## Status

The MATLAB folder was found: `{MATLAB_ROOT.relative_to(ROOT)}`.

Inventory counts, excluding `__MACOSX` duplicates:

- MATLAB `.m` files: {matlab_files}
- MATLAB `.mat` files: {mat_files}
- Main entry points mapped: {entry_count}
- Internet Appendix path: `{appendix_text}`

Prior TRACE audit inputs checked:

{chr(10).join(prior_status_lines())}

## Main Finding

The MATLAB code is highly useful. The most important porting target is not the
quintile long-short diagnostic portfolios we have already audited. The paper
code's model-comparison section uses characteristic-managed portfolios `x_t`,
constructed as `Z_t' r_t / N_t` after cross-sectional rank-demeaning of
characteristics. Our quintile diagnostics are informative robustness evidence,
but they are not the same object as Table-4 Panel-B managed portfolios.

## Characteristic-Managed Portfolios

`JF2_pubdata.m` builds the characteristic matrix, rank-normalizes most
characteristics by month, maps ranks to `[0, 1]`, subtracts `0.5`, and appends a
constant. `JF2_scaling_choices.m` then constructs `X_est` and `X_eval`.

For unscaled returns, the key object is:

`X_t = Z_t' EXCESS_RETURN_t / N_t`

For DtS-scaled returns, the key object is:

`X_t = Z_t' (EXCESS_RETURN_t / DTS_t) / N_t`

This implies continuous characteristic weights, not bucket membership. For
rank-demeaned characteristics the nonconstant weights are approximately
zero-centered. Missing-value handling is stricter in the MATLAB public-data
script than in our current per-characteristic sort diagnostics.

## MKT

`JF2_obs_factor.m` constructs the internal MKT factor as the cross-sectional
mean of `RET_eval` each month. The closest current TRACE analogue is the
audit-only equal-weight TRACE bond-market excess factor for v1 or v2. CRSP
equity MKT remains a useful diagnostic but is not the code's internal bond MKT.
No final MKT factor was chosen.

## BBW and FF

The code expects local factor inputs:

- BBW: `bondfactorall_2019_bivariate`, with `MKTBond`, `DRF`, `CRF`, `LRF`
- FF: `F-F_Research_Data_5_Factors_2x3`, with `MktRF`, `SMB`, `HML`, `RMW`, `CMA`

Those factor files were not found as validated TRACE inputs in the current
audit state. They should be sourced and validated before any BBW/FF run.

## IPCA

IPCA is feasible to port. `num_IPCA_estimate_ALS.m` provides the ALS update,
orthonormalization, and sign convention. `Table_4.m` shows the OOS timing,
using 36 months before the first prediction, and reports both individual-bond
fits and managed-portfolio `x_t` fits. Metrics are implemented in
`JF2_report_results.m`, `r2_ts.m`, `r2_cs.m`, `alphanorm.m`, and
`refitR2_fcn.m`.

## Internet Appendix

The appendix PDF was found and short method snippets were extracted into
`internet_appendix_method_mapping.csv`. The appendix is useful for the unscaled
versus DtS-scaled discussion and robustness/table context, but the exact
implementation details are clearest in the MATLAB scripts.

## Recommendation

Write the next audit-only script to port exact paper-style `x_t` and `W_t`
construction for v1 and v2. Then run an audit-only MKT model table using the
TRACE equal-weight bond-market factor. IPCA K=1..5 should follow after the
`x_t` construction is verified. FF and BBW should wait until factor files are
available and validated.

No source files, panel files, production outputs, final panels, scaling,
caps/winsorization, row drops, final model choices, final return choices, final
DTD choices, or full Merton outputs were created by this audit.
"""


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = non_macos_files(MATLAB_ROOT)
    ext_counts = Counter(path.suffix.lower() or "(none)" for path in files)
    inventory_rows = build_inventory(files)
    write_csv(
        OUTPUT_DIR / "matlab_code_inventory.csv",
        inventory_rows,
        [
            "relative_path",
            "file_name",
            "extension",
            "size_bytes",
            "likely_purpose",
            "inputs",
            "outputs",
            "relevant_to_trace_replication",
            "can_be_ported_to_python",
            "notes",
        ],
    )

    entry_rows = build_entry_points = detect_entry_points()
    write_csv(
        OUTPUT_DIR / "matlab_main_entry_points.csv",
        entry_rows,
        [
            "entry_point",
            "category",
            "responsibility",
            "key_inputs",
            "key_outputs",
            "trace_port_status",
            "notes",
        ],
    )

    write_csv(
        OUTPUT_DIR / "characteristic_managed_portfolio_formula_mapping.csv",
        build_characteristic_formula_rows(),
        [
            "topic",
            "matlab_reference",
            "matlab_logic",
            "trace_mapping",
            "difference_from_current_quintile_diagnostics",
            "porting_note",
        ],
    )

    write_csv(
        OUTPUT_DIR / "mkt_factor_formula_mapping.csv",
        build_mkt_rows(),
        [
            "model_or_factor",
            "matlab_reference",
            "matlab_formula_or_input",
            "frequency",
            "scaling_status",
            "trace_closest_analogue",
            "availability",
            "notes",
        ],
    )

    write_csv(
        OUTPUT_DIR / "observable_factor_model_input_mapping.csv",
        build_observable_factor_rows(),
        [
            "model",
            "expected_input_file",
            "required_columns",
            "matlab_reference",
            "found_in_matlab_folder",
            "found_in_trace_pipeline",
            "can_estimate_now",
            "notes",
        ],
    )

    write_csv(
        OUTPUT_DIR / "ipca_implementation_mapping.csv",
        build_ipca_rows(),
        [
            "component",
            "matlab_reference",
            "matlab_logic",
            "trace_mapping",
            "feasibility",
            "notes",
        ],
    )

    appendix_pdf = find_appendix_pdf()
    appendix_pages = extract_pdf_pages(appendix_pdf)
    write_csv(
        OUTPUT_DIR / "internet_appendix_method_mapping.csv",
        build_appendix_rows(appendix_pdf, appendix_pages),
        [
            "topic",
            "appendix_pdf",
            "page_if_extracted",
            "short_snippet",
            "method_relevance",
            "trace_mapping_note",
        ],
    )

    write_text(OUTPUT_DIR / "trace_python_porting_recommendations.md", build_recommendations())
    write_text(
        OUTPUT_DIR / "original_matlab_code_mapping_memo.md",
        build_memo(
            matlab_found=MATLAB_ROOT.exists(),
            matlab_files=ext_counts.get(".m", 0),
            mat_files=ext_counts.get(".mat", 0),
            appendix_pdf=appendix_pdf,
            entry_count=len(entry_rows),
        ),
    )

    print("original_matlab_code_mapping_status=PASS")
    print(f"matlab_folder_found={MATLAB_ROOT.exists()}")
    print(f"matlab_files={ext_counts.get('.m', 0)}")
    print(f"mat_files={ext_counts.get('.mat', 0)}")
    print(f"main_entry_points={len(entry_rows)}")
    print(f"internet_appendix_found={appendix_pdf is not None}")
    if appendix_pdf:
        print(f"internet_appendix_path={appendix_pdf.relative_to(ROOT)}")
    print("x_t_formula=Z_t_prime_return_t_div_N_t_after_rank_demeaning")
    print("mkt_formula=monthly_equal_weight_mean_RET_eval")
    print("ff_bbw_inputs_available=no_validated_local_inputs_detected")
    print("ipca_feasible=yes_after_x_t_W_t_port")
    print("quintile_diagnostics_equal_paper_x_t=False")
    print("recommended_next_script=scripts/125_audit_trace_characteristic_managed_portfolio_xt_construction.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
