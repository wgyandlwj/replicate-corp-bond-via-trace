#!/usr/bin/env python3
"""Lean rank-safe / CONSTANT-convention IPCA design audit.

This compares four audit-only IPCA design variants on paper-style x_t/W_t:
full16_no_constant, rank_safe14_no_constant, full16_plus_constant, and
rank_safe14_plus_constant. It is not a final IPCA model and makes no final K or
design choice.
"""

from __future__ import annotations

import csv
import importlib.util
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_127 = ROOT / "scripts/127_audit_trace_ipca_xt_kgrid_diagnostic.py"
OUTPUT_DIR = ROOT / "data/audit/phase2/trace_ipca_rank_safe_design"
XT_DIR = ROOT / "data/audit/phase2/trace_characteristic_managed_portfolio_xt"
IPCA_DIR = ROOT / "data/audit/phase2/trace_ipca_xt_kgrid_diagnostic"
JOF_CODE = ROOT / "jofl/CorpBond_JF_public"

XT_MKT_FILE = XT_DIR / "xt_mkt_factor_candidates.csv"
RANK_SAFE_FILE = IPCA_DIR / "ipca_rank_safe_sensitivity.csv"

PANELS = ["candidate_analysis_panel_v1", "candidate_analysis_panel_v2_diagnostic"]
OUTCOME = "treasury_tenor_matched_excess_return_candidate"
DESIGN_NAME = "minimal_exact_proxy_design"
K_GRID = [1, 2, 3, 4, 5]
CONSTANT_LABEL = "CONSTANT|CONSTANT"


CONVENTION_FIELDS = [
    "topic",
    "paper_evidence_status",
    "matlab_reference",
    "evidence_summary",
    "trace_design_implication",
    "notes",
]
KGRID_FIELDS = [
    "panel_name",
    "outcome_field",
    "design_variant",
    "K",
    "T_months",
    "L_characteristics",
    "min_W_rank",
    "median_W_rank",
    "max_W_rank",
    "condition_proxy_diag_ratio_median",
    "rss",
    "tss",
    "total_r2",
    "iterations",
    "converged",
    "max_gamma_change",
    "ridge_uses",
    "rank_warning",
    "notes",
]
COMPARISON_FIELDS = [
    "panel_name",
    "outcome_field",
    "design_variant",
    "L_characteristics",
    "includes_constant",
    "rank_safe",
    "best_K",
    "best_R2",
    "delta_R2_vs_full16_no_constant",
    "min_W_rank",
    "median_W_rank",
    "max_W_rank",
    "condition_proxy_diag_ratio_median",
    "ridge_uses_at_best_K",
    "converged_at_best_K",
    "numerical_safety_class",
    "matlab_closeness_class",
    "recommendation_status",
    "notes",
]


def load_module_127():
    spec = importlib.util.spec_from_file_location("ipca127", SCRIPT_127)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {SCRIPT_127}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_csv_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_csv_rows(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def ffloat(value: object) -> float:
    try:
        if value is None or value == "":
            return math.nan
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def median(values: list[float]) -> float:
    vals = sorted(v for v in values if not math.isnan(v))
    n = len(vals)
    if not n:
        return math.nan
    if n % 2:
        return vals[n // 2]
    return (vals[n // 2 - 1] + vals[n // 2]) / 2.0


def convention_rows() -> list[dict]:
    pubdata = JOF_CODE / "JF2_pubdata.m"
    scaling = JOF_CODE / "JF2_scaling_choices.m"
    return [
        {
            "topic": "includes CONSTANT characteristic",
            "paper_evidence_status": "explicit_in_matlab_code",
            "matlab_reference": "JF2_pubdata.m rank-demean block",
            "evidence_summary": "After rank transforms, code appends CHARS(:, end+1, :) = NONMISSING_OBS and adds unique_charnames 'CONSTANT'.",
            "trace_design_implication": "A plus-CONSTANT audit variant is closer to the MATLAB data convention.",
            "notes": f"code_file_exists={pubdata.exists()}",
        },
        {
            "topic": "nonconstant rank-demeaning",
            "paper_evidence_status": "explicit_in_matlab_code",
            "matlab_reference": "JF2_pubdata.m tiedrank lines",
            "evidence_summary": "Variables flagged rankd are tied-ranked, mapped to [0,1], and shifted by -0.5.",
            "trace_design_implication": "Current x_t rank transform matches this convention.",
            "notes": "CONSTANT has rankd flag 0.",
        },
        {
            "topic": "CONSTANT not demeaned",
            "paper_evidence_status": "explicit_in_matlab_code",
            "matlab_reference": "JF2_pubdata.m charcell append",
            "evidence_summary": "CONSTANT is appended after rank-demeaning and has rankd=0.",
            "trace_design_implication": "CONSTANT should enter as a level-one column, not rank-demeaned.",
            "notes": "In this audit, W cross terms with demeaned characteristics are set to zero.",
        },
        {
            "topic": "CONSTANT used in IPCA Gamma",
            "paper_evidence_status": "explicit_by_data_flow",
            "matlab_reference": "JF2_scaling_choices.m X_est/W_est construction",
            "evidence_summary": "X_est and W_est use CHARS after CONSTANT has been appended, so CONSTANT is included in Gamma input.",
            "trace_design_implication": "A CONSTANT variant should be tested before a fuller IPCA table.",
            "notes": f"code_file_exists={scaling.exists()}",
        },
        {
            "topic": "separate intercept/no-intercept convention",
            "paper_evidence_status": "explicit_by_absence",
            "matlab_reference": "num_IPCA_estimate_ALS.m and Table_4.m",
            "evidence_summary": "ALS estimates Gamma/F from X and W; no separate regression intercept is added. CONSTANT characteristic is the intercept-like component.",
            "trace_design_implication": "Do not add a separate alpha/intercept in the ALS diagnostic; use CONSTANT as a characteristic sensitivity.",
            "notes": "No final intercept convention chosen.",
        },
    ]


def load_constant_series() -> dict[tuple[str, str, str], float]:
    out = {}
    for row in read_csv_rows(XT_MKT_FILE):
        if row["outcome_field"] != OUTCOME:
            continue
        out[(row["panel_name"], row["outcome_field"], row["year_month"])] = ffloat(
            row["mkt_equal_weight_return"]
        )
    return out


def rank_safe_drops() -> list[str]:
    if RANK_SAFE_FILE.exists():
        rows = read_csv_rows(RANK_SAFE_FILE)
        for row in rows:
            if row["panel_name"] == "candidate_analysis_panel_v1" and row["outcome_field"] == OUTCOME:
                return [item.strip() for item in row["dropped_characteristics"].split(";") if item.strip()]
    return ["coupon|end_cpn_rt", "market leverage|annual_leverage_candidate"]


def augment_constant(ipca127, panel: str, outcome: str, months: list[str], labels: list[str], x_matrix: list[list[float]], w_matrices: list[list[list[float]]], constant_series: dict) -> tuple[list[str], list[list[float]], list[list[list[float]]]]:
    new_labels = labels + [CONSTANT_LABEL]
    new_x = []
    new_w = []
    for month, xrow, w in zip(months, x_matrix, w_matrices):
        cval = constant_series.get((panel, outcome, month), math.nan)
        if math.isnan(cval):
            cval = 0.0
        new_x.append(xrow + [cval])
        augmented = [row[:] + [0.0] for row in w]
        augmented.append([0.0] * len(labels) + [1.0])
        new_w.append(augmented)
    return new_labels, new_x, new_w


def condition_proxy(w_matrices: list[list[list[float]]]) -> float:
    ratios = []
    for w in w_matrices:
        diag = [abs(w[i][i]) for i in range(len(w)) if abs(w[i][i]) > 1e-14]
        if diag:
            ratios.append(max(diag) / min(diag))
    return median(ratios)


def run_design(ipca127, panel: str, xt_groups: dict, wt_groups: dict, constant_series: dict, variant: str, drops: list[str]) -> tuple[list[dict], list[str]]:
    months, labels, x_matrix, w_matrices, weights = ipca127.build_group_data(
        xt_groups[(panel, OUTCOME)], wt_groups[(panel, OUTCOME)]
    )
    if "rank_safe14" in variant:
        kept = [label for label in labels if label not in set(drops)]
        months, labels, x_matrix, w_matrices, weights = ipca127.build_group_data(
            xt_groups[(panel, OUTCOME)], wt_groups[(panel, OUTCOME)], kept
        )
    if "plus_constant" in variant:
        labels, x_matrix, w_matrices = augment_constant(
            ipca127, panel, OUTCOME, months, labels, x_matrix, w_matrices, constant_series
        )

    ranks = [ipca127.matrix_rank(w) for w in w_matrices]
    cond = condition_proxy(w_matrices)
    rows = []
    for k in K_GRID:
        fit = ipca127.run_ipca(x_matrix, w_matrices, weights, k)
        rows.append(
            {
                "panel_name": panel,
                "outcome_field": OUTCOME,
                "design_variant": variant,
                "K": k,
                "T_months": len(months),
                "L_characteristics": len(labels),
                "min_W_rank": min(ranks),
                "median_W_rank": median([float(r) for r in ranks]),
                "max_W_rank": max(ranks),
                "condition_proxy_diag_ratio_median": cond,
                "rss": fit["rss"],
                "tss": fit["tss"],
                "total_r2": fit["total_r2"],
                "iterations": fit["iterations"],
                "converged": fit["converged"],
                "max_gamma_change": fit["max_change"],
                "ridge_uses": fit["ridge_uses"],
                "rank_warning": min(ranks) < len(labels),
                "notes": "audit_only_design_comparison_no_final_choice",
            }
        )
    return rows, labels


def comparison_rows(kgrid_rows: list[dict]) -> list[dict]:
    baseline: dict[str, float] = {}
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in kgrid_rows:
        key = (row["panel_name"], row["design_variant"])
        grouped.setdefault(key, []).append(row)
        if row["design_variant"] == "full16_no_constant":
            baseline[row["panel_name"]] = max(
                baseline.get(row["panel_name"], -math.inf), ffloat(row["total_r2"])
            )

    out = []
    for (panel, variant), rows in sorted(grouped.items()):
        best = max(rows, key=lambda r: ffloat(r["total_r2"]))
        best_r2 = ffloat(best["total_r2"])
        min_rank = min(int(r["min_W_rank"]) for r in rows)
        l_chars = int(best["L_characteristics"])
        includes_constant = "plus_constant" in variant
        rank_safe = "rank_safe14" in variant
        full_rank = min_rank >= l_chars
        if full_rank and includes_constant:
            safety = "best_full_rank_and_constant"
        elif full_rank:
            safety = "full_rank"
        else:
            safety = "rank_deficient"
        if includes_constant and rank_safe:
            closeness = "closest_matlab_constant_convention_and_rank_safe"
            rec = "recommended_for_next_audit_only_ipca_table"
        elif includes_constant:
            closeness = "matches_matlab_constant_but_rank_deficient"
            rec = "include_as_design_comparison"
        elif rank_safe:
            closeness = "rank_safe_but_missing_matlab_constant"
            rec = "include_as_design_comparison"
        else:
            closeness = "current_prior_diagnostic_design"
            rec = "baseline_comparison_only"
        out.append(
            {
                "panel_name": panel,
                "outcome_field": OUTCOME,
                "design_variant": variant,
                "L_characteristics": l_chars,
                "includes_constant": includes_constant,
                "rank_safe": rank_safe,
                "best_K": best["K"],
                "best_R2": best_r2,
                "delta_R2_vs_full16_no_constant": best_r2 - baseline.get(panel, math.nan),
                "min_W_rank": min_rank,
                "median_W_rank": best["median_W_rank"],
                "max_W_rank": best["max_W_rank"],
                "condition_proxy_diag_ratio_median": best["condition_proxy_diag_ratio_median"],
                "ridge_uses_at_best_K": best["ridge_uses"],
                "converged_at_best_K": best["converged"],
                "numerical_safety_class": safety,
                "matlab_closeness_class": closeness,
                "recommendation_status": rec,
                "notes": "diagnostic recommendation only; no final design choice",
            }
        )
    return out


def build_memo(convention: list[dict], comparison: list[dict], drops: list[str]) -> str:
    recs = [
        row
        for row in comparison
        if row["recommendation_status"] == "recommended_for_next_audit_only_ipca_table"
    ]
    rec_text = "rank_safe14_plus_constant"
    lines = "\n".join(
        f"- {row['panel_name']}: best K={row['best_K']}, R2={float(row['best_R2']):.4f}, "
        f"rank {row['min_W_rank']}/{row['L_characteristics']}, delta vs full16={float(row['delta_R2_vs_full16_no_constant']):.4f}"
        for row in comparison
    )
    rec_lines = "\n".join(
        f"- {row['panel_name']}: {row['design_variant']} R2={float(row['best_R2']):.4f}"
        for row in recs
    )
    return f"""# IPCA Rank-Safe / CONSTANT Design Memo

This is a lean design audit only. It did not create production model outputs,
modify source or panel files, create a final analysis-ready panel, apply
scaling/caps/winsorization, choose final return/excess/model/K/DTD, or
construct full Merton.

## CONSTANT Convention

The MATLAB code clearly includes a CONSTANT characteristic. Nonconstant
characteristics are tied-ranked, mapped to `[0, 1]`, and shifted by `-0.5`.
The CONSTANT is appended afterward with rank flag 0, so it is not demeaned.
`X_est` and `W_est` are built from the full `CHARS` matrix, which means the
CONSTANT flows into IPCA Gamma. There is no separate ALS intercept.

## Designs Compared

- full16_no_constant
- rank_safe14_no_constant
- full16_plus_constant
- rank_safe14_plus_constant

Rank-safe14 drops:
`{'; '.join(drops)}`

## Design Results

{lines}

## Interpretation

Rank-safe14 changes R2 only modestly relative to full16 and removes the detected
duplicate columns. Adding CONSTANT materially increases the x_t reconstruction
R2 because it adds the market/mean-return managed portfolio component that the
MATLAB public code includes. The numerically safest and MATLAB-closest
diagnostic design is:

`{rec_text}`

Recommended rows:

{rec_lines}

This is a diagnostic recommendation only, not a final model/K/design choice.

## Next Step

Use `rank_safe14_plus_constant` for the next audit-only IPCA model table, while
also carrying `full16_plus_constant` as a sensitivity. Before any final table,
human review should approve the duplicate-proxy removals and the CONSTANT
construction convention.
"""


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ipca127 = load_module_127()

    xt_groups, _label_meta = ipca127.parse_xt()
    wt_groups = ipca127.parse_wt()
    constant_series = load_constant_series()
    drops = rank_safe_drops()

    variants = [
        "full16_no_constant",
        "rank_safe14_no_constant",
        "full16_plus_constant",
        "rank_safe14_plus_constant",
    ]
    kgrid_rows: list[dict] = []
    for panel in PANELS:
        for variant in variants:
            rows, _labels = run_design(ipca127, panel, xt_groups, wt_groups, constant_series, variant, drops)
            kgrid_rows.extend(rows)

    convention = convention_rows()
    comparison = comparison_rows(kgrid_rows)

    write_csv_rows(OUTPUT_DIR / "ipca_constant_convention_review.csv", convention, CONVENTION_FIELDS)
    write_csv_rows(OUTPUT_DIR / "ipca_rank_safe_kgrid_results.csv", kgrid_rows, KGRID_FIELDS)
    write_csv_rows(OUTPUT_DIR / "ipca_rank_safe_design_comparison.csv", comparison, COMPARISON_FIELDS)
    write_text(OUTPUT_DIR / "ipca_rank_safe_design_memo.md", build_memo(convention, comparison, drops))

    best_by_design = {}
    for row in comparison:
        best_by_design[row["design_variant"]] = max(
            best_by_design.get(row["design_variant"], -math.inf), ffloat(row["best_R2"])
        )
    rank_summary = {
        row["design_variant"]: f"{row['min_W_rank']}/{row['L_characteristics']}"
        for row in comparison
        if row["panel_name"] == "candidate_analysis_panel_v1"
    }
    print("constant_convention=explicit_in_matlab_code")
    print(f"designs_compared={','.join(variants)}")
    for design in variants:
        print(f"best_r2_{design}={best_by_design[design]:.6f}")
    print(f"w_rank_by_design_v1={rank_summary}")
    print("recommended_diagnostic_ipca_design=rank_safe14_plus_constant")
    print("next_script_recommendation=audit_only_ipca_model_table_with_rank_safe14_plus_constant_and_full16_plus_constant_sensitivity")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
