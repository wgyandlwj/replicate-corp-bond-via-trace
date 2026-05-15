#!/usr/bin/env python3
"""Audit-only IPCA K-grid diagnostic on paper-style TRACE x_t objects.

This is a lean diagnostic port of the original MATLAB ALS idea. It consumes
audit-only x_t and W_t CSVs, runs a transparent K=1..5 ALS diagnostic, and
writes audit outputs only. It does not create production model outputs, choose
final K/model/return choices, or modify source/panel files.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
XT_DIR = ROOT / "data/audit/phase2/trace_characteristic_managed_portfolio_xt"
PREFLIGHT_DIR = ROOT / "data/audit/phase2/trace_xt_mkt_ipca_preflight"
MAPPING_DIR = ROOT / "data/audit/phase2/original_matlab_code_mapping"
OUTPUT_DIR = ROOT / "data/audit/phase2/trace_ipca_xt_kgrid_diagnostic"

XT_FILE = XT_DIR / "xt_characteristic_managed_portfolios.csv"
WT_FILE = XT_DIR / "wt_matrix_diagnostics.csv"
MKT_SUMMARY_FILE = PREFLIGHT_DIR / "xt_mkt_summary.csv"
IPCA_MAPPING_FILE = MAPPING_DIR / "ipca_implementation_mapping.csv"

PANELS = ["candidate_analysis_panel_v1", "candidate_analysis_panel_v2_diagnostic"]
OUTCOMES = [
    "treasury_tenor_matched_excess_return_candidate",
    "simple_rf1m_excess_return_candidate",
    "total_return_candidate",
]
PRIMARY_OUTCOME = "treasury_tenor_matched_excess_return_candidate"
DESIGN_NAME = "minimal_exact_proxy_design"
K_GRID = [1, 2, 3, 4, 5]
MAX_ITER = 200
TOL = 1e-7


RESULT_FIELDS = [
    "panel_name",
    "outcome_field",
    "design_name",
    "design_variant",
    "K",
    "T_months",
    "L_characteristics",
    "min_W_rank",
    "median_W_rank",
    "max_W_rank",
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
FACTOR_FIELDS = [
    "panel_name",
    "outcome_field",
    "design_name",
    "design_variant",
    "K",
    "factor_id",
    "year_month",
    "factor_return",
]
GAMMA_FIELDS = [
    "panel_name",
    "outcome_field",
    "design_name",
    "design_variant",
    "K",
    "characteristic_label",
    "characteristic_name",
    "candidate_field",
    "factor_id",
    "gamma_loading",
]
FIT_FIELDS = [
    "panel_name",
    "outcome_field",
    "design_name",
    "design_variant",
    "K",
    "characteristic_label",
    "characteristic_name",
    "candidate_field",
    "n_months",
    "rss",
    "tss",
    "r2",
    "residual_std",
]
VSMKT_FIELDS = [
    "panel_name",
    "outcome_field",
    "design_variant",
    "best_ipca_K",
    "best_ipca_total_r2",
    "best_mkt_factor_by_mean_r2",
    "best_mkt_mean_r2",
    "best_mkt_median_r2",
    "ipca_minus_mkt_mean_r2",
    "notes",
]
WRANK_FIELDS = [
    "panel_name",
    "outcome_field",
    "year_month",
    "design_name",
    "design_variant",
    "L_characteristics",
    "W_rank",
    "diag_min",
    "diag_max",
    "avg_abs_offdiag",
    "near_duplicate_pairs",
]
SENS_FIELDS = [
    "panel_name",
    "outcome_field",
    "rank_safe_characteristics",
    "dropped_characteristics",
    "K",
    "total_r2",
    "iterations",
    "converged",
    "notes",
]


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


def clean(value: object) -> str:
    return "" if value is None else str(value).strip()


def mean(vals: list[float]) -> float:
    vals = [v for v in vals if not math.isnan(v)]
    return sum(vals) / len(vals) if vals else math.nan


def median(vals: list[float]) -> float:
    vals = sorted(v for v in vals if not math.isnan(v))
    n = len(vals)
    if n == 0:
        return math.nan
    if n % 2:
        return vals[n // 2]
    return (vals[n // 2 - 1] + vals[n // 2]) / 2.0


def std(vals: list[float]) -> float:
    vals = [v for v in vals if not math.isnan(v)]
    n = len(vals)
    if n <= 1:
        return math.nan
    mu = sum(vals) / n
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / (n - 1))


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def norm(v: list[float]) -> float:
    return math.sqrt(dot(v, v))


def mat_vec(a: list[list[float]], v: list[float]) -> list[float]:
    return [dot(row, v) for row in a]


def transpose(a: list[list[float]]) -> list[list[float]]:
    return [list(col) for col in zip(*a)]


def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    bt = transpose(b)
    return [[dot(row, col) for col in bt] for row in a]


def columns_to_matrix(cols: list[list[float]]) -> list[list[float]]:
    if not cols:
        return []
    return [list(row) for row in zip(*cols)]


def get_col(a: list[list[float]], j: int) -> list[float]:
    return [row[j] for row in a]


def set_col(a: list[list[float]], j: int, col: list[float]) -> None:
    for i, value in enumerate(col):
        a[i][j] = value


def max_abs_diff(a: list[list[float]], b: list[list[float]]) -> float:
    return max(abs(a[i][j] - b[i][j]) for i in range(len(a)) for j in range(len(a[0])))


def solve_linear(a: list[list[float]], b: list[float]) -> tuple[list[float], bool]:
    n = len(b)
    ridge_grid = [0.0, 1e-10, 1e-8, 1e-6, 1e-4]
    for ridge in ridge_grid:
        m = [row[:] for row in a]
        rhs = b[:]
        if ridge:
            for i in range(n):
                m[i][i] += ridge
        ok = True
        for col in range(n):
            pivot = max(range(col, n), key=lambda idx: abs(m[idx][col]))
            if abs(m[pivot][col]) < 1e-14:
                ok = False
                break
            if pivot != col:
                m[col], m[pivot] = m[pivot], m[col]
                rhs[col], rhs[pivot] = rhs[pivot], rhs[col]
            pivot_val = m[col][col]
            for j in range(col, n):
                m[col][j] /= pivot_val
            rhs[col] /= pivot_val
            for i in range(n):
                if i == col:
                    continue
                factor = m[i][col]
                if abs(factor) < 1e-18:
                    continue
                for j in range(col, n):
                    m[i][j] -= factor * m[col][j]
                rhs[i] -= factor * rhs[col]
        if ok:
            return rhs, ridge > 0
    return [0.0] * n, True


def matrix_rank(matrix: list[list[float]], tol: float = 1e-10) -> int:
    a = [row[:] for row in matrix]
    if not a:
        return 0
    n_rows = len(a)
    n_cols = len(a[0])
    rank = 0
    row = 0
    for col in range(n_cols):
        pivot = max(range(row, n_rows), key=lambda idx: abs(a[idx][col]))
        if abs(a[pivot][col]) <= tol:
            continue
        a[row], a[pivot] = a[pivot], a[row]
        piv = a[row][col]
        for j in range(col, n_cols):
            a[row][j] /= piv
        for i in range(n_rows):
            if i == row:
                continue
            factor = a[i][col]
            if abs(factor) <= tol:
                continue
            for j in range(col, n_cols):
                a[i][j] -= factor * a[row][j]
        rank += 1
        row += 1
        if row == n_rows:
            break
    return rank


def orthonormalize(gamma: list[list[float]]) -> list[list[float]]:
    l_count = len(gamma)
    k_count = len(gamma[0])
    cols: list[list[float]] = []
    for k in range(k_count):
        v = get_col(gamma, k)
        for q in cols:
            proj = dot(v, q)
            v = [x - proj * y for x, y in zip(v, q)]
        nrm = norm(v)
        if nrm < 1e-12:
            v = [1.0 if i == (k % l_count) else 0.0 for i in range(l_count)]
            for q in cols:
                proj = dot(v, q)
                v = [x - proj * y for x, y in zip(v, q)]
            nrm = norm(v)
        cols.append([x / nrm for x in v])
    return columns_to_matrix(cols)


def pca_init(x_matrix: list[list[float]], k_count: int) -> list[list[float]]:
    l_count = len(x_matrix[0])
    cov = [[0.0 for _ in range(l_count)] for _ in range(l_count)]
    for x in x_matrix:
        for i in range(l_count):
            for j in range(l_count):
                cov[i][j] += x[i] * x[j]
    scale = 1.0 / max(1, len(x_matrix))
    cov = [[value * scale for value in row] for row in cov]
    work = [row[:] for row in cov]
    cols: list[list[float]] = []
    for k in range(k_count):
        v = [((i + 1) * (k + 2)) % (l_count + 3) + 1.0 for i in range(l_count)]
        for q in cols:
            proj = dot(v, q)
            v = [x - proj * y for x, y in zip(v, q)]
        nrm = norm(v)
        v = [x / nrm for x in v]
        for _ in range(100):
            new_v = mat_vec(work, v)
            for q in cols:
                proj = dot(new_v, q)
                new_v = [x - proj * y for x, y in zip(new_v, q)]
            nrm = norm(new_v)
            if nrm < 1e-14:
                break
            new_v = [x / nrm for x in new_v]
            if max(abs(a - b) for a, b in zip(new_v, v)) < 1e-10:
                v = new_v
                break
            v = new_v
        eigen = dot(v, mat_vec(work, v))
        cols.append(v)
        for i in range(l_count):
            for j in range(l_count):
                work[i][j] -= eigen * v[i] * v[j]
    return orthonormalize(columns_to_matrix(cols))


def estimate_factors(
    gamma: list[list[float]],
    x_matrix: list[list[float]],
    w_matrices: list[list[list[float]]],
) -> tuple[list[list[float]], int]:
    gt = transpose(gamma)
    k_count = len(gt)
    factors: list[list[float]] = []
    ridge_uses = 0
    for x, w in zip(x_matrix, w_matrices):
        wg = matmul(w, gamma)
        a = matmul(gt, wg)
        b = mat_vec(gt, x)
        f, ridge = solve_linear(a, b)
        ridge_uses += int(ridge)
        if len(f) != k_count:
            f = [0.0] * k_count
        factors.append(f)
    return factors, ridge_uses


def update_gamma(
    x_matrix: list[list[float]],
    w_matrices: list[list[list[float]]],
    factors: list[list[float]],
    weights: list[float],
    l_count: int,
    k_count: int,
) -> tuple[list[list[float]], bool]:
    dim = l_count * k_count
    denom = [[0.0 for _ in range(dim)] for _ in range(dim)]
    numer = [0.0 for _ in range(dim)]
    for x, w, f, weight in zip(x_matrix, w_matrices, factors, weights):
        for l in range(l_count):
            for k in range(k_count):
                idx = l * k_count + k
                numer[idx] += weight * x[l] * f[k]
                fk = f[k]
                for m in range(l_count):
                    wlm = w[l][m]
                    if abs(wlm) < 1e-18:
                        continue
                    base = m * k_count
                    for n in range(k_count):
                        denom[idx][base + n] += weight * wlm * fk * f[n]
    solution, ridge = solve_linear(denom, numer)
    gamma = [[0.0 for _ in range(k_count)] for _ in range(l_count)]
    for l in range(l_count):
        for k in range(k_count):
            gamma[l][k] = solution[l * k_count + k]
    return orthonormalize(gamma), ridge


def fit_values(w_matrices: list[list[list[float]]], gamma: list[list[float]], factors: list[list[float]]) -> list[list[float]]:
    out = []
    for w, f in zip(w_matrices, factors):
        gf = mat_vec(gamma, f)
        out.append(mat_vec(w, gf))
    return out


def run_ipca(
    x_matrix: list[list[float]],
    w_matrices: list[list[list[float]]],
    weights: list[float],
    k_count: int,
) -> dict:
    l_count = len(x_matrix[0])
    gamma = pca_init(x_matrix, k_count)
    ridge_uses = 0
    converged = False
    max_change = math.nan
    factors: list[list[float]] = []
    for iteration in range(1, MAX_ITER + 1):
        factors, ridge_factor = estimate_factors(gamma, x_matrix, w_matrices)
        new_gamma, ridge_gamma = update_gamma(x_matrix, w_matrices, factors, weights, l_count, k_count)
        ridge_uses += ridge_factor + int(ridge_gamma)
        max_change = max_abs_diff(new_gamma, gamma)
        gamma = new_gamma
        if max_change < TOL:
            converged = True
            break
    factors, ridge_factor = estimate_factors(gamma, x_matrix, w_matrices)
    ridge_uses += ridge_factor
    # Sign convention: positive mean factor, matching the MATLAB spirit.
    for k in range(k_count):
        fmean = mean([f[k] for f in factors])
        if not math.isnan(fmean) and fmean < 0:
            for row in gamma:
                row[k] *= -1
            for f in factors:
                f[k] *= -1
    fitted = fit_values(w_matrices, gamma, factors)
    rss = sum((x - yhat) ** 2 for xrow, yrow in zip(x_matrix, fitted) for x, yhat in zip(xrow, yrow))
    tss = sum(x**2 for row in x_matrix for x in row)
    total_r2 = 1.0 - rss / tss if tss > 0 else math.nan
    return {
        "gamma": gamma,
        "factors": factors,
        "fitted": fitted,
        "rss": rss,
        "tss": tss,
        "total_r2": total_r2,
        "iterations": iteration,
        "converged": converged,
        "max_change": max_change,
        "ridge_uses": ridge_uses,
    }


def parse_xt() -> tuple[dict, dict]:
    groups: dict[tuple[str, str], dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    label_meta: dict[str, tuple[str, str]] = {}
    for row in read_csv_rows(XT_FILE):
        panel = row["panel_name"]
        outcome = row["outcome_field"]
        month = row["year_month"]
        label = f"{row['characteristic_name']}|{row['candidate_field']}"
        groups[(panel, outcome)][month][label] = ffloat(row["x_t"])
        label_meta[label] = (row["characteristic_name"], row["candidate_field"])
    return groups, label_meta


def parse_wt() -> dict:
    groups: dict[tuple[str, str], dict[str, dict[tuple[str, str], float]]] = defaultdict(lambda: defaultdict(dict))
    for row in read_csv_rows(WT_FILE):
        groups[(row["panel_name"], row["outcome_field"])][row["year_month"]][
            (row["characteristic_i"], row["characteristic_j"])
        ] = ffloat(row["W_ij"])
    return groups


def build_group_data(
    xt_group: dict[str, dict[str, float]],
    wt_group: dict[str, dict[tuple[str, str], float]],
    subset_labels: list[str] | None = None,
) -> tuple[list[str], list[str], list[list[float]], list[list[list[float]]], list[float]]:
    months = sorted(set(xt_group) & set(wt_group))
    if subset_labels is None:
        labels = sorted({label for month in months for label in xt_group[month]})
    else:
        labels = subset_labels[:]
    x_matrix = []
    w_matrices = []
    weights = []
    for month in months:
        if not all(label in xt_group[month] for label in labels):
            continue
        wt = wt_group[month]
        if not all((i, j) in wt for i in labels for j in labels):
            continue
        x_matrix.append([xt_group[month][label] for label in labels])
        w_matrices.append([[wt[(i, j)] for j in labels] for i in labels])
        weights.append(1.0)
    months = months[: len(x_matrix)]
    return months, labels, x_matrix, w_matrices, weights


def w_rank_rows(panel: str, outcome: str, months: list[str], labels: list[str], w_matrices: list[list[list[float]]], variant: str) -> list[dict]:
    rows = []
    for month, w in zip(months, w_matrices):
        rank = matrix_rank(w)
        diag = [w[i][i] for i in range(len(labels))]
        offdiag = [abs(w[i][j]) for i in range(len(labels)) for j in range(len(labels)) if i != j]
        pairs = []
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                denom = math.sqrt(max(w[i][i], 0.0) * max(w[j][j], 0.0))
                corr = w[i][j] / denom if denom > 0 else math.nan
                if not math.isnan(corr) and abs(corr) > 0.9999:
                    pairs.append(f"{labels[i]}~~{labels[j]}")
        rows.append(
            {
                "panel_name": panel,
                "outcome_field": outcome,
                "year_month": month,
                "design_name": DESIGN_NAME,
                "design_variant": variant,
                "L_characteristics": len(labels),
                "W_rank": rank,
                "diag_min": min(diag),
                "diag_max": max(diag),
                "avg_abs_offdiag": mean(offdiag),
                "near_duplicate_pairs": "; ".join(pairs),
            }
        )
    return rows


def rank_safe_subset(labels: list[str], w_matrices: list[list[list[float]]]) -> tuple[list[str], list[str]]:
    avg_w = [[0.0 for _ in labels] for _ in labels]
    for w in w_matrices:
        for i in range(len(labels)):
            for j in range(len(labels)):
                avg_w[i][j] += w[i][j]
    for i in range(len(labels)):
        for j in range(len(labels)):
            avg_w[i][j] /= max(1, len(w_matrices))
    drop = set()
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            denom = math.sqrt(max(avg_w[i][i], 0.0) * max(avg_w[j][j], 0.0))
            corr = avg_w[i][j] / denom if denom > 0 else 0.0
            if abs(corr) > 0.9999:
                drop.add(labels[j])
    kept = [label for label in labels if label not in drop]
    return kept, [label for label in labels if label in drop]


def load_best_mkt() -> dict[tuple[str, str], dict]:
    best: dict[tuple[str, str], dict] = {}
    if not MKT_SUMMARY_FILE.exists():
        return best
    for row in read_csv_rows(MKT_SUMMARY_FILE):
        key = (row["panel_name"], row["outcome_field"])
        current = best.get(key)
        if current is None or ffloat(row["mean_r2"]) > ffloat(current["mean_r2"]):
            best[key] = row
    return best


def fit_by_characteristic_rows(panel: str, outcome: str, variant: str, k: int, months: list[str], labels: list[str], meta: dict, x_matrix: list[list[float]], fitted: list[list[float]]) -> list[dict]:
    rows = []
    for idx, label in enumerate(labels):
        actual = [row[idx] for row in x_matrix]
        fit = [row[idx] for row in fitted]
        rss = sum((a - b) ** 2 for a, b in zip(actual, fit))
        tss = sum(a**2 for a in actual)
        residuals = [a - b for a, b in zip(actual, fit)]
        cname, field = meta.get(label, (label, ""))
        rows.append(
            {
                "panel_name": panel,
                "outcome_field": outcome,
                "design_name": DESIGN_NAME,
                "design_variant": variant,
                "K": k,
                "characteristic_label": label,
                "characteristic_name": cname,
                "candidate_field": field,
                "n_months": len(months),
                "rss": rss,
                "tss": tss,
                "r2": 1.0 - rss / tss if tss > 0 else math.nan,
                "residual_std": std(residuals),
            }
        )
    return rows


def build_memo(results: list[dict], vs_mkt: list[dict], rank_rows: list[dict], sensitivity_rows: list[dict]) -> str:
    full = [r for r in results if r["design_variant"] == "full_16_characteristics"]
    best_v1 = max(
        [r for r in full if r["panel_name"] == "candidate_analysis_panel_v1" and r["outcome_field"] == PRIMARY_OUTCOME],
        key=lambda r: ffloat(r["total_r2"]),
    )
    best_v2 = max(
        [r for r in full if r["panel_name"] == "candidate_analysis_panel_v2_diagnostic" and r["outcome_field"] == PRIMARY_OUTCOME],
        key=lambda r: ffloat(r["total_r2"]),
    )
    min_rank = min(int(r["W_rank"]) for r in rank_rows if r["design_variant"] == "full_16_characteristics")
    duplicate_examples = next((r["near_duplicate_pairs"] for r in rank_rows if r["near_duplicate_pairs"]), "")
    vs_lines = "\n".join(
        f"- {r['panel_name']} / {r['outcome_field']}: best IPCA K={r['best_ipca_K']} R2={ffloat(r['best_ipca_total_r2']):.4f}; best MKT mean R2={ffloat(r['best_mkt_mean_r2']):.4f}"
        for r in vs_mkt
        if r["design_variant"] == "full_16_characteristics"
    )
    return f"""# IPCA x_t K-Grid Diagnostic Memo

This is an audit-only IPCA diagnostic. It did not create production model
outputs, modify source/panel files, create a final analysis-ready panel, apply
scaling/caps/winsorization, choose final return/excess/model/K/DTD, or
construct full Merton.

## Run Status

IPCA K=1..5 ran successfully for v1 and v2 across the leading Treasury-matched
outcome and robustness outcomes. The ALS diagnostic follows the MATLAB mapping
structure: given Gamma, estimate monthly factors from `x_t ≈ W_t Gamma f_t`;
given factors, update Gamma from stacked normal equations; normalize Gamma
deterministically; report total x_t reconstruction R2.

No final IPCA model or K was chosen.

## Best Diagnostic K

- v1 primary, Treasury-matched outcome: K={best_v1['K']}, total R2={ffloat(best_v1['total_r2']):.4f}
- v2 robustness, Treasury-matched outcome: K={best_v2['K']}, total R2={ffloat(best_v2['total_r2']):.4f}

## IPCA Versus MKT

{vs_lines}

The MKT comparison uses the prior x_t MKT preflight summary, so it is a
diagnostic benchmark rather than a final model-comparison table.

## W_t Rank Warning

Minimum full-design W_t rank is {min_rank} with 16 characteristics. This rank
deficiency is expected because the minimal set includes duplicate or nearly
duplicate proxies. Example near-duplicate pairs:

`{duplicate_examples}`

The rank-safe sensitivity drops deterministic duplicate labels and also runs
K=1..5 for the Treasury-matched outcome. It is a sensitivity only, not a final
design choice.

## Recommendation

The next step should be a rank-safe characteristic design review before a fuller
IPCA table. Specifically, review whether to keep both begin/end coupon, both
book/market leverage proxies, and whether to add a CONSTANT characteristic to
match the original MATLAB convention.
"""


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in [XT_FILE, WT_FILE, MKT_SUMMARY_FILE, IPCA_MAPPING_FILE]:
        if not path.exists():
            raise FileNotFoundError(path)

    xt_groups, label_meta = parse_xt()
    wt_groups = parse_wt()
    best_mkt = load_best_mkt()

    result_rows: list[dict] = []
    factor_rows: list[dict] = []
    gamma_rows: list[dict] = []
    fit_rows: list[dict] = []
    vs_mkt_rows: list[dict] = []
    rank_diag_rows: list[dict] = []
    sensitivity_rows: list[dict] = []

    best_by_group: dict[tuple[str, str, str], dict] = {}

    for panel in PANELS:
        for outcome in OUTCOMES:
            months, labels, x_matrix, w_matrices, weights = build_group_data(
                xt_groups[(panel, outcome)], wt_groups[(panel, outcome)]
            )
            rank_diag_rows.extend(w_rank_rows(panel, outcome, months, labels, w_matrices, "full_16_characteristics"))
            ranks = [matrix_rank(w) for w in w_matrices]
            rank_warning = min(ranks) < len(labels)
            for k in K_GRID:
                fit = run_ipca(x_matrix, w_matrices, weights, k)
                row = {
                    "panel_name": panel,
                    "outcome_field": outcome,
                    "design_name": DESIGN_NAME,
                    "design_variant": "full_16_characteristics",
                    "K": k,
                    "T_months": len(months),
                    "L_characteristics": len(labels),
                    "min_W_rank": min(ranks),
                    "median_W_rank": median([float(r) for r in ranks]),
                    "max_W_rank": max(ranks),
                    "rss": fit["rss"],
                    "tss": fit["tss"],
                    "total_r2": fit["total_r2"],
                    "iterations": fit["iterations"],
                    "converged": fit["converged"],
                    "max_gamma_change": fit["max_change"],
                    "ridge_uses": fit["ridge_uses"],
                    "rank_warning": rank_warning,
                    "notes": "audit_only_full_design_rank_deficient" if rank_warning else "audit_only_full_design",
                }
                result_rows.append(row)
                key = (panel, outcome, "full_16_characteristics")
                if key not in best_by_group or ffloat(row["total_r2"]) > ffloat(best_by_group[key]["total_r2"]):
                    best_by_group[key] = row
                for t_idx, month in enumerate(months):
                    for f_idx, value in enumerate(fit["factors"][t_idx], start=1):
                        factor_rows.append(
                            {
                                "panel_name": panel,
                                "outcome_field": outcome,
                                "design_name": DESIGN_NAME,
                                "design_variant": "full_16_characteristics",
                                "K": k,
                                "factor_id": f"F{f_idx}",
                                "year_month": month,
                                "factor_return": value,
                            }
                        )
                for l_idx, label in enumerate(labels):
                    cname, field = label_meta[label]
                    for f_idx in range(k):
                        gamma_rows.append(
                            {
                                "panel_name": panel,
                                "outcome_field": outcome,
                                "design_name": DESIGN_NAME,
                                "design_variant": "full_16_characteristics",
                                "K": k,
                                "characteristic_label": label,
                                "characteristic_name": cname,
                                "candidate_field": field,
                                "factor_id": f"F{f_idx + 1}",
                                "gamma_loading": fit["gamma"][l_idx][f_idx],
                            }
                        )
                fit_rows.extend(
                    fit_by_characteristic_rows(
                        panel,
                        outcome,
                        "full_16_characteristics",
                        k,
                        months,
                        labels,
                        label_meta,
                        x_matrix,
                        fit["fitted"],
                    )
                )

            if outcome == PRIMARY_OUTCOME:
                kept, dropped = rank_safe_subset(labels, w_matrices)
                if dropped:
                    smonths, slabels, sx, sw, swgt = build_group_data(
                        xt_groups[(panel, outcome)], wt_groups[(panel, outcome)], kept
                    )
                    rank_diag_rows.extend(w_rank_rows(panel, outcome, smonths, slabels, sw, "rank_safe_sensitivity"))
                    sranks = [matrix_rank(w) for w in sw]
                    for k in K_GRID:
                        fit = run_ipca(sx, sw, swgt, k)
                        sensitivity_rows.append(
                            {
                                "panel_name": panel,
                                "outcome_field": outcome,
                                "rank_safe_characteristics": "; ".join(slabels),
                                "dropped_characteristics": "; ".join(dropped),
                                "K": k,
                                "total_r2": fit["total_r2"],
                                "iterations": fit["iterations"],
                                "converged": fit["converged"],
                                "notes": "rank_safe_sensitivity_not_final",
                            }
                        )
                        result_rows.append(
                            {
                                "panel_name": panel,
                                "outcome_field": outcome,
                                "design_name": DESIGN_NAME,
                                "design_variant": "rank_safe_sensitivity",
                                "K": k,
                                "T_months": len(smonths),
                                "L_characteristics": len(slabels),
                                "min_W_rank": min(sranks),
                                "median_W_rank": median([float(r) for r in sranks]),
                                "max_W_rank": max(sranks),
                                "rss": fit["rss"],
                                "tss": fit["tss"],
                                "total_r2": fit["total_r2"],
                                "iterations": fit["iterations"],
                                "converged": fit["converged"],
                                "max_gamma_change": fit["max_change"],
                                "ridge_uses": fit["ridge_uses"],
                                "rank_warning": min(sranks) < len(slabels),
                                "notes": "rank_safe_sensitivity_not_final",
                            }
                        )

    for key, best in sorted(best_by_group.items()):
        panel, outcome, variant = key
        mkt = best_mkt.get((panel, outcome), {})
        vs_mkt_rows.append(
            {
                "panel_name": panel,
                "outcome_field": outcome,
                "design_variant": variant,
                "best_ipca_K": best["K"],
                "best_ipca_total_r2": best["total_r2"],
                "best_mkt_factor_by_mean_r2": mkt.get("mkt_factor_name", ""),
                "best_mkt_mean_r2": mkt.get("mean_r2", ""),
                "best_mkt_median_r2": mkt.get("median_r2", ""),
                "ipca_minus_mkt_mean_r2": ffloat(best["total_r2"]) - ffloat(mkt.get("mean_r2", "")),
                "notes": "IPCA total R2 versus MKT average characteristic R2; diagnostic comparison only",
            }
        )

    write_csv_rows(OUTPUT_DIR / "ipca_kgrid_results.csv", result_rows, RESULT_FIELDS)
    write_csv_rows(OUTPUT_DIR / "ipca_factor_timeseries.csv", factor_rows, FACTOR_FIELDS)
    write_csv_rows(OUTPUT_DIR / "ipca_gamma_loadings.csv", gamma_rows, GAMMA_FIELDS)
    write_csv_rows(OUTPUT_DIR / "ipca_fit_by_characteristic.csv", fit_rows, FIT_FIELDS)
    write_csv_rows(OUTPUT_DIR / "ipca_vs_mkt_summary.csv", vs_mkt_rows, VSMKT_FIELDS)
    write_csv_rows(OUTPUT_DIR / "ipca_w_rank_diagnostics.csv", rank_diag_rows, WRANK_FIELDS)
    write_csv_rows(OUTPUT_DIR / "ipca_rank_safe_sensitivity.csv", sensitivity_rows, SENS_FIELDS)
    write_text(OUTPUT_DIR / "ipca_xt_kgrid_diagnostic_memo.md", build_memo(result_rows, vs_mkt_rows, rank_diag_rows, sensitivity_rows))

    v1_primary = max(
        [
            r
            for r in result_rows
            if r["panel_name"] == "candidate_analysis_panel_v1"
            and r["outcome_field"] == PRIMARY_OUTCOME
            and r["design_variant"] == "full_16_characteristics"
        ],
        key=lambda r: ffloat(r["total_r2"]),
    )
    v2_primary = max(
        [
            r
            for r in result_rows
            if r["panel_name"] == "candidate_analysis_panel_v2_diagnostic"
            and r["outcome_field"] == PRIMARY_OUTCOME
            and r["design_variant"] == "full_16_characteristics"
        ],
        key=lambda r: ffloat(r["total_r2"]),
    )
    min_rank = min(int(r["W_rank"]) for r in rank_diag_rows if r["design_variant"] == "full_16_characteristics")
    print("ipca_run_status=PASS")
    print("panels_processed=candidate_analysis_panel_v1,candidate_analysis_panel_v2_diagnostic")
    print(f"outcomes_processed={','.join(OUTCOMES)}")
    print("k_grid_run=1,2,3,4,5")
    print(f"best_k_v1_primary_outcome=K{v1_primary['K']}|r2={ffloat(v1_primary['total_r2']):.6f}")
    print(f"best_k_v2_primary_outcome=K{v2_primary['K']}|r2={ffloat(v2_primary['total_r2']):.6f}")
    print("ipca_vs_mkt_summary_written=True")
    print(f"w_t_rank_warning=min_rank_{min_rank}_of_16")
    print("rank_safe_sensitivity_run=True")
    print("recommended_next_step=rank_safe_characteristic_design_review_before_full_ipca_table")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
