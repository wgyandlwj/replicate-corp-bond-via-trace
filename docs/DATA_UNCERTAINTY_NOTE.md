# Data-Uncertainty / Ex-Ante Robustness Note

This note summarizes the diagnostic ex-ante TRACE branch added in response to
the data-uncertainty concern: filters based on future sample availability,
future endpoint prices, realized returns, or ex-post cleaning rules can create
look-ahead bias for tradable portfolio construction.

In the regenerated project framing, this branch is part of the TRACE-local case
study for an LLM-assisted strategy implementation workflow. It demonstrates how
the agent-assisted pipeline can identify a methodological concern, construct a
bounded diagnostic branch, validate it, and report the result without replacing
the primary reconciliation panel.

The new branch is:

- Panel: `candidate_analysis_panel_exante_v0_diagnostic`
- Rule: `trace_exante_rolling36_high_coupon_v0_diagnostic`
- Source: `preliminary_characteristics_candidates / baseline_median_w5_10_200`

The branch replaces the static full-sample 36-month history screen with a
rolling prior-history screen. At each month, inclusion requires at least 36
prior monthly return observations before the current return month. It does not
use v2 non-extreme policy membership, realized return filters, caps,
winsorization, or final return choices.

Key diagnostics:

- Rows / CUSIP+symbol bonds: 88,574 / 4,148
- Active months: 170
- First selected month: 2006-08
- Paper gap: -56,359 rows / -232 bonds
- Duplicate selected keys: 0
- Total return mean: 0.5966%
- Inferred Treasury RF mean: 0.4023%
- Treasury-matched excess mean: 0.1943%

Relative to v1, the ex-ante branch retains 68,032 rows and removes 76,609 rows.
The retained rows have mean total return 0.5817%; the removed rows have mean
total return 0.5812%.

The paper-style x_t and four-model diagnostics remain feasible. The ex-ante
branch preserves the broad v1/v2 model ranking:

1. IPCA
2. BBW4
3. TRACE equal-weight MKT
4. FF5

Aligned diagnostic R2 values are:

- IPCA K=5: 0.993290
- BBW4: 0.714548
- TRACE equal-weight MKT: 0.636224
- FF5: 0.390942

Interpretation: `exante_v0` is a tradability/data-uncertainty robustness branch.
It is much smaller by design because the rolling 36-month prior-history rule is
genuinely as-of and is not tuned to the paper anchor. It should not replace v1
or v2 and is not a final production factor panel.
