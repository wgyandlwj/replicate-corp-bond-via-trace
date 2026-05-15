# TRACE Agency/Interdealer Approved Checkpoint

## Approved Scripts

- `scripts/10_clean_trace_error_filters_unified.py`
- `scripts/11_clean_trace_agency_interdealer.py`

## Approved Validation Runs

- January 2007
- January 2013
- Full-year 2007
- Full-year 2013
- February 2012
- Full-year 2012

## Approved Full-Year Agency/Interdealer Benchmark Counts

| Target year | Input after error filters | Agency removals | Interdealer buy-side removals | Final rows |
|---|---:|---:|---:|---:|
| 2007 | 6,256,125 | 339,627 | 1,553,837 | 4,362,661 |
| 2012 | 15,526,345 | 75,213 | 3,926,587 | 11,524,545 |
| 2013 | 15,367,348 | 0 | 3,803,055 | 11,564,293 |

## Notes

- Optional/commented filters were not applied.
- Raw `rpt_side_cd` was preserved.
- Retained interdealer sell-side rows are identified by `rpt_side_cd_clean = D`.
- Agency deletion uses exact trimmed/uppercased `cmsn_trd = N`; blank `cmsn_trd` is not treated as `N`.
- This checkpoint covers transaction-level cleaning only. No monthly prices, returns, master merge, or corporate-bond filters have been done yet.
