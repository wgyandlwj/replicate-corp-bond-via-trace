# TRACE Error-Filter Approved Checkpoint

## Approved Script

`scripts/10_clean_trace_error_filters_unified.py`

## Approved Validation Runs

- January 2007
- Full-year 2007
- January 2013
- Full-year 2013
- February 2012
- Full-year 2012

## Approved Full-Year Benchmark Counts

| Target year | Target before | Target removals | Target after |
|---|---:|---:|---:|
| 2007 | 6,700,029 | 443,904 | 6,256,125 |
| 2012 | 16,487,437 | 961,092 | 15,526,345 |
| 2013 | 16,276,835 | 909,487 | 15,367,348 |

## Notes

The regime split is based on `trd_rpt_dt` / `report_date` at `2012-02-06`.

The unified 2007 result includes 14 legitimate post-2012 X/C removals for rows
with 2007 execution dates but post-2012 report dates.

## Current Status

Error filters approved.

Agency/interdealer duplicate removal not yet implemented.

Monthly price and return construction not yet started.
