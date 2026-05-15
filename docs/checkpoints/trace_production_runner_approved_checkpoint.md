# TRACE Production Runner Approved Checkpoint

## Approved Production Scripts

- `scripts/10_clean_trace_error_filters_unified.py`
- `scripts/11_clean_trace_agency_interdealer.py`
- `scripts/12_run_trace_dick_nielsen_cleaning_batch.py`

## Approved Production Validation Runs

- July 2002 monthly
- September 2020 monthly
- Full-year 2007
- Full-year 2012
- Full-year 2013

## Approved Benchmark Counts

| Run | Error-filter input rows | Error-filter removals | Error-filter output rows | Agency removals | Interdealer removals | Final cleaned rows |
|---|---:|---:|---:|---:|---:|---:|
| July 2002 monthly | 653,879 | 47,775 | 606,104 | 17,325 | 100,698 | 488,081 |
| September 2020 monthly | 1,814,783 | 54,658 | 1,760,125 | 118,692 | 411,881 | 1,229,552 |
| Full-year 2007 | 6,700,029 | 443,904 | 6,256,125 | 339,627 | 1,553,837 | 4,362,661 |
| Full-year 2012 | 16,487,437 | 961,092 | 15,526,345 | 75,213 | 3,926,587 | 11,524,545 |
| Full-year 2013 | 16,276,835 | 909,487 | 15,367,348 | 0 | 3,803,055 | 11,564,293 |

## Notes

- Optional/commented Dick-Nielsen filters were not applied.
- No monthly prices or returns have been constructed.
- No TRACE master merge has been performed.
- Final production outputs are written under `data/cleaned/btds/`.
- Pilot outputs under `data/cleaning_pilot/btds/` are protected and should not be overwritten.
