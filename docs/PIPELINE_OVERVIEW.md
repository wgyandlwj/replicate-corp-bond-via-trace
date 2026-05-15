# Pipeline Overview

The TRACE-local replication pipeline is organized into:

1. TRACE return and endpoint-price candidate construction.
2. CRSP Treasury and risk-free input validation.
3. CRSP/Compustat/Bond-CRSP linkage and characteristic construction.
4. Candidate analysis panels:
   - v1 primary: sample-anchor focused.
   - v2 diagnostic robustness: Table-I-fit focused.
5. Paper-style managed portfolio objects:
   - `x_t = Z_t' r_t / N_t`
   - `W_t = Z_t' Z_t / N_t`
6. Diagnostic MKT, FF5, BBW4, and IPCA model comparisons.
7. Overleaf report under `reports/trace_reconciliation_overleaf/`.

All reported model comparisons are audit diagnostics, not final production model results.
