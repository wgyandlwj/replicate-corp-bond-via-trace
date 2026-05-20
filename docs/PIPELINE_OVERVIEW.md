# Pipeline Overview

This repository is organized around an LLM-assisted strategy implementation
case study. The broader project asks whether LLMs can help extract, implement,
validate, and document empirical trading strategies from papers, appendices,
and replication code. The TRACE corporate bond work is the benchmark
implementation block.

Because ICE data are not available in this project environment, the empirical
pipeline is TRACE-local. It is designed to support diagnostic replication,
robustness analysis, and model comparison, not final ICE-paper production
tables.

The TRACE-local implementation pipeline is organized into:

1. TRACE return and endpoint-price candidate construction.
2. CRSP Treasury and risk-free input validation.
3. CRSP/Compustat/Bond-CRSP linkage and characteristic construction.
4. Candidate analysis panels:
   - v1 primary: sample-anchor focused.
   - v2 diagnostic robustness: Table-I-fit focused.
   - exante_v0 diagnostic robustness: data-uncertainty / as-of filtering focused.
5. Paper-style managed portfolio objects:
   - `x_t = Z_t' r_t / N_t`
   - `W_t = Z_t' Z_t / N_t`
6. Diagnostic MKT, FF5, BBW4, and IPCA model comparisons.
7. Overleaf reports:
   - legacy TRACE reconciliation report under `reports/trace_reconciliation_overleaf/`
   - regenerated LLM strategy implementation report under `reports/llm_trace_strategy_overleaf/`
8. Sanitized GitHub documentation and release audit.

All reported model comparisons are audit diagnostics, not final production model
results. No final panel, return definition, model, K, DTD, scaling, cap, or
winsorization choice has been made.
