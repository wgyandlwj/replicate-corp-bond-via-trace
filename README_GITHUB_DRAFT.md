# LLM-Assisted Corporate Bond Strategy Pipeline Diagnostics

This repository contains code and sanitized documentation for an LLM-assisted
strategy implementation case study. The empirical benchmark is a TRACE-local
corporate bond return, characteristic, managed-portfolio, and model-diagnostic
pipeline. The broader project asks whether LLMs can help extract, implement,
validate, and document trading strategies from papers, appendices, and
replication code.

## Status

Current status: TRACE-local diagnostic implementation and audit. No final
analysis-ready panel, final return measure, final excess-return measure, final
model, final K, final DTD choice, scaling, cap, or winsorization choice has
been made. ICE data are not available in this project environment, so the
results should not be described as exact ICE-paper production tables.

## Data Availability Warning

Raw WRDS/TRACE, CRSP, Compustat, CBOE, Fama-French, BBW, paper PDF, and MATLAB replication-code inputs are not redistributed. Users must obtain restricted data through their own licenses.

## Quick Start

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Populate licensed inputs under `data/inputs/`, then run the relevant pipeline scripts in `scripts/`.

## Folder Structure

- `scripts/`: pipeline and audit scripts.
- `docs/`: sanitized GitHub documentation.
- `reports/llm_trace_strategy_overleaf/`: regenerated Overleaf-ready report with LLM-agent framing.
- `reports/trace_reconciliation_overleaf/`: earlier TRACE reconciliation report.
- `data/README.md`: placeholder only; raw and derived data are excluded.

## Sanitized Result Snapshot

- v1 primary panel: 144,641 rows / 4,362 bonds.
- v2 robustness panel: 143,881 rows / 4,353 bonds.
- exante_v0 data-uncertainty branch: 88,574 rows / 4,148 bonds.
- Aligned diagnostic model ranking: IPCA > BBW4 > TRACE EW MKT > FF5.

## Citations

Citation metadata in `reports/llm_trace_strategy_overleaf/references.bib` should be verified before final release.
