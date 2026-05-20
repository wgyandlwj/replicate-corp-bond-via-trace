# Reproducibility Guide

## Environment

Create a Python environment and install requirements:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Data Placement

Licensed inputs are not included. Place them under:

- `data/inputs/`
- `references/`
- `jofl/`

Generated outputs are expected under:

- `data/derived/`
- `data/audit/`

## Main Pipeline Stages

- TRACE return construction and endpoint-price candidates.
- Treasury/risk-free validation.
- CRSP/Compustat linkage and characteristic construction.
- v1/v2 candidate panel construction and validation.
- exante_v0 data-uncertainty robustness branch construction and diagnostics.
- Paper-style x_t and W_t construction.
- Diagnostic MKT/FF/BBW/IPCA model audits.
- LLM-assisted strategy-implementation reporting.

The exact scripts are grouped in the Overleaf report appendices. Full
reproduction requires licensed WRDS/TRACE, CRSP, Compustat, and factor inputs.
ICE data are not included or assumed available; the empirical outputs are
TRACE-local diagnostics.

## Reports

- `reports/llm_trace_strategy_overleaf/`: regenerated Overleaf report framing
  the work as an LLM-assisted strategy implementation case study.
- `reports/trace_reconciliation_overleaf/`: earlier TRACE reconciliation report.

No raw data files are required inside Overleaf.
