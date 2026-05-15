# TRACE Corporate Bond Return Replication Diagnostics

This repository contains code and sanitized documentation for a TRACE-local corporate bond return reconciliation and model-diagnostic pipeline.

## Status

Current status: diagnostic replication and audit. No final analysis-ready panel, final return measure, final excess-return measure, final model, final K, final DTD choice, scaling, cap, or winsorization choice has been made.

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
- `reports/trace_reconciliation_overleaf/`: Overleaf-ready report.
- `data/README.md`: placeholder only; raw and derived data are excluded.

## Sanitized Result Snapshot

- v1 primary panel: 144,641 rows / 4,362 bonds.
- v2 robustness panel: 143,881 rows / 4,353 bonds.
- Aligned diagnostic model ranking: IPCA > BBW4 > TRACE EW MKT > FF5.

## Citations

Citation metadata in `reports/trace_reconciliation_overleaf/references.bib` should be verified before final release.
