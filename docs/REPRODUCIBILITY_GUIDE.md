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
- Paper-style x_t and W_t construction.
- Diagnostic MKT/FF/BBW/IPCA model audits.

The exact scripts are listed in the Overleaf report appendix. Full reproduction requires licensed WRDS/TRACE, CRSP, Compustat, and factor inputs.
