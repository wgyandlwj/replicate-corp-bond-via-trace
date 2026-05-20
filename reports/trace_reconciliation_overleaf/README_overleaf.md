# TRACE Reconciliation Overleaf Report

This folder is self-contained for Overleaf.

## Upload

Upload the entire `reports/trace_reconciliation_overleaf/` folder to Overleaf, or upload `reports/trace_reconciliation_overleaf.zip` if it was created locally.

## Compile

Compile `main.tex`. If references do not appear on the first compile, recompile. Overleaf usually runs the bibliography step automatically when using `natbib` with `\bibliography{references}`.

## Contents

The report uses generated `.tex` tables and prose only. No local data files, Python scripts, parquet files, or audit CSVs are needed inside Overleaf.

The report now includes a data-uncertainty / ex-ante robustness addendum. This addendum documents the diagnostic `candidate_analysis_panel_exante_v0_diagnostic` branch, which uses a rolling prior-history screen and is reported as robustness only, not as a replacement for v1 or v2.

## Bibliography Caveat

Several bibliography entries were created from locally available filenames and audit context. Before final submission, verify exact metadata for the WRDS/TRACE SSRN paper, the Internet Appendix, and the BBW factor reference.
