# replicate_corp_bond_via_trace

## Raw TRACE CSV to Parquet

Set up the local Python environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Convert raw yearly TRACE Enhanced BTDS CSV files into raw string-only Parquet
files:

```bash
.venv/bin/python scripts/convert_trace_raw_csv_to_parquet.py
```

The converter leaves the original CSV files in `data/` untouched and writes:

```text
data/parquet_raw/btds/year=2002/trace_enhanced_btds_2002_raw.parquet
data/parquet_raw/btds/year=2003/trace_enhanced_btds_2003_raw.parquet
...
```

Validate all yearly Parquet files and write a report:

```bash
.venv/bin/python scripts/validate_trace_raw_parquet.py
```

For a slower full row-count check against the original CSV files:

```bash
.venv/bin/python scripts/validate_trace_raw_parquet.py --check-csv-row-count
```

Convert the raw TRACE master file into raw string-only Parquet:

```bash
.venv/bin/python scripts/convert_trace_master_to_parquet.py
```

This leaves `data/trace_master_file.csv` untouched and writes:

```text
data/parquet_raw/master/trace_master_file.parquet
```

Validate the master Parquet file:

```bash
.venv/bin/python scripts/validate_trace_master_parquet.py
```

## Step 3: Raw Data Audit

Create raw BTDS audit reports:

```bash
.venv/bin/python scripts/audit_raw_btds_parquet.py
```

Create raw TRACE master audit reports:

```bash
.venv/bin/python scripts/audit_trace_master_parquet.py
```

Create raw BTDS-to-master linkage audit reports:

```bash
.venv/bin/python scripts/audit_btds_master_linkage.py
```

## Step 4: Memory-Safe Cleaning Skeleton

Run the DuckDB skeleton for one month with one-month buffers:

```bash
.venv/bin/python scripts/05_clean_trace_memory_safe_skeleton.py --target-year 2007 --target-month 1 --overwrite
```

The skeleton intentionally performs only one audited removal stage:
blank/null `cusip_id`. It keeps the wide raw rows in DuckDB `raw_window`,
uses a narrow `work_window` for cleaning keys and typed helpers, then joins
back to `raw_window` once for final output.
