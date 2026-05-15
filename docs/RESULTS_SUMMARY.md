# Sanitized Results Summary

Current diagnostic stance:

- Primary panel v1: 144,641 rows and 4,362 CUSIP+symbol bonds.
- Paper anchor: 144,933 rows and 4,380 bonds.
- v1 gap: -292 rows and -18 bonds.
- Robustness panel v2: 143,881 rows and 4,353 bonds.
- v2 gap: -1,052 rows and -27 bonds.

Aligned common-window four-model diagnostic ranking for Treasury x_t:

1. IPCA
2. BBW4
3. TRACE equal-weight MKT
4. FF5

Caveats:

- v1 is primary because it is closer to the sample anchor.
- v2 is robustness because it improves Table I fit.
- No final return, excess return, model, K, DTD, scaling, cap, or winsorization choice has been made.
- Observable-factor R2 and IPCA total reconstruction R2 are aligned diagnostics, not final paper model-comparison choices.
