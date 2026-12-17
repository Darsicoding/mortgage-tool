# Data provenance (retrieved: 2 December 2026)

Provider: Swiss National Bank (SNB), portal https://data.snb.ch/ — "CSV (all)" export, publication level 2026-12-01 14:30.

| File (folder `data/`) | Cube | MD5 | Rows | Period used |
| --- | --- | --- | --- | --- |
| snb-data-zikrepro-en-all-20261201_1430.csv | zikrepro, "Published interest rates for new transactions" (https://data.snb.ch/en/topics/ziredev/cube/zikrepro) | 26d71eac5b12272eae79ce96ba55bbf7 | 256 732 | 2007-12 → 2026-10 |
| snb-data-zimoma-en-all-20261201_1430.csv | zimoma, "Money market rates" (https://data.snb.ch/en/topics/ziredev/cube/zimoma) | 0a0a1a25ce8d2c1f2a9cfb976871bdd7 | 659 months | SARON: 1999-06 → 2026-11 |

Units: % per year, end of month, published rates (unweighted average, D0 = "M") for new business.
Mortgage series (D0 = M), codes deduced by comparing the CSV with the table shown on the portal (October 2025):
MV = variable (2.81), 11 = fixed 1 year (1.30), 20 = 2 years (1.28), 30 = 3 years (1.32), 50 = 5 years (1.48), 70 = 7 years (1.62), 10 = 10 years (1.81).
Codes 40, 60, 80, 9 correspond in order to 4, 6, 8, 9 years (1.41, 1.55, 1.69, 1.75: consistent with the progression), to be confirmed on the portal.
October 2026 values: 5 years 1.909, 10 years 2.089; SARON end of October 2026: -0.057.
Series starts in December 2007 (start of the zikrepro series). The 227 months common to both files are used.
