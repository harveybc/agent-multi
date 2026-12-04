# 562: Can the opener rank net outcomes before costs are realized?

Frozen EURUSD F account, 2021-23. Compare entries exclusive to F and entries
shared with H separately. Do not change the book, fit parameters, select a
threshold or use 2024. Verify the archived forecast, decision clock, side,
horizon, size, SL and TP for every fill.

Primary score: projected TP distance divided by one entry-time scheduled
spread, two market slippages and two commission sides, all per EUR unit.
This is a market-to-market budget, not the known cost of the future exit.
Sensitivity: TP distance alone; and the same ratio with adverse scheduled swap
reserved until the selected horizon or the mandatory weekly close, whichever
comes first. Do not anticipate favorable swap. No realized outcomes in scores.

Primary endpoint: Spearman correlation with realized net pips per unit.
Also report AUC for positive net, mean net by within-year quartile, gross and
realized costs, and annual results. Quartiles describe the book, not a trading
rule; ties stay together. Pooled Spearman intervals: resample whole UTC weeks
within year, 2,000 draws, seed 562, percentile 95%. Require repeatability
across years and both cohorts before proposing a prospective filter.
