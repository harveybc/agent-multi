# 564: Direct realized net per entry, fixed book

Repeat 563's three chronological evaluation folds and identical entry features.
Response = actual book USD net / (EUR units x 0.0001), equally weighted fills;
hold, barrier labels, eventual exit, cohort and year are never predictors.
Fit a constant historical mean, then standardized ridge (alpha=1) with the
three state fields, then with the eight additional signed seasonal fields.
Fit on previous years only with actual exit bar closed before January 1.
Primary run seeds with 2020's full-cost 550 book (a different closer);
repeat 2022/23 with only previous F years to isolate this mismatch.

Primary difference = state squared error minus mean-control squared error,
on all out-of-year fills. Report RMSE, MAE, Spearman, net-win AUC and
seasonal increment; entry-week paired bootstrap, stratified within year,
5,000 draws seed 564. Report fixed predicted-net > 0 counts and mean realized
net, including by cohort/year; no threshold search or hypothetical account
returns. Zero is the immediate payoff of no trade, not future slot value.

Consider a sequential account test only if the primary upper 95% bound
is below zero, the state model ranks extras positively in at least two
years and its positive-score extras realize positive mean net in at least
two years. The seasonal arm is exploratory, not a fallback winner.
