# 565: temporal learnability of the USDJPY H6 margin within TRAIN

Resume the outstanding 548 diagnostic, not the closed EURUSD re-entry filters.
Use the original 13 x 66 causal windows and BUY/SELL executable net margin
in bp from 539/548. Restrict outcomes to 2018-21. Fit expanding prefixes from
2018, with one complete following year per fold (2019, 2020, 2021). Exclude
training labels not resolved strictly before January 1. This conditions on
the previously selected columns; it does not replay historical selection.

CPU diagnostic, not a neural refit. Avoid importing an encoder previously
trained on later rows. Compress the entire original window to 16 principal
components learned only on the fold's training windows, add the latest
available technical.return_1 explicitly, and fit a linear least-absolute-
deviation head per side (intercept, no tuning). Compare against each side's
training median. Primary = paired normalized MAE minus median MAE, averaged
across sides (each divided by its TRAIN target SD), then across forward rows.
Report native bp per side and each year's in-fit and forward errors.

Positive control on exactly the same windows: plant opposite BUY/SELL margins
of 10 bp times the latest return channel standardized on each fold's fit.
Require forward MAE < 0.00001 bp for each side in every fold. Do not interpret
real-target failure if this fails. One primary comparison, percentile interval
from 5,000 paired UTC entry-week draws stratified by year, seed 565. Claim
transfer for this probe only if pooled upper bound < 0 and each year's
point estimate improves. Otherwise do not promote or search more dimensions,
thresholds or seeds on these years. No trading replay or DEAP.
