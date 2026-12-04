# 563: Entry-time TP-first probability

Score precisely the 1,855 F fills of 562, not a new policy. Target is executable
TP before SL or forced close under passive holding (calendar = 0; intrabar dual
touch = SL; include entry bar). Use passive replay even on discretionary exits.
Reconcile with archived HOLD on shared fills. The actual F net is a separate
secondary endpoint, not this target.

Seed fit with full-cost 550 entries in 2020, then expand with previous F years.
Train only on resolved labels before January 1 of the scored year, no refitting
within year. Prior-only; L2 logistic (C=1), fit-only z-score of executable
SL and TP distances divided by previous completed ATR, and hours to mandatory
exit; same model plus eight signed seasonal forecasts / same ATR. Barriers
already come from the opener: the question is incremental value.

Primary: seasonal-minus-state paired Brier difference (negative is better),
95% descriptive percentile interval resampling active entry weeks within
year, 5,000 draws, seed 563. Report annual and cohort scores, AUC of TP-first,
actual net win AUC and Spearman with F net pips. No threshold, simulation
of a new policy, hyperparameter search, or evaluation on 2024.
