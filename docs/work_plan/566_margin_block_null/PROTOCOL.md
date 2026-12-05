# 566. Null fit gains for the 565 USDJPY H6 margin probe

Use precisely the 565 fit prefixes (2018; 2018-19; 2018-20), labels, original
13 x 66 windows, causal latest return, 16 fit-only PCs, and the same certified
LAD solver for both sides. Do not evaluate later outcomes. Reproduce the six
unshifted TRAIN MAEs. The gain is median MAE minus fitted MAE, divided by
side-specific fit SD. Average sides and then equally weight the three folds.
These nested folds are not independent.

Primary null: split each source calendar year into observed UTC ISO weeks,
then circularly rotate its paired label sequence to start at another active
week's first row. Use K = minimum active week count across source years.
Enumerate k=1..K-1 using week floor(k*weeks_in_year/K). A source year gets
the same mapping whenever reused in another fold. Preserve the chronological
ordering within the circular tape, but unequal week lengths mean not all
destination rows retain the same hour of week.

Clock-preserving sensitivity: K-1 deterministic draws, seed 566. Group weeks
by exact sequence of UTC weekday and hour within source year; cyclically
shift by a random nonzero offset within each group. Leave singleton weeks
untouched, disclose coverage. Keep BUY and SELL together and refit both heads
for every draw. No row crosses a calendar year, no labels gained or discarded.

Report real gain, null median and 95th percentile, number >= real, and
observed-inclusive tail rank (1+exceedances)/(1+draws), pooled and per fold.
This is a descriptive negative control, not an exact randomization p-value
for a stationary market. Require real pooled gain strictly above both 95th
percentiles before treating in-fit alignment as noteworthy; even passing does
not overturn 565's forward failure or authorize a new account/architecture.
