# 569. Scope of stop and independent next work

Operator requirement: finish 568 on its documented verdict; do not stop
unrelated ready work, auto-promote a failed model, or depend on chat to
start a registered successor. No new neural fit, 2022+, provider or demo.
Dependency distinction: after completion (any scientific verdict) versus
requires a named verdict. Missing inputs and technical failures are not
scientific results. Persist receipts; never repeat a finished ID on polling.

Acceptance checks: reject unknown dependencies, forward references and duplicate
IDs; negative verdict skips its conditional child but allows independent work;
second dispatch does not rerun completed jobs; failures do not prevent unrelated
jobs. Atomic per-task receipts, single dispatcher lock. Use a user timer independent
of the per-experiment timers. This queue runs registered tests, not prose.

New TRAIN-only work in master task 8 before any synthetic generator:

1. Check real USDJPY FXCM M1 to FXCM H1 OHLC reconciliation in 2018-21 by
   matching timestamps and all eight bid/ask fields. Distinguish missing
   minute bars, invalid quotes, incomplete hours and value mismatches. Export
   per-year counts. Not a parity check against the separate G10 feature lake.
2. Independently, quantify loss of execution information in H1-only data
   for all 5,600 original 539 TRAIN origins. At entry compare H1 open at t to
   exact M1 t+1 minute; at exit use the H1 open at the hour of actual settlement
   (favorable retrospective alignment, not a trading rule). Keep identical
   conversion and 0.8 bp commission. Report coverage, margin MAE and positive-net
   sign changes per side. Accept exact substitution only if every fill and
   both margins reproduce to 1e-8 bp. Do not use an approximation in training.
3. If substitution is rejected, automatically export matched TRAIN-only
   intrahour corrections (actual minus H1 for the four execution prices),
   reconcile restored net labels, and count missing cases rather than filling
   them. This is a generator validation fixture, not model inputs or new samples.

4. After that fixture is verified, test the first-minute entry quote component
   only. Fit 2018-20, evaluate 2021 within TRAIN on the matched subset. Targets
   jointly: first-minute mid move from the known hourly opening mid, and minute
   spread, both in bp of hourly opening mid. Draw both together. Compare the
   entire empirical training distribution against the empirical distribution
   of the 64 nearest prior training rows in standardized opening spread and
   cyclic UTC hour. No H1 highs/lows/closes, future H6 path or exit as inputs.
   Exact multivariate energy score (lower is better); keep if upper paired
   weekly 95% interval for conditional minus unconditional < 0 (5,000 draws,
   seed 572). On success automatically export the refit library for a future
   independent simulator check; on failure skip export. Not a full generator.
