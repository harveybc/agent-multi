# 578-579: order versus donor selection (diagnostic only)

USDJPY FXCM H1. Fit and real donor windows 2018-20 only. Reference 2021
inside TRAIN. No 2022+, account, policy, costs, selection of a seed, or
training of neural networks. Study the distribution of log mid-open
movement over six hours in basis points, not profit.

578: reproduce the 24 raw-path schedules of 577. Keep the inventory exactly
fixed, first and last triplets in place (including the truncated tail).
Compare original order, permutation of triplets within starting sign, and
permutation of individual legs within sign. Preserve internal candles and
total length. Rebase each leg to the preceding close. Identity must reproduce
the 577 W1 values. Use exactly its full H6 support, and report separately
the subset with six preceding contiguous hours. On the subset, compare
distributions by UTC hour of week and volatility, not just the pooled return.
Volatility is RMS of six hourly mid-open log moves through origin. Terciles
are fit on historical eligible origins only. Classify each path on its own
past. Report coverage of shared strata instead of silently imputing any.

Real-to-real control: sample intact H6 windows from eligible 2018-20
origins at the same UTC hour of week as each 2021 origin. Do not match on
future returns or the 2021 volatility. Historical windows must be complete.
Twenty-four fixed seeds measure simulation variability, not independent
market replications. No promotion signaled by a low pooled W1.

579: use original TRAIN timestamps and prices, with and without requiring
both H6 endpoints to lie within a single complete three-leg fit block.
Compare against 2021 at identical hour-of-week support and matched sample
size. This is a retrospective selection diagnostic, never a tradable filter.
Record coverage, unique available donors, conditional and pooled distance.
If support shrinks, do not extrapolate to missing cells.

580-581, specified after 578-579 and before either control was run: for
580 randomly thin the unrestricted real inventory without replacement to
the exact selected count per hour of week; redraw the panel and compare.
For 581 hold all historical movements and past-volatility cells fixed;
permute movements across calendar slots only within the same past-coverage
flag and volatility tercile. Pooled W1 and conditional support must be
unchanged. The placebo destroys hour attribution, not the marginal returns.

582 descriptive follow-up: partition every eligible historical H6 window
into inside one triplet, crossing triplets with all seven bars covered,
partially covered, or completely uncovered. Report counts, signed and
absolute movement. Mix components at their actual frequencies; verify
reconstruction of the unrestricted mean. No tuning or seed selection.
