# Nonoverlapping USDJPY H1 block campaign

The runnable plan is campaign.json, not a list of instructions for a human.
Omega CPU only. No policy training, no live/demo, no validation/test.

| Requirement | Check and automatic successor |
|---|---|
| Build a whole clock before selecting H6 evaluation origins | A generator taking only training artifacts, observed timestamps and seed. Partition uninterrupted runs into disjoint 7-bar blocks plus short tails. No missing hours generated. Generate and persist all tapes before calling the held-year origin selector. |
| Preserve historical coverage where feasible | TRAIN eligible H6 donors supply frequencies for partial and uncovered blocks; remaining mass keeps the original pivot path. Historical donor starts match UTC hour of day (not day of week) and their first seven bars define class. Same placement, unconditioned real donor is the placebo. Report achieved provenance, not requested proportions as fact. |
| Paired controls and temporal transfer | 24 seeds from 577; fit 2018-20 / score 2021, also refit 2018-19 / score 2020. Both years internal to TRAIN, not novel market confirmations. Reproduce 2021 original W1 against 578. Evaluate pooled and conditional H6 W1, four excursions, valid quotes. |
| Continuous features | Compute original and candidate with the 66 original producers on all seeds and both clocks. Check half-prefix equality, coverage and W1/IQR. |
| Decision without another message | Require upper endpoint of 95% paired weekly bootstrap of median H6 W1 delta below zero versus original and placebo in both years, and non-worse median feature distance in each year. Positive: rerun with 24 new seeds on both folds. Negative: run the predeclared 21-bar alternative in both folds (not an open-ended search). |
| End condition | Produce machine-readable result and Markdown automatically, with branch, metrics, reason for stopping and scope. Neither branch authorizes training SAC. Scientific rejection is not an infrastructure failure. |

Coverage frequencies are estimated per training fold, not chosen to match
2021 outcomes. For tails shorter than seven rows, donor classification uses
the donor's seven-bar reference even though only its prefix is emitted.
Its realized H6 blend is measured afterwards. No synthetic-only hours or
reuse of the earlier calendar of labelled windows to schedule replacements.
