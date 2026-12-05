# 567: inventory of usable real history before the USDJPY H6 training window

Execute the independent inventory part of task 8. For the 66-input USDJPY
recipe only, target an eight-year historical window ending with TRAIN
(2014-21). Do not shorten the original 2018-21 window, borrow later data,
change columns, run a predictor, or impute unavailable inputs. Count what
can actually be assembled from the clock-verified 508 packet, 539 calendar,
pair of economic labels, seasonal-label requirement, spread and commission.

For each available year count packet rows, passing the business clock,
input_ok, exact 13 x 66 finite windows with stride two hours, finite seasonal
label, exact entry-minute quote, and admissible H6 settlement. Report first
and last usable origin, active weeks, and a greedy disjoint subset (entry
strictly after previous exit; descriptive, not independent samples). Years
outside the verified packet are unavailable here, not demonstrated unavailable
from every source. Reconcile 2018-21 timestamps, indices, quotes, labels and
input tensors to the archived experiment. Export prefix labels/row indices
and identify the immutable packet/recipe; never overwrite historical data.
If verified extra rows exist, propose a paired size contrast without claiming
that more history improves a model. No P&L evaluation, GPU, or demo.
