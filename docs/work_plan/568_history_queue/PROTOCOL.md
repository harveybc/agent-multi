# 568. Autonomous real-history contrast (USDJPY H6)

Freeze 548's original 13 x 66 features, encoder checkpoint 532/7, zero 208 x 2
readout, original TRAIN target scales, and the same 1,404 monitor origins in
2022. No test, live inference, feature selection, synthetic generation or DEAP.
Each device runs a complete within-device sequence:

1. Original 5,600 2018-21 examples per epoch.
2. Extended 7,701 including exactly the 2,101 verified 567 rows.
3. Update-budget control: original data only, complete shuffled pass then
   shuffled repeats to reach 7,701 examples. Not new examples.

Separate devices use shuffle/dropout seeds 7 and 31, not different encoders.
Full-network AdamW, batch 256, LR 3e-4, weight decay .004, max 2,000 epochs.
Monitor-only normalized MAE; minimum improvement 1e-8. Count bad epochs for
early stopping from epoch 100, patience 80; LR patience 20 from epoch 20,
restore champion and optimizer moments, divide current LR by 5 down to 4.8e-7.
Persist resumable training state and progress; reload winner and reproduce
its predictions. Compare raw bp per side and normalized MAE on identical
dates. Weekly paired interval on extended minus each control, averaging
paired-seed losses per date before week bootstrap (5,000 draws, seed 568).
Consider independent confirmation only if both seeds improve against both
controls and both pooled upper 95% bounds are negative. Otherwise stop.
Do not select weights for production using this monitor. No more fits after
the queue. Local publication of weights is not required; keep them with runs.
