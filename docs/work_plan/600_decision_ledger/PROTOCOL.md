# 600. Same-state attribution of the 599 discordant validation signals

Reproduce both 599 records before exporting actions. Replay the unchanged
market-only greedy policies in the native account, USD 10,000 initial capital,
calendar, sizing, TP/SL and costs unchanged. No test, re-optimization or live
orders. Signal codes: 0 neutral, 1 BUY, 2 SELL. With an existing position
the opposite signal requests a close rather than an immediate reversal.

Start with the native action vector. In the forward ordering replace one more
discordant signal with the fixed-critic signal at each replay. Adjacent
replays share the precise prefix state and use the native policy thereafter.
The reverse replacement order uses a native prefix and the fixed-critic
policy thereafter. Neither order peeks ahead when executing either policy.
The choice of which disagreement to analyze is retrospective.

Check each pair's bar, cash, position (including direction, size, barriers
and entry costs), entry counters and settled trade count before the switch.
Replay until the end of the year. Assert per-trade cash reconciliation,
per-switch net = gross minus four costs, and both original endpoints.
Summing terminal cash differences telescopes to exactly fixed minus native;
the two attribution paths are alternative explanations, not additive samples.

Trade accounting partitions net changes by the order already open or filled
at the next open (direct), later entries exclusive to fixed or native, and
other matched entries (key: entry bar and direction). Matched entries may
have different sizes or exits. Exclusive later entries are not necessarily
immediate reentries. Gross and costs are a second decomposition of the same
net, not additional sources of profit. Per-tick USD effects below one cent in
absolute value count as neutral; the financial sums are not rounded.

Reproduce with the 399-compatible Python:

```bash
python tools/role600_pipeline.py ~/.local/state/agent-multi/attribution600
```

The two seed reconstructions run sequentially on GPU. CPU workers replay
both attribution orders in parallel as verified signals become available.
