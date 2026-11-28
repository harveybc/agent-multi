# 496. Prospective pause control (research only)

Freeze before running the comparison. Inherit 485 seasonal/no_vol_side,
one slot, both net filters, q=1, original execution costs, 10,000 USD per
annual account. No SAC, DEAP, changed trade sizes or new fitted thresholds.

1. Available: accept positive-net orders, otherwise remain available.
2. Signal: same; when flat and the selected BUY is rejected, pause for the
   485 fold-local pre-year median BUY duration for its scale, capped at the
   known weekly force-flat time. Never extend an existing wait.
3. Random: on its own flat, no-order origin, sample a pause using the signal
   arm's historical ratio of pause starts to flat no-order opportunities, in
   the same six-hour UTC band in the previous 13 completed market weeks.
   Sample a nominal duration from the signal pauses in that same history and
   band, then cap at the current known deadline. No observations or no starts:
   probability zero. No same-week budget, outcomes or exposure matching.
   Use 1,024 fixed PCG64 paths (indices 0..1023), draws per origin independent
   of account activity. Carry the reference history across years, but reset
   the account balance annually. Past counts mature when a week ends.

Archive run = engineering check, never independent validation. Reproduce
485 deterministic returns, drawdown, entries and exits. Test no-lookahead
by changing future trade outcomes and denied BUY exits, and check zero-pause
ledger identity. Report net returns, realized drawdown, exposure hours,
activity by side, pauses, idle weeks and displaced entries. On new data use
one predeclared full calendar year: signal must beat available and the 95th
percentile random return, without worse realized drawdown than available
or the median random path. A pass goes to independent audit, never directly
to demo. No substitutes for missing data; no service changes. If no year
is admissible, retain a shadow-only research queue; do not label it observing
until fresh timestamped inputs and decisions are actually recorded.
