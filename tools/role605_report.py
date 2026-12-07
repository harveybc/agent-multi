"""Verify opportunity accounting and compare sequential policies on the same clock."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from tools.role605_sequential import BASE, ARMS


def report(src):
    summaries = {}
    for year in (0,2020,2021,2022,2023):
        events = pd.read_csv(src/f'events-{year}.csv')
        accounts = json.loads((src/f'accounts-{year}.json').read_text())
        by_id = {(r['seed'],r['arm']):r for r in accounts}
        assert set(by_id) == {(s,a) for s in (7,19) for a in ARMS} and len(accounts)==6
        data = []
        for (seed,arm), row in by_id.items():
            g = events[(events.seed==seed)&(events.arm==arm)].set_index('utc_ns')
            base = events[(events.seed==seed)&(events.arm=='native')].set_index('utc_ns')
            assert g.index.is_unique and g.index.is_monotonic_increasing
            pd.testing.assert_frame_equal(g[['native','proposal']],base[['native','proposal']])
            busy,was_busy = g.position!=0,base.position!=0
            assert (g.loc[busy,'native']==g.loc[busy,'action']).all()
            assert row['proposals']==len(g)==sum(row[k] for k in ('occupied','fills','rejected','flat_nop'))
            np.testing.assert_allclose(g.trade_net.sum(),row['event_net'],rtol=0,atol=1e-6)
            n = by_id[seed,'native']
            diff = {k:row[k]-n[k] for k in ('event_net','other_net','net','ret','dd','trades','gross')}
            np.testing.assert_allclose(diff['event_net']+diff['other_net'],diff['net'],rtol=0,atol=1e-6)
            data.append(dict(seed=seed,arm=arm,newly_occupied=int((busy&~was_busy).sum()),
                             newly_free=int((~busy&was_busy).sum()),delta_vs_native=diff))
        summaries['continuous' if year==0 else str(year)] = data
    return dict(decision='sequential_train_diagnostic_no_promotion',comparisons=summaries)


if __name__=='__main__':
    (Path(sys.argv[1])/'result.json').write_text(json.dumps(report(BASE/'605_sequential_open'),indent=2,allow_nan=False)+'\n')
