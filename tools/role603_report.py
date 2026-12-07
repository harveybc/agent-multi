"""Audit sealed matched controls, original-case parity and paired account deltas."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / 'docs/work_plan'
COST = ['spread_usd', 'slippage_usd', 'financing_usd', 'commission_usd']
VALUE = ['net', 'direct', 'downstream', 'gross', 'cost']
KEY = ['utc_ns', 'side', 'continuation']


def describe(df):
    return {str(seed): dict(n=len(g), case=float(g.case_net.mean()), control=float(g.control_net.mean()),
                            **{k: float(g[k].mean()) for k in VALUE},
                            wins=int((g.net >= .01).sum()), losses=int((g.net <= -.01).sum()))
            for seed, g in df.groupby('seed')}


def report(src):
    seals = json.loads((src/'seal.json').read_text())
    statuses, pairs, days, gaps, unsupported = Counter(), [], [], [], []
    for year in range(2020, 2024):
        key = f'plan-{year}.json'
        raw = (src/key).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == seals[key]
        plan = json.loads(raw)
        statuses.update(r['status'] for r in plan)
        matched = [r for r in plan if r['status'] == 'matched']
        controls = {r['control'] for r in matched}
        assert len(controls) == len(matched)
        old = pd.read_csv(ROOT/f'602_crossed_open_wait/cases-{year}.csv').set_index(KEY)
        assert old.index.is_unique
        missing = [r['case'] for r in plan if r['status'] != 'matched']
        unsupported.append(old[(old.origin7 == 1) & (old.filled == 1) & old.index.get_level_values('utc_ns').isin(missing)])
        assert controls.isdisjoint(old.index.get_level_values('utc_ns'))
        df = pd.read_csv(src/f'cases-{year}.csv').set_index(KEY)
        assert df.index.is_unique and len(df) == 4*len(matched)
        df['cost'] = df[COST].sum(axis=1)
        for residual in [df.net-df.direct-df.downstream, df.net-df.open_balance+df.wait_balance,
                         df.net-df.gross+df.cost]:
            np.testing.assert_allclose(residual, 0, atol=1e-6)
        for r in matched:
            t, u = [pd.Timestamp(r[k], unit='ns', tz='UTC') for k in ('case', 'control')]
            assert t.year == u.year == year and (t.quarter,t.dayofweek,t.hour) == (u.quarter,u.dayofweek,u.hour)
            days.append(abs((t-u).total_seconds())/86400)
            gaps.append(abs(np.log(r['vol_case']/r['vol_control'])))
            assert days[-1] <= 42 and gaps[-1] <= np.log(1.25)
            for seed in (7, 19):
                suffix = (r['side'], seed)
                c, b = (df.loc[(r[k], *suffix)] for k in ('case', 'control'))
                assert c.origin7 == 1 and b.origin7 == 0
                cols = ['filled','net','open_balance','wait_balance','direct','downstream','gross',*COST]
                np.testing.assert_allclose(c[cols],old.loc[(r['case'],*suffix),cols],rtol=0,atol=1e-6)
                pairs.append(dict(year=year, side=r['side'], seed=seed, case_fill=c.filled, control_fill=b.filled,
                                  case_net=c.net, control_net=b.net, **{k:c[k]-b[k] for k in VALUE}))
    paired = pd.DataFrame(pairs)
    primary = paired[(paired.case_fill == 1) & (paired.control_fill == 1)]
    return dict(decision='matched_train_diagnostic_no_promotion', coverage=dict(statuses),
                both_filled=len(primary)//2, median_days=float(np.median(days)),
                median_vol_ratio=float(np.exp(np.median(gaps))), max_vol_ratio=float(np.exp(max(gaps))),
                overall=describe(primary), all_matched=describe(paired),
                unmatched_executable={str(s):dict(n=len(g),case=float(g.net.mean()))
                                      for s,g in pd.concat(unsupported).groupby(level='continuation')},
                by_year={str(y):describe(g) for y,g in primary.groupby('year')},
                by_side={s:describe(g) for s,g in primary.groupby('side')})


if __name__ == '__main__':
    (Path(sys.argv[1])/'result.json').write_text(json.dumps(report(ROOT/'603_matched_clock'), indent=2, allow_nan=False)+'\n')
