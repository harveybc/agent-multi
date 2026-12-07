import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parents[1]/'docs/work_plan/607_stage_stability'


def test_quarters_match_account_and_reference():
    result = json.loads((DATA/'RESULT.json').read_text())
    totals = defaultdict(dict)
    with (DATA/'quarters.csv').open() as f:
        for r in csv.DictReader(f):
            q = totals[int(r['flat']),r['arm'],int(r['manager'])]
            assert r['quarter'] not in q
            q[r['quarter']] = float(r['equity_change_usd'])
    ref = json.loads((DATA.parent/'605_sequential_open/accounts-0.json').read_text())
    assert len(totals) == len(result['accounts']) == 18
    for a in result['accounts']:
        q = totals[a['flat'],a['arm'],a['manager']]
        assert set(q) == {f'{y}Q{i}' for y in range(2020,2024) for i in range(1,5)}
        np.testing.assert_allclose(sum(q.values()), a['net'], rtol=0, atol=1e-6)
        if a['flat'] == a['manager']:
            old = next(r for r in ref if r['seed']==a['flat'] and r['arm']==a['arm'])
            assert all(a[k] == old[k] for k in old if k != 'seed')


def test_same_entry_and_common_support():
    groups = defaultdict(list)
    with (DATA/'positions.csv').open() as f:
        for r in csv.DictReader(f):
            groups[r['utc_ns'],r['arm']].append(r)
    assert len(groups) == 198*2
    common = []
    for (t,arm), rows in groups.items():
        assert sorted(int(r['manager']) for r in rows) == [0,7,19]
        for k in ('filled','signal','direction','entry_price','entry_bar_abs','units','stop_loss','take_profit'):
            assert len({r[k] for r in rows}) == 1
        if arm == 'original' and rows[0]['filled'] == '1':
            assert groups[t,'inverse'][0]['filled'] == '1'
            common.append(t)
    assert len(common) == 152
