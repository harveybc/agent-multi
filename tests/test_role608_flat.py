import csv
import json
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parents[1]/'docs/work_plan/608_flat_disagreements'


def test_distinct_decisions_and_order_opportunity_reconciliation():
    result = json.loads((DATA/'RESULT.json').read_text())
    with (DATA/'cases.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len({r['utc_ns'] for r in rows}) == len(rows)
    for r in rows:
        a,b = int(r['action7']),int(r['action19'])
        assert a != b and r['kind']==('19_opens' if a==0 else '19_waits' if b==0 else 'opposite')
        t,end = int(r['utc_ns']),int(r['stop_utc_ns'])
        assert t<=end and (t//86400000000000-3)//7 == (end//86400000000000-3)//7
        direct = float(r['order19'])-float(r['order7'])
        net = float(r['total19'])-float(r['total7'])
        np.testing.assert_allclose([direct,net,net-direct],
                                   [float(r[k]) for k in ('direct','net','later')],rtol=0,atol=1e-7)
    for k,g in result['local'].items():
        group = [r for r in rows if r['kind']==k]
        usable = [r for r in group if max(int(r[c]) for c in ('filled7','filled19'))]
        assert len(group)==g['attempts'] and len(usable)==g['executable']
        if usable:
            for metric,mean in g['means'].items():
                np.testing.assert_allclose(np.mean([float(r[metric]) for r in usable]),mean)


def test_factorial_quarters_reproduce_accounts():
    result = json.loads((DATA/'RESULT.json').read_text())
    with (DATA/'quarters.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==16 and len({r['quarter'] for r in rows})==16
    series = {k:np.array([float(r[k]) for r in rows]) for k in rows[0] if k!='quarter'}
    for k,a in result['accounts'].items():
        np.testing.assert_allclose(series[k].sum(),a['net'],atol=1e-7)
    np.testing.assert_allclose(series['timing']+series['side'],series['19']-series['7'],atol=1e-7)
    for k in ('side','timing'):
        np.testing.assert_allclose(series[k].sum(),result['contributions'][k]['net'])
