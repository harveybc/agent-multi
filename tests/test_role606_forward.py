import csv
import json
from pathlib import Path
import pytest

SRC=Path(__file__).resolve().parents[1]/'docs/work_plan/606_forward_sac'


def test_forward_accounts_and_single_proposal_stream():
    data=json.loads((SRC/'RESULT.json').read_text())
    rows=list(csv.DictReader((SRC/'events-2025.csv').open()))
    assert data['first_utc'].startswith('2025-') and data['last_utc'].startswith('2025-')
    keys={(a['seed'],a['arm']) for a in data['accounts']}
    assert keys=={(s,k) for s in (7,19) for k in ('native','original','inverse')}
    clocks=set()
    for a in data['accounts']:
        group=[x for x in rows if int(x['seed'])==a['seed'] and x['arm']==a['arm']]
        clocks.add(tuple((x['utc_ns'],x['proposal']) for x in group))
        assert len(group)==a['proposals']==sum(a[k] for k in ('occupied','flat_nop','rejected','fills'))
        assert a['event_net']==pytest.approx(sum(float(x['trade_net']) for x in group))
        assert a['net']==pytest.approx(a['balance']-10000,abs=1e-6)
        assert a['net']==pytest.approx(a['gross']-sum(a['costs'].values()),abs=1e-6)
    assert len(clocks)==1
