"""Cross both frozen native continuations on the same flat pre-2024 decisions."""
import csv
from pathlib import Path
import sys

import numpy as np

from role600_attribution import BASE, COST, difference
from role601_open_wait import PINS


def run(year,dest,panel=None):
    from role599_critic_fork import PARENT, ROOT, p, market_for
    assert 2020<=year<=2023
    if panel is None:
        panel={}
        with (BASE/f'docs/work_plan/601_pre2024_open_wait/cases-{year}.csv').open() as file:
            for r in csv.DictReader(file):
                if r['arm']=='native':
                    origin=panel.setdefault((int(r['utc_ns']),r['side']),set())
                    s=int(r['seed'])
                    assert s in PINS and s not in origin
                    origin.add(s)
    spec=p.read(PARENT/'SPEC.json')
    p.verify_files(PARENT,{k:v for k,v in spec['files'].items() if k.startswith(('data/','engine/')) or k=='SUPPORT_RECIPE.json'})
    market=market_for(PARENT,spec,p.read(ROOT/'model/61/bundle/RECIPE.json'))
    env=p.environment(market,p.read(PARENT/'RISK.json'),6,[f'{year}-01-01',f'{year+1}-01-01'],.99)
    eng=env.engine
    env.reset()
    ids=env.rows[env.bar:eng.last][env.valid[env.bar:eng.last]]
    stamps=market.inputs.row_ts_ns[ids]
    assert np.all(np.diff(stamps)>0) and str(np.datetime64(int(stamps[-1]),'ns')).startswith(str(year))
    streams={}
    for s in PINS:
        src=Path.home()/f'.local/state/agent-multi/attribution600/actions-{s}.npz'
        assert p.file_sha(src)==PINS[s]
        with np.load(src) as pack:
            streams[s]=pack['native'][ids]
    def replay(i,act,seed):
        env.reset()
        for j,a in enumerate(streams[seed]):
            b=env.bar
            assert env.rows[b]==ids[j] and not env.finished
            if j==i:
                assert eng.pos is None and not eng.entries_day and not eng.trades and eng.balance==10000.
                start=b
            env.step(int(0 if j<i else act if j==i else a))
        assert env.finished and eng.pos is None
        book={(t['entry_bar_abs'],t['direction']):t for t in eng.trades}
        assert len(book)==len(eng.trades)
        np.testing.assert_allclose(sum(t['net_usd'] for t in book.values()),eng.balance-10000,rtol=0,atol=1e-6)
        return book,eng.balance,start
    rows=[]
    for num,((ts,side),origin) in enumerate(sorted(panel.items())):
        i=np.searchsorted(stamps,ts)
        assert stamps[i]==ts and side in ('BUY','SELL')
        act=1 if side=='BUY' else 2
        fills=[]
        for s in PINS:
            wait,cash,b=replay(i,0,s)
            if num==0:
                ctrl,check,b2=replay(i,0,s)
                assert b2==b and check==cash and ctrl==wait
            op,total,b2=replay(i,act,s)
            assert b==b2
            v=difference(op,wait,b,None)
            delta=total-cash
            np.testing.assert_allclose(delta,v['net'],rtol=0,atol=1e-6)
            t=op.get((b+1,1 if act==1 else -1))
            filled=int(t is not None)
            assert v['direct_count_fixed']==filled and v['direct_count_native']==0
            fills.append(None if not filled else tuple(t[k] for k in ('direction','entry_bar_abs','entry_price','units','stop_loss','take_profit')))
            if not filled:
                assert abs(delta)<1e-6
            rows.append(dict(year=year,utc_ns=ts,side=side,origin7=int(7 in origin),origin19=int(19 in origin),
                             continuation=s,filled=filled,open_balance=total,wait_balance=cash,net=delta,
                             direct=v['direct'],downstream=delta-v['direct'],gross=v['gross'],**{k:v[k] for k in COST}))
        assert fills[0]==fills[1]
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/f'cases-{year}.csv'
    with path.with_suffix('.tmp').open('w') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    path.with_suffix('.tmp').replace(path)
    print(year,len(panel),'paired opportunities',flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]))
