"""Single-decision interventions on a full-year account, same prefix and continuation."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from role600_attribution import BASE, COST, difference

PINS={7:'fd57e6a307982be91edeff4c636dc7184835ca7c73805fb9905012f5d5d8c278',
      19:'6c4bf229fbfc51cc665a63c33614ded9b58b6e5d08f83cd8f38662455405a9cb'}
HOUR=3600000000000


def momentum(e,b,side):
    if b<6 or e.v[b]-e.v[b-6]!=6*HOUR:
        return 'gap'
    x=(e.c[b]-e.c[b-6])*(1 if side==1 else -1)
    return 'aligned' if x>0 else 'opposed' if x<0 else 'unchanged'


def run(year,dest):
    from role599_critic_fork import PARENT,ROOT,PERIODS,p,market_for
    assert year in range(2020,2024) or year==0
    spec=p.read(PARENT/'SPEC.json')
    p.verify_files(PARENT,{k:v for k,v in spec['files'].items() if k.startswith(('data/','engine/')) or k=='SUPPORT_RECIPE.json'})
    m=market_for(PARENT,spec,p.read(ROOT/'model/61/bundle/RECIPE.json'))
    interval=[f'{year}-01-01',f'{year+1}-01-01'] if year else PERIODS['TRAIN']
    env=p.environment(m,p.read(PARENT/'RISK.json'),6,interval,.99)
    e=env.engine
    env.reset()
    ids=env.rows[env.bar:e.last][env.valid[env.bar:e.last]]
    stamps=m.inputs.row_ts_ns[ids]
    assert np.all(np.diff(stamps)>0) and stamps.max()<np.datetime64('2024-01-01','ns').astype('int64')
    rows=[]; census=[]
    for seed in (7,19):
        src=Path.home()/f'.local/state/agent-multi/attribution600/actions-{seed}.npz'
        assert p.file_sha(src)==PINS[seed]
        with np.load(src) as pack:
            streams={k:pack[k][ids] for k in ('native','fixed')}
        same=streams['native']==streams['fixed']
        consider=(~same)&((streams['native']==0)|(streams['fixed']==0))
        for arm,actions in streams.items():
            def replay(flip=-1,change=None):
                env.reset()
                states={}
                for i,a in enumerate(actions):
                    b=env.bar
                    assert not env.finished and env.rows[b]==ids[i]
                    if year and consider[i] and (flip==-1 or i==flip) and e.pos is None:
                        states[i]=(b,e.balance,e.entries_day.copy(),len(e.trades))
                    env.step(int(change if i==flip else a))
                assert env.finished and e.pos is None
                book={(t['entry_bar_abs'],t['direction']):t for t in e.trades}
                assert len(book)==len(e.trades)
                np.testing.assert_allclose(sum(t['net_usd'] for t in book.values()),
                                           e.balance-e.cfg.capital,atol=1e-6,rtol=0)
                return states,book,e.balance
            states,book,cash=replay()
            if not year:
                ref=p.read(BASE/f'docs/work_plan/599_critic_fork/seed-{seed}.json')['steps']['128']
                assert ref[arm]['TRAIN']['n']==len(ids) and ref[arm]['TRAIN']['trades']==len(book)
                assert ref['different_actions']['TRAIN']==int((~same).sum())
                np.testing.assert_allclose(100*(cash/e.cfg.capital-1),ref[arm]['TRAIN']['ret'],atol=1e-6,rtol=0)
            census.append(dict(year=year,seed=seed,arm=arm,decisions=len(ids),disagree=int((~same).sum()),
                               open_wait=int(consider.sum()),flat=len(states) if year else None,
                               baseline_balance=cash,trades=len(book)))
            for i,(b,bal,days,count) in states.items():
                side=int(max(x[i] for x in streams.values()))
                a=int(actions[i])
                st,alternate,other=replay(i,side if a==0 else 0)
                assert st[i]==(b,bal,days,count)
                op,wait,delta=(alternate,book,other-cash) if a==0 else (book,alternate,cash-other)
                money=difference(op,wait,b,None)
                np.testing.assert_allclose(money['net'],delta,atol=1e-6,rtol=0)
                assert not money['direct_count_native']
                filled=money['direct_count_fixed']
                assert filled in (0,1)
                if not filled:
                    assert abs(delta)<1e-6
                direct=money['direct']
                rows.append(dict(seed=seed,year=year,arm=arm,utc_ns=int(stamps[i]),side='BUY' if side==1 else 'SELL',
                                 momentum=momentum(e,b,side),balance=bal,baseline_action=a,filled=filled,
                                 net=delta,direct=direct,downstream=delta-direct,gross=money['gross'],
                                 **{k:money[k] for k in COST}))
    dest.mkdir(parents=True,exist_ok=True)
    if year:
        with (dest/f'cases-{year}.csv').open('w') as file:
            writer=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader();writer.writerows(rows)
    (dest/f'accounts-{year}.json').write_text(json.dumps(census,indent=2)+'\n')
    print(year,'flat paired decisions:',len(rows),flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]))
