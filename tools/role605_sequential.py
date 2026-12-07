"""Chronological opening overrides on frozen native streams and a shared slot."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

ARMS = ('native','original','inverse')
BASE = Path(__file__).resolve().parents[1]/'docs/work_plan'


def requested(native, proposal, occupied, arm):
    if arm not in ARMS or proposal not in (0,1,2):
        raise ValueError((arm,proposal))
    if arm == 'native' or not proposal or occupied:
        return native
    return proposal if arm == 'original' else 3-proposal


def simulate(env, ids, stamps, actions, proposals, arm, *, position_actions=None):
    from role600_attribution import COST
    e = env.engine
    env.reset()
    if position_actions is not None and np.shape(position_actions) != np.shape(actions):
        raise ValueError('unaligned position actions')
    events = []
    for i,(native,side) in enumerate(zip(actions,proposals,strict=True)):
        b = env.bar
        assert not env.finished and env.rows[b] == ids[i]
        pos = 0 if e.pos is None else e.pos.direction
        act = (int(position_actions[i]) if pos and position_actions is not None
               else requested(int(native),int(side),pos,arm))
        if side:
            events.append(dict(utc_ns=int(stamps[i]),entry_bar=b+1,position=int(pos),
                               proposal=int(side),native=int(native),action=int(act)))
        env.step(act)
    assert env.finished and e.pos is None
    book = {t['entry_bar_abs']:t for t in e.trades}
    assert len(book) == len(e.trades)
    for ev in events:
        trade = book.get(ev['entry_bar'])
        ev['filled'] = int(trade is not None)
        if trade is not None:
            assert ev['position'] == 0 and trade['direction'] == {1:1,2:-1}[ev['action']]
        ev['trade_net'] = trade['net_usd'] if trade is not None else 0.
    cap = e.cfg.capital
    eq = np.r_[cap,np.asarray(env.equity_trace)[:,1]]
    peaks = np.maximum.accumulate(eq)
    net = e.balance-cap
    gross = sum(t['gross_usd'] for t in book.values())
    costs = {k:sum(t[k] for t in book.values()) for k in COST}
    np.testing.assert_allclose([sum(t['net_usd'] for t in book.values()),gross-sum(costs.values())],net,atol=1e-6,rtol=0)
    event_net = sum(ev['trade_net'] for ev in events)
    occupied = sum(ev['position']!=0 for ev in events)
    fills = sum(ev['filled'] for ev in events)
    nop = sum(ev['position']==0 and ev['action']==0 for ev in events)
    stats = dict(arm=arm,decisions=len(ids),trades=len(book),balance=e.balance,net=net,
                 ret=100*net/cap,dd=100*float(np.max(1-eq/peaks)),proposals=len(events),
                 occupied=occupied,fills=fills,flat_nop=nop,rejected=len(events)-occupied-fills-nop,
                 changed=sum(ev['action']!=ev['native'] for ev in events),event_net=event_net,
                 other_net=net-event_net,gross=gross,costs=costs)
    return stats,events


def run(year,dest):
    from role599_critic_fork import PARENT,ROOT,PERIODS,p,market_for
    from role601_open_wait import PINS
    assert year in (0,2020,2021,2022,2023)
    spec = p.read(PARENT/'SPEC.json')
    p.verify_files(PARENT,{k:v for k,v in spec['files'].items() if k.startswith(('data/','engine/')) or k=='SUPPORT_RECIPE.json'})
    m = market_for(PARENT,spec,p.read(ROOT/'model/61/bundle/RECIPE.json'))
    interval = [f'{year}-01-01',f'{year+1}-01-01'] if year else PERIODS['TRAIN']
    env = p.environment(m,p.read(PARENT/'RISK.json'),6,interval,.99)
    env.reset()
    ids = env.rows[env.bar:env.engine.last][env.valid[env.bar:env.engine.last]]
    stamps = m.inputs.row_ts_ns[ids]
    assert np.all(np.diff(stamps)>0) and max(stamps)<np.datetime64('2024-01-01','ns').astype('int64')
    refs = {r['seed']:r for r in p.read(BASE/f'601_pre2024_open_wait/accounts-{year}.json') if r['arm']=='native'}
    rows,accounts = [],[]
    for seed in (7,19):
        path = Path.home()/f'.local/state/agent-multi/attribution600/actions-{seed}.npz'
        assert p.file_sha(path)==PINS[seed]
        with np.load(path) as pack:
            act = pack['native'][ids]
            if seed == 7:
                fixed = pack['fixed'][ids]
                props = np.where((act!=fixed)&((act==0)|(fixed==0)),np.maximum(act,fixed),0)
                assert np.count_nonzero(props) == refs[7]['open_wait']
        for arm in ARMS:
            stats,events = simulate(env,ids,stamps,act,props,arm)
            if arm == 'native':
                ref = refs[seed]
                assert stats['decisions']==ref['decisions'] and stats['trades']==ref['trades']
                np.testing.assert_allclose(stats['balance'],ref['baseline_balance'],atol=1e-6,rtol=0)
                if seed==7 and year:
                    assert len(events)-stats['occupied']==ref['flat']
            rows.extend(dict(seed=seed,arm=arm,**ev) for ev in events)
            accounts.append(dict(seed=seed,**stats))
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/f'events-{year}.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    (dest/f'accounts-{year}.json').write_text(json.dumps(accounts,indent=2,allow_nan=False)+'\n')
    print(year,len(accounts),'accounts',flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]))
