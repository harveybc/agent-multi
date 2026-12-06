"""Chronological and reverse-order telescoping attribution, in the native account."""
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

BASE=Path(__file__).resolve().parents[1]
COST=('spread_usd','slippage_usd','commission_usd','financing_usd')
GROUPS=('direct','later_fixed_only','later_native_only','other_matched')


def difference(f,n,bar,position):
    totals={g:0. for g in GROUPS}
    totals.update(gross=0.,**{k:0. for k in COST})
    for side in ('fixed','native'):
        totals['direct_'+side]=0.
        totals['direct_count_'+side]=0
        totals['later_count_'+side]=0
    for key in f.keys()|n.keys():
        a,b=f.get(key,{}),n.get(key,{})
        diff=a.get('net_usd',0.)-b.get('net_usd',0.)
        if key==position or key[0]==bar+1:
            g='direct'
            for side,trade in (('fixed',a),('native',b)):
                totals['direct_'+side]+=trade.get('net_usd',0.)
                totals['direct_count_'+side]+=int(bool(trade))
        elif a and b:
            g='other_matched'
        else:
            assert key[0]>bar+1
            g='later_fixed_only' if a else 'later_native_only'
            totals['later_count_'+('fixed' if a else 'native')]+=1
        totals[g]+=diff
        totals['gross']+=a.get('gross_usd',0.)-b.get('gross_usd',0.)
        for k in COST:
            totals[k]+=a.get(k,0.)-b.get(k,0.)
    net=sum(totals[g] for g in GROUPS)
    np.testing.assert_allclose(net,totals['gross']-sum(totals[k] for k in COST),atol=1e-7,rtol=0)
    return dict(net=net,**totals)


def run(seed,order,dest):
    from role599_critic_fork import PARENT,PERIODS,ROOT,p,market_for
    spec=p.read(PARENT/'SPEC.json')
    market=market_for(PARENT,spec,p.read(ROOT/'model/61/bundle/RECIPE.json'))
    env=p.environment(market,p.read(PARENT/'RISK.json'),6,PERIODS['VALIDATION'],.99)
    e=env.engine
    cap=e.cfg.capital
    with np.load(dest/f'actions-{seed}.npz') as pack:
        ids=pack['ids']; f=pack['fixed'][ids]; n=pack['native'][ids]
    ds=np.flatnonzero(f!=n)
    ref=p.read(BASE/f'docs/work_plan/599_critic_fork/seed-{seed}.json')['steps']['128']
    assert len(ds)==ref['different_actions']['VALIDATION']
    def simulate(actions,watch):
        env.reset()
        states={}
        for i,a in enumerate(actions):
            bar=env.bar
            assert not env.finished and env.rows[bar]==ids[i]
            if i in watch:
                states[i]=(bar,e.balance,asdict(e.pos) if e.pos is not None else None,
                           e.entries_day.copy(),len(e.trades))
            env.step(int(a))
        book={(t['entry_bar_abs'],t['direction']):t for t in e.trades}
        assert env.finished and e.pos is None and len(book)==len(e.trades)
        np.testing.assert_allclose(e.balance-cap,sum(t['net_usd'] for t in book.values()),atol=1e-6,rtol=0)
        return states,book,e.balance
    if order not in ('forward','reverse'):
        raise ValueError(order)
    # Both paths begin with native everywhere. Change one signal at a time.
    path=ds if order=='forward' else ds[::-1]
    actions=n.copy()
    states,book,cash=simulate(actions,{path[0]})
    def parity(which,balance,trades):
        np.testing.assert_allclose(100*(balance/cap-1),ref[which]['VALIDATION']['ret'],atol=1e-7,rtol=0)
        assert trades==ref[which]['VALIDATION']['trades']
    parity('native',cash,len(book))
    initial=cash
    rows=[]
    for j,i in enumerate(path):
        actions[i]=f[i]
        watch=set(path[j:j+2])
        nxt,ledger,balance=simulate(actions,watch)
        assert states[i]==nxt[i]
        bar,bal,pos,_,_=states[i]
        key=(pos['entry_bar'],pos['direction']) if pos else None
        money=difference(ledger,book,bar,key)
        np.testing.assert_allclose(money['net'],balance-cash,atol=1e-6,rtol=0)
        rows.append(dict(seed=seed,order=order,decision=int(i),utc_ns=int(market.inputs.row_ts_ns[ids[i]]),
                         pre_balance=bal,position=key[1] if key else 0,native=int(n[i]),fixed=int(f[i]),**money))
        states,book,cash=nxt,ledger,balance
    np.testing.assert_array_equal(actions,f)
    parity('fixed',cash,len(book))
    net=sum(r['net'] for r in rows)
    np.testing.assert_allclose(net,cash-initial,rtol=0,atol=1e-6)
    path=dest/f'ledger-{seed}-{order}.csv'
    with path.open('w') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    print(seed,order,len(rows),net,flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
