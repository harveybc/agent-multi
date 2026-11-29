"""Attribute forced flat-state opens to their own trade and subsequent account."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

import role489_critic_factorial as f
from app.decision_attribution import fork_env, state_view


def branch(env, action):
    before=state_view(env)
    e=fork_env(env)
    n=len(e.engine.trades)
    old=e.engine.counts['entries']
    e.step(action)
    entered=e.engine.counts['entries']-old
    assert entered in (0,1) and (action!=0 or entered==0)
    while not e.finished:
        e.step(int(f.signal[e.rows[e.bar]]))
    assert before==state_view(env)
    total=e.engine.balance-e.engine.cfg.capital
    np.testing.assert_allclose(sum(v['net_usd'] for v in e.engine.trades),total,rtol=0,atol=1e-6)
    trade=e.engine.trades[n] if entered else None
    if entered:
        assert trade['direction']==(1 if action==1 else -1)
    return total,entered,trade['net_usd'] if entered else 0.


def week(w):
    old=f.cached(f.OUT/'weeks'/(w+'.json'),f.digest(f.cfg))['rows']
    target={r['row']:r for r in old if r['side']==0}
    e=f.environment(f.market,f.risk,f.spec['design']['horizon'],
                    [w,str((pd.Timestamp(w)+pd.Timedelta(days=7)).date())],f.cfg['gamma'])
    e.reset()
    out=[]
    while not e.finished:
        row=int(e.rows[e.bar]); actor=int(f.signal[row])
        if row in target:
            ref=target.pop(row)
            assert e.engine.pos is None and actor==ref['actor']
            b=[branch(e,i) for i in range(3)]
            np.testing.assert_allclose([v[0] for v in b],ref['cash'],rtol=0,atol=1e-6)
            for i,side in [(1,'BUY'),(2,'SELL')]:
                cash,entered,local=b[i]
                delta=cash-b[0][0]
                out.append(dict(week=w,row=row,action=side,entered=entered,actor=actor,
                    local=local,account_delta=delta,other_delta=delta-local))
        e.step(actor)
    assert not target
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    f.init_worker()
    with ProcessPoolExecutor(a.workers,mp_context=get_context('fork')) as pool:
        df=pd.DataFrame([row for wk in pool.map(week,f.cfg['weeks']) for row in wk])
    assert df.week.str[:4].isin(['2020','2021','2022','2023']).all()
    df['period']=np.where(df.week.str.startswith('2023'),'2023','2020-22')
    sign=lambda s:np.sign(s.where(s.abs()>1e-6,0))
    rows=[]
    for (period,side),g in df.groupby(['period','action']):
        x=g[g.entered==1]
        sl,sa=sign(x.local),sign(x.account_delta)
        rows.append(dict(period=period,side=side,n=len(g),entered=len(x),weeks=x.week.nunique(),
            same=int((sl*sa==1).sum()),opposite=int((sl*sa==-1).sum()),ties=int((sl*sa==0).sum()),
            local_win_account_loss=int(((sl>0)&(sa<0)).sum()),local_loss_account_win=int(((sl<0)&(sa>0)).sum()),
            local=x.local.mean(),delta=x.account_delta.mean(),other=x.other_delta.mean()))
    a.out.mkdir(parents=True,exist_ok=True)
    df.to_csv(a.out/'branches.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(rows).to_csv(a.out/'summary.csv',index=False)
    assert df.groupby(['week','row']).entered.nunique().max()==1
    x=df[df.entered==1]
    def actions(col):
        tab=x.pivot(index=['period','week','row'],columns='action',values=col)
        return tab.assign(NOP=0.)[['NOP','BUY','SELL']]
    local,delta=actions('local'),actions('account_delta')
    regret=delta.max(axis=1)-delta.to_numpy()[np.arange(len(delta)),local.to_numpy().argmax(1)]
    assert (regret>=0).all()
    regret.groupby(level='period').agg(states='size',mismatches=lambda v:(v>1e-6).sum(),
        mean_shortfall_usd='mean',max_shortfall_usd='max').to_csv(a.out/'oracle_check.csv')
