"""Attribute frozen pre-2025 entries. No policy selection or post-2024 price rows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
from tools.role470_barriers import probe
from tools.role471_net_selector import outcomes
from tools.role477_accounts import opportunity_panel
from tools.role478_direction import LIVE_H, load
from tools.role479_gross_cost import estimate_cost, fill_components, known_friction, ridge
from tools.role482_net_gate import side_horizon
from tools.role485_cash_wait import durations, NS_H
from tools.audit498_fills import rebuild as independent_panel


def frozen_fold(year,a):
    assert 2020<=year<=2024
    ts,pred,_=load(a.root if year<2024 else a.aux,year)
    cutoff=pd.Timestamp(str(year),tz='UTC').value
    stop=pd.Timestamp(str(year+1),tz='UTC').value
    assert ts.max()<stop
    idx,fit,b,sig,data,costs,fees,_=opportunity_panel(ts,pred,year,a.hist,a.market,a.bundle)
    t,op,hi,lo,c,atr,_,_,_,dead=data
    prof,spread,roll=costs
    assert t.max()<stop
    pnl,end=outcomes(idx,t,op,hi,lo,atr,dead,spread,roll,fees,1.,1.)
    tr,ev=map(np.flatnonzero,(fit,~fit))
    assert t[end[tr]].max()<cutoff<=t[idx[ev]].min()
    raw,fr=fill_components(tr,idx,data,costs,end,pnl)
    med=durations(t[idx[tr]],t[end[tr,:3]],cutoff)
    known=known_friction(spread[idx],fees[0],fees[3])
    entry=np.where(np.arange(6)<3,op[idx[tr],None]+spread[idx[tr],None]+fees[0],
                   op[idx[tr],None]-fees[0])
    cost=estimate_cost(fr*entry/50000-known[tr],known[ev],c[idx[ev]-1])
    x=np.c_[b[:,:7],sig,abs(sig)]
    red=np.delete(x,[5,6],axis=1)
    score=ridge(x[tr],raw,x[ev])-cost
    r,kk=side_horizon(ridge(red[tr],raw,red[ev]),score)
    return idx,data,costs,fees,ev,pnl,end,med,cost,score,r,kk


def one(args):
    year,a=args
    idx,data,costs,fees,ev,pnl,end,med,cost,score,r,kk=frozen_fold(year,a)
    t,op,_,_,_,atr,_,_,_,dead=data
    _,spread,roll=costs
    base=idx[ev]; times=t[base]; cuts=dead[base]; bands=times//NS_H%24//6
    records=[]
    for arm in ('available','signal'):
        bal,free=10000.,-1
        for j,k in zip(r,kk):
            i=base[j]; now=t[i]; h=LIVE_H[k%3]; buy=k<3
            if now<=free:continue
            if score[j,k]<=0:
                if arm=='signal' and buy:free=min(now+med[k%3],dead[i])
                continue
            side=1 if buy else -1; w=atr[i-1]*np.sqrt(h)
            p=probe(i,side,w,w,1.,h,data,costs)
            other=probe(i,-side,w,w,1.,h,data,costs)
            u=p['end'];free=t[u]
            assert u==end[ev[j],k] and free<=cuts[j]
            np.testing.assert_allclose([p['usd'],other['usd']],pnl[ev[j],[k,(k+3)%6]],atol=1e-8)
            peers=np.flatnonzero((cuts==cuts[j])&(bands==bands[j])&(times!=now))
            en=op[i]+(spread[i] if buy else 0)+side*fees[0]
            units=bal*5/en
            paid_spread=units*(spread[i] if buy else spread[u])
            commission=units*2*fees[3]
            slip=units*(fees[0]+(fees[1] if p['reason'].startswith('sl') else fees[0] if p['reason']=='calendar' else 0))
            swap=units*(roll[u]-roll[i])*fees[4 if buy else 5]
            friction=paid_spread+commission+slip-swap
            gross=p['gross_same_fills_usd']*bal/10000; net=p['usd']*bal/10000
            np.testing.assert_allclose(gross-friction,net,atol=1e-8)
            peers_net=pnl[ev[peers],k].mean() if len(peers) else np.nan
            records.append(dict(year=year,arm=arm,entry_ns=now,exit_ns=free,week=cuts[j],
                side='buy' if buy else 'sell',h=h,win=int(net>0),reason=p['reason'],
                balance=bal+net,gross=gross,spread=paid_spread,commission=commission,
                slippage=slip,swap_credit=swap,cost=friction,net=net,
                score_10k=score[j,k],net_10k=p['usd'],mirror_10k=other['usd'],
                predicted_gross_10k=score[j,k]+cost[j,k],predicted_cost_10k=cost[j,k],
                gross_10k=p['gross_same_fills_usd'],cost_10k=p['friction_usd'],
                side_delta=p['usd']-other['usd'],peer_count=len(peers),peer_10k=peers_net,
                time_delta=p['usd']-peers_net))
            bal+=net
    df=pd.DataFrame(records)
    if year<2024:
        old=pd.read_csv(a.previous/'books.csv.gz').query("year==@year and arm=='seasonal' and variant=='no_vol_side'")
        for arm,mode in [('available','both_filtered'),('signal','cash_wait')]:
            q=df[df.arm==arm]; ref=old[old['mode']==mode]
            np.testing.assert_array_equal(q[['entry_ns','exit_ns','side','h']].values,
                    ref[['entry_ns','exit_bar_open_ns','side','hours']].values)
            np.testing.assert_allclose(q[['balance','net']].values,ref[['balance','net_usd']].values,atol=1e-8)
    else:
        # 498 has independent barrier and ridge implementations. Give it a price
        # file physically ending in 2024, not the mixed-year market warehouse.
        with TemporaryDirectory() as tmp:
            market=Path(tmp)
            pd.read_parquet(a.market/'bars.parquet',filters=[('timestamp','<',pd.Timestamp('2025',tz='UTC'))]).to_parquet(market/'bars.parquet')
            shutil.copyfile(a.market/'closures.json',market/'closures.json')
            z,ck=independent_panel(SimpleNamespace(market=market,models=a.aux,bundle=a.bundle),year)
        np.testing.assert_array_equal(ck,kk)
        np.testing.assert_array_equal(z['ts'],times[r])
        np.testing.assert_array_equal(z['accepted'],score[r,kk]>0)
        np.testing.assert_array_equal(z['end'],t[end[ev[r],kk]])
        np.testing.assert_array_equal(z['span'],med[kk%3])
        np.testing.assert_allclose(z['net'],pnl[ev[r],kk],atol=1e-8,rtol=0)
    return df


def summarize(df,keys):
    res=df.groupby(keys,as_index=False).agg(n=('net','size'),wins=('win','sum'),
                **{k:(k,'sum') for k in ['gross','spread','commission','slippage','swap_credit','cost','net']},
                **{k:(k,'mean') for k in ['score_10k','net_10k','mirror_10k','side_delta','peer_10k','time_delta',
                                           'predicted_gross_10k','gross_10k','predicted_cost_10k','cost_10k']},
                time_pairs=('time_delta','count'))
    res['win_pct']=100*res.wins/res.n
    return res


def bootstrap(df):
    # Resample whole observed settlement weeks within each year, preserving the
    # selected/mirror pair. Descriptive uncertainty on the fixed-entry contrasts.
    out=[]
    for arm,g in df.groupby('arm'):
        for key in ('side_delta','time_delta'):
            gen=np.random.default_rng(499)
            sums=np.zeros(5000); counts=sums.copy()
            for _,block in g.groupby('year'):
                w=block.groupby('week')[key].agg(['sum','count']).values
                sample=w[gen.integers(len(w),size=(len(sums),len(w)))].sum(1)
                sums+=sample[:,0];counts+=sample[:,1]
            lo,hi=np.quantile(sums/counts,[.025,.975])
            out.append(dict(arm=arm,contrast=key,observed=g[key].mean(),lo=lo,hi=hi,n=g[key].count()))
    return pd.DataFrame(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','aux','hist','market','bundle','previous','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    with ProcessPoolExecutor(5) as pool:
        df=pd.concat(pool.map(one,[(y,a) for y in range(2020,2025)]),ignore_index=True)
    a.out.mkdir(exist_ok=True,parents=True)
    np.testing.assert_allclose(df.predicted_gross_10k-df.predicted_cost_10k,df.score_10k)
    np.testing.assert_allclose(df.gross_10k-df.cost_10k,df.net_10k,atol=1e-8)
    np.testing.assert_allclose(df.groupby(['arm','year']).net.sum(),
                               df.groupby(['arm','year']).balance.last()-10000,atol=1e-8)
    df.to_csv(a.out/'entries.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    for name,keys in [('annual',['arm','year']),('side_horizon',['arm','side','h']),
                      ('annual_side_horizon',['arm','year','side','h']),('pooled',['arm'])]:
        summarize(df,keys).to_csv(a.out/f'{name}.csv',index=False)
    bootstrap(df).to_csv(a.out/'paired.csv',index=False)
    # Descriptive ranks inside each completed year, not thresholds for trading.
    groups=df.groupby(['arm','year'])
    df['score_third']=groups.score_10k.transform(lambda s:pd.qcut(s,3,labels=False))+1
    summarize(df,['arm','score_third']).to_csv(a.out/'score_thirds.csv',index=False)
    ranks=df[['arm','year']].join(groups[['score_10k','net_10k']].rank())
    ranks.groupby(['arm','year'])[['score_10k','net_10k']].corr().xs('score_10k',level=-1)['net_10k'].rename(
        'spearman_score_vs_realized').to_csv(a.out/'rank_by_year.csv')
