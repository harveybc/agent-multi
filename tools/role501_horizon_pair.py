"""Paired top-two horizon audit, using frozen 499 inputs and economic outcomes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tools.role499_opening_audit import LIVE_H, frozen_fold


def fold(args):
    year,a=args
    idx,data,_,_,ev,pnl,end,_,_,score,r,k=frozen_fold(year,a)
    np.testing.assert_array_equal(r,np.arange(len(ev)))
    base=3*(k//3)
    ids=base[:,None]+np.arange(3)
    ranked=base[:,None]+np.argsort(-score[r[:,None],ids],axis=1,kind='stable')
    np.testing.assert_array_equal(ranked[:,0],k)
    j=ranked[:,1]
    ts=data[0][idx[ev]]
    ref=pd.read_csv(a.previous/'entries.csv.gz').query("arm=='available' and year==@year")
    opened=np.isin(ts,ref.entry_ns)
    np.testing.assert_array_equal(ts[opened],ref.entry_ns)
    np.testing.assert_array_equal(np.array(LIVE_H)[k[opened]%3],ref.h)
    np.testing.assert_array_equal(k[opened]<3,ref.side.eq('buy'))
    np.testing.assert_array_equal(data[0][end[ev[opened],k[opened]]],ref.exit_ns)
    np.testing.assert_allclose(pnl[ev[opened],k[opened]],ref.net_10k,rtol=0,atol=1e-8)
    m=score[r,k]-score[r,j]
    d=pnl[ev,k]-pnl[ev,j]
    assert np.isfinite(m).all() and np.isfinite(d).all() and (m>=0).all()
    return pd.DataFrame(dict(year=year,week=data[-1][idx[ev]],entry_ns=ts,
        side=np.where(k<3,'BUY','SELL'),first=np.array(LIVE_H)[k%3],second=np.array(LIVE_H)[j%3],
        first_net=pnl[ev,k],second_net=pnl[ev,j],margin=m,delta=d,opened=opened,
        positive=score[r,k]>0,win=d>1e-8,loss=d< -1e-8,
        calendar_tie=(abs(d)<=1e-8)&(data[0][end[ev,k]]==data[-1][idx[ev]])&
                     (end[ev,k]==end[ev,j])))


def stats(g):
    decisive=g.win|g.loss
    return dict(n=len(g),wins=g.win.sum(),losses=g.loss.sum(),ties=(~decisive).sum(),
        hit=g.win.sum()/decisive.sum() if decisive.any() else np.nan,
        predicted_ties=(g.margin<=1e-8).sum(),calendar_ties=g.calendar_tie.sum(),
        margin=g.margin.mean(),delta=g.delta.mean(),
        first_net=g.first_net.mean(),second_net=g.second_net.mean(),
        rho=g.margin.rank().corr(g.delta.rank()))


def interval(g):
    rng=np.random.default_rng(501)
    sums=np.zeros((5000,4))
    for _,a in g.groupby('year'):
        w=a.groupby('week').agg({'delta':'sum','margin':'size','win':'sum','loss':'sum'}).to_numpy()
        sums+=w[rng.integers(len(w),size=(len(sums),len(w)))].sum(1)
    dx,n,win,loss=sums.T
    return dict(zip(['delta_lo','delta_hi','hit_lo','hit_hi'],
                    np.r_[np.quantile(dx/n,[.025,.975]),np.quantile(win/(win+loss),[.025,.975])]))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','aux','hist','market','bundle','previous','out'):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    with ProcessPoolExecutor(5) as p:
        df=pd.concat(p.map(fold,[(y,a) for y in range(2020,2025)]),ignore_index=True)
    assert df.entry_ns.is_unique
    a.out.mkdir(exist_ok=True,parents=True)
    outputs={name:[] for name in ('pooled','annual','terciles','pairs')}
    for name,g in [('all',df),('admitted',df[df.positive]),('opened',df[df.opened])]:
        outputs['pooled'].append(dict(scope=name,**stats(g),**interval(g)))
        for y,v in g.groupby('year'):
            outputs['annual'].append(dict(scope=name,year=y,**stats(v)))
        # Retrospective descriptive bins within year and cohort, not thresholds for trading.
        bins=g.groupby('year').margin.transform(lambda x:pd.qcut(x,3,labels=False))
        for b,v in g.groupby(bins):
            outputs['terciles'].append(dict(scope=name,tercile=b+1,**stats(v)))
        for (side,h,j),v in g.groupby(['side','first','second']):
            outputs['pairs'].append(dict(scope=name,side=side,first=h,second=j,**stats(v)))
    for name,rows in outputs.items():
        pd.DataFrame(rows).to_csv(a.out/(name+'.csv'),index=False)
    df.to_csv(a.out/'origin_pairs.csv.gz',index=False,compression={'method':'gzip','mtime':0})
