"""Frozen selector diagnostic; counterfactual means at constant USD 10,000 exposure basis."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from tools.role499_opening_audit import frozen_fold, fill_components, LIVE_H

METRICS=['pred','real','gap','gross_gap','cost_gap']
STAGES=['six','direction','horizon','admitted','opened']


def fold(args):
    year,a=args
    idx,data,costs,_,ev,pnl,end,_,predcost,score,r,k=frozen_fold(year,a)
    t,*_,deadline=data
    assert t.max()<pd.Timestamp(str(year+1),tz='UTC').value
    np.testing.assert_array_equal(r,np.arange(len(ev)))  # No direction ties in the counted universe.
    gross,friction=fill_components(ev,idx,data,costs,end,pnl)
    i=idx[ev];ts=t[i];week=deadline[i]
    actual=pnl[ev];gap=score-actual
    metrics=np.stack([score,actual,gap,score+predcost-gross,friction-predcost],axis=2)
    np.testing.assert_allclose(metrics[:,:,2],metrics[:,:,3]+metrics[:,:,4],atol=1e-8)
    off=(k//3)*3
    directional=metrics[r[:,None],off[:,None]+np.arange(3)].mean(axis=1)
    chosen=metrics[r,k];positive=chosen[:,0]>0
    opened=np.zeros(len(r),bool);until=-1
    for j in np.flatnonzero(positive):
        if ts[j]>until:
            opened[j]=True
            until=t[end[ev[j],k[j]]]
    ref=pd.read_csv(a.previous/'entries.csv.gz').query("arm=='available' and year==@year")
    np.testing.assert_array_equal(ts[opened],ref.entry_ns)
    np.testing.assert_array_equal(t[end[ev[opened],k[opened]]],ref.exit_ns)
    np.testing.assert_array_equal(np.array(LIVE_H)[k[opened]%3],ref.h)
    np.testing.assert_array_equal(k[opened]<3,ref.side.eq('buy'))
    np.testing.assert_allclose(chosen[opened,:2],ref[['score_10k','net_10k']],atol=1e-8,rtol=0)

    frames=[]
    for stage,values,mask in zip(STAGES,[metrics.mean(1),directional,chosen,chosen,chosen],
                                 [np.ones(len(r),bool)]*3+[positive,opened]):
        frames.append(pd.DataFrame(values[mask],columns=METRICS).assign(
            year=year,week=week[mask],origin_ns=ts[mask],stage=stage,ultimately_opened=opened[mask]))
    candidates=[]; mix=[]
    for j,h in enumerate((*LIVE_H,*LIVE_H)):
        v=metrics[:,j].mean(0)
        candidates.append(dict(year=year,side='BUY' if j<3 else 'SELL',h=h,n=len(r),
            **dict(zip(METRICS,v)),chosen=int((k==j).sum()),opened=int((opened&(k==j)).sum())))
    # Give each side/horizon its ACTUAL annual selection frequency, but independent
    # of the origin. A frequent preference for a biased action survives this control.
    marg=metrics.mean(0)
    for stage,weights,actual_gap in [
        ('six',np.full(6,1/6),gap.mean()),
        ('direction',np.repeat(np.bincount(k//3,minlength=2)/len(k)/3,3),directional[:,2].mean()),
        ('horizon',np.bincount(k,minlength=6)/len(k),chosen[:,2].mean())]:
        baseline=weights@marg[:,2]
        mix.append(dict(year=year,stage=stage,n=len(k),gap=actual_gap,
                        fixed_mix_gap=baseline,origin_specific_gap=actual_gap-baseline))
    return pd.concat(frames),pd.DataFrame(candidates),pd.DataFrame(mix)


def summary(rows,keys):
    return rows.groupby(keys,sort=False,as_index=False).agg(n=('gap','size'),**{k:(k,'mean') for k in METRICS})


def intervals(rows):
    # Keep all stages in a block together and recompute each stage denominator.
    sumboot=np.zeros((5000,5));nboot=sumboot.copy()
    rng=np.random.default_rng(500)
    for _,g in rows.groupby('year'):
        tbl=g.groupby(['week','stage']).gap.agg(['sum','count']).unstack().fillna(0)
        pick=rng.integers(len(tbl),size=(len(sumboot),len(tbl)))
        sumboot+=tbl['sum'][STAGES].to_numpy()[pick].sum(1)
        nboot+=tbl['count'][STAGES].to_numpy()[pick].sum(1)
    assert np.all(nboot>0)
    ci=np.quantile(np.diff(sumboot/nboot,axis=1),[.025,.975],axis=0)
    observed=rows.groupby('stage').gap.mean().loc[STAGES].diff().dropna()
    return pd.DataFrame(dict(start=STAGES[:-1],end=STAGES[1:],gap_change=observed.to_numpy(),lo=ci[0],hi=ci[1]))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','aux','hist','market','bundle','previous','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    with ProcessPoolExecutor(5) as pool:
        rows,actions,mix=map(pd.concat,zip(*pool.map(fold,[(y,a) for y in range(2020,2025)])))
    a.out.mkdir(parents=True,exist_ok=True)
    for filename,df in [('stages',summary(rows,['stage'])),('annual',summary(rows,['year','stage'])),
                        ('same_537',summary(rows[rows.ultimately_opened],['stage'])),
                        ('blocks',summary(rows,['year','week','stage'])),('candidates',actions),
                        ('mix_control',mix),('increments',intervals(rows))]:
        df.to_csv(a.out/f'{filename}.csv',index=False)
