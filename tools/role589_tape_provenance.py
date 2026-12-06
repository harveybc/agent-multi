"""Audit realized H6 sources and control for the amount of real-priority coverage."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import wasserstein_distance as w1

from tools.role586_continuous import (KINDS, ROOT, SEEDS, assign, classify, excursions,
    fit_blocks, historical_draw, market_windows, original_bars, ownership, prepare, render, schedule)


def provenance(si,starts,base_blocks,train_blocks):
    sw=si[starts[:,None]+np.arange(7)]
    pure=(sw<0).all(axis=1)
    historical=(sw>=0).all(axis=1)&(np.diff(sw,axis=1)==1).all(axis=1)
    out=np.full(len(starts),"composite",dtype="U16")
    out[pure]=classify(base_blocks,starts[pure])
    out[historical]=classify(train_blocks,sw[historical,0])
    return {k:int((out==k).sum()) for k in (*KINDS,"composite")}


def joins(q,si,clock,obs):
    use=si>=0
    mask=(np.diff(clock)==3600)&((use[1:]!=use[:-1])|(use[1:]&(np.diff(si)!=1)))
    def metrics(b):
        return [1e4*np.abs(np.log(b[1:,0]/b[:-1,3]))[mask],
                (2e4*(b[:,4]-b[:,0])/(b[:,4]+b[:,0]))[1:][mask]]
    return [dict(w1_bp=w1(x,y),p95_sim_real=np.quantile([x,y],.95,axis=1).tolist())
            for x,y in zip(metrics(q),metrics(obs))]


def main(dest):
    prior=json.loads((dest.parent/"586-continuous-tape/result.json").read_text())
    train,h,th,fit,regime,_,trans=prepare()
    ids,_=fit_blocks(train,th)
    ref=market_windows(h,[2021])
    old=market_windows(train,range(2018,2021)).query("past").copy()
    old=old.assign(kind=classify(ids,old.row.to_numpy()),move=old.row,vol=0.)
    pools={(hour,k):g.row.to_numpy() for (hour,k),g in old.groupby(["hour","kind"])}
    starts=ref.row.to_numpy()
    tr,obs=train.to_numpy(),h.to_numpy()
    truth=excursions(obs,starts)[:,0]
    clock=h.index.as_unit("s").asi8
    runs=[]
    for seed,prev in zip(SEEDS,prior["runs"],strict=True):
        anchor=train.BidClose.iloc[-1]
        base,block=original_bars(schedule(fit,regime,trans,len(h),seed),anchor,len(h))
        c=assign((classify(block,starts)=="crossing").astype(int),np.array(prior["quotas"]),seed+58300)
        mask=c>=2
        rng=np.random.default_rng(seed+58301)
        r=np.full(len(starts),-1,int)
        r[mask]=[rng.choice(pools[(hour,KINDS[k])]) for hour,k in zip(ref.hour[mask],c[mask])]
        placebo=np.where(mask,historical_draw(old,ref,seed).move.to_numpy(),-1)
        stats={}
        for k,priority,rows in (("primary",False,r),("priority",True,r),("priority_placebo",True,placebo)):
            bars,si=render(base,tr,ownership(len(base),starts,mask,priority),starts,rows,anchor)
            d=w1(excursions(bars,starts)[:,0],truth)
            if k!="priority_placebo":
                np.testing.assert_allclose(d,prev["scores"]["continuous" if k=="primary" else "real_priority"]["pooled"],atol=1e-9)
            stats[k]=dict(w1_bp=d,real_bars=int((si>=0).sum()),coverage=provenance(si,starts,block,ids),
                          joins=joins(bars,si,clock,obs))
        assert stats["priority"]["real_bars"]==stats["priority_placebo"]["real_bars"]
        runs.append(dict(seed=seed,stats=stats))
    return dict(decision="provenance_only",runs=runs)


if __name__=="__main__":
    dest=Path(sys.argv[1])
    (dest/"result.json").write_text(json.dumps(main(dest),indent=2,allow_nan=False)+"\n")
