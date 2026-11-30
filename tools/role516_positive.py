"""Frozen-encoder positive controls for chronological USDJPY SELL ranking."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tools.role509_refit import sha
from tools.role511_paired import fit
from tools.role513_rank import cells,summarize
from tools.role514_fit_rank import load_fit_archive,verify_fit
from tools.role515_week_null import cell_index,spread


def standardize(train,forward):
    mu=train.mean(); sd=train.std()
    if not np.isfinite(mu+sd) or sd<1e-8:
        raise ValueError("invalid training signal")
    return np.clip((train-mu)/sd,-3,3),np.clip((forward-mu)/sd,-3,3),mu,sd


def plant(y,s,a):
    return y+np.column_stack((-a*s,a*s))


def passed(positive,lower,correlation):
    return bool(positive>=6 and lower>0 and correlation>=.80)


def run(a):
    fits,time,x,y,df,model,step,windows,ts=load_fit_archive(a)
    p512=a.report/"512_timing"
    cc=json.loads((p512/"mask.json").read_text())["columns"].index("technical.return_1")
    origins=pd.read_csv(p512/"forecasts.csv.gz")
    monitors=pd.read_csv(a.report/"513_rank/opportunities.csv.gz")
    previous=pd.read_csv(a.report/"514_fit_rank/fit_vs_forward.csv").set_index(["head","scope"])
    v=np.random.default_rng(516).normal(size=x.shape[1]); v/=np.linalg.norm(v)
    it=ts.get_indexer(time)
    assert (it>=0).all() and np.array_equal(ts[it],time)
    lineage=[];details=[];opps=[]
    for k,r in fits.iterrows():
        start=pd.Timestamp(int(k[:4]),1 if k.endswith("H1") else 7,1,tz="UTC")
        use=time+pd.Timedelta(hours=6)<start
        ck=a.models/(k+".npz")
        assert sha(ck)==r["head"] and use.sum()==r.fit
        with np.load(ck) as state:
            tr,_=verify_fit(x[use],y[use],state)
        ic=cell_index(df[use].reset_index(drop=True))
        np.testing.assert_allclose(spread(ic,tr[:,1:2],y[use,1:2])[0],previous.loc[(k,"fit"),"delta"],atol=1e-8)
        f=origins.query("block==@k")
        j=ts.get_indexer(pd.to_datetime(f.t,unit="s",utc=True))
        assert (j>=0).all() and time[use].max()+pd.Timedelta(hours=6)<ts[j].min()
        xf=np.concatenate([step.embed(model,model.loss.actor_network_params,
            torch.from_numpy(windows[j[i:i+256]])).numpy() for i in range(0,len(j),256)]).astype(float)
        m=monitors.query("block==@k").reset_index(drop=True); ic=cell_index(m)
        ix=pd.Index(f.t).get_indexer(m.t)
        assert (ix>=0).all()
        xf=xf[ix]; base,_=fit(x[use],y[use],xf)
        np.testing.assert_allclose(base[:,1],m.score,rtol=1e-8,atol=1e-8)
        for src,raw,raw_f in [("latent",x[use]@v,xf@v),
                ("return_1",windows[it[use],-1,cc].astype(float),windows[j[ix],-1,cc].astype(float))]:
            s,sf,mu,sd=standardize(raw,raw_f)
            lineage.append(dict(head=k,source=src,fit=int(use.sum()),monitor=len(m),sha256=sha(ck),mu=mu,sd=sd))
            for amp in (0,5,10,20):
                pred,_=fit(x[use],plant(y[use],s,amp),xf)
                add=amp*sf
                target=m.net.to_numpy()+add
                increment=pred[:,1]-base[:,1]
                if not amp:
                    np.testing.assert_allclose(increment,0,rtol=0,atol=1e-10)
                else:
                    np.testing.assert_allclose(pred.sum(axis=1),base.sum(axis=1),rtol=0,atol=1e-8)
                d=m.assign(score=pred[:,1],net=target)
                summary=summarize(cells(d),m)
                if not amp:
                    np.testing.assert_allclose(summary["delta"],previous.loc[(k,"forward"),"delta"],atol=1e-8)
                corr=float(np.corrcoef(increment,add)[0,1]) if amp else np.nan
                details.append(dict(head=k,source=src,amp=amp,correlation=corr,
                    actual_net_gap=spread(ic,pred[:,1:2],m.net.to_numpy()[:,None])[0],
                    oracle_gap=spread(ic,sf[:,None],target[:,None])[0],**summary))
                opps.append(d[["block","cluster","hour","t","score","net"]].assign(
                    source=src,amp=amp,signal=sf,actual=m.net,increment=increment))
        print(k,"verified",flush=True)
    all_rows=pd.concat(opps,ignore_index=True); detail=pd.DataFrame(details); rows=[]
    for (src,amp),g in all_rows.groupby(["source","amp"]):
        z=detail.query("source==@src and amp==@amp")
        combined=summarize(cells(g),g)
        n=int((z.delta>0).sum());corr=z.correlation.median() if amp else np.nan
        realized=cells(g.assign(net=g.actual))
        oracle=cells(g.assign(score=g.signal))
        rows.append(dict(source=src,amp=amp,positive=n,median_correlation=corr,
            primary_pass=passed(n,combined["lo"],corr) if amp==20 else None,
            actual_net_gap=(realized.high-realized.low).mean(),oracle_gap=(oracle.high-oracle.low).mean(),**combined))
    a.out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out/"summary.csv",index=False)
    detail.to_csv(a.out/"by_head.csv",index=False)
    pd.DataFrame(lineage).to_csv(a.out/"lineage.csv",index=False)
    all_rows.to_csv(a.out/"scores.csv.gz",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("src","jobs","bundle","cache","closures","report","models","out"):
        p.add_argument(name,type=lambda v:Path(v).resolve())
    run(p.parse_args())
