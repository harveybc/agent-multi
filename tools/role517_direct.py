"""Matched raw-return bypass experiment on the archived H6 encoder."""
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
from tools.role516_positive import plant,standardize,passed


def bypass(emb,raw):
    if raw.shape!=(len(emb),) or not np.isfinite(raw).all():
        raise ValueError("one finite raw return per window")
    return np.column_stack((emb,raw))


def paired(control,direct,universe):
    keys=["block","cluster","hour"]
    c=control.sort_values(keys).reset_index(drop=True)
    d=direct.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(c[keys+["n"]],d[keys+["n"]])
    # In each original cell take the direct-minus-control difference in spreads.
    row=summarize(d.assign(high=d.high-c.high,low=d.low-c.low),universe)
    return {k:row[k] for k in ("delta","lo","hi")}


def run(a):
    fits,time,x,y,_,model,step,windows,ts=load_fit_archive(a)
    cols=json.loads((a.report/"512_timing/mask.json").read_text())["columns"]
    col=cols.index("technical.return_1")
    it=ts.get_indexer(time)
    if (it<0).any(): raise ValueError("missing fit origin")
    origins=pd.read_csv(a.report/"512_timing/forecasts.csv.gz")
    ref=pd.read_csv(a.report/"516_positive/scores.csv.gz").query("source=='return_1' and amp in [0,20]")
    a.out.mkdir(parents=True,exist_ok=True)
    opps=[];by=[];lineage=[]
    for k,r in fits.iterrows():
        start=pd.Timestamp(int(k[:4]),1 if k.endswith("H1") else 7,1,tz="UTC")
        use=time+pd.Timedelta(hours=6)<start
        ck=a.models/(k+".npz")
        assert use.sum()==r.fit and sha(ck)==r["head"]
        with np.load(ck) as state:
            verify_fit(x[use],y[use],state)
        f=origins.query("block==@k")
        j=ts.get_indexer(pd.to_datetime(f.t,unit="s",utc=True))
        assert (j>=0).all() and time[use].max()+pd.Timedelta(hours=6)<ts[j].min()
        emb=np.concatenate([step.embed(model,model.loss.actor_network_params,
            torch.from_numpy(windows[j[i:i+256]])).numpy() for i in range(0,len(j),256)]).astype(float)
        m=ref.query("block==@k and amp==0").reset_index(drop=True)
        ix=pd.Index(f.t).get_indexer(m.t)
        assert (ix>=0).all()
        raw=windows[it[use],-1,col].astype(float)
        rawf=windows[j[ix],-1,col].astype(float)
        s,sf,mu,sd=standardize(raw,rawf)
        np.testing.assert_allclose(sf,m.signal,rtol=0,atol=1e-12)
        for arm,xx,xf in [("encoder",x[use],emb[ix]),("direct",bypass(x[use],raw),bypass(emb[ix],rawf))]:
            lineage.append(dict(head=k,arm=arm,features=xx.shape[1],n_fit=len(xx),n_monitor=len(xf),
                                mean_raw=mu,std_raw=sd,original_head=sha(ck)))
            for amp in (0,20):
                pred,_=fit(xx,plant(y[use],s,amp),xf)
                score=pred[:,1]
                if amp==0: base=score.copy()
                archived=ref.query("block==@k and amp==@amp")
                np.testing.assert_array_equal(m.t,archived.t)
                if arm=="encoder":
                    np.testing.assert_allclose(score,archived.score,rtol=1e-8,atol=1e-8)
                g=m[["block","cluster","hour","t","actual"]].assign(score=score,net=m.actual+amp*sf,
                    arm=arm,amp=amp,increment=score-base)
                np.testing.assert_allclose(g.net,archived.net,rtol=0,atol=1e-9)
                corr=float(np.corrcoef(score-base,sf)[0,1]) if amp else np.nan
                summary=summarize(cells(g),g)
                by.append(dict(head=k,arm=arm,amp=amp,correlation=corr,**summary))
                opps.append(g)
        print(k,"checked",flush=True)
    detail=pd.DataFrame(by);all_opps=pd.concat(opps,ignore_index=True); rows=[];diffs=[]
    for amp in (0,20):
        cc={}
        for arm in ("encoder","direct"):
            g=all_opps.query("arm==@arm and amp==@amp")
            cc[arm]=cells(g);summary=summarize(cc[arm],g)
            z=detail.query("arm==@arm and amp==@amp")
            n=int((z.delta>0).sum())
            corr=z.correlation.median() if amp else np.nan
            real=cells(g.assign(net=g.actual))
            rows.append(dict(arm=arm,amp=amp,positive_heads=n,median_corr=corr,
                actual_gap=(real.high-real.low).mean(),artificial_pass=passed(n,summary["lo"],corr) if amp else None,
                **summary))
        diffs.append(dict(amp=amp,**paired(cc["encoder"],cc["direct"],g)))
    for file,table in [("summary",pd.DataFrame(rows)),("by_head",detail),
                       ("paired",pd.DataFrame(diffs)),("lineage",pd.DataFrame(lineage))]:
        table.to_csv(a.out/(file+".csv"),index=False)
    all_opps.to_csv(a.out/"scores.csv.gz",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("src","jobs","bundle","cache","closures","report","models","out"):
        p.add_argument(name,type=lambda v:Path(v).resolve())
    run(p.parse_args())
