"""Real-label conditional ranking upstream of the frozen USDJPY encoder."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tools.role509_refit import sha
from tools.role511_paired import fit
from tools.role513_rank import cells,summarize
from tools.role514_fit_rank import load_fit_archive,verify_fit
from tools.role515_week_null import cell_index,spread
from tools.role517_direct import paired


def raw_views(w):
    if w.ndim!=3 or not np.isfinite(w).all():
        raise ValueError("finite origin x lag x feature windows required")
    return w[:,-1].astype(float),w.reshape(len(w),-1).astype(float)


def pca(train,forward,width):
    if not 0<width<=min(train.shape):
        raise ValueError("invalid width")
    mu=train.mean(axis=0);sd=train.std(axis=0)
    sd=np.where(sd>1e-8,sd,1.)
    z=(train-mu)/sd
    eig,v=np.linalg.eigh(z.T@z/len(z))
    basis=v[:,-width:][:,::-1]
    return z@basis,((forward-mu)/sd)@basis,float(eig[-width:].sum()/eig.sum())


def run(a):
    fits,time,x,y,df,model,step,windows,ts=load_fit_archive(a)
    origins=pd.read_csv(a.report/"512_timing/forecasts.csv.gz")
    monitor=pd.read_csv(a.report/"513_rank/opportunities.csv.gz")
    ref=pd.read_csv(a.report/"514_fit_rank/fit_vs_forward.csv").set_index(["head","scope"])
    it=ts.get_indexer(time)
    assert (it>=0).all() and windows.shape[1:]==(13,66)
    rows=[];scores=[]
    for k,r in fits.iterrows():
        start=pd.Timestamp(int(k[:4]),1 if k.endswith("H1") else 7,1,tz="UTC")
        use=time+pd.Timedelta(hours=6)<start
        ck=a.models/(k+".npz")
        assert use.sum()==r.fit and sha(ck)==r["head"]
        with np.load(ck) as state:
            archived,_=verify_fit(x[use],y[use],state)
        f=origins.query("block==@k")
        j=ts.get_indexer(pd.to_datetime(f.t,unit="s",utc=True))
        assert (j>=0).all() and time[use].max()+pd.Timedelta(hours=6)<ts[j].min()
        emb=np.concatenate([step.embed(model,model.loss.actor_network_params,
            torch.from_numpy(windows[j[i:i+256]])).numpy() for i in range(0,len(j),256)]).astype(float)
        m=monitor.query("block==@k").reset_index(drop=True)
        idx=pd.Index(f.t).get_indexer(m.t)
        assert (idx>=0).all()
        tr_last,tr_full=raw_views(windows[it[use]])
        fw_last,fw_full=raw_views(windows[j[idx]])
        tr_pca,fw_pca,retained=pca(tr_full,fw_full,emb.shape[1])
        ic=cell_index(df[use].reset_index(drop=True))
        for arm,tr,fw in [("encoder",x[use],emb[idx]),("raw_full",tr_full,fw_full),
                          ("pca208",tr_pca,fw_pca),("last",tr_last,fw_last)]:
            pred,st=fit(tr,y[use],fw)
            in_fit=((tr-st["mean"])/st["sd"])@st["w"]+st["intercept"]
            train_gap=spread(ic,in_fit[:,1:2],y[use,1:2])[0]
            g=m[["block","cluster","hour","t","net"]].assign(score=pred[:,1],arm=arm)
            s=summarize(cells(g),g)
            if arm=="encoder":
                np.testing.assert_allclose(in_fit,archived,atol=1e-8)
                np.testing.assert_allclose(g.score,m.score,rtol=1e-8,atol=1e-8)
                np.testing.assert_allclose([train_gap,s["delta"]],ref.loc[[(k,"fit"),(k,"forward")],"delta"],atol=1e-8)
            rows.append(dict(head=k,arm=arm,width=tr.shape[1],rows_fit=len(tr),rows_monitor=len(fw),
                retained_variance=retained if arm=="pca208" else np.nan,train_gap=train_gap,**s))
            scores.append(g)
        print(k,"matched",flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    by=pd.DataFrame(rows);opps=pd.concat(scores,ignore_index=True)
    control=cells(opps.query("arm=='encoder'"))
    summary=[]
    for arm,g in opps.groupby("arm"):
        c=cells(g);s=summarize(c,g);pair=paired(control,c,g);b=by.query("arm==@arm")
        n=int((b.delta>0).sum())
        summary.append(dict(arm=arm,width=int(b.width.iloc[0]),positive_heads=n,
            median_train_gap=b.train_gap.median(),paired_delta=pair["delta"],paired_lo=pair["lo"],paired_hi=pair["hi"],
            primary_gate=(n>=5 and s["high"]>0 and s["delta"]>0 and pair["lo"]>0) if arm=="raw_full" else None,**s))
    by.to_csv(a.out/"by_head.csv",index=False)
    pd.DataFrame(summary).to_csv(a.out/"summary.csv",index=False)
    opps.to_csv(a.out/"scores.csv.gz",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("src","jobs","bundle","cache","closures","report","models","out"):
        p.add_argument(name,type=lambda v:Path(v).resolve())
    run(p.parse_args())
