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


def score_blocks(a):
    fits,time,x,y,df,model,step,windows,ts=load_fit_archive(a)
    origins=pd.read_csv(a.report/"512_timing/forecasts.csv.gz")
    it=ts.get_indexer(time)
    assert (it>=0).all() and windows.shape[1:]==(13,66)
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
        tr_last,tr_full=raw_views(windows[it[use]])
        fw_last,fw_full=raw_views(windows[j])
        tr_pca,fw_pca,retained=pca(tr_full,fw_full,emb.shape[1])
        ic=cell_index(df[use].reset_index(drop=True))
        for arm,tr,fw in [("encoder",x[use],emb),("raw_full",tr_full,fw_full),
                          ("pca208",tr_pca,fw_pca),("last",tr_last,fw_last)]:
            pred,st=fit(tr,y[use],fw)
            in_fit=((tr-st["mean"])/st["sd"])@st["w"]+st["intercept"]
            train_gap=spread(ic,in_fit[:,1:2],y[use,1:2])[0]
            if arm=="encoder":
                np.testing.assert_allclose(in_fit,archived,atol=1e-8)
            signals=f[["block","t"]].assign(arm=arm,score=pred[:,1])
            yield signals, dict(head=k,arm=arm,width=tr.shape[1],rows_fit=len(tr),
                retained_variance=retained if arm=="pca208" else np.nan,train_gap=train_gap)


def run(a):
    signals=[]; metadata=[]
    for frame, info in score_blocks(a):
        signals.append(frame); metadata.append(info)
    archive=pd.concat(signals,ignore_index=True)
    origins=pd.read_csv(a.report/"512_timing/forecasts.csv.gz",usecols=["block","t"])
    expected=origins.loc[origins.block<="2023H1",["block","t"]].sort_values("t")
    assert set(archive.arm)=={"encoder","raw_full","pca208","last"} and np.isfinite(archive.score).all()
    for _,frame in archive.groupby("arm"):
        pd.testing.assert_frame_equal(frame.sort_values("t")[["block","t"]].reset_index(drop=True),
                                      expected.reset_index(drop=True))
    a.out.mkdir(parents=True,exist_ok=True)
    archive.to_csv(a.out/"signals.csv.gz",index=False)
    if a.signals_only:
        return
    monitor=pd.read_csv(a.report/"513_rank/opportunities.csv.gz")
    ref=pd.read_csv(a.report/"514_fit_rank/fit_vs_forward.csv").set_index(["head","scope"])
    rows=[];scores=[]
    for frame,info in zip(signals,metadata,strict=True):
        k=info["head"];arm=info["arm"]
        m=monitor.query("block==@k").reset_index(drop=True)
        g=m[["block","cluster","hour","t","net"]].merge(frame,on=["block","t"],how="left",validate="one_to_one")
        assert g.score.notna().all()
        s=summarize(cells(g),g)
        if arm=="encoder":
            np.testing.assert_allclose(g.score,m.score,rtol=1e-8,atol=1e-8)
            np.testing.assert_allclose([info["train_gap"],s["delta"]],ref.loc[[(k,"fit"),(k,"forward")],"delta"],atol=1e-8)
        rows.append(dict(**info,rows_monitor=len(g),**s))
        scores.append(g)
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
    p.add_argument("--signals-only",action="store_true")
    for name in ("src","jobs","bundle","cache","closures","report","models","out"):
        p.add_argument(name,type=lambda v:Path(v).resolve())
    run(p.parse_args())
