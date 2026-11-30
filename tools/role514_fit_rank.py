"""Diagnose in-fit versus forward SELL ranking on saved 512 heads."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from tools.role509_refit import sha
from tools.role511_paired import fit_rows
from tools.role512_timing import WEEK, MONDAY
from tools.role513_rank import cells, summarize


def verify_fit(x, y, state):
    mu=state["mean"]; sd=state["sd"]; w=state["w"]; intercept=state["intercept"]
    np.testing.assert_allclose(mu,x.mean(axis=0),rtol=0,atol=1e-10)
    scale=x.std(axis=0)
    np.testing.assert_allclose(sd,np.where(scale>1e-8,scale,1),rtol=0,atol=1e-10)
    np.testing.assert_allclose(intercept,y.mean(axis=0),rtol=0,atol=1e-10)
    a=(x-mu)/sd
    pred=a@w+intercept
    # Gradient of the exact two-output ridge objective minimized in 511/512.
    g=a.T@(pred-y)/len(y)+.01*w
    err=float(abs(g).max())
    if err>1e-8:
        raise ValueError(f"archived weights do not solve this fit: {err}")
    return pred,err


def load_fit_archive(a):
    sys.path.insert(0,str(a.src))
    import train_phase2_step3 as step
    p512=a.report/"512_timing"
    mask=json.loads((p512/"mask.json").read_text())
    recipe=json.loads((a.models/"recipe.json").read_text())
    cfg=json.loads((a.jobs/"usdjpy/run.json").read_text())
    path=a.bundle/"usdjpy.npz"
    assert sha(path)==mask["dataset"]==cfg["npz"] and sha(a.models/"recipe.json")==mask["recipe"]
    fits=pd.read_csv(p512/"fits.csv").set_index("block")
    manifest=pd.read_csv(a.report/"511_paired/quote_manifest.csv")
    calendar=json.loads(a.closures.read_text())
    with np.load(path) as z:
        ts=pd.to_datetime(z["ts"],utc=True)
        assert ts.max()<pd.Timestamp("2024",tz="UTC")
        ok=z["input_ok"]
        windows=step.slice_windows(z["windows"],list(z["names"]),mask["columns"])
        idx=np.flatnonzero(z["valid"]&(ts<pd.Timestamp("2023-07",tz="UTC")))
        used,(_,y)=fit_rows("USDJPY",ts[idx],z["y"][idx],manifest,a.cache,calendar)
        ix=idx[used]
    torch.set_num_threads(2)
    model=step.build_model(recipe,cfg["effective"],seed=7,device="cpu")
    x=np.concatenate([step.embed(model,model.loss.actor_network_params,
        torch.from_numpy(windows[ix[i:i+256]])).numpy() for i in range(0,len(ix),256)]).astype(float)
    block=np.where(ts.month<=6,"H1","H2")
    block=np.array([f"{year}{h}" for year,h in zip(ts.year,block,strict=True)])
    t=ts.as_unit("s").asi8
    starts={b:(t[ok&(block==b)].min()-MONDAY)//WEEK*WEEK+MONDAY for b in set(block[ok])}
    df=pd.DataFrame(dict(t=t[ix],block=block[ix],hour=((t[ix]-MONDAY)%WEEK)//3600,net=y[:,1]))
    df["cluster"]=(df.t-df.block.map(starts))//(4*WEEK)
    return fits,ts[ix],x,y,df,model,step,windows,ts


def run(a):
    fits,train_time,x,y,df,*_=load_fit_archive(a)
    p513=a.report/"513_rank"
    orig=pd.read_csv(p513/"opportunities.csv.gz")
    summary=pd.read_csv(p513/"summary.csv").query("scope=='all'").set_index("block")
    records=[]; comparisons=[]; provenance=[]
    for k,r in fits.iterrows():
        cut=pd.Timestamp(int(k[:4]),1 if k.endswith("H1") else 7,1,tz="UTC")
        loc=train_time+pd.Timedelta(hours=6)<cut
        assert loc.sum()==r.fit and train_time[loc][-1]==pd.Timestamp(r.last_fit)
        ck=a.models/(k+".npz")
        assert sha(ck)==r["head"]
        with np.load(ck) as state:
            pred,err=verify_fit(x[loc],y[loc],state)
        train=df.loc[loc].assign(score=pred[:,1])
        monitor=orig[orig.block==k]
        for scope,g in [("fit",train),("forward",monitor)]:
            s=summarize(cells(g),g)
            if scope=="forward":
                for metric in s:
                    np.testing.assert_allclose(s[metric],summary.loc[k,metric],rtol=1e-10,atol=1e-10)
            records.append(dict(head=k,scope=scope,rows=len(g),**s))
        provenance.append(dict(head=k,sha256=sha(ck),rows=r.fit,first=int(train.t.min()),
            last=int(train.t.max()),gradient_max=err))
        # The next expanding fit contains much of the preceding forward period.
        pos=fits.index.get_loc(k)
        if not pos:
            continue
        prev=fits.index[pos-1]
        before=orig[orig.block==prev]
        after=train[train.block==prev]
        common=before.merge(after,on="t",suffixes=("_before","_after"),validate="one_to_one")
        np.testing.assert_allclose(common.net_before,common.net_after,rtol=0,atol=1e-9)
        for col in ["cluster","hour","block"]:
            np.testing.assert_array_equal(common[col+"_before"],common[col+"_after"])
        for label in ["before","after"]:
            g=common[["t"]+[c+"_"+label for c in ("block","cluster","hour","net","score")]].copy()
            g.columns=["t","block","cluster","hour","net","score"]
            comparisons.append(dict(period=prev,head=prev if label=="before" else k,
                status=label,common=len(g),**summarize(cells(g),g)))
    a.out.mkdir(parents=True,exist_ok=True)
    for filename,rows in [("fit_vs_forward",records),("same_dates",comparisons),("verification",provenance)]:
        pd.DataFrame(rows).to_csv(a.out/(filename+".csv"),index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("src","jobs","bundle","cache","closures","report","models","out"):
        p.add_argument(name,type=lambda v:Path(v).resolve())
    run(p.parse_args())
