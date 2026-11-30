"""Rank raw USDJPY SELL scores within matched local calendar cells."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from tools.role509_refit import sha
from tools.role511_paired import signal
from tools.role512_timing import MONDAY, WEEK, opportunity


def slot_free(t, book):
    # The current origin is free if no *earlier* accepted order still occupies it.
    if book.empty:
        return np.ones(len(t),bool)
    book=book.sort_values("t")
    ex=pd.DatetimeIndex(pd.to_datetime(book.exit,utc=True)).as_unit("s").asi8
    i=np.searchsorted(book.t,t,side="left")-1
    return (i<0)|(t>ex[i.clip(min=0)])


def cells(df):
    rows=[]
    for key,g in df.groupby(["block","cluster","hour"]):
        s=g.score.to_numpy();y=g.net.to_numpy()
        if len(g)<2 or s.max()==s.min():
            continue
        hi=s==s.max();lo=s==s.min()
        i,j=np.triu_indices(len(s),1)
        ds=np.sign(s[i]-s[j]);dy=np.sign(y[i]-y[j])
        informative=ds!=0
        rows.append(dict(zip(("block","cluster","hour"),key,strict=True))|
            dict(n=len(s),high=y[hi].mean(),low=y[lo].mean(),pred_high=s.max(),pred_low=s.min(),
                 pairs=int(informative.sum()),credit=((1+ds[informative]*dy[informative])/2).sum()))
    return pd.DataFrame(rows)


def summarize(c,universe):
    # Keep calendar clusters with zero informative cells in the resampling frame.
    frame=universe.drop_duplicates(["block","cluster"])[["block","cluster"]]
    totals=c.assign(ncells=1,delta=c.high-c.low).groupby(["block","cluster"])[["ncells","delta","pairs","credit"]].sum()
    frame=frame.merge(totals.reset_index(),how="left",on=["block","cluster"]).fillna(0)
    rng=np.random.default_rng(513)
    reps=np.zeros((10000,4))
    for _,g in frame.groupby("block"):
        a=g[["ncells","delta","pairs","credit"]].to_numpy()
        reps+=a[rng.integers(len(a),size=(len(reps),len(a)))].sum(axis=1)
    reps=reps[(reps[:,0]>0)&(reps[:,2]>0)]
    ci=np.quantile(reps[:,1]/reps[:,0],[.025,.975])
    concord=np.quantile(reps[:,3]/reps[:,2],[.025,.975])
    return dict(origins_used=int(c.n.sum()),cells=len(c),pairs=int(c.pairs.sum()),clusters=len(frame),
        high=c.high.mean(),low=c.low.mean(),delta=(c.high-c.low).mean(),lo=ci[0],hi=ci[1],
        predicted_delta=(c.pred_high-c.pred_low).mean(),concordance=c.credit.sum()/c.pairs.sum(),
        concord_lo=concord[0],concord_hi=concord[1])


def run(a):
    sys.path.insert(0,str(a.src))
    import train_phase2_step3 as step
    root=a.report/"512_timing"
    mask=json.loads((root/"mask.json").read_text())
    path=a.bundle/"usdjpy.npz"
    assert sha(path)==mask["dataset"] and sha(a.models/"recipe.json")==mask["recipe"]
    recipe=json.loads((a.models/"recipe.json").read_text())
    cfg=json.loads((a.jobs/"usdjpy/run.json").read_text())
    with np.load(path) as z:
        ts=z["ts"]//10**9;ok=z["input_ok"]
        assert ts.max()<pd.Timestamp("2024",tz="UTC").timestamp() and np.all(np.diff(ts)>0)
        windows=step.slice_windows(z["windows"],list(z["names"]),mask["columns"])
    torch.set_num_threads(2)
    model=step.build_model(recipe,cfg["effective"],seed=7,device="cpu")
    manifests=pd.read_csv(a.report/"511_paired/quote_manifest.csv")
    origins=pd.read_csv(root/"forecasts.csv.gz")
    fits=pd.read_csv(root/"fits.csv").set_index("block")
    ledger=pd.read_csv(root/"ledger.csv")
    ref=pd.read_csv(a.report/"511_paired/scores.csv.gz").query("asset=='USDJPY' and target=='executable'")
    closures=json.loads(a.closures.read_text())
    data=[]
    for year in range(2020,2024):
        pieces=[]
        for row in manifests.query("asset=='USDJPY' and year==@year and status==200").itertuples():
            p=a.cache/f"USDJPY-{year}-{row.week}.csv.gz"
            assert sha(p)==row.sha256
            g=pd.read_csv(p,usecols=["DateTime","BidOpen","AskOpen"])
            if len(g):pieces.append(g)
        q=pd.concat(pieces)
        q.index=pd.to_datetime(q.pop("DateTime"),format="%m/%d/%Y %H:%M:%S.%f",utc=True)
        q=q.loc[np.isfinite(q).all(axis=1)&(q.BidOpen>0)&(q.AskOpen>=q.BidOpen)].sort_index()
        assert q.index.is_unique
        for half in (1,2):
            key=f"{year}H{half}"; f=origins.query("block==@key").copy()
            if key=="2023H2":
                np.testing.assert_array_equal(ref.t,f.t)
                pred=ref[["buy","sell"]].to_numpy()
            else:
                ix=np.searchsorted(ts,f.t)
                np.testing.assert_array_equal(ts[ix],f.t)
                assert ok[ix].all()
                ck=a.models/(key+".npz")
                assert sha(ck)==fits.loc[key,"head"]
                # Preserve 512's embedding batch boundaries.
                x=np.concatenate([step.embed(model,model.loss.actor_network_params,
                    torch.from_numpy(windows[ix[i:i+256]])).numpy() for i in range(0,len(ix),256)]).astype(float)
                with np.load(ck) as state:
                    pred=((x-state["mean"])/state["sd"])@state["w"]+state["intercept"]
            np.testing.assert_allclose(signal(pred),f.pred,rtol=1e-8,atol=1e-8)
            o=opportunity(f,q,closures)
            book=ledger.query("block==@key")
            for r in book.query("side<0").itertuples():
                np.testing.assert_allclose(o[r.t][1],r.net,rtol=0,atol=1e-9)
            f["score"]=pred[:,1];f["free"]=slot_free(f.t.to_numpy(),book)
            first=(int(f.t.min())-MONDAY)//WEEK*WEEK+MONDAY
            f["cluster"]=(f.t-first)//(4*WEEK)
            f["hour"]=((f.t-MONDAY)%WEEK)//3600
            f["net"]=f.t.map({t:v[1] for t,v in o.items()})
            data.append(f.dropna(subset=["net"]))
    df=pd.concat(data,ignore_index=True); reports=[];all_cells=[]
    for label,sub in [("all",df),("free",df[df.free])]:
        c=cells(sub);all_cells.append(c.assign(scope=label))
        for key in [*sorted(df.block.unique()),"historical_pooled"]:
            blocks=df.block.unique()[:-1] if key=="historical_pooled" else [key]
            assert key!="historical_pooled" or set(blocks)==set(fits.index)
            part=c[c.block.isin(blocks)]
            reports.append(dict(block=key,scope=label,eligible=int(sub.block.isin(blocks).sum()),
                **summarize(part,df[df.block.isin(blocks)])))
    a.out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(reports).to_csv(a.out/"summary.csv",index=False)
    pd.concat(all_cells).to_csv(a.out/"cells.csv.gz",index=False)
    df.to_csv(a.out/"opportunities.csv.gz",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("src","jobs","bundle","cache","closures","report","models","out"):
        p.add_argument(k,type=lambda v:Path(v).resolve())
    run(p.parse_args())
