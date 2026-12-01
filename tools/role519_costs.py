"""Reconcile USDJPY H6 returns at the previously scored 518 extrema."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role506_price_edge import cash
from tools.role509_refit import sha

KEYS=["block","cluster","hour"]
METRICS=["gross","spread","conversion","before_fee","fee","net","gross_win","net_win"]


def decompose(b0,a0,b1,a1):
    gross_buy,_,sell,fee=cash("USDJPY",b0,a0,b1,a1)
    gross=-gross_buy
    # First settle the executable bid-ask price difference at exit mid. The
    # remaining difference is solely the sign-dependent JPY->USD conversion.
    mid_settled=1e4*(b0-a1)/((b1+a1)/2)
    d=pd.DataFrame(dict(gross=gross,spread=gross-mid_settled,conversion=mid_settled-sell,
                        before_fee=sell,fee=fee,net=sell-fee,gross_win=gross>0,net_win=sell>fee))
    np.testing.assert_allclose(d.gross-d.spread-d.conversion-d.fee,d.net,atol=1e-10,rtol=0)
    return d


def extrema(g):
    by=g.groupby(KEYS).score
    high=by.transform("max");low=by.transform("min")
    return pd.concat([g.loc[(high!=low)&(g.score==v)].groupby(KEYS)[METRICS].mean().assign(rank=r)
                      for r,v in [("high",high),("low",low)]]).reset_index()


def summarize(g):
    # Resample entire four-week clusters within each semester, not individual origins.
    a=g.assign(n=1).groupby(["block","cluster"])[["n","gross","before_fee","net"]].sum().reset_index()
    rng=np.random.default_rng(519)
    sums=np.zeros((10000,4))
    for _,p in a.groupby("block"):
        v=p[["n","gross","before_fee","net"]].to_numpy()
        sums+=v[rng.integers(len(v),size=(len(sums),len(v)))].sum(axis=1)
    ci=np.quantile(sums[:,1:]/sums[:,:1],[.025,.975],axis=0)
    return dict(g[METRICS].mean())|dict(cells=len(g),clusters=len(a),
        **{k+"_"+suffix:ci[j,i] for i,k in enumerate(["gross","before_fee","net"])
           for j,suffix in enumerate(["lo","hi"])})


def run(report,cache,out):
    exp=report/"518_upstream"
    s=pd.read_csv(exp/"scores.csv.gz")
    if s.duplicated(["arm","t"]).any():raise ValueError("duplicate scored origin")
    manifest=pd.read_csv(report/"511_paired/quote_manifest.csv")
    ref=pd.read_csv(exp/"by_head.csv").set_index(["arm","head"])
    ref_all=pd.read_csv(exp/"summary.csv").set_index("arm")
    origins=s[["t","net"]].drop_duplicates().sort_values("t")
    assert origins.t.is_unique
    times=pd.to_datetime(origins.t,unit="s",utc=True)
    assert times.max()<pd.Timestamp("2023-07",tz="UTC")
    details=[]
    for year,p in origins.groupby(times.dt.year):
        pieces=[]
        for r in manifest.query("asset=='USDJPY' and year==@year and status==200").itertuples():
            if year==2023 and r.week>26:continue
            file=cache/f"USDJPY-{year}-{r.week}.csv.gz"
            if sha(file)!=r.sha256:raise ValueError(str(file))
            d=pd.read_csv(file,usecols=["DateTime","BidOpen","AskOpen"])
            if len(d):pieces.append(d)
        q=pd.concat(pieces)
        q.index=pd.to_datetime(q.pop("DateTime"),format="%m/%d/%Y %H:%M:%S.%f",utc=True)
        q=q.loc[np.isfinite(q).all(axis=1)&(q.BidOpen>0)&(q.AskOpen>=q.BidOpen)].sort_index()
        assert q.index.is_unique
        t=pd.DatetimeIndex(pd.to_datetime(p.t,unit="s",utc=True))
        e=q.loc[t+pd.Timedelta(minutes=1)]
        target=t+pd.Timedelta(hours=6)
        z=q.iloc[q.index.searchsorted(target)]
        costs=decompose(*[v.to_numpy() for v in (e.BidOpen,e.AskOpen,z.BidOpen,z.AskOpen)])
        np.testing.assert_allclose(costs.net,p.net,atol=1e-9,rtol=0)
        details.append(costs.assign(t=p.t.to_numpy(),delay_minutes=(z.index-target).total_seconds()/60))
    d=pd.concat(details,ignore_index=True)
    selected=[];summary=[];splits=[]
    for arm,p in s.groupby("arm"):
        merged=p.drop(columns="net").merge(d,on="t",validate="one_to_one")
        assert len(merged)==len(p)==len(d)
        c=extrema(merged);selected.append(c.assign(arm=arm))
        for rank,g in c.groupby("rank"):
            z=summarize(g)
            np.testing.assert_allclose(z["net"],ref_all.loc[arm,rank],atol=1e-9,rtol=0)
            summary.append(dict(arm=arm,rank=rank,**z))
            for block,h in g.groupby("block"):
                z=summarize(h)
                np.testing.assert_allclose(z["net"],ref.loc[(arm,block),rank],atol=1e-9,rtol=0)
                splits.append(dict(arm=arm,block=block,rank=rank,**z))
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(summary).to_csv(out/"summary.csv",index=False)
    pd.DataFrame(splits).to_csv(out/"by_head.csv",index=False)
    pd.concat(selected).to_csv(out/"cells.csv.gz",index=False)
    d.to_csv(out/"reconciliation.csv.gz",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("report","cache","out"):p.add_argument(name,type=Path)
    args=p.parse_args()
    run(args.report,args.cache,args.out)
