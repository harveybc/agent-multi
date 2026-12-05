"""Refit both sides on paired label blocks; no forward labels or account replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role565_train_margin_transfer import ROOT, OUT as PREV, design, lad, split

OUT = ROOT / "566_margin_block_null"


def weeks(t):
    stamps = pd.DatetimeIndex(pd.to_datetime(t, unit="s", utc=True))
    df = pd.DataFrame(dict(week=stamps.strftime("%G-%V"), slot=24*stamps.weekday+stamps.hour))
    return [(g.index.to_numpy(),tuple(g.slot)) for _,g in df.groupby("week",sort=False)]


def mapping(blocks, mode, k, K, year):
    chunks = [i for i,_ in blocks]
    ids = np.concatenate(chunks)
    if k == 0:
        return ids.copy()
    if mode == "rotate":
        off = k*len(chunks)//K
        assert 0 < off < len(chunks)
        return np.concatenate(chunks[off:]+chunks[:off])
    if mode != "clock":
        raise ValueError(mode)
    groups = {}
    for i,(_,pattern) in enumerate(blocks):
        groups.setdefault(pattern,[]).append(i)
    order = ids.copy()
    rng = np.random.default_rng([566,year,k])
    for group in groups.values():
        if len(group)>1:
            offset = rng.integers(1,len(group))
            for dst,src in zip(group,np.roll(group,offset)):
                order[chunks[dst]]=chunks[src]
    return order


def fit_fold(args):
    yr,d,y,dates,K = args
    med,sd = np.median(y,axis=0),y.std(axis=0)
    z = (y-med)/sd
    ref = abs(z).mean(axis=0)
    years = pd.to_datetime(dates,unit="s",utc=True).year.to_numpy()
    partitions = []
    for year in np.unique(years):
        idx = np.flatnonzero(years==year)
        partitions.append((int(year),idx,weeks(dates[idx])))
    rows = []
    for mode,draws in [("real",[0]),("rotate",range(1,K)),("clock",range(1,K))]:
        for k in draws:
            order = np.arange(len(y))
            for year,idx,blocks in partitions:
                order[idx] = idx[mapping(blocks,mode,k,K,year)]
            np.testing.assert_array_equal(np.sort(order),np.arange(len(y)))
            np.testing.assert_array_equal(years[order],years)
            for side,name in enumerate(["buy","sell"]):
                w,_,cert = lad(d,z[order,side])
                mae = abs(z[order,side]-d@w).mean()
                rows.append(dict(fold=yr,mode=mode,draw=k,side=name,n=len(d),
                    moved=np.count_nonzero(order!=np.arange(len(y))),gain=ref[side]-mae,
                    model_bp=mae*sd[side],median_bp=ref[side]*sd[side],dual_gap=cert["gap"]))
    return rows


def summarize(values, real):
    count = int(np.count_nonzero(values>=real))
    return dict(real=real,median=np.median(values),p95=np.quantile(values,.95),
                exceed=count,draws=len(values),tail=(1+count)/(1+len(values)))


def main(path):
    prev = ROOT/"548_relative_refit"
    tag = ROOT/"539_target_pair/labelled.csv.gz"
    assert hashlib.sha256(tag.read_bytes()).hexdigest()=="fec10b24e1cd545f8053707d103084664f0baa7d9068267ed6eba5310cace76e"
    f = pd.read_csv(tag,float_precision="round_trip",usecols=["t","exit","year"])
    chron = f.query("2018<=year<=2020").reset_index(drop=True)
    with np.load(path) as a:
        full = a["original"]
        assert hashlib.sha256(full.tobytes()).hexdigest()==json.loads((prev/"original/receipt.json").read_text())["tensor"]
        x,y = full[:len(chron)],a["y"][:len(chron)]
        np.testing.assert_array_equal(a["t"][:len(chron)],chron.t)
        labels=pd.read_csv(tag,float_precision="round_trip",nrows=len(chron))
        np.testing.assert_array_equal(labels[["buy","sell"]],y)
    ret = pd.Index(pd.read_csv(prev/"range.csv").feature).get_loc("technical.return_1")
    K = min(len(weeks(g.t)) for _,g in chron.groupby("year"))
    jobs=[]
    for yr in (2019,2020,2021):
        idx,_ = split(f,yr)
        np.testing.assert_array_equal(idx,chron.index[chron.year<yr])
        jobs.append((yr,design(x[idx],np.arange(len(idx)),ret),y[idx],chron.t.to_numpy()[idx],K))
    with ProcessPoolExecutor(max_workers=3) as pool:
        df=pd.DataFrame([r for batch in pool.map(fit_fold,jobs) for r in batch])
    real=df.query("mode=='real'").sort_values(["fold","side"])
    check=pd.read_csv(PREV/"scores.csv").query("period=='fit'").sort_values(["year","side"])
    for key in ("model_bp","median_bp","n"):
        np.testing.assert_allclose(real[key],check[key],atol=1e-8,rtol=0)
    scores=df.groupby(["fold","mode","draw"]).gain.mean().reset_index()
    pooled=scores.groupby(["mode","draw"]).gain.mean().reset_index()
    result=[]
    for label,g in [("all",pooled),*scores.groupby("fold")]:
        for mode in ("rotate","clock"):
            result.append(dict(fold=label,mode=mode,**summarize(g.loc[g["mode"]==mode,"gain"],
                                         g.loc[g["mode"]=="real","gain"].item())))
    df.to_csv(OUT/"fits.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(result).to_csv(OUT/"summary.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arrays",type=Path)
    main(p.parse_args().arrays)
