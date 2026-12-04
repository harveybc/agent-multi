"""Construct the paired tensors in the exact producer environment from 547."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role547_price_clock_scale import BASE, H, ROOT, align, indicators, module, session, sha

OUT = ROOT/"548_relative_refit"


def relative_frame(frame, close, fd):
    den = close.astype(float).shift(1)
    assert (den.dropna()>0).all()
    offset = {f"technical.{kind}_{p}":1. for p in (10,20,50,100,200) for kind in ("sma","ema")}
    offset.update({f"technical.bb_{k}":1. for k in ("upper","middle","lower")})
    offset["emd.emd_residue"] = 1.
    offset.update({f"fracdiff.fracdiff_d_{d}":float(fd(d).sum()) for d in (.4,.6,.8)})
    return pd.DataFrame({k:frame[k].astype(float)/den-v for k,v in offset.items()}),offset


def build(lake,builder,dest):
    evidence = json.loads((ROOT/"547_price_clock_scale/result.json").read_text())
    src = lake/"market_data/forex/g10/usdjpy/1h.parquet"
    rec = BASE/"experiments/512-usdjpy/recipe.json"
    array = BASE/"datasets/option3-clock-v2-508/usdjpy.npz"
    for p,key in [(src,"raw_sha"),(rec,"recipe_sha"),(array,"npz_sha")]:
        assert sha(p)==evidence[key]
    def producer(p):
        assert sha(p)==evidence["producer_hashes"][p.name]
        return module(p)
    b = producer(builder)
    w22,w23 = [producer(lake/"_scripts/workers"/file) for file in
               ("stage22_trading_features_worker.py","stage23_signal_decomposition_worker.py")]
    w23.sampled_positions = lambda n,window,step:range(window,n+1,step)
    names = json.loads(rec.read_text())["list"]["columns"]
    raw = pd.read_parquet(src,filters=[("datetime","<",pd.Timestamp("2023",tz="UTC"))]).rename(columns={"datetime":"timestamp"})
    physical = align(raw.timestamp)+H
    use = session(physical)&(physical.year>=2016)&(physical.year<=2022)
    tag = ROOT/"539_target_pair/labelled.csv.gz"
    assert sha(tag)=="fec10b24e1cd545f8053707d103084664f0baa7d9068267ed6eba5310cace76e"
    f = pd.read_csv(tag,float_precision="round_trip")
    t,y = f.t.to_numpy(),f[["buy","sell"]].to_numpy()
    ix = f.ix.to_numpy()
    slots = ix[:,None]+np.arange(-24,1,2)
    np.testing.assert_array_equal(physical[use].as_unit("ns").asi8[slots],t[:,None]*10**9+np.arange(-24,1,2)*H.value)
    feat = indicators(raw,w22,w23,names)
    rel,offset = relative_frame(feat,raw.close,w23.fracdiff_weights)
    ids = [names.index(k) for k in offset]
    x = b.expanding_z(feat[use].to_numpy(dtype=float),2000)[slots]
    with np.load(array) as d:
        np.testing.assert_array_equal(x,d["windows"][ix][:,:,[d["names"].tolist().index(k) for k in names]])
    xr = x.copy()
    xr[:,:,ids] = b.expanding_z(rel[use].to_numpy(),2000)[slots]
    cut = np.flatnonzero(physical.year==2021)[-1]+1
    pre = raw.iloc[:cut]
    relpre,_ = relative_frame(indicators(pre,w22,w23,names),pre.close,w23.fracdiff_weights)
    np.testing.assert_array_equal(b.expanding_z(relpre[use[:cut]].to_numpy(),2000)[slots[f.year==2021]],xr[f.year==2021][:,:,ids])
    assert np.isfinite(xr).all()
    changed = (x!=xr).any(axis=(0,1))
    np.testing.assert_array_equal(np.flatnonzero(changed),sorted(ids))
    assert len(f)==7004 and (f.year<2022).sum()==5600 and f.exit[:5600].max()<t[5600]
    bounds = []
    def outside(a):
        return ((a[5600:]<a[:5600].min(0))|(a[5600:]>a[:5600].max(0))).any(1)
    for j,k in enumerate(names):
        bounds.append(dict(feature=k,changed=bool(changed[j]),offset=offset.get(k),
                           original=int(outside(x[:,:,j]).sum()),relative=int(outside(xr[:,:,j]).sum())))
    pd.DataFrame(bounds).to_csv(OUT/"range.csv",index=False)
    np.savez(dest,original=x,relative=xr,t=t,y=y)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("lake","builder","dest"):
        p.add_argument("--"+k,type=Path,required=True)
    build(**vars(p.parse_args()))
