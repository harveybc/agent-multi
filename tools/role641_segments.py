"""Post-selection analysis only. Price pivots must never enter the feature packets."""
import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

from role641_components import load_data, save_json


def partition(bars, zig, params):
    hours=bars.index.as_unit("ns").asi8//3600000000000
    ids=np.full(len(bars),-1)
    records=[]
    boundaries=np.flatnonzero((np.diff(hours)!=1)|(np.diff(bars.index.year)!=0))+1
    for rows in np.split(np.arange(len(bars)),boundaries):
        if len(rows)<params.depth+2:
            continue
        p=zig.hindsight_pivots(bars.BidHigh.to_numpy()[rows],bars.BidLow.to_numpy()[rows],params)
        for (start,side,price),(end,side2,price2) in zip(p,p[1:]):
            if end<=start or side==side2:
                raise ValueError("ambiguous segment")
            # Half-open bins: a pivot belongs to the new segment, never double-count a tick.
            ix=rows[start:end]
            ids[ix]=len(records)
            records.append(dict(start=bars.index[ix[0]],end=bars.index[rows[end]],duration=len(ix),
                        price_change=float(price2-price),direction=int(side2)))
    return ids,pd.DataFrame(records)


def report(root):
    from app.zigzag_opportunities import engine
    if not (root/"COMPLETE.json").is_file():
        raise ValueError("requires sealed feature packets")
    df,_=load_data(root)
    barsfile=Path("/var/tmp/sac70-warm-v3-20261108/data/bars.parquet")
    repo=Path("/var/tmp/hs-expert-guided-rl-20261019")
    bh=hashlib.sha256(barsfile.read_bytes()).hexdigest()
    if bh!="c80847bb149c7af1ad50e42301b5cd70608e6c37702ce8cc6a7b9eb70f36d2ca":
        raise ValueError("OHLC version")
    bars=pd.read_parquet(barsfile,columns=["timestamp","available_at","BidHigh","BidLow"],
          filters=[("available_at",">=",df.index[0]),("available_at","<=",df.index[-1])]).set_index("available_at")
    if not (bars.index==bars.timestamp+pd.Timedelta(hours=1)).all() or not bars.index.equals(df.index):
        raise ValueError("bar close/feature clock mismatch")
    code=subprocess.check_output(["git","-C",str(repo),"cat-file","blob","1aaea5cb2262130cf4ce8ff7c87a745ccbe82290"])
    zh=hashlib.sha256(code).hexdigest()
    if zh!="c06592f6478f3887213e985a80de5823dd953d3887ce25bec0272197860affda":
        raise ValueError("pivot code version")
    engine(repo)
    zz=types.ModuleType("app.short_horizon.zig641")
    zz.__package__="app.short_horizon"
    sys.modules[zz.__name__]=zz
    exec(compile(code,"pinned_zigzag","exec"),zz.__dict__)
    settings=((3,3,5,1),(6,4,5,2),(12,7,25,6),(24,12,25,11))
    paths=[]
    for horizon,depth,deviation,backstep in settings:
        ids,spans=partition(bars,zz,zz.Params(depth=depth,deviation_pips=deviation,backstep=backstep))
        spans.to_parquet(root/f"pivot_intervals_{horizon}.parquet")
        matched=ids>=0
        frames=[]
        for i,name in enumerate(df.columns):
            with np.load(root/f"f{i:02}.npz") as p:
                valid=np.isfinite(p["forecast"]) & np.isfinite(p["observed"])
                err=pd.DataFrame(dict(delta=(p["observed"]-p["forecast"])[matched],
                           residual=p["residual"][matched],sigma=p["sigma"][matched],
                           signal=(p["trend"]+p["season"])[matched],
                           observed=p["observed"][matched],strict=p["strict"][matched].astype(int),
                           valid=valid[matched].astype(int)))
            grouped=err.groupby(ids[matched],sort=True)
            s=grouped.agg(n=("observed","size"),available=("observed","count"),strict=("strict","sum"),
                    scored=("valid","sum"),innovation_sd=("delta","std"),residual_sd=("residual","std"),
                    signal_sd=("signal","std"),mean_prior_sigma=("sigma","mean"))
            # Missing for identity, zero dispersion or a singleton: not an infinite measured SNR.
            s["component_ratio_db"]=20*np.log10(s.signal_sd.where(s.signal_sd>0)/s.residual_sd.where(s.residual_sd>0))
            s["feature"]=name
            frames.append(s.rename_axis("segment").reset_index())
        outfile=root/f"segment_diagnostics_{horizon}.parquet"
        pd.concat(frames,ignore_index=True).to_parquet(outfile,index=False)
        paths.extend([outfile,root/f"pivot_intervals_{horizon}.parquet"])
    save_json(root/"SEGMENTS.json",dict(scope="retrospective descriptive component power, not identified predictive SNR",
              price=bh,implementation=zh,settings=settings,
              files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}))


if __name__=="__main__":
    report(Path(sys.argv[1]))
