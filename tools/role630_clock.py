"""Reconcile H8 FX gating quotes against M30 on the union of actual input slots."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from app.frozen_recipe_inputs import file_sha
from tools.role628_h8 import ROOT, FIT, MON, HOUR, read, checked


def leg(args):
    key,filename,pin,time,slots=args
    path=Path(filename); checked(path,pin)
    halves=path.with_name(key.upper()+"_M30.parquet")
    baseline=read(ROOT/"docs/work_plan/624_continuation/INPUTS.json")["legs"][key]
    checked(halves,baseline["m30_sha256"])
    obs=pd.read_parquet(path).set_index("timestamp")
    raw=pd.read_parquet(halves).set_index("Time")
    if not obs.index.is_unique or not raw.index.is_unique: raise ValueError("ambiguous quotes")
    ids,inv=np.unique(slots,return_inverse=True)
    ix=pd.to_datetime(ids-HOUR,unit="ns",utc=True)
    a=raw.reindex(ix); b=raw.reindex(ix+pd.Timedelta(minutes=30))
    x=np.column_stack([a.Open,np.maximum(a.High,b.High.to_numpy()),np.minimum(a.Low,b.Low.to_numpy()),b.Close])
    y=obs.reindex(ix)[["open","high","low","close"]].to_numpy()
    good=np.isclose(x,y,atol=1e-12,rtol=0).all(1)
    finite=np.isfinite(x).all(1)
    views={}
    for name,mask in (("prefix",time<FIT),("common",(time>=FIT)&(time<MON)),("monitor",time>=MON)):
        positions=inv.reshape(slots.shape)[mask]
        unique=np.unique(positions)
        views[name]=dict(distinct_slot_bars=len(unique),windows=len(positions),
                         missing_m30=int((~finite[unique]).sum()),finite_disagreements=int((finite[unique]&~good[unique]).sum()),
                         affected_windows=int((~good[positions].all(1)).sum()),
                         exceptional_bar_starts=[str(t) for t in ix[unique[~good[unique]]]])
    return key,views


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args()
    specfile=Path.home()/".local/share/agent-multi/g3-producers354-20261114-r6/SPEC.json"
    checked(specfile,read(ROOT/"docs/work_plan/619_pit_inputs/RESULT.json")["source_hashes"]["spec"])
    spec=read(specfile);bank=a.root/"data/H8.npz"
    checked(bank,read(ROOT/"docs/work_plan/629_pre2016_risk/LABELS.json")["h8_sha256"])
    with np.load(bank) as z:
        time,slots=z["time"],z["slots"]
    jobs=[]
    for k in ("audusd","gbpusd","usdchf","usdjpy"):
        path=spec["external"]["paths"]["fx"][k]
        jobs.append((k,path,spec["pins"][path],time,slots))
    with ProcessPoolExecutor(4) as pool: results=dict(pool.map(leg,jobs))
    (a.root/"CLOCK.json").write_text(json.dumps(dict(scope="13_SLOT_EVENT_CLOCK_NOT_RECEIPT_OR_257_BAR_WARMUP",
        legs=results,receipt_time_certified=False),indent=2)+"\n")
