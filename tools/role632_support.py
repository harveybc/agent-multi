"""Non-governing complete-half audit. Do not replace, impute or refit inputs."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from app.frozen_recipe_inputs import FrozenRecipeInputs
from app.rl_subset import refit_train_scaler
from tools.role628_h8 import ROOT,STATE,HISTORY,HOUR,MON,FIT,BUNDLE,checked,read,digest

LEGS=("audusd","gbpusd","usdchf","usdjpy")


def exposures(grid,slots,bad,width=257):
    loc=grid.searchsorted(slots)
    if np.any(loc>=len(grid)) or not np.array_equal(grid[loc],slots) or np.any(loc<width-1):
        raise ValueError("unknown slot or truncated warmup")
    prefix=np.r_[0,np.cumsum(bad,dtype=np.int64)]
    return bad[loc].any(1),(prefix[loc+1]!=prefix[loc+1-width]).any(1)


def run(dest,base):
    receipt=read(ROOT/"docs/work_plan/619_pit_inputs/RESULT.json")
    pins=receipt["source_hashes"]
    archive=read(ROOT/"docs/work_plan/631_paired_books/CLOCK.json")["rows"]
    selected=STATE/"619-point-in-time-replica/SELECTED61.parquet"
    checked(selected,receipt["panel_sha256"])
    frame=pd.read_parquet(selected)
    warm=HISTORY/"WARMUP_OHLC.parquet";checked(warm,pins[warm.name])
    grids=[pd.read_parquet(warm).index.append(frame.loc["2016":"2019"].index),frame.loc["2020":"2024"].index]
    specfile=Path.home()/".local/share/agent-multi/g3-producers354-20261114-r6/SPEC.json"
    checked(specfile,pins["spec"]);spec=read(specfile)
    bank=base/"data/H8.npz"
    checked(bank,read(ROOT/"docs/work_plan/629_pre2016_risk/LABELS.json")["h8_sha256"])
    with np.load(bank) as z: t,slots=z["time"],z["slots"]
    def scan(k):
        path=Path(spec["external"]["paths"]["fx"][k]);checked(path,spec["pins"][str(path)])
        half=path.with_name(k.upper()+"_M30.parquet")
        checked(half,read(ROOT/"docs/work_plan/624_continuation/INPUTS.json")["legs"][k]["m30_sha256"])
        hourly=pd.read_parquet(path).set_index("timestamp")
        m=pd.read_parquet(half).set_index("Time")
        if not hourly.index.is_unique or not m.index.is_unique: raise ValueError("duplicate source")
        direct=[];affected=[];extra=[]; prior=np.zeros(len(t),bool)
        known=pd.DatetimeIndex([pd.Timestamp(r["utc"]) for r in archive if r["asset"]==k])
        for idx,pick in zip(grids,(t<FIT,t>=FIT)):
            grid=idx.as_unit("ns").asi8+HOUR
            h=hourly.reindex(idx)[["open","high","low","close"]].to_numpy()
            def sub(clock): return m.reindex(clock)[["Open","High","Low","Close"]].to_numpy()
            a,b=sub(idx),sub(idx+pd.Timedelta(minutes=30))
            paired=np.column_stack([a[:,0],np.maximum(a[:,1],b[:,1]),np.minimum(a[:,2],b[:,2]),b[:,3]])
            bad=~np.isclose(h,paired,atol=1e-12,rtol=0).all(axis=1)
            _,missing=exposures(grid,slots[pick],~(np.isfinite(h[:,3])&(h[:,3]>0)))
            if missing.any(): raise ValueError("old eligibility not reproduced")
            d,aff=exposures(grid,slots[pick],bad)
            direct.extend(d);affected.extend(aff)
            kd,ka=exposures(grid,slots[pick],idx.isin(known))
            if not np.array_equal(d,kd): raise ValueError("direct support changed since 631")
            prior[pick]=ka
            pos=np.searchsorted(grid,np.unique(slots[pick]))
            edges=np.zeros(len(grid)+1,int)
            np.add.at(edges,pos-256,1);np.add.at(edges,pos+1,-1)
            for i in np.flatnonzero((edges.cumsum()[:-1]>0)&bad&~idx.isin(known)):
                extra.append(dict(utc=str(idx[i]),halves=[bool(np.isfinite(x[i]).all()) for x in (a,b)]))
        return k,(np.array(direct),np.array(affected),prior,extra)
    with ThreadPoolExecutor(4) as pool: scans=dict(pool.map(scan,LEGS))
    d,a,prior=[np.logical_or.reduce([s[i] for s in scans.values()]) for i in range(3)]
    checked(BUNDLE/"RECIPE.json",pins["recipe"])
    rec=refit_train_scaler(read(BUNDLE/"RECIPE.json"),frame.loc["2020":"2024"].rename_axis("timestamp").reset_index())
    x=FrozenRecipeInputs.from_frame(rec,frame.rename_axis("timestamp").reset_index())
    ix=x.row_ts_ns.searchsorted(t)
    np.testing.assert_array_equal(x.row_ts_ns[ix],t)
    np.testing.assert_array_equal(x.slot_ts_ns[ix],slots)
    with np.load(bank) as z: np.testing.assert_array_equal(x.windows[ix],z["windows"])
    stats={}
    for name,m in (("prefix",t<FIT),("common",(t>=FIT)&(t<MON)),("monitor",t>=MON)):
        stats[name]=dict(total=int(m.sum()),direct=int(d[m].sum()),warmup_only=int((a&~d&m).sum()),
                         strict_kept=int((~a&m).sum()),all_affected=int((a&m).sum()),from_631=int((prior&m).sum()),
                         extra_only=int((a&~prior&m).sum()),retained_tensor_sha256=digest(x.windows[ix[m&~a]]),
                         retained_clock_sha256=digest(t[m&~a]))
    np.savez_compressed(dest/"mask.npz",time=t,direct=d,affected=a)
    (dest/"SUPPORT.json").write_text(json.dumps(dict(stats=stats,new_upstream_hours={k:v[3] for k,v in scans.items()},
                full_tensor_exact=True,original_h8_sha256=read(ROOT/"docs/work_plan/629_pre2016_risk/LABELS.json")["h8_sha256"],
                rule="both finite M30 and OHLC parity in every one of the 257 bars for all 13 slots and all 4 crosses"),
                indent=2)+"\n")


if __name__=="__main__": run(*map(Path,sys.argv[1:]))
