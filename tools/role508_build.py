"""Isolated Option 3 corrected development arrays. Does not fit models or read holdout targets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.causal_stl_inputs import endpoint_series
from tools.role507_prefix import HASH, module, sha
from tools.role508_clock import ASSETS, H, align, session

STL=dict(period=48,seasonal=13,robust=False,history=384)
CUTS=pd.DatetimeIndex(["2022-07-01","2023-01-01","2023-07-01","2024-01-01"],tz="UTC")
FAMILIES=("technical","statistical","wavelet","emd","fracdiff","hilbert","multitaper")


def season_chunk(item):
    values,skip=item
    return endpoint_series(values,STL)[skip:]


def seasonal(values,workers):
    chunks=np.array_split(np.arange(len(values)),min(workers*4,len(values)))
    args=[]
    for ids in chunks:
        i,j=ids[0],ids[-1]+1
        a=max(0,i-STL["history"]+1)
        args.append((values[a:j],i-a))
    with ProcessPoolExecutor(workers) as ex:
        return np.concatenate(list(ex.map(season_chunk,args)))


def verified(rows,asset,expected,period_key):
    f=rows.loc[rows.asset==asset]
    if set(f[period_key])!=set(expected) or not f.passed.eq(True).all() or f[period_key].duplicated().any():
        raise ValueError("incomplete clock evidence: "+asset)
    return f


def targets(seas,ts):
    y=np.full(len(ts),np.nan,np.float32)
    ok=(ts[6:]-ts[:-6]==6*H)&(CUTS.searchsorted(ts[6:],side="right")==CUTS.searchsorted(ts[:-6],side="right"))
    ids=np.flatnonzero(ok)
    y[ids]=seas[ids+6]-seas[ids]
    return y


def features(raw,a):
    wk=a.lake/"_scripts/workers"
    for filename,digest in {
        "stage22_trading_features_worker.py":"7495a0d974a7eb086eef0c11927b1c536946746ee3544ad82f6c256d1c6ee050",
        "stage23_signal_decomposition_worker.py":"545e34726c028d12a974717b7596e7b514630df47265abaed849aef9441e4178",
    }.items():
        if sha(wk/filename)!=digest:raise ValueError("feature producer changed: "+filename)
    w22=module(wk/"stage22_trading_features_worker.py")
    w23=module(wk/"stage23_signal_decomposition_worker.py")
    # Private imported module: neither the live worker nor the lake is changed.
    # end is exclusive on a price slice, but an end equal to len(raw) is valid.
    w23.sampled_positions=lambda n,window,step:range(window,n+1,step)
    return (w22.compute_technical(raw),w22.compute_statistical(raw),w23.compute_wavelet(raw)[0],
            w23.compute_emd_proxy(raw)[0],w23.compute_fracdiff(raw)[0],
            w23.compute_hilbert_features(raw,"1h")[0],w23.compute_multitaper(raw,"1h")[0])


def build(a,k,builder):
    src=a.lake/f"market_data/forex/g10/{k}/1h.parquet"
    months=verified(pd.read_csv(a.evidence/"months.csv"),k,
                    pd.date_range("2016","2024",inclusive="left",freq="MS").strftime("%Y-%m-%d"),"period")
    verified(pd.read_csv(a.evidence/"eras.csv"),k,range(2016,2024),"year")
    if set(months.source_sha256)!={sha(src)}:raise ValueError("input hash changed")
    weeks=pd.read_csv(a.evidence/"weeks.csv")
    weeks=weeks[weeks.asset==k]
    if not weeks.passed.eq(True).all() or weeks.period.duplicated().any():raise ValueError("failed week")
    raw=pd.read_parquet(src,filters=[("datetime","<",pd.Timestamp("2024",tz="UTC"))]).rename(columns={"datetime":"timestamp"})
    stamps=pd.DatetimeIndex(raw.timestamp)
    if not stamps.is_monotonic_increasing or not stamps.is_unique or not np.isfinite(raw[["high","low","open","close"]]).all().all():
        raise ValueError("OHLC order or missing prices")
    t=align(stamps)+H
    use=session(t)&(t.year>=2016)&(t.year<=2023)
    sunday=(t.normalize()+pd.to_timedelta((6-t.dayofweek)%7,unit="d")).strftime("%Y-%m-%d")
    excluded=use&~sunday.isin(weeks.period)
    if set(sunday[excluded])-{"2023-07-09"}:raise ValueError("additional unverified weeks; audit required")
    use &= ~excluded
    ts=t[use]
    if not ts.is_unique or not ts.is_monotonic_increasing:raise ValueError("corrected timestamp collision")
    cols=[];families=[];parts=[]
    for name,f in zip(FAMILIES,features(raw,a),strict=True):
        np.testing.assert_array_equal(raw.timestamp,f.timestamp)
        x=f.drop(columns="timestamp")
        cols.extend(name+"."+key for key in x)
        families.extend([name]*len(x.columns))
        parts.append(x.to_numpy(dtype=np.float64)[use])
    z=builder.expanding_z(np.column_stack(parts),2000)
    slots=np.arange(len(ts))[:,None]+np.arange(-24,1,2)
    ids=slots.clip(min=0)
    windows=z[ids]
    ns=ts.as_unit("ns").asi8
    input_ok=(slots[:,0]>=0)&(np.diff(ns[ids],axis=1)==2*H.value).all(axis=1)&np.isfinite(windows).all((1,2))&(windows!=0).any((1,2))
    y=targets(seasonal(raw.close.to_numpy()[use],a.workers),ts)
    valid=input_ok&np.isfinite(y)
    original=a.original/(k+".npz")
    if sha(original)!=HASH[k]:raise ValueError("original bundle changed: "+k)
    with np.load(original) as old:
        np.testing.assert_array_equal(cols,old["names"])
        old_t=pd.to_datetime(old["ts"],utc=True)
        old_mask=old["valid"]&(old_t.year<2024)
        comparable=align(old_t[old_mask]-H)+H
    dest=a.out/(k+".npz")
    if dest.exists():raise FileExistsError(dest)
    tmp=dest.with_suffix(".partial.npz")
    np.savez(tmp,ts=ns,source_bar_open_nominal_ns=stamps[use].as_unit("ns").asi8,windows=windows,
             y=y,input_ok=input_ok,valid=valid,names=np.array(cols),families=np.array(families))
    tmp.replace(dest)
    return dict(asset=k,rows=len(ts),cols=len(cols),valid=int(valid.sum()),forecast_origins=int(input_ok.sum()),
                monitor=int((valid&(ts>=CUTS[2])).sum()),removed_vs_v1=len(comparable.difference(ts[valid])),
                added_vs_v1=len(ts[valid].difference(comparable)),common=len(ts[valid].intersection(comparable)),
                unverified_rows=int(excluded.sum()),unverified_weeks=sorted(set(sunday[excluded])),
                file_sha256=sha(dest),legacy_sha256=sha(original))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("lake","builder","original","evidence","out"):p.add_argument(key,type=Path)
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    if not 1<=a.workers<=32:raise ValueError("workers")
    if sha(a.builder)!="f7cf0cf2745ec21aef310ce16b1cf7f96da8694ae17c9bdeb86ba2bf89f56932":raise ValueError("builder drift")
    builder=module(a.builder)
    a.out.mkdir(exist_ok=True,parents=True)
    if any(a.out.iterdir()):raise FileExistsError("new output directory required")
    results=[]
    for k in ASSETS:
        result=build(a,k,builder)
        print(k,result["valid"],flush=True);results.append(result)
    (a.out/"bundle.json").write_text(json.dumps(dict(schema="option3.h6.corrected_clock.v2",assets=results),indent=2)+"\n")
