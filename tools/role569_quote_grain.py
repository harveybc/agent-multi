"""TRAIN-only FXCM M1/H1 reconciliation and execution-grain audit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role506_price_edge import cash

ROOT=Path(__file__).resolve().parents[1]/"docs/work_plan"
FIELDS=[s+c for s in ("Bid","Ask") for c in ("Open","High","Low","Close")]
PRICE=["b0","a0","b1","a1"]


def tape(year,minute):
    m=(pd.read_csv(ROOT/"511_paired/quote_manifest.csv").query("asset=='USDJPY' and year==@year and status==200")
       if minute else pd.read_csv(ROOT/"508_corrected_clock/references.csv").query("asset=='usdjpy' and year==@year"))
    pieces=[]
    for r in m.itertuples():
        path=(Path(f"/var/tmp/role511-quotes/USDJPY-{year}-{r.week}.csv.gz") if minute else
              Path(f"/var/tmp/role508-h1/usdjpy-{year}-{r.week}.csv.gz"))
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r.sha256
        piece=pd.read_csv(path,usecols=["DateTime",*FIELDS])
        if not piece.empty:
            pieces.append(piece)
    q=pd.concat(pieces)
    q.index=pd.to_datetime(q.pop("DateTime"),format="%m/%d/%Y %H:%M:%S.%f",utc=True)
    q=q.loc[q.index.year==year].sort_index()
    assert q.index.is_unique and (q.index.second==0).all()
    return q[FIELDS]


def valid(q):
    good=np.isfinite(q).all(axis=1)&q.gt(0).all(axis=1)
    for side in ("Bid","Ask"):
        o,h,l,c=(q[side+k] for k in ("Open","High","Low","Close"))
        good &= (h>=np.maximum(o,c))&(l<=np.minimum(o,c))
    for k in ("Open","Close","High","Low"):
        good &= q["Bid"+k]<=q["Ask"+k]
    return good


def parity(year):
    minutes,hours=tape(year,True),tape(year,False)
    vm,vh=valid(minutes),valid(hours)
    m=minutes[vm].groupby(minutes[vm].index.floor("h"))
    agg=m.agg({k:fn for k,fn in zip(FIELDS,["first","max","min","last"]*2)})
    complete=agg[m.size()==60]
    matched=complete.index.intersection(hours[vh].index)
    diff=(complete.loc[matched]-hours.loc[matched]).abs()
    return dict(year=year,m1=len(minutes),invalid_m1=int((~vm).sum()),h1=len(hours),
        invalid_h1=int((~vh).sum()),incomplete=len(agg)-len(complete),h1_without_valid_minutes=len(hours.index.difference(agg.index)),
        complete_without_valid_h1=len(complete)-len(matched),compared=len(diff),
        unequal=int((diff.max(axis=1)>1e-10).sum()),max_price_diff=diff.max().max())


def labels(q):
    _,b,s,_=cash("USDJPY",*(q[k].to_numpy() for k in PRICE))
    return np.column_stack((b-.8,s-.8))


def actual(year):
    path=ROOT/"539_target_pair/labelled.csv.gz"
    assert hashlib.sha256(path.read_bytes()).hexdigest()=="fec10b24e1cd545f8053707d103084664f0baa7d9068267ed6eba5310cace76e"
    return pd.read_csv(path,float_precision="round_trip").query("year==@year").copy()


def execution(year):
    real=actual(year)
    h=tape(year,False)
    h=h[valid(h)]
    proxy=pd.DataFrame(index=real.index)
    for suf,stamp in [("0",real.t),("1",real.exit)]:
        match=h.reindex(pd.to_datetime(stamp,unit="s",utc=True).dt.floor("h"))
        for col,s in [("BidOpen","b"),("AskOpen","a")]:
            proxy[s+suf]=match[col].to_numpy()
    keep=proxy.notna().all(axis=1)
    rb=real.loc[keep]
    approx=proxy.loc[keep]
    true=labels(rb)
    np.testing.assert_allclose(true,rb[["buy","sell"]],atol=1e-10,rtol=0)
    pred=labels(approx)
    diff=abs(pred-true)
    return dict(year=year,n=len(real),matched=len(rb),missing=len(real)-len(rb),
        both_exact=int((diff<=1e-8).all(axis=1).sum()),buy_mae_bp=diff[:,0].mean(),
        sell_mae_bp=diff[:,1].mean(),buy_flips=int(((pred[:,0]>0)!=(true[:,0]>0)).sum()),
        sell_flips=int(((pred[:,1]>0)!=(true[:,1]>0)).sum())),rb,approx


def worker(args):
    mode,y=args
    if mode=="parity":
        return parity(y),None
    stats,rb,approx=execution(y)
    if mode=="fixture":
        delta=rb[PRICE]-approx[PRICE]
        rebuilt=labels(approx[PRICE]+delta)
        np.testing.assert_allclose(rebuilt,rb[["buy","sell"]],atol=1e-8,rtol=0)
        return stats,pd.concat([rb[["t","exit","year"]],delta.add_prefix("delta_")],axis=1)
    return stats,None


def main(mode,dest):
    with ProcessPoolExecutor(max_workers=4) as pool:
        items=list(pool.map(worker,[(mode,y) for y in range(2018,2022)]))
    stats=pd.DataFrame([s for s,_ in items])
    stats.to_csv(dest/"annual.csv",index=False)
    if mode=="parity":
        assert stats.compared.min()>0
        verdict="all_compared_equal" if stats.unequal.sum()==0 else "hour_discrepancies"
    else:
        assert stats.n.sum()==5600 and (stats.matched+stats.missing==stats.n).all()
        verdict="exact_substitute" if stats.both_exact.sum()==5600 else "minute_required"
        if mode=="fixture":
            table=pd.concat([d for _,d in items])
            assert table.t.is_unique and len(table)==stats.matched.sum()
            table.to_csv(dest/"execution_residuals.csv.gz",index=False,compression={"method":"gzip","mtime":0})
            verdict="fixture_verified"
    (dest/"result.json").write_text(json.dumps(dict(decision=verdict,mode=mode),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("parity","execution","fixture"))
    p.add_argument("dest",type=Path)
    main(**vars(p.parse_args()))
