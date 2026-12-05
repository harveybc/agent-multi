"""Expanding chronological probe of H6 margin transfer within the 548 TRAIN set."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role544_deterministic_lad import lad

ROOT = Path(__file__).resolve().parents[1]/"docs/work_plan"
OUT = ROOT/"565_train_margin_transfer"


def split(f, year):
    cut = pd.Timestamp(str(year),tz="UTC").value//10**9
    fit = np.flatnonzero((f.year<year)&(f.exit<cut))
    ev = np.flatnonzero(f.year==year)
    assert f.exit.iloc[fit].max()<cut<=f.t.iloc[ev].min()
    return fit, ev


def design(x, fit, ret, k=16):
    flat = x.reshape(len(x),-1).astype(float)
    flat -= flat[fit].mean(axis=0)
    _,s,vt = np.linalg.svd(flat[fit],full_matrices=False)
    assert s[k-1]>0
    pcs = flat @ vt[:k].T / (s[:k]/np.sqrt(len(fit)))
    r = x[:,-1,ret].astype(float)
    r = (r-r[fit].mean())/r[fit].std()
    return np.column_stack((np.ones(len(x)),pcs,r))


def interval(d):
    sums = np.zeros((5000,2))
    rng = np.random.default_rng(565)
    for _,g in d.groupby("year"):
        a=g.groupby("week").delta.agg(["sum","size"]).to_numpy()
        sums+=a[rng.integers(len(a),size=(len(sums),len(a)))].sum(axis=1)
    return np.quantile(sums[:,0]/sums[:,1],[.025,.975])


def main(path):
    prev = ROOT/"548_relative_refit"
    tag = ROOT/"539_target_pair/labelled.csv.gz"
    assert hashlib.sha256(tag.read_bytes()).hexdigest()=="fec10b24e1cd545f8053707d103084664f0baa7d9068267ed6eba5310cace76e"
    f = pd.read_csv(tag,float_precision="round_trip").query("2018<=year<=2021").reset_index(drop=True)
    assert len(f)==5600 and f.t.is_monotonic_increasing and f.t.is_unique and (f.exit>f.t).all()
    ret = pd.Index(pd.read_csv(prev/"range.csv").feature).get_loc("technical.return_1")
    with np.load(path) as a:
        full = a["original"]
        assert hashlib.sha256(full.tobytes()).hexdigest()==json.loads((prev/"original/receipt.json").read_text())["tensor"]
        x=full[:len(f)]
        np.testing.assert_array_equal(a["t"][:len(f)],f.t)
        y=f[["buy","sell"]].to_numpy()
        np.testing.assert_array_equal(a["y"][:len(f)],y)
    scores,rows,certs=[],[],[]
    for yr in (2019,2020,2021):
        fit,ev=split(f,yr)
        # No outcome or feature from later years in this fold's projection.
        d=design(x[:ev[-1]+1],fit,ret)
        planted=10*d[:,[-1]]*np.array([[1.,-1.]])
        rec=f.loc[ev,["t","year","buy","sell"]].copy()
        for n,side in enumerate(("buy","sell")):
            wp,_,_=lad(d[fit],planted[fit,n])
            plant_err=np.abs(d[ev]@wp-planted[ev,n]).mean()
            assert plant_err<1e-5
            sd=y[fit,n].std()
            med=np.median(y[fit,n])
            w,_,cert=lad(d[fit],(y[fit,n]-med)/sd)
            pred=med+sd*(d@w)
            certs.append(dict(year=yr,side=side,**cert))
            for name,ix in [("fit",fit),("forward",ev)]:
                model=np.abs(pred[ix]-y[ix,n]).mean()
                ref=np.abs(med-y[ix,n]).mean()
                scores.append(dict(year=yr,side=side,period=name,n=len(ix),model_bp=model,
                    median_bp=ref,delta_normalized=(model-ref)/sd,sd=sd,plant_forward_bp=plant_err))
            rec[side+"_pred"]=pred[ev]
            rec[side+"_median"]=med
            rec[side+"_delta"]=(abs(pred[ev]-y[ev,n])-abs(med-y[ev,n]))/sd
        rows.append(rec)
    ledger=pd.concat(rows)
    ledger["week"]=pd.to_datetime(ledger.t,unit="s",utc=True).dt.strftime("%G-W%V")
    ledger["delta"]=ledger[["buy_delta","sell_delta"]].mean(axis=1)
    lo,hi=interval(ledger)
    res=dict(n=len(ledger),delta=ledger.delta.mean(),lo=lo,hi=hi,
             passes=bool(hi<0 and (ledger.groupby("year").delta.mean()<0).all()),solver_checks=certs)
    pd.DataFrame(scores).to_csv(OUT/"scores.csv",index=False)
    ledger.to_csv(OUT/"forward.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (OUT/"result.json").write_text(json.dumps(res,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arrays",type=Path)
    main(p.parse_args().arrays)
