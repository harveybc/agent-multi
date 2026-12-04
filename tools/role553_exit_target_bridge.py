"""Offline paired comparison only: no oracle is passed to an account policy."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role461_seasonal_account import hit
from tools.role550_execution_years import FULL, H, NS, REF, ROOT, cost_arrays, digest, forecasts, load
from tools.role550_execution_years import OUT as Y550
from tools.role551_exit_slot import OUT as Y551
from tools.role552_exit_clock import OUT as Y552

OUT = ROOT/"553_exit_target_bridge"


def endpoint(side, cur, sl, tp, delta):
    """First stop horizon, zero if TP comes first or neither is reached."""
    move = side*delta
    stop = move <= side*(sl-cur)
    crosses = np.flatnonzero(stop | (move >= side*(tp-cur)))
    return int(H[crosses[0]]) if len(crosses) and stop[crosses[0]] else 0


def first_touch(data, spread, r, i, last, through):
    t, op, hi, lo = data[:4]
    for j in range(i,last+1):
        if t[j]>=data[9][r.entry_index]:
            return "calendar", j
        add = spread[j] if r.side<0 else 0.
        h = hit(r.side,op[j]+add,hi[j]+add,lo[j]+add,r.sl,r.tp,through)
        if h:
            return h[0], j
    return "none", -1


def main(src, market, recipe, folds):
    receipt=json.loads((Y550/"receipt.json").read_text())
    pol=REF/"cost-paid/policy.json"
    for path in [market/"bars.parquet",market/"closures.json",recipe,pol]:
        assert digest(path)==receipt["inputs"][path.name]
    policy=json.loads(pol.read_text())["policy"]
    assert policy["early_margin_atr"]==0
    profile=json.loads(recipe.read_text())["business"]["evaluation_and_policy"]["profile"]
    data=load(src,market,policy)
    t,op,_,_,close=data[:5]
    spread,_=cost_arrays(t,json.loads((market/"closures.json").read_text()),profile)
    with np.load(src/"stl_series.npz") as z:
        k=np.searchsorted(z["avail_ns"],t+NS)
        np.testing.assert_array_equal(z["avail_ns"][k],t+NS)
        seasonal=z["seasonal"][k].astype(float)
    book=pd.read_csv(Y550/"endpoint_books.csv.gz",float_precision="round_trip").query("mask==@FULL")
    pairs=pd.read_csv(Y551/"pairs.csv.gz")
    clock=pd.read_csv(Y552/"positions.csv.gz")
    df=book.rename(columns={"entry_index":"entry"}).merge(
        pairs[["year","entry","hold_exit","hold_reason"]],validate="one_to_one").merge(
        clock[["year","entry","bucket","reports","signal_h"]],validate="one_to_one")
    assert len(df)==len(book)==len(pairs)==len(clock)
    details=[]
    for fold in receipt["folds"]:
        y=fold["year"]
        start,end=[pd.Timestamp(str(v),tz="UTC").value for v in (y,y+1)]
        ts,pred,hashes=forecasts(folds,y)
        assert hashes==fold["hashes"]
        keep=(ts>=max(start,t[0]+NS))&(ts<end)
        ix=np.searchsorted(t+NS,ts[keep])
        np.testing.assert_array_equal(t[ix]+NS,ts[keep])
        assert len(ix)==len(np.unique(ix))==fold["origins"] and np.isfinite(pred[keep]).all()
        tape=dict(zip(ix,pred[keep]))
        for r in df.query("year==@y").assign(entry_index=lambda x:x.entry).itertuples():
            checked=fire=0
            for i in range(r.entry+1,r.exit_index+1):
                p=i-1
                ex=op[i]+(spread[i] if r.side<0 else 0.)
                if (t[i]>=data[9][r.entry] or r.side*(ex-r.sl)<=0 or r.side*(ex-r.tp)>=0
                    or t[i]-t[p]!=NS or p not in tape):
                    continue
                checked+=1
                cur=close[p]+(spread[p] if r.side<0 else 0.)
                pred_h=endpoint(r.side,cur,r.sl,r.tp,tape[p])
                if pred_h:
                    assert i==r.exit_index
                    fire=pred_h
                d=(p+H)[(p+H)<len(t)]
                good=(t[d]+NS<end)&(t[d]-t[p]==(d-p)*NS)&np.isfinite(seasonal[d])
                d=d[np.logical_and.accumulate(good)]
                if not len(d) or not np.isfinite(seasonal[p]):
                    continue
                assert np.all(np.diff(t[p:d[-1]+1])==NS)
                sea=seasonal[d]-seasonal[p]
                archived=data[6][p,:len(d)]
                valid=np.isfinite(archived)
                np.testing.assert_allclose(sea[valid],archived[valid],atol=1e-8,rtol=0)
                price=close[d]+(spread[d] if r.side<0 else 0.)-cur
                reason,j=first_touch(data,spread,r,i,d[-1],profile["limit_through"])
                assert (reason,j)==((r.hold_reason,r.hold_exit) if r.hold_exit<=d[-1] else ("none",-1))
                alive=int((d<=r.hold_exit).sum())
                views=[("available",len(d)),("available_lifetime",alive)]
                if len(d)==len(H):
                    views.extend([("full",len(H)),("lifetime",alive)])
                for view,n in views:
                    assert n>=1
                    details.append(dict(year=y,entry=r.entry,bar=i,side=r.side,view=view,
                        horizons=n,dest=r.hold_reason.split("_")[0],bucket=r.bucket,
                        P=endpoint(r.side,cur,r.sl,r.tp,tape[p][:n]),
                        S=endpoint(r.side,cur,r.sl,r.tp,sea[:n]),
                        C=endpoint(r.side,cur,r.sl,r.tp,price[:n]),
                        I=int(reason.startswith("sl") and j<=d[n-1])))
            assert checked==r.reports and fire==max(0,r.signal_h)
    rows=pd.DataFrame(details)
    rows.to_csv(OUT/"decisions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    keys=["view","year","entry","side","dest","bucket"]
    arms=list("PSCI")
    pos=rows.assign(**{k:rows[k]>0 for k in arms}).groupby(keys)[arms].any().reset_index()
    pos.to_csv(OUT/"positions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pos.groupby(["view","dest","bucket"]).agg(n=("entry","size"),
        **{k:(k,"sum") for k in arms}).to_csv(OUT/"summary.csv")
    group=["view","dest","bucket"]
    changes=[]
    for g,part in pos.groupby(group):
        for left,right in zip(arms,arms[1:]):
            changes.append(dict(zip(group,g),contrast=left+right,
                gained=int((~part[left]&part[right]).sum()),lost=int((part[left]&~part[right]).sum())))
    pd.DataFrame(changes).to_csv(OUT/"transitions.csv",index=False)
    (OUT/"support.json").write_text(json.dumps(dict(positions=len(df),reports=int(df.reports.sum()),
        observable_positions=int((df.reports>0).sum()),paired_reports=rows.view.value_counts().to_dict(),
        paired_positions=pos.view.value_counts().to_dict(),seasonal_sha256=digest(src/"stl_series.npz"),
        label_sha256=digest(src/"dataset_sdelta.npz")),indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("src","market","recipe","folds"):
        parser.add_argument(k,type=Path)
    main(**vars(parser.parse_args()))
