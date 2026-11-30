"""Post-fit paired descriptive intervals. H2 2023 is the monitor, not new evidence."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role509_refit import sha


def by_week(index,values):
    g=pd.DataFrame(dict(week=index.strftime("%G-%V"),value=values)).groupby("week").value.agg(["sum","count"])
    sums=g.to_numpy()
    samples=np.random.default_rng(509).choice(len(g),(5000,len(g)))
    s=sums[samples].sum(axis=1)
    return dict(weeks=len(g),positive_weeks=int((g["sum"]>0).sum()),mean=float(np.mean(values)),
                lo=float(np.quantile(s[:,0]/s[:,1],.025)),hi=float(np.quantile(s[:,0]/s[:,1],.975)))


def check(k,root,bundle):
    result=json.loads((root/k/"result.json").read_text())
    p=bundle/(k+".npz")
    if sha(p)!=result["npz"]:raise ValueError("wrong NPZ")
    with np.load(p) as z:
        ts=pd.to_datetime(z["ts"],utc=True)
        use=z["valid"]&(ts>=pd.Timestamp("2023-07-01",tz="UTC"))
        idx=ts[use];y=z["y"][use].astype(float)
    df=pd.read_csv(root/k/"forecasts.csv")
    pred=df.set_index(pd.to_datetime(df.t,unit="s",utc=True)).pred.loc[idx].to_numpy()
    err=np.abs(y-pred)
    np.testing.assert_allclose(err.mean(),result["mae"],rtol=1e-7)
    gap=by_week(idx,np.abs(y)-err)
    hist=pd.read_json(root/k/"refit/epochs.jsonl",lines=True)
    return dict(**{j:result[j] for j in ("asset","selected","epoch","best_epoch","naive","mae","skill")},
                last_epoch_val=hist.val_mae.iloc[-1],**gap)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","bundle","out"):p.add_argument(name,type=Path)
    a=p.parse_args()
    rows=[check(k,a.root,a.bundle) for k in ("usdchf","usdjpy","nzdusd")]
    pd.DataFrame(rows).to_csv(a.out,index=False)
