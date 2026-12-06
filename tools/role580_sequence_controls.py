"""Equal-inventory and calendar placebo controls for 578 and 579."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from tools.role578_sequence import (SEEDS, attach, fit_blocks, historical_draw,
                                    market_windows, prepare, score)


def matched_inventory(donors, selected, seed):
    rng=np.random.default_rng(seed)
    rows=[]
    for h,n in selected.hour.value_counts().sort_index().items():
        pool=donors.index[donors.hour==h]
        rows.extend(rng.choice(pool,n,replace=False))
    out=donors.loc[sorted(rows)]
    assert out.index.is_unique
    pd.testing.assert_series_equal(out.groupby("hour").size(),selected.groupby("hour").size())
    return out


def placebo(drawn, past, cuts, seed):
    rng=np.random.default_rng(seed)
    result=drawn.copy()
    cells=np.asarray(past,dtype=int)*3+np.searchsorted(cuts,drawn.vol)
    for k in np.unique(cells):
        rows=np.flatnonzero(cells==k)
        result.iloc[rows]=drawn.iloc[rng.permutation(rows)].to_numpy()
    np.testing.assert_array_equal(np.sort(drawn.move),np.sort(result.move))
    np.testing.assert_array_equal(np.searchsorted(cuts,drawn.vol),np.searchsorted(cuts,result.vol))
    return result


def main(mode,dest):
    train,hold,th,fit,_,_,_=prepare()
    def read(q,years):
        return attach(market_windows(q,years),((q.BidOpen+q.AskOpen)/2).to_numpy())
    old,ref=read(train,range(2018,2021)),read(hold,[2021])
    cuts=old.vol.dropna().quantile([1/3,2/3]).to_numpy()
    donors=old.loc[old.past]
    ids,n=fit_blocks(train,th)
    assert n==len(fit)
    i=donors.row.to_numpy()
    sel=donors.loc[(ids[i]>=0)&(ids[i]==ids[i+6])]
    ref=ref.loc[ref.hour.isin(sel.hour)].reset_index(drop=True)
    runs=[]
    for seed in SEEDS:
        if mode=="inventory":
            a=historical_draw(matched_inventory(donors,sel,seed+58000),ref,seed)
            b=historical_draw(sel,ref,seed)
        else:
            a=historical_draw(donors,ref,seed)
            b=placebo(a,ref.past,cuts,seed+58100)
        s,c=score(ref,{"control":a,"changed":b},cuts)
        if mode=="clock":
            np.testing.assert_allclose(s["changed"]["pooled"],s["control"]["pooled"],atol=1e-12,rtol=0)
        runs.append(dict(seed=seed,scores=s,coverage=c))
    stats={}
    for key in ("pooled","by_hour_vol"):
        vals=np.array([[r["scores"][k][key] for k in ("control","changed")] for r in runs])
        diff=vals[:,1]-vals[:,0]
        stats[key]=dict(medians=np.median(vals,axis=0).tolist(),paired_delta=float(np.median(diff)),
                        worse=int((diff>1e-12).sum()))
    out=dict(decision="diagnostic_only",mode=mode,n=len(ref),summary=stats,runs=runs)
    (dest/"result.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    assert sys.argv[1] in ("inventory","clock")
    main(sys.argv[1],Path(sys.argv[2]))
