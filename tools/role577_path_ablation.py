"""Paired path-decoder ablation under a common segment schedule."""
import json
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from tools.role574_segment_quotes import decode, execution, prepare


def init():
    global DATA
    train,q,_,fit,regime,pools,trans=prepare()
    _,r,_=execution(2021)
    ix=pd.to_datetime(r.t.to_numpy(),unit="s",utc=True)
    keep=r.exit.to_numpy()==r.t.to_numpy()+21600
    for k in range(7):
        keep &= (ix+pd.Timedelta(hours=k)).isin(q.index)
    start=q.index.get_indexer(ix[keep])
    end=q.index.get_indexer(ix[keep]+pd.Timedelta(hours=6))
    def moves(arr):
        mid=(arr[:,0]+arr[:,4])/2
        return 1e4*np.log(mid[end]/mid[start])
    DATA=train.BidClose.iloc[-1],q,fit,regime,pools,trans,moves,moves(q.to_numpy())


def pair(seed):
    anchor,q,fit,regime,pools,trans,moves,truth=DATA
    rng=np.random.default_rng(seed)
    rng_inner=np.random.default_rng(seed+100000)
    state=rng.choice(3)
    raw,rebuilt=[],[]
    count=0
    sign=0
    while count<len(q):
        candidates=[legs for _,v,legs in fit if regime(v)==state and
                    (not sign or sign*legs[0][-1,3]<0)]
        for target in candidates[rng.integers(len(candidates))]:
            a=anchor*np.exp(target)
            b=anchor*np.exp(decode(target,pools[state],rng_inner))
            np.testing.assert_allclose(a[-1,3],b[-1,3],rtol=1e-13)
            anchor=a[-1,3]
            sign=np.sign(target[-1,3])
            raw.append(a)
            rebuilt.append(b)
            count+=len(a)
        state=rng.choice(3,p=trans[state]/trans[state].sum())
    values=[moves(np.vstack(x)[:len(q)]) for x in (raw,rebuilt)]
    return dict(seed=seed,n=len(truth),real_mean=float(truth.mean()),
                mean_bp=[float(x.mean()) for x in values],
                w1_bp=[float(wasserstein_distance(x,truth)) for x in values])


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=4,initializer=init) as pool:
        rows=list(pool.map(pair,range(57700,57724)))
    w=np.array([r["w1_bp"] for r in rows])
    out=dict(decision="paired_diagnostic_only",runs=rows,
             median_w1_bp=np.median(w,axis=0).tolist(),
             improved=int(np.sum(w[:,1]<w[:,0])),
             median_paired_delta=float(np.median(w[:,1]-w[:,0])))
    (Path(sys.argv[1])/"result.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
