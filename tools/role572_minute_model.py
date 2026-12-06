"""TRAIN-only first-minute entry quote submodel; no account or policy training."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from tools.role569_quote_grain import execution


def encode(t,b,a,b1,a1):
    mid=(a+b)/2
    assert (mid>0).all() and (a>=b).all() and (a1>=b1).all()
    theta=pd.to_datetime(t,unit="s",utc=True).hour.to_numpy()*(2*np.pi/24)
    x=np.column_stack((1e4*(a-b)/mid,np.cos(theta),np.sin(theta)))
    y=np.column_stack((1e4*((a1+b1)/2-mid)/mid,1e4*(a1-b1)/mid))
    return x,y


def score(x,y,v,z,k=64):
    """Exact energy for finite empirical distributions, including self-pairs."""
    assert len(x)>=k and np.isfinite(np.r_[y,z]).all()
    scale=x.std(axis=0)
    scale[scale==0]=1.
    neighbors=np.argsort(cdist(v/scale,x/scale),axis=1,kind="stable")[:,:k]
    between=cdist(y,y)
    obs=cdist(z,y)
    baseline=obs.mean(axis=1)-.5*between.mean()
    model=np.array([obs[i,n].mean()-.5*between[np.ix_(n,n)].mean()
                    for i,n in enumerate(neighbors)])
    return baseline,model


def main(mode,dest):
    xs,ys,ts=[],[],[]
    for year in range(2018,2022):
        _,r,h=execution(year)
        t=r.t.to_numpy()
        x,y=encode(t,h.b0.to_numpy(),h.a0.to_numpy(),r.b0.to_numpy(),r.a0.to_numpy())
        xs.append(x);ys.append(y);ts.append(t)
    fixture=pd.read_csv(dest.parent/"571-minute-fixture/execution_residuals.csv.gz")
    np.testing.assert_array_equal(np.concatenate(ts),fixture.t)
    if mode=="export":
        np.savez_compressed(dest/"library.npz",t=np.concatenate(ts),x=np.vstack(xs),
                            y=np.vstack(ys),scale=np.vstack(xs).std(axis=0),k=64)
        result=dict(decision="research_library_only",n=len(fixture))
    else:
        x,y=np.vstack(xs[:3]),np.vstack(ys[:3])
        assert ts[2].max()+60<ts[3].min()
        base,model=score(x,y,xs[3],ys[3])
        df=pd.DataFrame(dict(t=ts[3],base=base,model=model,delta=model-base))
        w=pd.to_datetime(ts[3],unit="s",utc=True).strftime("%G-%V")
        a=df.groupby(w).delta.agg(["sum","size"]).to_numpy()
        draws=a[np.random.default_rng(572).integers(len(a),size=(5000,len(a)))].sum(axis=1)
        lo,hi=np.quantile(draws[:,0]/draws[:,1],[.025,.975])
        result=dict(decision="candidate" if hi<0 else "no_gain",train=len(x),evaluation=len(df),
            weeks=len(a),baseline=base.mean(),conditional=model.mean(),delta=df.delta.mean(),lo=lo,hi=hi)
        df.to_csv(dest/"scores.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (dest/"result.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["compare","export"])
    p.add_argument("dest",type=Path)
    main(**vars(p.parse_args()))
