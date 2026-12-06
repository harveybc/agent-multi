"""Apply feasible minute draws to complete synthetic H6 paths, without policy fitting."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from tools.role569_quote_grain import execution, labels
from tools.role574_segment_quotes import minute_neighbors, prepare, synth


def main():
    train,hold,_,fit,regime,pools,trans=prepare()
    _,all_rows,_=execution(2021)
    t=all_rows.t.to_numpy()
    ix=pd.to_datetime(t,unit="s",utc=True)
    keep=all_rows.exit.to_numpy()==t+21600
    for k in range(7):
        keep &= (ix+pd.Timedelta(hours=k)).isin(hold.index)
    r=all_rows.loc[keep].copy()
    t=r.t.to_numpy()
    ends=pd.to_datetime(t+21600,unit="s",utc=True)
    realout=hold.loc[ends]
    true=labels(r)
    proxy=labels(r.assign(b1=realout.BidOpen.to_numpy(),a1=realout.AskOpen.to_numpy()))
    runs=[]
    for seed in (574,575):
        q=synth(hold.index,train.BidClose.iloc[-1],fit,regime,pools,trans,seed)
        samples,allowed,at=minute_neighbors(q,t)
        supported=allowed.any(axis=1)
        rng=np.random.default_rng(576+seed)
        draws=np.array([s[rng.choice(np.flatnonzero(m))] for s,m in zip(samples,allowed) if m.any()])
        mid=((at.AskOpen+at.BidOpen)/2).to_numpy()[supported]
        out=q.loc[ends[supported]]
        quotes=pd.DataFrame(dict(b0=mid*(1+(draws[:,0]-draws[:,1]/2)/1e4),
                                 a0=mid*(1+(draws[:,0]+draws[:,1]/2)/1e4),
                                 b1=out.BidOpen.to_numpy(),a1=out.AskOpen.to_numpy()))
        for key,side in (("b0","Bid"),("a0","Ask")):
            v=quotes[key].to_numpy()
            assert ((v>=at[side+"Low"].to_numpy()[supported]-1e-10)&
                    (v<=at[side+"High"].to_numpy()[supported]+1e-10)).all()
        sim=labels(quotes)
        obs=true[supported]
        runs.append(dict(seed=seed,n=len(obs),mean_net_bp=sim.mean(axis=0).tolist(),
                         positive_fraction=(sim>0).mean(axis=0).tolist(),
                         w1_bp=[wasserstein_distance(obs[:,j],sim[:,j]) for j in (0,1)]))
    return dict(decision="not_for_policy_training",available=len(all_rows),complete_exact=len(r),
                real_exit_proxy_mae_bp=np.abs(proxy-true).mean(axis=0).tolist(),
                real_mean_net_bp=true.mean(axis=0).tolist(),
                real_positive_fraction=(true>0).mean(axis=0).tolist(),runs=runs)


if __name__=="__main__":
    (Path(sys.argv[1])/"result.json").write_text(json.dumps(main(),indent=2,allow_nan=False)+"\n")
