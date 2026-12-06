"""Within-window quote excursions; replay the exact 583 origins and donors."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from tools.role583_window_mixture import (ARMS, KINDS, SEEDS, assign, classify, equal_w1,
    fit_blocks, historical_draw, market_windows, original_bars, prepare, schedule)


METRICS=("buy_favorable","buy_adverse","sell_favorable","sell_adverse")


def excursions(bars,i):
    start=bars[i]
    stop=bars[i+6]
    six=bars[i[:,None]+np.arange(6)]
    hi_b=np.maximum(six[:,:,1].max(axis=1),stop[:,0])
    lo_b=np.minimum(six[:,:,2].min(axis=1),stop[:,0])
    hi_a=np.maximum(six[:,:,5].max(axis=1),stop[:,4])
    lo_a=np.minimum(six[:,:,6].min(axis=1),stop[:,4])
    ext=1e4*np.maximum(0,np.stack([hi_b/start[:,4]-1,1-lo_b/start[:,4],
                                    1-lo_a/start[:,0],hi_a/start[:,0]-1],axis=1))
    move=1e4*np.log((stop[:,0]+stop[:,4])/(start[:,0]+start[:,4]))
    return np.column_stack([move,ext])


def main(dest):
    src=dest.parent/"583-window-mixture"
    meta=json.loads((src/"result.json").read_text())
    packet=src/"returns.npz"
    assert hashlib.sha256(packet.read_bytes()).hexdigest()==meta["packet_sha256"]
    with np.load(packet) as d:
        replay,truth,stamps=d["move"],d["truth"],d["t"]
    train,h,th,fit,regime,_,trans=prepare()
    ids,_=fit_blocks(train,th)
    ref=market_windows(h,[2021])
    np.testing.assert_array_equal(ref.t,stamps)
    old=market_windows(train,range(2018,2021)).query("past").copy()
    rows=old.row.to_numpy()
    old=old.assign(kind=classify(ids,rows),move=rows,vol=0.)
    pools={(hour,k):s.row.to_numpy() for (hour,k),s in old.groupby(["hour","kind"])}
    obs=excursions(h.to_numpy(),ref.row.to_numpy())
    np.testing.assert_allclose(obs[:,0],truth,atol=1e-9,rtol=0)
    need=np.array([meta["quotas"][k] for k in KINDS])
    runs=[]
    for j,seed in enumerate(SEEDS):
        bars,block=original_bars(schedule(fit,regime,trans,len(h),seed),train.BidClose.iloc[-1],len(h))
        i=ref.row.to_numpy()
        a=excursions(bars,i)
        b=excursions(train.to_numpy(),historical_draw(old,ref,seed).move.to_numpy(int))
        route=assign((classify(block,i)=="crossing").astype(int),need,seed+58300)
        repl=np.flatnonzero(route>=2)
        rng=np.random.default_rng(seed+58301)
        sampled=np.array([rng.choice(pools[(hour,KINDS[k])]) for hour,k in zip(ref.hour.to_numpy()[repl],route[repl])])
        mix,p=a.copy(),a.copy()
        mix[repl]=excursions(train.to_numpy(),sampled)
        p[repl]=b[repl]
        vals=np.stack([a,mix,p,b])
        np.testing.assert_allclose(vals[:,:,0],replay[j],atol=1e-9,rtol=0)
        runs.append(equal_w1(vals[:,:,1:].transpose(0,2,1),obs[:,1:].T))
    x=np.stack(runs)
    return dict(decision="window_shape_only",n=len(ref),metrics=METRICS,arms=ARMS,
        median_w1_bp=dict(zip(ARMS,np.median(x,axis=0).tolist())),
        mixture_wins={k:(x[:,1]<x[:,i]).sum(axis=0).tolist() for i,k in enumerate(ARMS) if i!=1},
        seeds=list(SEEDS),w1_by_seed=x.tolist())


if __name__=="__main__":
    dest=Path(sys.argv[1])
    (dest/"result.json").write_text(json.dumps(main(dest),indent=2,allow_nan=False)+"\n")
