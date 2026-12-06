"""Fixed TRAIN-only pivot-coverage mixture on paired economic windows."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from tools.role578_sequence import (ROOT, SEEDS, attach, fit_blocks, historical_draw,
                                    market_windows, prepare, schedule, score)
from tools.role582_donor_partition import classify

KINDS=("inside","crossing","partial","uncovered")
ARMS=("original","mixture","unconditioned_mix","real_blocks")


def quotas(counts,n):
    ideal=n*counts/counts.sum()
    out=np.floor(ideal).astype(int)
    out[np.argsort(-(ideal-out),kind="stable")[:n-out.sum()]]+=1
    return out


def assign(actual,need,seed):
    rng=np.random.default_rng(seed)
    c=np.full(len(actual),-1,int)
    for k in (0,1):
        pool=np.flatnonzero(actual==k)
        if len(pool)<need[k]:
            raise ValueError(f"synthetic class {k}: need {need[k]}, have {len(pool)}")
        c[rng.choice(pool,need[k],replace=False)]=k
    c[c<0]=rng.permutation(np.repeat([2,3],need[2:]))
    np.testing.assert_array_equal(np.bincount(c,minlength=4),need)
    return c


def original_bars(plan,anchor,clock):
    candles,ids=[],[]
    for i,g in enumerate(plan):
        for leg in g:
            bars=anchor*np.exp(leg)
            candles.append(bars)
            ids.append(np.full(len(bars),i))
            anchor=bars[-1,3]
    return np.vstack(candles)[:clock],np.concatenate(ids)[:clock]


def original(plan,anchor,clock):
    bars,ids=original_bars(plan,anchor,clock)
    return (bars[:,0]+bars[:,4])/2,ids


def equal_w1(a,b):
    return np.abs(np.sort(a,axis=-1)-np.sort(b,axis=-1)).mean(axis=-1)


def experiment(dest):
    train,hold,th,fit,regime,_,trans=prepare()
    def panel(q,years):
        return attach(market_windows(q,years),((q.BidOpen+q.AskOpen)/2).to_numpy())
    old=panel(train,range(2018,2021))
    cuts=old.vol.dropna().quantile([1/3,2/3]).to_numpy()
    donors=old[old.past].copy()
    ids,n=fit_blocks(train,th)
    assert n==len(fit) and train.index.max()<hold.index.min()
    donors["kind"]=classify(ids,donors.row.to_numpy())
    pools={(h,k):s.index.to_numpy() for (h,k),s in donors.groupby(["hour","kind"])}
    counts=donors.kind.value_counts().loc[list(KINDS)].to_numpy()
    prior=json.loads((ROOT/"578_sequence/582.json").read_text())
    assert counts.tolist()==[prior["classes"][k]["n"] for k in KINDS]
    ref=panel(hold,[2021])
    need=quotas(counts,len(ref))
    previous=json.loads((ROOT/"578_sequence/578.json").read_text())
    signature=hashlib.sha256(ref.t.to_numpy("<i8").tobytes()).hexdigest()
    assert signature==previous["origins_sha256"]
    rows,paths=[],[]
    for seed,prev in zip(SEEDS,previous["runs"],strict=True):
        assert seed==prev["seed"]
        mid,block=original(schedule(fit,regime,trans,len(hold),seed),train.BidClose.iloc[-1],len(hold))
        classes=classify(block,ref.row.to_numpy())
        assert set(classes)<=set(KINDS[:2])
        chosen=assign((classes=="crossing").astype(int),need,seed+58300)
        synth=attach(ref,mid)[["move","vol"]]
        real=historical_draw(donors,ref,seed)
        mix,placebo=synth.copy(),synth.copy()
        repl=np.flatnonzero(chosen>=2)
        rng=np.random.default_rng(seed+58301)
        donor_ix=[rng.choice(pools[(h,KINDS[k])]) for h,k in zip(ref.hour.to_numpy()[repl],chosen[repl])]
        sampled=donors.loc[donor_ix]
        np.testing.assert_array_equal(sampled.hour,ref.hour.iloc[repl])
        np.testing.assert_array_equal(sampled.kind,np.asarray(KINDS)[chosen[repl]])
        mix.iloc[repl]=sampled[["move","vol"]].to_numpy()
        placebo.iloc[repl]=real.iloc[repl].to_numpy()
        arms=dict(zip(ARMS,(synth,mix,placebo,real)))
        s,c=score(ref,arms,cuts)
        for name in ("original","real_blocks"):
            np.testing.assert_allclose(s[name]["pooled"],prev["scores"][name]["pooled"],rtol=0,atol=1e-8)
        paths.append(np.stack([a.move for a in arms.values()]))
        rows.append(dict(seed=seed,scores=s,coverage=c,unique_replacement_donors=int(sampled.t.nunique())))
    np.savez_compressed(dest/"returns.npz",move=np.stack(paths),truth=ref.move,t=ref.t)
    summary={}
    vs={}
    for metric in ("pooled","by_hour_vol"):
        vals=np.array([[r["scores"][a][metric] for a in ARMS] for r in rows])
        summary[metric]=dict(zip(ARMS,np.median(vals,axis=0)))
        vs[metric]={a:dict(delta=float(np.median(vals[:,1]-vals[:,j])),wins=int((vals[:,1]<vals[:,j]).sum()))
                    for j,a in enumerate(ARMS) if a!="mixture"}
    return dict(decision="window_diagnostic_only",n=len(ref),origins_sha256=signature,
                fit_counts=dict(zip(KINDS,counts.tolist())),quotas=dict(zip(KINDS,need.tolist())),
                packet_sha256=hashlib.sha256((dest/"returns.npz").read_bytes()).hexdigest(),
                summary=summary,mixture_vs=vs,runs=rows)


def robustness(dest):
    src=dest.parent/"583-window-mixture"
    meta=json.loads((src/"result.json").read_text())
    path=src/"returns.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta["packet_sha256"]
    with np.load(path) as d:
        x,y,t=d["move"],d["truth"],pd.to_datetime(d["t"],unit="s",utc=True)
    def delta(ix):
        d=equal_w1(x[:,:,ix],y[ix])
        return np.median(d[:,1,None]-d[:,[0,2,3]],axis=0)
    names=("original","unconditioned_mix","real_blocks")
    whole=delta(np.arange(len(y)))
    np.testing.assert_allclose(whole,[meta["mixture_vs"]["pooled"][k]["delta"] for k in names],atol=1e-9)
    quarters={str(k):dict(n=int((t.quarter==k).sum()),delta=dict(zip(names,delta(t.quarter==k))))
              for k in range(1,5)}
    keys=t.strftime("%G-%V")
    blocks=[np.flatnonzero(keys==k) for k in np.unique(keys)]
    rng=np.random.default_rng(584)
    draws=[delta(np.concatenate([blocks[j] for j in rng.integers(len(blocks),size=len(blocks))]))
           for _ in range(1000)]
    ci=np.quantile(draws,[.025,.975],axis=0).T
    return dict(decision="no_policy_training",weeks=len(blocks),quarterly=quarters,
                median_delta=dict(zip(names,whole)),weekly_ci95=dict(zip(names,ci.tolist())))


if __name__=="__main__":
    fn={"mix":experiment,"weeks":robustness}[sys.argv[1]]
    dest=Path(sys.argv[2])
    (dest/"result.json").write_text(json.dumps(fn(dest),indent=2,allow_nan=False)+"\n")
