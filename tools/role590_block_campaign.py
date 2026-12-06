"""Clock-first, finite campaign. The evaluation schedule never enters generation."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from tools.role569_quote_grain import FIELDS, ROOT, tape, valid
from tools.role574_segment_quotes import groups
from tools.role586_continuous import (SEEDS, attach, classify, digest, equal_w1, excursions,
    fit_blocks, indicator_job, market_windows, original_bars, render, schedule, score)
from tools.role589_tape_provenance import provenance

PRIMARY=("590-block-2021","591-block-2020")
ARMS=("original","continuous","placebo","historical")


def partition(clock,limit):
    if not len(clock) or limit<1 or np.any(np.diff(clock)<=0):
        raise ValueError("invalid clock or block length")
    cuts=np.r_[0,np.flatnonzero(np.diff(clock)!=3600)+1,len(clock)]
    return [(s,min(limit,b-s)) for a,b in zip(cuts,cuts[1:]) for s in range(a,b,limit)]


def select_branch(upper,feature_delta):
    return "replicate" if np.all(np.array(upper)<0) and np.all(np.array(feature_delta)<=0) else "long_blocks"


def read(path):
    return json.loads(path.read_text())


def save(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def fit_train(train,year,limit):
    assert train.index.year.max()<year
    clk=train.index.as_unit("s").asi8
    th=2.5*np.median(np.abs(np.diff(np.log(train.BidClose)))[np.diff(clk)==3600])
    fit=groups(train,th)
    cuts=np.quantile([v for _,v,_ in fit],[1/3,2/3])
    def regime(v):
        return int(np.searchsorted(cuts,v))
    trans=np.zeros((3,3),int)
    for a,b in zip(fit,fit[1:]):
        if a[0]==b[0]:
            trans[regime(a[1]),regime(b[1])]+=1
    ids,n=fit_blocks(train,th)
    assert n==len(fit) and trans.sum(axis=1).min()>0
    hist=market_windows(train,range(2018,year)).query("past")
    kind=classify(ids,hist.row.to_numpy())
    p=np.array([(kind=="partial").mean(),(kind=="uncovered").mean()])
    hist=attach(hist,((train.BidOpen+train.AskOpen)/2).to_numpy())
    volcuts=hist.vol.quantile([1/3,2/3]).to_numpy()
    pools={}
    for length in range(1,limit+1):
        span=max(7,length)
        ix=np.arange(1,len(train)-span+1)
        ix=ix[clk[ix+span-1]-clk[ix-1]==span*3600]
        cat=classify(ids,ix)
        hour=train.index.hour.to_numpy()[ix]
        for h in range(24):
            for k in ("partial","uncovered","any"):
                pools[length,h,k]=ix[(hour==h)&((cat==k) if k!="any" else True)]
    return train.to_numpy(),fit,regime,trans,ids,p,pools,volcuts


def generate(model,clock,limit,seed):
    tr,fit,regime,trans,ids,p,pools,_=model
    base,blk=original_bars(schedule(fit,regime,trans,len(clock),seed),tr[-1,3],len(clock))
    spans=partition(clock,limit)
    starts=np.array([i for i,_ in spans])
    owner=np.repeat(np.arange(len(spans)),[n for _,n in spans])
    assert len(owner)==len(clock)
    rng=np.random.default_rng(seed+59000)
    hist=[]; treated=[]
    for s,n in spans:
        h=int(clock[s]//3600%24)
        u=rng.random()
        k="partial" if u<p[0] else ("uncovered" if u<p.sum() else "synthetic")
        hist.append(rng.choice(pools[n,h,"any"]))
        treated.append(-1 if k=="synthetic" else rng.choice(pools[n,h,k]))
    real=np.asarray(hist)
    rows=np.asarray(treated)
    prices,sources=[base],[np.full(len(clock),-1)]
    for take in (rows,np.where(rows>=0,real,-1),real):
        bars,si=render(base,tr,owner,starts,take,tr[-1,3])
        assert valid(pd.DataFrame(bars,columns=FIELDS)).all()
        prices.append(bars);sources.append(si)
    assert np.array_equal(sources[1]>=0,sources[2]>=0)
    return np.stack(prices),np.stack(sources),blk


def trial(dest,year,limit,seeds):
    dest.mkdir(parents=True,exist_ok=True)
    train=pd.concat([tape(y,False) for y in range(2018,year)])
    train=train[valid(train)]
    h=tape(year,False)
    h=h[valid(h)]
    clock=h.index.as_unit("s").asi8
    model=fit_train(train,year,limit)
    # Seal *all* scenario tapes before retrieving held-year economic origins.
    fps={}
    for seed in seeds:
        path=dest/f"tape_{seed}.npz"
        prices,src,blk=generate(model,clock,limit,seed)
        np.savez_compressed(path,clock=clock,original=prices[0],continuous=prices[1],
                            placebo=prices[2],historical=prices[3],sources=src,blocks=blk,
                            reference=h.to_numpy())
        fps[str(seed)]=digest(path)
    ref=market_windows(h,[year])
    ref=attach(ref,((h.BidOpen+h.AskOpen)/2).to_numpy())
    idx=ref.row.to_numpy()
    truth=excursions(h.to_numpy(),idx)
    old=read(ROOT/"578_sequence/578.json")["runs"] if year==2021 and seeds==list(SEEDS) else None
    runs=[]; moves=[]
    for j,seed in enumerate(seeds):
        with np.load(dest/f"tape_{seed}.npz") as pack:
            frames={}; ext={}; prov={}
            for i,k in enumerate(ARMS):
                bars=pack[k]
                frames[k]=attach(ref,(bars[:,0]+bars[:,4])/2)
                ext[k]=equal_w1(excursions(bars,idx)[:,1:].T,truth[:,1:].T).tolist()
                prov[k]=provenance(pack["sources"][i],idx,pack["blocks"],model[4])
            vals,c=score(ref,frames,model[-1])
            if old:
                np.testing.assert_allclose(vals["original"]["pooled"],old[j]["scores"]["original"]["pooled"],atol=1e-9,rtol=0)
            runs.append(dict(seed=seed,scores=vals,coverage=c,excursions=ext,provenance=prov))
            moves.append(np.stack([frames[k].move for k in ARMS]))
    np.savez_compressed(dest/"moves.npz",x=np.stack(moves),t=ref.t,y=ref.move)
    return dict(decision="generated",year=year,block_cap=limit,bars=len(clock),origins=len(ref),
                fit_years=list(range(2018,year)),real_probabilities=model[5].tolist(),seeds=seeds,
                tape_sha=fps,move_sha=digest(dest/"moves.npz"),runs=runs)


def review(src):
    m=read(src/"result.json")
    path=src/"moves.npz"
    assert digest(path)==m["move_sha"]
    with np.load(path) as d:
        x,y,t=d["x"],d["y"],pd.to_datetime(d["t"],unit="s",utc=True)
    keys=t.strftime("%G-%V")
    blocks=[np.flatnonzero(keys==k) for k in np.unique(keys)]
    def delta(ix):
        w=equal_w1(x[:,:,ix],y[ix])
        return np.median(w[:,1,None]-w[:,[0,2]],axis=0)
    rng=np.random.default_rng(593)
    boot=[delta(np.concatenate([blocks[k] for k in rng.integers(len(blocks),size=len(blocks))]))
          for _ in range(1000)]
    return dict(year=m["year"],origins=len(t),block_cap=m["block_cap"],weeks=len(blocks),
                w1=dict(zip(ARMS,np.median(equal_w1(x,y),axis=0))),
                paired_ci=np.quantile(boot,[.025,.975],axis=0).T.tolist(),
                coverage=np.mean([r["provenance"]["continuous"]["composite"] for r in m["runs"]]))


def check_features(src):
    m=read(src/"result.json")
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(indicator_job,[(src,s,m["tape_sha"][str(s)]) for s in m["seeds"]]))
    v=np.array([[np.median(list(r["w1_iqr"][k].values())) for k in ARMS[:2]] for r in rows])
    return dict(year=m["year"],median=np.median(v,axis=0).tolist(),delta=float(np.median(v[:,1]-v[:,0])),
                finite_min=min(r["finite"] for r in rows),runs=rows)


def gate(reviews,feat):
    return select_branch([[b[1] for b in r["paired_ci"]] for r in reviews],[f["delta"] for f in feat])


def campaign(mode,dest):
    state=dest.parent
    if mode in ("2020","2021"):
        return trial(dest,int(mode),7,list(SEEDS))
    if mode=="features":
        return dict(decision="verified",folds=[check_features(state/k) for k in PRIMARY])
    if mode=="gate":
        folds=[review(state/k) for k in PRIMARY]
        feat=read(state/"592-block-inputs/result.json")["folds"]
        return dict(decision=gate(folds,feat),folds=folds)
    if mode in ("replicate","long_blocks"):
        limit=21 if mode=="long_blocks" else 7
        seeds=list(SEEDS) if limit==21 else list(range(59400,59424))
        folds=[]; feat=[]
        for year in (2021,2020):
            src=dest/str(year)
            save(src/"result.json",trial(src,year,limit,seeds))
            folds.append(review(src))
            feat.append(check_features(src))
        return dict(decision="research_candidate" if gate(folds,feat)=="replicate" else "stop_no_qualification",
                    branch=mode,folds=folds,features=feat)
    if mode!="report":
        raise ValueError(mode)
    primary=read(state/"593-block-gate/result.json")
    branch=primary["decision"]
    extra="594-block-replication" if branch=="replicate" else "595-block-duration"
    follow=read(state/extra/"result.json")
    lines=["# USDJPY H6: automatic campaign result","",
           f"Primary verdict: {branch}. Executed successor: {extra}. Final: {follow['decision']}.",
           "","| Block cap | Year | Origins | Original W1 bp | Candidate | Placebo | All historical |",
           "|---:|---:|---:|---:|---:|---:|---:|"]
    for r in primary["folds"]+follow["folds"]:
        w=r["w1"]
        lines.append(f"| {r['block_cap']} | {r['year']} | {r['origins']} | "+" | ".join(f"{w[k]:.4f}" for k in ARMS)+" |")
    lines.extend(["","No test data, SAC or broker. Completion is a scientific stop, not an authorization prompt.",
                  "A failed comparison ends this batch; it must not auto-tune on the same panel forever."])
    (dest/"REPORT.md").write_text("\n".join(lines)+"\n")
    return dict(decision=follow["decision"],branch=extra,primary=primary["folds"],followup=follow["folds"],
                feature_deltas=[f["delta"] for f in follow["features"]])


if __name__=="__main__":
    mode,dest=sys.argv[1],Path(sys.argv[2])
    save(dest/"result.json",campaign(mode,dest))
