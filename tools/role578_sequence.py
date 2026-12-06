"""Paired segment order and historical donor-selection diagnostics, TRAIN only."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance as w1

from tools.role574_segment_quotes import ROOT, execution, pivots, prepare

SEEDS = range(57700, 57724)
ARMS = ("original", "triplets", "legs", "real_blocks")


def schedule(fit, regime, trans, size, seed):
    rng = np.random.default_rng(seed)
    state, sign, count, inventory = rng.choice(3), 0, 0, []
    while count < size:
        choices = [legs for _, v, legs in fit if regime(v)==state and
                   (not sign or sign*legs[0][-1,3]<0)]
        legs = choices[rng.integers(len(choices))]
        inventory.append(legs)
        count += sum(map(len,legs))
        sign = np.sign(legs[-1][-1,3])
        state = rng.choice(3,p=trans[state]/trans[state].sum())
    return inventory


def permute(groups, mode, seed):
    rng = np.random.default_rng(seed)
    flat = [x for g in groups for x in g]
    if mode == "original":
        return flat
    if mode not in ("triplets","legs"):
        raise ValueError(mode)
    steps = 3 if mode == "triplets" else 1
    perm = list(flat)
    for sign in (-1,1):
        slots = [i for i in range(3,len(flat)-3,steps) if sign*flat[i][-1,3]>0]
        for i,j in zip(slots,rng.permutation(slots)):
            perm[i:i+steps] = flat[j:j+steps]
    assert sorted(map(id,flat))==sorted(map(id,perm))
    assert all(np.sign(a[-1,3])==np.sign(b[-1,3]) for a,b in zip(flat,perm))
    return perm


def market_windows(q, years):
    orig = pd.concat([execution(y)[1] for y in years])
    coord = pd.to_datetime(orig.t.to_numpy(),unit="s",utc=True)
    ok = orig.exit.to_numpy()==orig.t.to_numpy()+21600
    for k in range(7):
        ok &= (coord+pd.Timedelta(hours=k)).isin(q.index)
    coord=coord[ok]
    past=np.ones(len(coord),bool)
    for k in range(1,7):
        past &= (coord-pd.Timedelta(hours=k)).isin(q.index)
    return pd.DataFrame(dict(row=q.index.get_indexer(coord), t=coord.as_unit("s").asi8,
                             hour=coord.dayofweek*24+coord.hour, past=past))


def attach(frame, mid):
    row=frame.row.to_numpy()
    p=1e4*np.log(mid)
    rv=np.full(len(row),np.nan)
    ok=frame.past.to_numpy()
    rv[ok]=np.sqrt(np.mean(np.diff(p[row[ok,None]+np.arange(-6,1)],axis=1)**2,axis=1))
    return frame.assign(move=p[row+6]-p[row],vol=rv)


def historical_draw(train, ref, seed):
    rng=np.random.default_rng(seed)
    pools={h:g.index.to_numpy() for h,g in train.groupby("hour")}
    rows=[rng.choice(pools[h]) for h in ref.hour]
    return train.loc[rows,["move","vol"]].reset_index(drop=True)


def score(ref, arms, cuts):
    result={k:{"pooled":float(w1(ref.move,s.move))} for k,s in arms.items()}
    base=ref.past.to_numpy()
    frames={"truth":ref,**arms}
    # Never substitute reference volatility for simulated past volatility.
    groups={k:{} for k in frames}
    for k,s in frames.items():
        ready=base & np.isfinite(s.vol)
        labels=ref.hour.to_numpy()*3 + np.searchsorted(cuts,s.vol)
        for h in np.unique(labels[ready]):
            groups[k][h]=s.move.to_numpy()[ready & (labels==h)]
    common=set.intersection(*(set(d) for d in groups.values()))
    total=sum(len(groups["truth"][h]) for h in common)
    for k in arms:
        result[k]["by_hour_vol"]=sum(len(groups["truth"][h])*w1(groups["truth"][h],groups[k][h])
                                     for h in sorted(common))/total
    return result, dict(past=int(base.sum()),scored=total,cells=len(common))


def fit_blocks(train,threshold):
    rows=train.to_numpy()
    ids=np.full(len(rows),-1,int)
    n=0
    for ix in np.split(np.arange(len(rows)),np.flatnonzero(np.diff(train.index.as_unit("s").asi8)!=3600)+1):
        pts=list(pivots(np.log(rows[ix,3]),threshold))
        for k in range(0,len(pts)-3,3):
            ids[ix[pts[k]+1:pts[k+3]+1]]=n
            n+=1
    return ids,n


def main(mode,dest):
    train,hold,th,fit,regime,_,trans=prepare()
    assert train.index.max()<hold.index.min()
    def measured(q,years):
        return attach(market_windows(q,years),((q.BidOpen+q.AskOpen)/2).to_numpy())
    old,ref=measured(train,range(2018,2021)),measured(hold,[2021])
    cuts=old.vol.dropna().quantile([1/3,2/3]).to_numpy()
    # Donor prior volatility must be observable for stratified comparison.
    donors=old.loc[old.past].copy()
    core={}
    if mode=="selection":
        block,n=fit_blocks(train,th)
        assert n==len(fit)
        i=donors.row.to_numpy()
        selected=donors.loc[(block[i]>=0)&(block[i]==block[i+6])]
        core.update(real_donors=len(donors),selected_donors=len(selected),fit_blocks=n)
        ref=ref[ref.hour.isin(selected.hour)].reset_index(drop=True)
    else:
        assert set(ref.hour)<=set(donors.hour)
        old_runs=json.loads((ROOT/"574_segment_quotes/577.json").read_text())["runs"]
    rows=[]
    for idx,seed in enumerate(SEEDS):
        arms={}
        if mode=="selection":
            arms["all_donors"]=historical_draw(donors,ref,seed)
            arms["selected_donors"]=historical_draw(selected,ref,seed)
        else:
            plan=schedule(fit,regime,trans,len(hold),seed)
            for name in ARMS[:3]:
                legs=permute(plan,name,seed+57800)
                anchor=train.BidClose.iloc[-1]
                mid=[]
                for leg in legs:
                    price=anchor*np.exp(leg)
                    mid.append((price[:,0]+price[:,4])/2)
                    anchor=price[-1,3]
                arms[name]=attach(ref,np.concatenate(mid)[:len(hold)])
            arms["real_blocks"]=historical_draw(donors,ref,seed)
        s,c=score(ref,arms,cuts)
        if mode=="order":
            assert old_runs[idx]["seed"]==seed and old_runs[idx]["n"]==len(ref)
            np.testing.assert_allclose(s["original"]["pooled"],old_runs[idx]["w1_bp"][0],rtol=0,atol=1e-8)
        rows.append(dict(seed=seed,scores=s,coverage=c))
    names=list(rows[0]["scores"])
    metrics=("pooled","by_hour_vol")
    table={k:{} for k in names}
    for metric in metrics:
        values=np.array([[r["scores"][k][metric] for k in names] for r in rows])
        for j,k in enumerate(names):
            diff=values[:,j]-values[:,0]
            table[k][metric]=dict(median=float(np.median(values[:,j])),paired_delta=float(np.median(diff)),
                                  improved=int((diff<0).sum()))
    core.update(decision="diagnostic_only",mode=mode,n=len(ref),vol_cuts_bp=cuts.tolist(),
                origins_sha256=hashlib.sha256(ref.t.to_numpy("<i8").tobytes()).hexdigest(),
                summary=table,runs=rows)
    (dest/"result.json").write_text(json.dumps(core,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    mode=sys.argv[1]
    assert mode in ("order","selection")
    main(mode,Path(sys.argv[2]))
