"""TRAIN-only empirical segment decoder, indicator replay and minute geometry."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance

from tools.role507_prefix import module, sha
from tools.role547_price_clock_scale import indicators
from tools.role569_quote_grain import FIELDS, ROOT, execution, tape, valid
from tools.role572_minute_model import encode


def pivots(p, threshold):
    high = low = 0
    direction = 0
    for i, v in enumerate(p):
        if v > p[high]:
            high = i
        if v < p[low]:
            low = i
        if direction >= 0 and p[high]-v >= threshold:
            yield high
            direction, low = -1, i
        elif direction <= 0 and v-p[low] >= threshold:
            yield low
            direction, high = 1, i


def groups(q, threshold):
    cuts = np.flatnonzero(np.diff(q.index.as_unit("s").asi8) != 3600)+1
    rows = q.to_numpy()
    out = []
    for run, ix in enumerate(np.split(np.arange(len(q)), cuts)):
        p = np.log(rows[ix, 3])
        pts = list(pivots(p, threshold))
        for k in range(0, len(pts)-3, 3):
            legs = []
            for i, j in zip(pts[k:k+3], pts[k+1:k+4]):
                path = np.log(rows[ix[i+1:j+1]] / rows[ix[i], 3])
                legs.append(path)
            vol = np.sqrt(np.mean(np.concatenate([returns(s) for s in legs])**2))
            out.append((run, vol, legs))
    return out


def returns(s):
    return np.diff(s[:, 3], prepend=0.)


def decode(target, donors, rng):
    eligible = [d for d in donors if d is not target and d[-1, 3]*target[-1, 3] > 0]
    eligible.sort(key=lambda d: abs(np.log(len(d)/len(target))))
    d = eligible[rng.integers(min(16, len(eligible)))]
    # Interpolate in log-price space. A common positive amplitude preserves
    # candle ordering and the common offset anchors each new segment.
    u = np.arange(1, len(target)+1)/len(target)
    path = np.stack([np.interp(u, np.arange(len(d)+1)/len(d), np.r_[0.,v])
                     for v in d.T], axis=1)
    return path * (target[-1, 3]/d[-1, 3])


def prepare():
    frames = [tape(y, False) for y in range(2018, 2022)]
    train, hold = pd.concat(frames[:3]), frames[-1]
    train, hold = train[valid(train)], hold[valid(hold)]
    delta = np.log(train.BidClose).diff()
    th = 2.5*delta[train.index.to_series().diff()==pd.Timedelta(hours=1)].abs().median()
    fit = groups(train, th)
    cuts = np.quantile([vol for _, vol, _ in fit], [1/3, 2/3])
    regime = lambda vol: int(np.searchsorted(cuts, vol))
    pools = [[leg for _, vol, legs in fit if regime(vol)==r for leg in legs] for r in range(3)]
    trans = np.zeros((3,3), int)
    for a,b in zip(fit, fit[1:]):
        if a[0]==b[0]:
            trans[regime(a[1]),regime(b[1])] += 1
    assert trans.sum(axis=1).min() and train.index.max() < hold.index.min()
    return train, hold, th, fit, regime, pools, trans


def synth(clock, anchor, fit, regime, pools, trans, seed):
    rng = np.random.default_rng(seed)
    r = rng.choice(3)
    out, count = [], 0
    while count < len(clock):
        candidates = [legs for _,v,legs in fit if regime(v)==r and
                      (not out or legs[0][-1,3]*last_sign < 0)]
        legs = candidates[rng.integers(len(candidates))]
        for target in legs:
            path = anchor*np.exp(decode(target,pools[r],rng))
            anchor = path[-1,3]
            last_sign = np.sign(target[-1,3])
            out.append(path)
            count += len(path)
        r = rng.choice(3,p=trans[r]/trans[r].sum())
    return pd.DataFrame(np.vstack(out)[:len(clock)],index=clock,columns=FIELDS)


def features(q):
    src = Path(os.environ.get("FINANCIAL_DATA_ROOT", Path.home()/"Documents/GitHub/financial-data"))/"_scripts/workers"
    hashes = dict(line.split()[::-1] for line in (ROOT/"507_prefix/source_hashes.txt").read_text().splitlines())
    paths = [src/n for n in ("stage22_trading_features_worker.py","stage23_signal_decomposition_worker.py")]
    assert all(sha(p)==hashes[p.name] for p in paths)
    w22,w23 = map(module,paths)
    w23.sampled_positions=lambda n,window,step:range(window,n+1,step)
    cols=json.loads((ROOT/"567_real_prefix/receipt.json").read_text())["columns"]
    raw=q.iloc[:,:4].reset_index(drop=True).set_axis(["open","high","low","close"],axis=1)
    raw["timestamp"]=q.index
    assert len(cols)==66 and np.isfinite(raw.close).all()
    return indicators(raw,w22,w23,cols)


def minute_neighbors(q, t):
    with np.load(ROOT/"569_plan_queue/evidence/573-minute-library/library.npz") as lib:
        mask=lib["t"]<pd.Timestamp("2021",tz="UTC").timestamp()
        x,y=lib["x"][mask],lib["y"][mask]
    at=q.loc[pd.to_datetime(t,unit="s",utc=True).floor("h")]
    b,a=at.BidOpen.to_numpy(),at.AskOpen.to_numpy()
    v,_=encode(t,b,a,b,a)
    scale=x.std(axis=0)
    ix=np.argsort(cdist(v/scale,x/scale),axis=1,kind="stable")[:,:64]
    samples=y[ix]
    mid=((a+b)/2)[:,None]
    bid=mid*(1+(samples[:,:,0]-samples[:,:,1]/2)/1e4)
    ask=mid*(1+(samples[:,:,0]+samples[:,:,1]/2)/1e4)
    inside=np.ones_like(bid,dtype=bool)
    for arr,side in ((bid,"Bid"),(ask,"Ask")):
        inside &= (arr>=at[side+"Low"].to_numpy()[:,None]-1e-10)&(arr<=at[side+"High"].to_numpy()[:,None]+1e-10)
    return samples,inside,at


def compare(dest):
    train,hold,th,fit,regime,pools,trans=prepare()
    seen=groups(hold,th)
    rng=np.random.default_rng(574)
    errors=[]
    for _,vol,legs in seen:
        for leg in legs:
            truth=np.std(returns(leg))
            for name,pool in (("conditioned",pools[regime(vol)]),("pooled",sum(pools,[]))):
                sims=[np.std(returns(decode(leg,pool,rng))) for _ in range(8)]
                errors.append((name,abs(np.mean(sims)-truth)*1e4))
    real=features(hold)
    t=execution(2021)[1].t.to_numpy()
    records=[]
    for seed in (574,575):
        q=synth(hold.index,train.BidClose.iloc[-1],fit,regime,pools,trans,seed)
        assert valid(q).all()
        f=features(q)
        cut=len(q)//2
        np.testing.assert_allclose(f.iloc[:cut],features(q.iloc[:cut]),rtol=0,atol=0,equal_nan=True)
        good=(np.isfinite(f)&np.isfinite(real)).all(axis=1)
        assert good.any()
        gaps={}
        for col in f:
            a,b=real.loc[good,col],f.loc[good,col]
            scale=a.quantile(.75)-a.quantile(.25)
            if scale>0:
                gaps[col]=wasserstein_distance(a,b)/scale
        _,inside,_=minute_neighbors(q,t)
        records.append(dict(seed=seed,bars=len(q),complete=int(good.sum()),origins=len(t),
            outside_probability=float(1-inside.mean()),no_support=int((~inside.any(axis=1)).sum()),
            median_w1_iqr=float(np.median(list(gaps.values()))),distances=gaps))
    return dict(decision="diagnostic_only",threshold_log=float(th),fit_blocks=len(fit),hold_blocks=len(seen),
        transitions=trans.tolist(),controls_vol_mae_bp=pd.DataFrame(errors,columns=["a","b"]).groupby("a").b.mean().to_dict(),
        runs=records)


def energy(s,z):
    return np.linalg.norm(s-z,axis=1).mean()-.5*cdist(s,s).mean()


def restrict():
    _,r,_=execution(2021)
    q=tape(2021,False)
    s,inside,at=minute_neighbors(q[valid(q)],r.t.to_numpy())
    _,z=encode(r.t.to_numpy(),at.BidOpen.to_numpy(),at.AskOpen.to_numpy(),r.b0.to_numpy(),r.a0.to_numpy())
    real_ok=np.ones(len(r),bool)
    for col,side in (("b0","Bid"),("a0","Ask")):
        real_ok &= r[col].to_numpy()>=at[side+"Low"].to_numpy()-1e-10
        real_ok &= r[col].to_numpy()<=at[side+"High"].to_numpy()+1e-10
    keep=inside.any(axis=1)
    scores=np.array([(energy(a,b),energy(a[m],b)) for a,b,m in zip(s[keep],z[keep],inside[keep])])
    week=pd.to_datetime(r.t.to_numpy()[keep],unit="s",utc=True).strftime("%G-%V")
    groups_=pd.Series(scores[:,1]-scores[:,0]).groupby(week).agg(["sum","size"]).to_numpy()
    draws=groups_[np.random.default_rng(575).integers(len(groups_),size=(4000,len(groups_)))].sum(axis=1)
    ci=np.quantile(draws[:,0]/draws[:,1],[.025,.975])
    return dict(decision="geometry_diagnostic_only",origins=len(r),unsupported=int((~keep).sum()),
        real_outside=int((~real_ok).sum()),empirical_outside_probability=float(1-inside.mean()),
        common_scores=scores.mean(axis=0).tolist(),delta_ci=ci.tolist(),weeks=len(groups_))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("compare","restrict"))
    parser.add_argument("dest",type=Path)
    args=parser.parse_args()
    result=compare(args.dest) if args.mode=="compare" else restrict()
    (args.dest/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
