"""One quote per observed hour: paired H6 mixture assembly and validation."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance as w1

from tools.role574_segment_quotes import FIELDS, features, valid
from tools.role578_sequence import ROOT, attach, score
from tools.role585_mixture_excursions import (KINDS, SEEDS, assign, classify, equal_w1,
    excursions, fit_blocks, historical_draw, market_windows, original_bars, prepare, schedule)

ARMS=("original","continuous","continuous_placebo","real_priority")


def ownership(n,starts,real,real_first=False):
    starts,real=np.asarray(starts),np.asarray(real,dtype=bool)
    if len(real)!=len(starts) or np.any(starts<0) or np.any(starts+7>n) or np.any(np.diff(starts)<=0):
        raise ValueError("invalid origin sequence")
    owner=np.full(n,-1,int)
    order=np.argsort(~real,kind="stable") if real_first else np.arange(len(real))
    for j in order:
        part=owner[starts[j]:starts[j]+7]
        part[part<0]=j
    return owner


def render(base,donors,owner,starts,donor_rows,anchor):
    si=np.full(len(base),-1,int)
    use=(owner>=0)&(donor_rows[owner]>=0)
    si[use]=donor_rows[owner[use]]+np.flatnonzero(use)-starts[owner[use]]
    if np.any(si[use]<1) or np.any(si[use]>=len(donors)):
        raise ValueError("invalid donor including predecessor")
    # Rebase a whole uninterrupted source run once, not every candle.
    change=(use[1:]!=use[:-1])|(use[1:]&(np.diff(si)!=1))
    edges=np.r_[0,np.flatnonzero(change)+1,len(base)]
    out=base.copy()
    for i,j in zip(edges,edges[1:]):
        last=out[i-1,3] if i else anchor
        if use[i]:
            k=si[i]
            out[i:j]=donors[k:k+j-i]*(last/donors[k-1,3])
        elif i:
            out[i:j]=base[i:j]*(last/base[i-1,3])
    return out,si


def geometry(q,si,clock):
    mid=(q[:,0]+q[:,4])/2
    hour=np.diff(clock)==3600
    ret=np.diff(np.log(mid))
    pairs=hour[1:]&hour[:-1]
    use=si>=0
    joins=hour&((use[1:]!=use[:-1])|(use[1:]&(np.diff(si)!=1)))
    def stats(x):
        return np.quantile(x,[.5,.95]).tolist() if len(x) else []
    return dict(joins=int(joins.sum()),join_abs_gap_bp=stats(1e4*abs(np.log(q[1:,0]/q[:-1,3]))[joins]),
                join_open_spread_bp=stats((1e4*(q[:,4]-q[:,0])/mid)[1:][joins]),
                lag1=[float(np.corrcoef(x[1:][pairs],x[:-1][pairs])[0,1]) for x in (ret,abs(ret))])


def assemble(dest):
    train,h,th,fit,regime,_,trans=prepare()
    parent=dest.parent/"583-window-mixture"
    meta=json.loads((ROOT/"583_window_mixture/583.json").read_text())
    pkt=parent/"returns.npz"
    assert hashlib.sha256(pkt.read_bytes()).hexdigest()==meta["packet_sha256"]
    with np.load(pkt) as d:
        archived,truth,t=d["move"],d["truth"],d["t"]
    ref=market_windows(h,[2021])
    np.testing.assert_array_equal(ref.t,t)
    clock=h.index.as_unit("s").asi8
    old=market_windows(train,range(2018,2021)).query("past").copy()
    tr=train.to_numpy()
    old=attach(old,(tr[:,0]+tr[:,4])/2)
    cuts=old.vol.quantile([1/3,2/3]).to_numpy()
    ids,_=fit_blocks(train,th)
    old=old.assign(kind=classify(ids,old.row.to_numpy()),move=old.row)
    pools={(hour,k):s.row.to_numpy() for (hour,k),s in old.groupby(["hour","kind"])}
    obs=h.to_numpy()
    expected=excursions(obs,ref.row.to_numpy())
    ref=attach(ref,(obs[:,0]+obs[:,4])/2)
    starts=ref.row.to_numpy()
    win=starts[:,None]+np.arange(7)
    np.testing.assert_equal(np.diff(clock[win]),3600)
    need=np.array([meta["quotas"][k] for k in KINDS])
    runs,moves=[],[]
    for j,seed in enumerate(SEEDS):
        anchor=train.BidClose.iloc[-1]
        base,blocks=original_bars(schedule(fit,regime,trans,len(h),seed),anchor,len(h))
        chosen=assign((classify(blocks,starts)=="crossing").astype(int),need,seed+58300)
        re=chosen>=2
        ix=np.flatnonzero(re)
        rng=np.random.default_rng(seed+58301)
        sampled=np.array([rng.choice(pools[(hour,KINDS[k])]) for hour,k in zip(ref.hour.to_numpy()[ix],chosen[ix])])
        all_real=historical_draw(old,ref,seed).move.to_numpy(int)
        base_m=excursions(base,starts)[:,0]
        independent=np.stack([base_m.copy(),base_m.copy()])
        independent[0,re]=excursions(tr,sampled)[:,0]
        independent[1,re]=excursions(tr,all_real[re])[:,0]
        np.testing.assert_allclose(independent,archived[j,1:3],rtol=0,atol=1e-9)
        np.testing.assert_allclose(base_m,archived[j,0],rtol=0,atol=1e-9)
        rows=np.full(len(ref),-1,int)
        rows[re]=sampled
        owner=ownership(len(h),starts,re)
        geom,ext,intact,frames={},{},{},{}
        saved={"clock":clock,"reference":obs}
        for arm in ARMS:
            use_rows=rows if arm!="continuous_placebo" else np.where(re,all_real,-1)
            if arm=="original":
                bars,si=base,np.full(len(h),-1)
            else:
                winners=ownership(len(h),starts,re,True) if arm=="real_priority" else owner
                bars,si=render(base,tr,winners,starts,use_rows,anchor)
            assert valid(pd.DataFrame(bars,columns=FIELDS)).all()
            frames[arm]=attach(ref,(bars[:,0]+bars[:,4])/2)
            geom[arm]=geometry(bars,si,clock)
            if arm!="original":
                same=np.where(re[:,None],si[win]==use_rows[:,None]+np.arange(7),si[win]==-1).all(axis=1)
                intact[arm]=[int((same&(chosen==k)).sum()) for k in range(4)]
            e=excursions(bars,starts)
            ext[arm]=equal_w1(e[:,1:].T,expected[:,1:].T).tolist()
            if arm in ("original","continuous"):
                saved[arm]=bars
        np.savez_compressed(dest/f"tape_{seed}.npz",**saved)
        s,c=score(ref,frames,cuts)
        runs.append(dict(seed=seed,scores=s,coverage=c,geometry=geom,excursion_w1_bp=ext,intact=intact))
        moves.append(np.stack([frames[k].move for k in ARMS]+[independent[0]]))
    np.savez_compressed(dest/"moves.npz",x=np.stack(moves),t=t,y=truth)
    return dict(decision="assembled",bars=len(h),origins=len(ref),runs=runs,quotas=need.tolist(),
                real_geometry=geometry(obs,np.full(len(h),-1),clock),
                tape_sha={str(seed):digest(dest/f"tape_{seed}.npz") for seed in SEEDS},
                move_sha=digest(dest/"moves.npz"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def indicator_job(args):
    src,seed,sha=args
    path=src/f"tape_{seed}.npz"
    assert digest(path)==sha
    with np.load(path) as pack:
        clock=pd.to_datetime(pack["clock"],unit="s",utc=True)
        frames={}
        for arm in ("reference","original","continuous"):
            q=pd.DataFrame(pack[arm],index=clock,columns=FIELDS)
            f=features(q)
            if arm!="reference":
                n=len(q)//2
                np.testing.assert_allclose(features(q.iloc[:n]),f.iloc[:n],rtol=0,atol=0,equal_nan=True)
            frames[arm]=f
    good=np.logical_and.reduce([np.isfinite(v).all(axis=1) for v in frames.values()])
    real=frames["reference"][good]
    iqr=real.quantile(.75)-real.quantile(.25)
    assert len(iqr)==66 and (iqr>0).all()
    return dict(seed=seed,finite=int(good.sum()),w1_iqr={arm:{
        col:w1(real[col],frames[arm].loc[good,col])/iqr[col] for col in real}
        for arm in ("original","continuous")})


def indicators(dest):
    src=dest.parent/"586-continuous-tape"
    meta=json.loads((src/"result.json").read_text())
    with ProcessPoolExecutor(max_workers=4) as pool:
        runs=list(pool.map(indicator_job,[(src,s,meta["tape_sha"][str(s)]) for s in SEEDS]))
    return dict(decision="indicators_checked",runs=runs)


def weeks(dest):
    src=dest.parent/"586-continuous-tape"
    meta=json.loads((src/"result.json").read_text())
    assert digest(src/"moves.npz")==meta["move_sha"]
    with np.load(src/"moves.npz") as d:
        x,y,t=d["x"],d["y"],pd.to_datetime(d["t"],unit="s",utc=True)
    def delta(ix):
        a=equal_w1(x[:,:,ix],y[ix])
        return np.median(a[:,1,None]-a[:,[0,4,2]],axis=0)
    keys=t.strftime("%G-%V")
    blocks=[np.flatnonzero(keys==k) for k in np.unique(keys)]
    rng=np.random.default_rng(588)
    boot=[delta(np.concatenate([blocks[k] for k in rng.integers(len(blocks),size=len(blocks))]))
          for _ in range(1000)]
    return dict(decision="research_only",vs=["original","window_mixture","continuous_placebo"],
                median_delta=delta(np.arange(len(t))).tolist(),weeks=len(blocks),
                ci95=np.quantile(boot,[.025,.975],axis=0).T.tolist())


if __name__=="__main__":
    dest=Path(sys.argv[2])
    result={"assemble":assemble,"indicators":indicators,"weeks":weeks}[sys.argv[1]](dest)
    (dest/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
