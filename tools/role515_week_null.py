"""Paired-week conditional label randomization of archived USDJPY SELL ridge fits."""
import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tools.role509_refit import sha
from tools.role511_paired import fit
from tools.role512_timing import MONDAY,WEEK
from tools.role513_rank import cells
from tools.role514_fit_rank import load_fit_archive,verify_fit

REPS=999


def week_pairs(frame):
    groups=[]
    for _,g in frame.groupby(["block","cluster"]):
        weeks={}
        for row in g.itertuples():
            week,hour=divmod((row.t-MONDAY)//3600,168)
            d=weeks.setdefault(week,{})
            if hour in d: raise ValueError("duplicate week/hour")
            d[hour]=row.Index
        best=-1
        for order in permutations(sorted(weeks)):
            pairs=list(zip(order[::2],order[1::2]))
            n=sum(len(weeks[i].keys() & weeks[j].keys()) for i,j in pairs)
            if n>best:
                best=n; selected=pairs
        for i,j in selected:
            i,j=sorted((i,j))
            common=sorted(weeks[i].keys() & weeks[j].keys())
            if common:
                groups.append((i,j,[weeks[i][h] for h in common],[weeks[j][h] for h in common]))
    return groups


def cell_index(frame):
    ids=[g.index.to_numpy() for _,g in frame.groupby(["block","cluster","hour"]) if len(g)>1]
    if not ids: raise ValueError("no comparable cells")
    index=np.full((len(ids),max(map(len,ids))),-1)
    for i,rows in enumerate(ids): index[i,:len(rows)]=rows
    return index


def spread(index,scores,y):
    s=scores[index]; v=y[index]
    live=(index>=0)[:,:,None]
    top=np.where(live,s,-np.inf).max(axis=1,keepdims=True)
    bottom=np.where(live,s,np.inf).min(axis=1,keepdims=True)
    def extreme(bound):
        group=live&(s==bound)
        return (group*v).sum(axis=1)/group.sum(axis=1)
    # Uninformative cells do not contribute, as in 513.
    return np.nanmean(np.where((top!=bottom)[:,0],extreme(top)-extreme(bottom),np.nan),axis=0)


def null_summary(real,draws):
    lo,hi=np.quantile(draws,[.025,.975])
    return dict(real=float(real),null_median=np.median(draws),null_lo=lo,null_hi=hi,
                p_ge=(1+np.count_nonzero(draws>=real))/(len(draws)+1))


def run(a):
    fits,time,x,y,df,model,step,windows,ts=load_fit_archive(a)
    old=pd.read_csv(a.report/"514_fit_rank/fit_vs_forward.csv").set_index(["head","scope"])
    origins=pd.read_csv(a.report/"512_timing/forecasts.csv.gz")
    monitor=pd.read_csv(a.report/"513_rank/opportunities.csv.gz")
    rows=[]; pair_log=[];draw_log=[]
    for k,r in fits.iterrows():
        cutoff=pd.Timestamp(int(k[:4]),1 if k.endswith("H1") else 7,1,tz="UTC")
        use=time+pd.Timedelta(hours=6)<cutoff
        full=df.loc[use].copy()
        ck=a.models/(k+".npz")
        assert use.sum()==r.fit and sha(ck)==r["head"]
        with np.load(ck) as state:
            pf,_=verify_fit(x[use],y[use],state)
        full_c=cells(full.assign(score=pf[:,1]))
        np.testing.assert_allclose((full_c.high-full_c.low).mean(),old.loc[(k,"fit"),"delta"],atol=1e-8)
        pairs=week_pairs(full)
        left=np.concatenate([a for _,_,a,_ in pairs])
        right=np.concatenate([b for _,_,_,b in pairs])
        idx=np.r_[left,right]; n=len(idx); half=len(left)
        assert len(set(idx))==n and np.all(use[idx])
        np.testing.assert_array_equal(df.hour.to_numpy()[left],df.hour.to_numpy()[right])
        local=df.iloc[idx].reset_index(drop=True)
        take=cell_index(local)
        # Predict all original monitor origins to preserve 512's batch boundaries.
        f=origins.query("block==@k")
        j=ts.get_indexer(pd.to_datetime(f.t,unit="s",utc=True))
        assert (j>=0).all()
        xf=np.concatenate([step.embed(model,model.loss.actor_network_params,
            torch.from_numpy(windows[j[i:i+256]])).numpy() for i in range(0,len(j),256)]).astype(float)
        m=monitor.query("block==@k").reset_index(drop=True)
        subset=pd.Index(f.t).get_indexer(m.t)
        assert (subset>=0).all()
        xf=xf[subset]; mt=cell_index(m)
        with np.load(ck) as st:
            check=((xf-st["mean"])/st["sd"])@st["w"]+st["intercept"]
        np.testing.assert_allclose(check[:,1],m.score,rtol=1e-8,atol=1e-8)
        xx=x[idx]; yy=y[idx]; mu=xx.mean(axis=0); sd=xx.std(axis=0); sd=np.where(sd>1e-8,sd,1.)
        z=(xx-mu)/sd; zf=(xf-mu)/sd
        # Fixed design; solve once, apply the same ridge map to every pair of targets.
        solve=np.linalg.solve(z.T@z+np.eye(z.shape[1])*(.01*n),z.T)
        intercept=yy.mean(axis=0)
        signs=[]
        for wi,wj,li,ri in pairs:
            flips=np.random.default_rng(np.random.SeedSequence([515,wi,wj])).integers(2,size=REPS,dtype=np.int8)
            signs.append(flips)
            pair_log.append(dict(head=k,week_left=wi,week_right=wj,common_hours=len(li)))
        coins=np.stack(signs); lengths=np.array([len(li) for _,_,li,_ in pairs])
        fit_delta=[]; out_delta=[]; moved=[]
        for first in range(0,REPS+1,24):
            ids=np.arange(first,min(REPS+1,first+24))
            flip=np.repeat(coins[:,np.maximum(ids-1,0)].astype(bool)&(ids>0),lengths,axis=0)
            src=np.arange(half)[:,None]+half*flip
            both=yy[np.vstack([src,(src+half)%n])]
            weights=solve@(both-intercept).reshape(n,-1)
            def predict(design):
                return (design@weights).reshape(len(design),len(ids),2)+intercept
            tr=predict(z); fw=predict(zf)
            if first==0:
                direct,_=fit(xx,yy,xf)
                np.testing.assert_allclose(fw[:,0],direct,rtol=1e-8,atol=1e-8)
                np.testing.assert_array_equal(both[:,0],yy)
            fit_delta.extend(spread(take,tr[:,:,1],both[:,:,1]))
            out_delta.extend(spread(mt,fw[:,:,1],m.net.to_numpy()[:,None]))
            moved.extend(flip.mean(axis=0))
        if not np.isfinite([fit_delta,out_delta,moved]).all(): raise ValueError("undefined statistics")
        d=pd.DataFrame(dict(head=k,replica=np.arange(REPS+1),fit=fit_delta,forward=out_delta,moved=moved))
        draw_log.append(d)
        # Secondary sensitivity: no training trajectory keeps its original week.
        swapped=np.roll(yy,half,axis=0)
        sw,_=fit(xx,swapped,np.vstack((xx,xf)))
        all_swapped=dict(fit=spread(take,sw[:n,1:2],swapped[:,1:2])[0],
                         forward=spread(mt,sw[n:,1:2],m.net.to_numpy()[:,None])[0])
        for split in ("fit","forward"):
            vals=d[split].to_numpy()
            rows.append(dict(head=k,scope=split,full_rows=len(full),matched_rows=n,pairs=len(pairs),
                mean_moved=d.moved.iloc[1:].mean(),all_swapped=all_swapped[split],**null_summary(vals[0],vals[1:])))
        print(k,n,len(pairs),"complete",flush=True)
    draws=pd.concat(draw_log)
    joint=draws.groupby("replica")[["fit","forward"]].median()
    for split in joint:
        v=joint[split].to_numpy()
        swapped_median=np.median([r["all_swapped"] for r in rows if r["scope"]==split])
        rows.append(dict(head="joint_median",scope=split,all_swapped=swapped_median,**null_summary(v[0],v[1:])))
    a.out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out/"summary.csv",index=False)
    draws.to_csv(a.out/"draws.csv.gz",index=False)
    pd.DataFrame(pair_log).to_csv(a.out/"pairs.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("src","jobs","bundle","cache","closures","report","models","out"):
        p.add_argument(name,type=lambda v:Path(v).resolve())
    run(p.parse_args())
