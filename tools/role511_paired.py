"""Matched H6 target intervention. No fitting on the July-December 2023 monitor."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from tools.role506_price_edge import cash, read_quotes
from tools.role509_refit import sha, cuts
from tools.role509_slot import replay


def targets(asset, seasonal, b0, a0, b1, a1):
    gross,buy,sell,fee = cash(asset,b0,a0,b1,a1)
    econ = np.column_stack((buy-fee,sell-fee))
    # Substitute only the mid-price move. Keep identical realized execution frictions.
    season_bp = 1e4*seasonal/((a0+b0)/2)
    diff = season_bp-gross
    return econ+np.column_stack((diff,-diff)),econ


def signal(scores):
    buy,sell = np.asarray(scores).T
    if not np.isfinite(scores).all():
        raise ValueError("non-finite score")
    return np.select([(buy>0)&(buy>sell),(sell>0)&(sell>buy)],[buy,-sell],0.)


def fit(x,y,x_test):
    mean=x.mean(axis=0)
    sd=x.std(axis=0)
    sd=np.where(sd>1e-8,sd,1)
    a=(x-mean)/sd
    ym=y.mean(axis=0)
    w=np.linalg.solve(a.T@a+np.eye(a.shape[1])*(.01*len(a)),a.T@(y-ym))
    return ((x_test-mean)/sd)@w+ym,dict(mean=mean,sd=sd,w=w,intercept=ym)


def fit_rows(asset,ts,seasonal,manifest,cache,closures):
    pieces=[]
    for row in manifest.query("asset==@asset and status==200").itertuples():
        if row.year==2023 and row.week>27:
            continue
        file=cache/f"{asset}-{row.year}-{row.week}.csv.gz"
        if sha(file)!=row.sha256:
            raise ValueError(str(file))
        frame=pd.read_csv(file,usecols=["DateTime","BidOpen","AskOpen"])
        if frame.empty:
            continue
        frame=frame.loc[np.isfinite(frame.BidOpen)&np.isfinite(frame.AskOpen)&
                        (frame.BidOpen>0)&(frame.AskOpen>=frame.BidOpen)]
        frame.index=pd.to_datetime(frame.pop("DateTime"),format="%m/%d/%Y %H:%M:%S.%f",utc=True)
        pieces.append(frame)
    q=pd.concat(pieces).sort_index()
    if not q.index.is_unique:
        raise ValueError("duplicate quote timestamps")
    entry=ts+pd.Timedelta(minutes=1)
    end=ts+pd.Timedelta(hours=6)
    hour=ts.dayofweek*24+ts.hour
    def day(t):
        return (t.tz_convert("America/New_York").tz_localize(None)-pd.Timedelta(hours=17)).normalize()
    ok=(hour>=33)&(hour<=99)&(day(entry)==day(end))&entry.isin(q.index)&end.isin(q.index)
    # Earlier than the explicit calendar, reject labels within 12h of long quote breaks.
    gap=np.flatnonzero((q.index[1:]-q.index[:-1])>pd.Timedelta(hours=12))
    h=pd.Timedelta(hours=12)
    cutoff=pd.Timestamp(closures[0][0])
    calendar=np.asarray(ts<cutoff)
    for i in gap:
        calendar &= ~((ts<cutoff)&(end>=q.index[i]-h)&(ts<=q.index[i+1]+h))
    for (_,op),(stop,_) in zip(closures,closures[1:]):
        calendar |= (ts>=pd.Timestamp(op)+h)&(end<=pd.Timestamp(stop)-h)
    use=np.flatnonzero(ok&calendar)
    o=q.loc[entry[use]];e=q.loc[end[use]]
    return use,targets(asset,seasonal[use],*[v.to_numpy() for v in (o.BidOpen,o.AskOpen,e.BidOpen,e.AskOpen)])


def run(a):
    sys.path.insert(0,str(a.src))
    import train_phase2_step3 as step
    manifest=pd.read_csv(a.cache/"manifest.csv")
    reference=pd.read_csv(a.report/"506_h6_price/quotes.csv")
    saved=pd.read_csv(a.report/"509_refit/slot.csv")
    closures=json.loads(a.closures.read_text())
    torch.set_num_threads(2)
    a.out.mkdir(parents=True,exist_ok=True)
    a.models.mkdir(parents=True,exist_ok=True)
    results=[];sources=[];logs=[];forecasts=[];pairs=[]
    for asset in ("NZDUSD","USDCHF","USDJPY"):
        k=asset.lower()
        job=a.jobs/k
        recipe=json.loads((job/"selected.json").read_text())
        config=json.loads((job/"run.json").read_text())
        path=a.bundle/(k+".npz")
        assert sha(path)==config["npz"]
        with np.load(path) as z:
            ts=z["ts"]
            indices=cuts(ts,z["valid"])["refit"]
            use,labels=fit_rows(asset,pd.to_datetime(ts[indices],utc=True),z["y"][indices],manifest,a.cache,closures)
            train=indices[use]
            test=np.flatnonzero(z["input_ok"]&(ts>=pd.Timestamp("2023-07",tz="UTC").value))
            assert ts[train].max()+pd.Timedelta(hours=6).value<ts[test].min()
            windows=step.slice_windows(z["windows"],list(z["names"]),recipe["list"]["columns"])
        model=step.build_model(recipe,config["effective"],seed=7,device="cpu")
        def encode(ix):
            return np.concatenate([step.embed(model,model.loss.actor_network_params,
                torch.from_numpy(windows[ix[i:i+256]])).numpy() for i in range(0,len(ix),256)]).astype(float)
        x=encode(train);xt=encode(test)
        q,_=read_quotes(asset,a.monitor_cache,reference)
        origin=ts[test]//10**9
        baseline=pd.read_csv(job/"forecasts.csv")
        np.testing.assert_array_equal(origin,baseline.t)
        weeks=pd.Index(pd.to_datetime(origin,unit="s",utc=True).strftime("%G-%V")).unique()
        weekly={}
        for arm,y in zip(("seasonal","executable"),labels,strict=True):
            values,state=fit(x,y,xt)
            dest=a.models/f"{k}-{arm}.npz"
            np.savez_compressed(dest,**state)
            f=pd.DataFrame(dict(t=origin,pred=signal(values)))
            forecasts.append(f.assign(asset=asset,target=arm,buy=values[:,0],sell=values[:,1]))
            for gate in ("all","strong"):
                row,ledger=replay(asset,f,q,closures,gate)
                results.append(dict(**row,target=arm,net_sum_bp=ledger.net.sum() if len(ledger) else 0.))
                if len(ledger):
                    o=q.loc[pd.to_datetime(ledger.entry,utc=True)]
                    e=q.loc[pd.to_datetime(ledger.exit,utc=True)]
                    _,b,s,fee=cash(asset,*[v.to_numpy() for v in (o.BidOpen,o.AskOpen,e.BidOpen,e.AskOpen)])
                    np.testing.assert_allclose(np.where(ledger.side>0,b,s)-fee,ledger.net,rtol=0,atol=1e-9)
                    results[-1].update(same_times_always_buy_bp=(b-fee).mean(),
                                       same_times_always_sell_bp=(s-fee).mean())
                    logs.append(ledger.assign(target=arm))
                    s=ledger.groupby(pd.to_datetime(ledger.t,unit="s",utc=True).dt.strftime("%G-%V")).net.sum()
                else:
                    s=pd.Series(dtype=float)
                weekly[arm,gate]=s.reindex(weeks,fill_value=0.).to_numpy()
            sources.append(dict(asset=asset,target=arm,dataset=sha(path),recipe=sha(job/"selected.json"),
                n_original_fit=len(indices),n_matched_fit=len(train),first_fit=str(pd.Timestamp(ts[train[0]],tz="UTC")),
                last_fit=str(pd.Timestamp(ts[train[-1]],tz="UTC")),features=windows.shape[-1],embedding=x.shape[1],
                forecast_origins=len(test),nop_origins=int((f.pred==0).sum()),head_sha=sha(dest)))
        for gate in ("all","strong"):
            # Include zero-exposure weeks. This compares the two policies on a common time base.
            delta=weekly["executable",gate]-weekly["seasonal",gate]
            rng=np.random.default_rng(511)
            lo,hi=np.quantile(rng.choice(delta,(10000,len(delta))).mean(axis=1),[.025,.975])
            pairs.append(dict(asset=asset,gate=gate,weeks=len(delta),delta_bp_week=delta.mean(),lo=lo,hi=hi))
            old,_=replay(asset,baseline,q,closures,gate)
            ref=saved.query("asset==@asset and arm==@gate").iloc[0]
            assert old["trades"]==ref.trades
            np.testing.assert_allclose(old["net_bp_per_trade"],ref.net_bp_per_trade,rtol=0,atol=1e-9)
        print(asset,len(train),"paired target fits complete",flush=True)
    for name,rows in [("results",results),("lineage",sources),("paired_weeks",pairs)]:
        pd.DataFrame(rows).to_csv(a.out/(name+".csv"),index=False)
    pd.concat(forecasts).to_csv(a.out/"scores.csv.gz",index=False)
    pd.concat(logs).to_csv(a.out/"ledger.csv",index=False)
    manifest.to_csv(a.out/"quote_manifest.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("src","jobs","bundle","cache","monitor_cache","closures","report","models","out"):
        p.add_argument(k,type=lambda v:Path(v).resolve())
    run(p.parse_args())
