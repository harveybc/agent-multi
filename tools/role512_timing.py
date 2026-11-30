"""Conditional matched clocks for H6 USDJPY SELL timing. No 2024."""
import argparse
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from tools.role506_price_edge import cash
from tools.role509_refit import sha
from tools.role509_slot import replay
from tools.role511_paired import fit, fit_rows, signal

WEEK = 7*86400
MONDAY = 4*86400  # 1970-01-05 UTC


def schedules(weeks, sells, buys, candidates, strict):
    """Candidates map origin to (exposure in seconds from origin, net basis points)."""
    templates=[[t for t in sells if w<=t<w+WEEK] for w in weeks]
    pay=[]; mobile=set(); original=frozenset(t for group in templates for t in group)
    for perm in permutations(range(len(weeks))):
        calendar=[]
        for dst,src in enumerate(perm):
            if strict and len(templates[dst])!=len(templates[src]):
                break
            for t in templates[src]:
                new=t+weeks[dst]-weeks[src]
                if new not in candidates or candidates[new][0]!=candidates[t][0]:
                    break
                end=new+candidates[new][0]
                if any(new<=bx and bt<=end for bt,bx in buys):
                    break
                calendar.append(new)
            else:
                continue
            break
        else:
            calendar.sort()
            if any(t+candidates[t][0]>=u for t,u in zip(calendar,calendar[1:])):
                continue
            pay.append(sum(candidates[t][1] for t in calendar))
            mobile.update(original-set(calendar))
    if not pay:
        raise ValueError("identity schedule not feasible")
    actual=sum(candidates[t][1] for t in sorted(original))
    np.testing.assert_allclose(actual,pay[0],atol=1e-9)
    return actual,np.asarray(pay),len(original),len(mobile)


def opportunity(f,q,closures):
    t=pd.DatetimeIndex(pd.to_datetime(f.t,unit="s",utc=True))
    h=pd.Timedelta(hours=1)
    entry=t+pd.Timedelta(minutes=1); target=t+6*h
    i=q.index.searchsorted(target)
    ex=q.index[np.minimum(i,len(q)-1)]
    def day(x):
        return (x.tz_convert("America/New_York").tz_localize(None)-17*h).normalize()
    hour=t.dayofweek*24+t.hour
    ok=(hour>=33)&(hour<=99)&entry.isin(q.index)&(i<len(q))&(day(entry)==day(target))&(day(entry)==day(ex))
    span=np.zeros(len(t),bool)
    for (_,op),(cl,_) in zip(closures,closures[1:]):
        span|=(t>=pd.Timestamp(op)+12*h)&(ex<=pd.Timestamp(cl)-12*h)
    keep=np.flatnonzero(ok&span)
    o=q.loc[entry[keep]];e=q.iloc[i[keep]]
    _,_,sell,fee=cash("USDJPY",*[v.to_numpy() for v in (o.BidOpen,o.AskOpen,e.BidOpen,e.AskOpen)])
    dur=(ex[keep]-t[keep]).total_seconds().astype(int)
    return dict(zip(f.t.to_numpy()[keep],zip(dur,sell-fee,strict=True),strict=True))


def describe(records):
    rng=np.random.default_rng(512)
    n=np.array([r[2] for r in records])
    if not n.sum():
        return dict(sells=0,mobile=0)
    observed=sum(r[0] for r in records)
    clocks=np.array([r[1].mean() for r in records])
    null=sum(rng.choice(r[1],20000) for r in records)
    delta=np.array([r[0] for r in records])-clocks
    ii=rng.integers(len(n),size=(20000,len(n)))
    denom=n[ii].sum(axis=1)
    lo,hi=np.quantile(delta[ii].sum(axis=1)[denom>0]/denom[denom>0],[.025,.975])
    return dict(sells=int(n.sum()),mobile=sum(r[3] for r in records),net=observed/n.sum(),
                clock=clocks.sum()/n.sum(),edge=delta.sum()/n.sum(),ci_lo=lo,ci_hi=hi,
                null_p_ge=(1+(null>=observed-1e-9).sum())/(1+len(null)))


def run(a):
    sys.path.insert(0,str(a.src))
    import train_phase2_step3 as step
    mask=json.loads((a.models/"mask.json").read_text())
    recipe=json.loads((a.models/"recipe.json").read_text())
    cfg=json.loads((a.jobs/"usdjpy/run.json").read_text())
    path=a.bundle/"usdjpy.npz"
    assert sha(path)==mask["dataset"]==cfg["npz"] and sha(a.models/"recipe.json")==mask["recipe"]
    manifest=pd.read_csv(a.report/"511_paired/quote_manifest.csv")
    closures=json.loads(a.closures.read_text())
    with np.load(path) as z:
        ts=z["ts"]; utc=pd.to_datetime(ts,utc=True)
        assert ts.max()<pd.Timestamp("2024",tz="UTC").value
        avail=z["input_ok"]
        windows=step.slice_windows(z["windows"],list(z["names"]),mask["columns"])
        idx=np.flatnonzero(z["valid"]&(utc<pd.Timestamp("2023-07",tz="UTC")))
        use,(_,y)=fit_rows("USDJPY",utc[idx],z["y"][idx],manifest,a.cache,closures)
        train=idx[use]
    torch.set_num_threads(2)
    model=step.build_model(recipe,cfg["effective"],seed=7,device="cpu")
    def embed(ix):
        return np.concatenate([step.embed(model,model.loss.actor_network_params,
            torch.from_numpy(windows[ix[i:i+256]])).numpy() for i in range(0,len(ix),256)]).astype(float)
    x=embed(train)
    rows=[]; groups=[]; fits=[]; books=[]; hist={True:[],False:[]};scores=[]
    published=pd.read_csv(a.report/"511_paired/scores.csv.gz").query("asset=='USDJPY' and target=='executable'")
    old=pd.read_csv(a.report/"511_paired/ledger.csv").query("asset=='USDJPY' and target=='executable' and arm=='strong'")
    for year in range(2020,2024):
        pieces=[]
        for r in manifest.query("asset=='USDJPY' and year==@year and status==200").itertuples():
            file=a.cache/f"USDJPY-{year}-{r.week}.csv.gz"
            if sha(file)!=r.sha256:
                raise ValueError(str(file))
            d=pd.read_csv(file,usecols=["DateTime","BidOpen","AskOpen"])
            if len(d):
                pieces.append(d)
        q=pd.concat(pieces)
        q.index=pd.to_datetime(q.pop("DateTime"),format="%m/%d/%Y %H:%M:%S.%f",utc=True)
        q=q.loc[np.isfinite(q).all(axis=1)&(q.BidOpen>0)&(q.AskOpen>=q.BidOpen)].sort_index()
        assert q.index.is_unique
        for half in (1,2):
            key=f"{year}H{half}"
            start=pd.Timestamp(year,1 if half==1 else 7,1,tz="UTC"); stop=start+pd.DateOffset(months=6)
            test=np.flatnonzero(avail&(utc>=start)&(utc<stop))
            ref=key=="2023H2"
            if ref:
                f=published[["t","pred"]].copy()
                np.testing.assert_array_equal(f.t,ts[test]//10**9)
            else:
                sel=ts[train]+6*3600*10**9<start.value
                assert mask["spans"]["family_selection"]["last_ns"]+6*3600*10**9<start.value
                pred,state=fit(x[sel],y[sel],embed(test))
                f=pd.DataFrame(dict(t=ts[test]//10**9,pred=signal(pred)))
                ck=a.models/(key+".npz")
                np.savez_compressed(ck,**state)
                fits.append(dict(block=key,fit=sel.sum(),last_fit=str(utc[train[sel][-1]]),
                    first_origin=str(utc[test[0]]),last_origin=str(utc[test[-1]]),origins=len(f),head=sha(ck)))
            scores.append(f.assign(block=key))
            _,ledger=replay("USDJPY",f,q,closures,"strong")
            if ref:
                np.testing.assert_array_equal(ledger[["t","side"]],old[["t","side"]])
                np.testing.assert_allclose(ledger.net,old.net,atol=1e-9,rtol=0)
            if len(ledger):
                books.append(ledger.assign(block=key))
            candidates=opportunity(f,q,closures)
            sells=[];buys=[]
            for r in ledger.itertuples():
                end=pd.Timestamp(r.exit).value//10**9
                if r.side<0:
                    dur,net=candidates[r.t]
                    assert r.t+dur==end
                    np.testing.assert_allclose(net,r.net,rtol=0,atol=1e-9)
                    sells.append(r.t)
                else:
                    buys.append((r.t,end))
            first=(int(f.t.min())-MONDAY)//WEEK*WEEK+MONDAY
            weeks=list(range(first,int(f.t.max())+1,WEEK))
            for strict in (True,False):
                records=[]
                for j in range(0,len(weeks),4):
                    part=weeks[j:j+4]
                    r=schedules(part,sells,buys,candidates,strict)
                    records.append(r)
                    groups.append(dict(block=key,strict=strict,first_week=part[0],weeks=len(part),
                        n=r[2],mobile=r[3],permutations=len(r[1]),observed_bp=r[0],clock_bp=r[1].mean()))
                if not ref:
                    hist[strict].extend(records)
                rows.append(dict(block=key,strict=strict,**describe(records)))
            print(key,len(sells),"sales",flush=True)
    for strict,data in hist.items():
        rows.append(dict(block="historical_pooled",strict=strict,**describe(data)))
    a.out.mkdir(parents=True,exist_ok=True)
    for key,records in [("summary",rows),("strata",groups),("fits",fits)]:
        pd.DataFrame(records).to_csv(a.out/(key+".csv"),index=False)
    pd.concat(books).to_csv(a.out/"ledger.csv",index=False)
    pd.concat(scores).to_csv(a.out/"forecasts.csv.gz",index=False)
    (a.out/"mask.json").write_text(json.dumps(mask,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("src","jobs","bundle","cache","closures","report","models","out"):
        p.add_argument(k,type=lambda value: Path(value).resolve())
    run(p.parse_args())
