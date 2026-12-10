"""D5 evidence on strict E0/E1. Cannot authorize B0, a restore or publication."""
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
from datetime import date
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from tools import role621_epoch as native
from tools.role631_books import ROLES, ROOT, PARENT, BUNDLE, HISTORY, assemble, checked, digest, read, summarize
from tools.role634_barrier import CheckpointRef, Plateau
from tools.role635_folds import key, publish, PINS
from tools.role620_h4_manifest import MON, FIT, file_sha
from tools.role637_selector import observe


def bind(r,y,e,role,ref,arc):
    if (r["years"],r["epoch"],r["seed"],r["role"])!=(y,e,7,role):raise ValueError("mixed epoch or role")
    if r["initial"]!=arc["init"] or r["contract"]!=ref["contract"]:raise ValueError("unbound model")
    if e and (r["checkpoint"]!=ref["checkpoint"] or r["steps"]!=arc["epoch_batches"]
              or r["visits"]!=arc["train_rows"]):raise ValueError("incomplete or wrong epoch")
    if not e and (r["steps"] or r["visits"] or r["gradient_samples"] is not None):raise ValueError("trained E0")


def weekly(t,eq,interval):
    if len(t)!=len(eq) or (np.diff(t)<=0).any() or (eq<=0).any():raise ValueError("unusable equity")
    marks=pd.Series(eq,index=pd.to_datetime(t,utc=True))
    start,end=map(lambda d:pd.Timestamp(d,tz="UTC"),interval)
    edges=pd.date_range(start,end,freq="W-MON").union(pd.DatetimeIndex([end]))
    edges=edges[edges>start]
    # Last observed mark strictly before each Monday; the prior close carries across empty weeks.
    ix=marks.index.searchsorted(edges,side="left")-1
    closes=np.where(ix>=0,eq[np.maximum(ix,0)],eq[0])
    if not np.isclose(closes[-1],eq[-1],atol=1e-7,rtol=0):raise ValueError("outside split")
    rr=np.diff(np.r_[eq[0],closes])/np.r_[eq[0],closes[:-1]]
    sd=rr.std(ddof=1) if len(rr)>1 else 0
    return dict(weekly_sharpe=float(np.sqrt(52)*rr.mean()/sd) if sd>0 else None,
                weekly_returns=rr.tolist(),equity_sha256=digest(eq))


def account_pair(pair):
    y,e=pair;t=T[T>=FIT] if y==4 else T
    native.TS=t;values=[];means=[];roles={}
    ref=BOOKS[str(y)]["strict"];q=ref["quartet"]
    for role in ROLES:
        p=DEST/f"{role}-{y}-{e}.json";r=read(p)
        arc=next(a for a in ACCEPT if a["contract"]["role"]==role and a["contract"]["years"]==y)
        bind(r,y,e,role,q[role],arc)
        if not e:checked(p.with_suffix(".pt"),r["checkpoint"])
        checked(p.with_suffix(".npz"),r["bank"])
        with np.load(p.with_suffix(".npz")) as z:
            np.testing.assert_array_equal(z["time"],t);values.append(z["scores"]);means.append(z["means"])
        if e and digest(values[-1][t<MON])!=arc["score_hash"]:raise ValueError("foreign weights or scores")
        roles[role]=r
    splits=native_books(t,values,means,ref["splits"],REAL if y==4 else JOINED,REAL,RISK,bool(e))
    return y,e,dict(years=y,epoch=e,seed=7,roles=roles,splits=splits,
                    quartet=key({r:roles[r]["checkpoint"] for r in ROLES}))


def native_books(t,values,means,references,fit_market,monitor_market,risk,require_identical):
    native.TS=t
    splits={}
    for s,market in (("fit",fit_market),("monitor",monitor_market)):
        original=references[s];interval=original["interval"];want=t[t<MON] if s=="fit" else t[t>=MON]
        v=market.inputs;mask=np.isin(v.row_ts_ns,want)
        np.testing.assert_array_equal(v.row_ts_ns[mask],want)
        market.inputs=replace(v,valid=mask)
        observed=[];trades=[];sides={};extra={}
        def trace(ts,eq):extra.update(weekly(ts,eq,interval))
        book=native.account(market,risk,interval,values,means,sides,trades,observed,trace)
        if extra["equity_sha256"]!=book["equity_sha256"]:raise ValueError("different equity series")
        if trades:_,costs=summarize(trades,book["net_usd"])
        elif book["entries"]==0 and book["net_usd"]==0:costs=dict(ledger_sha256=key([]))
        else:raise ValueError("unbalanced ledger")
        book.update(**costs,input_clock=digest(want),consulted_clock=digest(np.asarray(observed,np.int64)))
        if any(book[k]!=original[k] for k in ("input_clock","consulted_clock")) or (require_identical and book!=original):
            raise ValueError("native account mismatch")
        days=(date.fromisoformat(interval[1])-date.fromisoformat(interval[0])).days
        splits[s]=dict(**book,weekly_sharpe=extra["weekly_sharpe"],weekly_returns=extra["weekly_returns"],
                       sides=sides,entries_week=7*book["entries"]/days,return_pct=book["net_usd"]/100,
                       annual_pp=100*((1+book["net_usd"]/10000)**(365.2425/days)-1))
    return splits


def main(dest,base):
    global DEST,T,REAL,JOINED,RISK,BOOKS,ACCEPT
    DEST=dest;data=base/"data"
    for f,h in PINS.items():checked(data/f,h)
    checked(data/"RISK.json",read(data/"strict-labels/LABELS.json")["risk_sha256"]);RISK=read(data/"RISK.json")
    source=read(ROOT/"docs/work_plan/634_strict_account_selector/RESULT.json")
    BOOKS=source["books"]
    for y,b in BOOKS.items():
        if key(b["strict"])!=source["checks"][y]["strict_replay_seal"]:raise ValueError("account seal")
    ACCEPT=read(ROOT/"docs/work_plan/633_strict_contract/ACCEPT.json")["results"]
    checked(HISTORY/"CLOSURES.json",PINS["prefix-closures.json"]);checked(PARENT/"data/closures.json",PINS["common-closures.json"])
    with np.load(data/"mask.npz") as z:T=z["time"][~z["affected"]]
    if digest(T)!=ACCEPT[0]["contract"]["clock"]:raise ValueError("opportunity clock")
    effective=dict(model=read(data/"MODEL_CONFIG.json"),risk=RISK,learning=dict(
        optimizer="AdamW",batch=512,lr=.0003,weight_decay=.001),source_hashes=PINS,
        logger_sha256=file_sha(Path(__file__)),account_sha256=file_sha(Path(native.__file__)))
    publish(dest/"effective.json",effective)
    JOINED,REAL=assemble(PARENT,BUNDLE,HISTORY);runs={4:{},8:{}}
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("fork")) as pool:
        for y,e,row in pool.map(account_pair,[(y,e) for y in runs for e in (0,1)]):runs[y][e]=row
    for y,records in runs.items():
        d=dest/f"h{y}";d.mkdir(exist_ok=True);curve=[];parent=None;gate=Plateau();history={}
        mods,opts=([CheckpointRef(records[0]["roles"][r]) for r in ROLES] for _ in range(2))
        for e,row in sorted(records.items()):
            ss=row["splits"];m=ss["monitor"];q=row["roles"]
            for r,model,opt in zip(ROLES,mods,opts):
                for ref in (model,opt):ref.epoch=e;ref.checkpoint=q[r]["checkpoint"]
            decision=observe(gate,mods,opts,e,m["annual_pp"],m["entries_week"],row["quartet"],history)
            if e==1 and decision["event"]!="champion":raise ValueError("does not reproduce E1 selection")
            row.update(previous=parent,selector=decision,
                effective_config=key(effective),pins=PINS)
            publish(d/f"epoch-{e}.json",row);parent=key(row)
            curve.append(dict(epoch=e,train_pp=ss["fit"]["annual_pp"],monitor_pp=m["annual_pp"],
                         train_entries_week=ss["fit"]["entries_week"],monitor_entries_week=m["entries_week"]))
        with (d/"curve.csv").open("w") as f:
            w=csv.DictWriter(f,fieldnames=curve[0]);w.writeheader();w.writerows(curve)
        subprocess.run([sys.executable,"-m","tools.role618_curve_review",str(d/"curve.csv"),str(d/"review"),
                        "--stop","interrupted"],check=True)
        publish(d/"stop.json",dict(scope="NON_GOVERNING",cause="predeclared_fixture_E0_E1_only",last=parent,
                convergence=read(d/"review/curve_review.json")["shape"],B0_dispatched=False))


if __name__=="__main__":main(*map(Path,sys.argv[1:]))
