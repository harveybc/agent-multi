"""Six independent continuous accounts on a sealed pre-cutoff parity tape."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from tools import role621_epoch as native
from tools.role631_books import ROLES,ROOT,PARENT,BUNDLE,HISTORY,assemble,checked,digest,read,summarize
from tools.role635_folds import ARMS,WEEKS,SCOPE,key,publish,PINS


def replay(pair):
    y,arm=pair
    folder=DEST/f"h{y}";p=read(folder/"package.json");package=key(p)
    if p["scope"]!=SCOPE or p["years"]!=y or p["roles"].keys()!=set(ROLES): raise ValueError("bad role package")
    expected=REFERENCE[str(y)]["strict"]["quartet"]
    for role,q in expected.items():
        if any(p["roles"][role][k]!=v for k,v in q.items()): raise ValueError("unexpected quartet")
    for k,v in p["controller"].items(): checked(ROOT/k,v)
    if p["risk"]!=RISK_PIN: raise ValueError("risk mismatch")
    weeks=[];seen=[];values=[[] for _ in ROLES];means={};projections={}
    for i in (0,1):
        grant=read(folder/f"cut-{i+1}.json")
        if grant["active"][arm]!=package or (i and grant["predecessor"]!=key(read(folder/"cut-1.json"))):
            raise ValueError("cut/package mismatch")
        lo,hi=[pd.Timestamp(d,tz="UTC").value for d in WEEKS[i:i+2]]
        t=T[(T>=lo)&(T<hi)]
        if not len(t): raise ValueError("missing strict witness ticks")
        weeks.append(len(t));seen.extend(t)
        for j,role in enumerate(ROLES):
            with np.load(DEST/f"{role}-{y}-{arm}-{i}.npz") as z:
                s,m=z["scores"],z["means"]
                np.testing.assert_array_equal(z["time"],t)
                if (str(z["package"])!=package or digest(m)!=p["roles"][role]["means"] or
                    s.shape!=(len(t),4,8 if j>=2 else 1) or not np.isfinite(s).all()):
                    raise ValueError("invalid actor projection")
                values[j].append(s);means[role]=m
                projections[f"{role}-{i}"]=digest(s)
    native.TS=np.array(seen,np.int64)
    v=REAL.inputs;mask=np.isin(v.row_ts_ns,native.TS)
    np.testing.assert_array_equal(v.row_ts_ns[mask],native.TS)
    REAL.inputs=replace(v,valid=mask)
    trades=[];observed=[]
    book=native.account(REAL,RISK,[WEEKS[0],WEEKS[-1]],list(map(np.concatenate,values)),
                        [means[r] for r in ROLES],ledger=trades,observed=observed)
    _,totals=summarize(trades,book["net_usd"]);cut=pd.Timestamp(WEEKS[1],tz="UTC")
    byweek=[[tr for tr in trades if (tr["exit_time"]<cut)==first] for first in (True,False)]
    if not all(byweek): raise ValueError("vacuous parity")
    return y,arm,dict(book=book,ledger=totals["ledger_sha256"],closed_trades=[len(b) for b in byweek],
                      ticks=weeks,consulted=[sum(t<cut.value for t in observed),sum(t>=cut.value for t in observed)],
                      ending_cash=[10000+sum(tr["net_usd"] for tr in byweek[0]),10000+book["net_usd"]],
                      projections=projections)


def main(dest,base):
    global DEST,REAL,RISK,RISK_PIN,T,REFERENCE
    DEST=dest;data=base/"data"
    REFERENCE=read(ROOT/"docs/work_plan/634_strict_account_selector/RESULT.json")["books"]
    for f,h in PINS.items(): checked(data/f,h)
    man=read(data/"strict-labels/LABELS.json");RISK_PIN=man["risk_sha256"]
    checked(data/"RISK.json",RISK_PIN);RISK=read(data/"RISK.json")
    checked(PARENT/"data/closures.json",PINS["common-closures.json"])
    _,REAL=assemble(PARENT,BUNDLE,HISTORY)
    with np.load(data/"mask.npz") as z: T=z["time"][~z["affected"]]
    if digest(T)!=man["clock_sha256"]: raise ValueError("wrong strict support")
    arms={4:{},8:{}}
    with ProcessPoolExecutor(max_workers=6,mp_context=get_context("fork")) as pool:
        for y,arm,result in pool.map(replay,[(y,a) for y in arms for a in ARMS]): arms[y][arm]=result
    histories={}
    for y,rows in arms.items():
        if not (rows["F"]==rows["W"]==rows["C"]): raise ValueError("arms diverged")
        f=dest/f"h{y}"
        histories[y]=dict(package=read(f/"package.json"),cuts=[read(f/f"cut-{i}.json") for i in (1,2)],
                cold=[read(f/"cold"/f"cut-{i}.json") for i in (1,2)],identical_arms=list(ARMS),
                parity=rows["F"])
    publish(dest/"RESULT.json",dict(scope=SCOPE,operational_publications=0,training_steps=0,
                parity_intervals=WEEKS,histories=histories))


if __name__=="__main__": main(*map(Path,sys.argv[1:]))
