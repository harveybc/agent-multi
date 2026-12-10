"""Counterfactual opportunity-clock sensitivity. Frozen models, no new training."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
import json
import sys
import numpy as np
from tools import role621_epoch as native
from tools.role631_books import ROLES,ROOT,MON,FIT,END,PARENT,BUNDLE,HISTORY,assemble,checked,digest,read,summarize


def job(args):
    y,policy=args
    take=T>=FIT if y==4 else np.ones(len(T),bool)
    native.TS=T[take]
    vals=[];means=[]
    for role in ROLES:
        with np.load(OLD/role/str(y)/"restore/account.npz") as z:
            s=z["scores"];means.append(z["means"])
        if policy=="rerun":
            path=DEST/f"{role}-{y}.npz"
            with np.load(path) as z:
                np.testing.assert_array_equal(z["time"],T[take&~A])
                if digest(z["scores"])!=read(path.with_suffix(".json"))["score_sha256"]: raise ValueError("bad scores")
                s[~A[take]]=z["scores"]
        vals.append(s)
    allow={"original":np.ones(len(T),bool),"direct":~D,"strict":~A,"rerun":~A}[policy]
    result={}
    for name,market,interval,part in (
        ("fit",REAL if y==4 else JOINED,[f"{2024-y}-01-01","2024-01-01"],take&(T<MON)),
        ("monitor",REAL,["2024-01-01","2024-12-30"],T>=MON)):
        want=T[allow&part];v=market.inputs;valid=np.isin(v.row_ts_ns,want)
        np.testing.assert_array_equal(v.row_ts_ns[valid],want)
        market.inputs=replace(v,valid=valid)
        sides={};trades=[]
        book=native.account(market,RISK,interval,vals,means,sides,trades)
        _,summary=summarize(trades,book["net_usd"])
        result[name]=dict(**book,**summary,sides=sides)
    if policy=="original" and result!=REFERENCE[str(y)]["restore"]: raise ValueError("631 not reproduced")
    return y,policy,result


def run(dest,base,old):
    global T,A,D,DEST,OLD,REAL,JOINED,RISK,REFERENCE
    DEST,OLD=dest,old
    with np.load(dest/"mask.npz") as z: T,A,D=z["time"],z["affected"],z["direct"]
    ref=read(ROOT/"docs/work_plan/631_paired_books/BOOKS.json")
    REFERENCE=ref["books"]
    checked(base/"data/RISK.json",ref["risk_sha256"]);RISK=read(base/"data/RISK.json")
    JOINED,REAL=assemble(PARENT,BUNDLE,HISTORY)
    books={4:{},8:{}}
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("fork")) as pool:
        for y,mode,row in pool.map(job,[(y,p) for y in books for p in ("original","direct","strict","rerun")]):
            books[y][mode]=row
    projection=[read(dest/f"{r}-{y}.json") for r in ROLES for y in books]
    match={y:books[y]["strict"]==books[y]["rerun"] for y in books}
    (dest/"RESULT.json").write_text(json.dumps(dict(scope="frozen paired clock sensitivity; not training",
        projection=projection,compact_ledger_exact=match,books=books),indent=2,allow_nan=False)+"\n")
    if not all(match.values()): raise ValueError("compact projection changed decisions: inspect RESULT")


if __name__=="__main__": run(*map(Path,sys.argv[1:]))
