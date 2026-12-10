"""Paired native account and ledger comparison after a forced epoch rollback."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from tools import role621_epoch as native
from tools.account397 import assemble
from tools.role628_h8 import BUNDLE,HISTORY
from tools.role620_h4_manifest import END,FIT,MON,PARENT,ROOT,ROLES,checked,digest,read

COSTS=("spread_usd","commission_usd","slippage_usd","financing_usd")


def encode(value):
    if isinstance(value,np.generic): return value.item()
    if isinstance(value,pd.Timestamp): return value.isoformat()
    raise TypeError(type(value).__name__)


def summarize(trades,net):
    for t in trades:
        if abs(t["gross_usd"]-sum(t[k] for k in COSTS)-t["net_usd"])>1e-7:
            raise ValueError("trade cost reconciliation failed")
    if not trades or abs(sum(t["net_usd"] for t in trades)-net)>1e-6:
        raise ValueError("empty or unbalanced book")
    raw=json.dumps(trades,sort_keys=True,default=encode,allow_nan=False,separators=(",",":")).encode()
    return raw,dict(ledger_sha256=sha256(raw).hexdigest(),reasons=dict(Counter(t["close_reason"] for t in trades)),
                    **{k:sum(t[k] for t in trades) for k in (*COSTS,"gross_usd")})


def task(args):
    y,mode=args
    native.TS=CLOCK[CLOCK>=FIT] if y==4 else CLOCK
    n=int(sum(native.TS<MON))
    values,means=[],[]
    for role in ROLES:
        path=DEST/role/str(y)/mode
        report=read(path/"reference.json")
        with np.load(path/"account.npz") as z:
            s,m=z["scores"],z["means"]
        e2=mode=="e2"
        if (report["role"]!=role or report["technical_epoch"]!=(2 if e2 else 3) or
            report["weights_from_epoch"]!=1 or not np.isclose(report["lr"],.0003 if e2 else .0003/5) or
            report["executed_batches"]!=report["epoch_batches"] or report["rows"]!=report["unique_rows_visited"] or
            s.shape!=(len(native.TS),4,8 if role.startswith("CLOSE") else 1) or m.shape!=(4,2) or
            not np.isfinite(s).all() or not np.isfinite(m).all() or digest(s[:n])!=report["score_hash"]):
            raise ValueError(f"wrong score bank {path}")
        values.append(s); means.append(m)
    result={}
    for label,market,interval in [
        ("fit",REAL if y==4 else JOINED,[f"{2024-y}-01-01","2024-01-01"]),
        ("monitor",REAL,["2024-01-01","2024-12-30"])]:
        trades=[]; sides={}
        book=native.account(market,RISK,interval,values,means,sides,trades)
        raw,summary=summarize(trades,book["net_usd"])
        (DEST/f"h{y}-{mode}-{label}.json.gz").write_bytes(gzip.compress(raw,mtime=0))
        result[label]=dict(**book,**summary,sides=sides)
    return y,mode,result


def run(dest,base):
    global DEST,CLOCK,RISK,JOINED,REAL
    DEST=dest
    pins=read(ROOT/"docs/work_plan/629_pre2016_risk/LABELS.json")
    checked(base/"data/H8.npz",pins["h8_sha256"])
    checked(base/"data/RISK.json",pins["risk_sha256"])
    RISK=read(base/"data/RISK.json")
    with np.load(base/"data/H8.npz") as z: CLOCK=z["time"]
    JOINED,REAL=assemble(PARENT,BUNDLE,HISTORY)
    for market,want in [(JOINED,CLOCK[CLOCK<MON]),(REAL,CLOCK[(CLOCK>=FIT)&(CLOCK<END)])]:
        v=market.inputs; mask=np.isin(v.row_ts_ns,want)
        np.testing.assert_array_equal(v.row_ts_ns[mask],want)
        market.inputs=replace(v,valid=mask)
    books={4:{},8:{}}
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("fork")) as pool:
        for y,mode,row in pool.map(task,[(y,m) for y in books for m in ("e2","direct","restore")]):
            books[y][mode]=row
    for y in books:
        if books[y]["direct"]!=books[y]["restore"]: raise ValueError("account replay diverged")
    return dict(scope="non-governing forced rollback; not a training qualification",risk_sha256=pins["risk_sha256"],
                books=books)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path);p.add_argument("base",type=Path)
    a=p.parse_args()
    res=run(a.dest,a.base)
    (a.dest/"BOOKS.json").write_text(json.dumps(res,indent=2,allow_nan=False)+"\n")
