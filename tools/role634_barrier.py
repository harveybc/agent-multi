"""Non-governing immutable book/selector boundary, first strict calibration."""
import copy
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
import json
import sys

import numpy as np
from tools import role621_epoch as native
from tools.role621_plateau import Plateau
from tools.role624_fixture import Ref
from tools.role631_books import ROLES,ROOT,MON,FIT,PARENT,BUNDLE,HISTORY,assemble,checked,digest,read,summarize
from tools.role633_strict import PINS,key
from tools.specialist_exposure403 import environment,HOUR


class CheckpointRef(Ref):
    """Model and optimizer live in the same immutable worker checkpoint."""
    def __init__(self,receipt):
        super().__init__()
        self.checkpoint=receipt["checkpoint"]

    def state_dict(self):
        return dict(super().state_dict(),checkpoint=self.checkpoint)

    def load_state_dict(self,state):
        super().load_state_dict(state)
        self.checkpoint=state["checkpoint"]


def task(args):
    y,mode=args
    take=T>=FIT if y==4 else np.ones(len(T),bool)
    native.TS=T[take]
    vals=[];means=[];quartet={}
    for role in ROLES:
        path=DEST/f"{role}-{y}.npz";receipt=read(path.with_suffix(".json"))
        checked(path,receipt["score_file"])
        arc=next(a for a in ACCEPT if a["contract"]["role"]==role and a["contract"]["years"]==y)
        if receipt["contract"]!=arc["contract"] or receipt["epoch"]!=1: raise ValueError("unbound projector")
        with np.load(path) as z:
            np.testing.assert_array_equal(z["time"],native.TS)
            s=z["scores"];m=z["means"]
        if digest(s[KEEP[take]&(native.TS<MON)])!=arc["score_hash"] or digest(m)!=receipt["means"]:
            raise ValueError("changed projection")
        vals.append(s);means.append(m)
        quartet[role]=dict(contract=key(arc["contract"]),checkpoint=receipt["checkpoint"],projection=receipt["score_file"])
    splits={};expected={}
    for name,market,period,part in (
        ("fit",REAL if y==4 else JOINED,[f"{2024-y}-01-01","2024-01-01"],take&(T<MON)),
        ("monitor",REAL,["2024-01-01","2024-12-30"],T>=MON)):
        strict=T[part&KEEP];want=T[part] if mode=="old" else strict
        v=market.inputs; mask=np.isin(v.row_ts_ns,want)
        np.testing.assert_array_equal(v.row_ts_ns[mask],want)
        market.inputs=replace(v,valid=mask)
        e=environment(market,RISK,3,period,.99).engine
        stamps=np.asarray(e.v[e.first:e.last],dtype=np.int64)+HOUR
        expected[name]=dict(interval=period,input_clock=digest(strict),consulted_clock=digest(stamps[np.isin(stamps,strict)]))
        trades=[];observed=[]
        book=native.account(market,RISK,period,vals,means,ledger=trades,observed=observed)
        if trades:
            _,costs=summarize(trades,book["net_usd"])
        elif book["entries"]==0 and book["net_usd"]==0:
            costs=dict(ledger_sha256=sha256(b"[]").hexdigest())
        else: raise ValueError("invalid empty account")
        splits[name]=dict(**book,**costs,input_clock=digest(want),consulted_clock=digest(np.array(observed,np.int64)))
    return y,mode,dict(epoch=1,quartet=quartet,splits=splits),expected


def offer(gate,models,opts,book,expected,quartet,epoch,seal):
    # Validate every dependency before calling the stateful scheduler.
    if epoch!=gate.epoch+1 or book["epoch"]!=epoch: raise ValueError("epoch")
    if set(quartet)!=set(ROLES) or book["quartet"]!=quartet: raise ValueError("quartet")
    if set(book["splits"])!={"fit","monitor"}: raise ValueError("splits")
    for name,b in book["splits"].items():
        if any(b[k]!=v for k,v in expected[name].items()): raise ValueError("account clock")
    if key(book)!=seal: raise ValueError("account contents")
    b=book["splits"]["monitor"]
    from datetime import date
    lo,hi=map(date.fromisoformat,b["interval"]); days=(hi-lo).days
    factor=1+b["net_usd"]/10000
    if days<=0 or factor<=0: raise ValueError("invalid account")
    return gate.observe(models,opts,epoch,100*(factor**(365.2425/days)-1),7*b["entries"]/days)


def test_offers(book,other,expected,reference):
    quartet=reference["quartet"]
    models,opts=([CheckpointRef(quartet[r]) for r in ROLES] for _ in range(2))
    for r in models+opts: r.epoch=1
    gate=Plateau();events=[]
    def present(b,epoch,seal): return offer(gate,models,opts,b,expected,quartet,epoch,seal)
    def state():
        return (copy.deepcopy(vars(gate)),[copy.deepcopy(x.state_dict()) for x in models+opts])
    def reject(b,e,seal,why):
        before=state()
        try: present(b,e,seal)
        except ValueError as err:
            if str(err)!=why: raise
        else: raise AssertionError("accepted invalid book")
        if before!=state(): raise AssertionError("rejection changed scheduler or optimizer references")
        events.append(why)
    seal=key(reference)
    reject(other,1,seal,"account clock")
    event=present(book,1,seal)
    real=dict(event=event,champion=gate.anchor_epoch,best=gate.best)
    # Keep the real champion; only the later offers and counters are injected.
    if event!="champion": raise ValueError("no active real E1 for champion-retention test")
    fixture=copy.deepcopy(book)
    # Give both patience counters a nonzero value before testing transactional rejection.
    gate.waits=4;gate.es_waits=3
    higher=copy.deepcopy(fixture);higher["epoch"]=2;higher["splits"]["monitor"]["net_usd"]+=500
    seal=key(higher)
    wrong=copy.deepcopy(other);wrong["epoch"]=2;wrong["splits"]["monitor"]["net_usd"]=higher["splits"]["monitor"]["net_usd"]+1000
    reject(wrong,2,seal,"account clock")
    for field in ("input_clock","consulted_clock"):
        b=copy.deepcopy(higher);b["splits"]["monitor"][field]="wrong"
        reject(b,2,seal,"account clock")
    b=copy.deepcopy(higher);b["quartet"].pop(ROLES[0]);reject(b,2,seal,"quartet")
    b=copy.deepcopy(higher);b["splits"]["monitor"]["net_usd"]+=1;reject(b,2,seal,"account contents")
    still=dict(champion=gate.anchor_epoch,lr_wait=gate.waits,es_wait=gate.es_waits,lr=opts[0].param_groups[0]["lr"])
    for r in models+opts:r.epoch=2
    if present(higher,2,seal)!="champion" or gate.anchor_epoch!=2: raise ValueError("valid positive control rejected")
    return dict(real_epoch_one=real,strict_replay_seal=key(reference),refusals=events,
                injected_wrong_book_gain_over_champion_usd=1500,fixture_state_after_rejections=still,valid_fixture_advanced_to=2)


def audit(dest,base):
    global DEST,T,KEEP,ACCEPT,RISK,REAL,JOINED
    DEST=dest;data=base/"data"
    ref=ROOT/"docs/work_plan/633_strict_contract/ACCEPT.json"
    ACCEPT=read(ref)["results"];support=read(data/"SUPPORT.json")
    checked(data/"SUPPORT.json",PINS["SUPPORT.json"]);checked(data/"H8.npz",support["original_h8_sha256"])
    checked(data/"RISK.json",ACCEPT[0]["contract"]["risk"])
    RISK=read(data/"RISK.json")
    checked(HISTORY/"CLOSURES.json",PINS["prefix-closures.json"])
    checked(PARENT/"data/closures.json",PINS["common-closures.json"])
    checked(PARENT/"SPEC.json","6f2eac163a338d5f3e24ad96f1571688e196e30900e5d007075054cb1b1008c1")
    with np.load(data/"mask.npz") as z,np.load(data/"H8.npz") as h:
        T=z["time"];KEEP=~z["affected"];np.testing.assert_array_equal(T,h["time"])
    if digest(T[KEEP])!=ACCEPT[0]["contract"]["clock"]: raise ValueError("strict clock mismatch")
    JOINED,REAL=assemble(PARENT,BUNDLE,HISTORY)
    books={4:{},8:{}};expected={}
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("fork")) as pool:
        for y,mode,book,exp in pool.map(task,[(y,m) for y in books for m in ("strict","old","confirmation")]):
            books[y][mode]=book
            if y in expected and exp!=expected[y]: raise ValueError("strict expectations diverge")
            expected[y]=exp
    checks={y:test_offers(b["strict"],b["old"],expected[y],b.pop("confirmation")) for y,b in books.items()}
    return dict(scope="technical first epoch plus labelled selector fixtures; no B0",books=books,checks=checks)


if __name__=="__main__":
    dest,base=map(Path,sys.argv[1:])
    (dest/"RESULT.json").write_text(json.dumps(audit(dest,base),indent=2,allow_nan=False)+"\n")
