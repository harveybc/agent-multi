"""Native accounts and two-factor contrasts; one fixed seed, no candidate selection."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from app.selected_input_market import market_for
from tools import role621_epoch as native
from tools.role622_restart import ROOT,BUNDLE,ROLES,checked,digest,read
from tools.role620_h4_manifest import PARENT
from tools.role627_fit import CELLS


def account(job):
    name,origins=job
    scores=[];means=[]
    for role,origin in zip(ROLES,origins,strict=True):
        folder=origin/role
        receipt=read(folder/"reference.json")
        with np.load(folder/"reference.npz") as z:
            s,m=z["scores"],z["means"]
        if digest(s)!=receipt["score_hash"] or not np.isfinite(m).all(): raise ValueError("bad projection")
        if origin.name in CELLS:
            parent,lr=CELLS[origin.name]
            ref=REF["workers"][role]
            if not (receipt["weights_from_epoch"]==parent and receipt["lr"]==lr and
                    receipt["technical_epoch"]==41 and all(receipt[k]==ref[k] for k in
                    ("role","rows","executed_batches","device","unique_rows_visited","order_hash","inference_rows"))):
                raise ValueError("unpaired role "+role)
            with np.load(BASE/"e41"/role/"reference.npz") as z: np.testing.assert_array_equal(m,z["means"])
        scores.append(s);means.append(m)
    result={}
    for split,span in [("fit",["2020-01-01","2024-01-01"]),("monitor",["2024-01-01","2024-12-30"])]:
        sides={}
        book=native.account(MARKET,RISK,span,scores,means,trade_summary=sides)
        if sum(s["entries"] for s in sides.values())!=book["entries"]: raise ValueError("missing side")
        result[split]=dict(book=book,sides=sides)
    if len(set(origins))==1 and origins[0].parent==BASE:
        original=read(BASE/f"result-{origins[0].name[1:]}.json")["books"]
        if [v["book"] for v in result.values()]!=original: raise ValueError("native replay differs")
    return name,result


def effects(cells,split):
    n=lambda k:cells[k][split]["book"]["net_usd"]
    return dict(lower_lr_from_late=n("late_low")-n("late_high"),
                lower_lr_from_early=n("early_low")-n("early_high"),
                rollback_at_high_lr=n("early_high")-n("late_high"),
                rollback_at_low_lr=n("early_low")-n("late_low"),
                interaction=(n("early_low")-n("early_high"))-(n("late_low")-n("late_high")))


def pairing(base,out):
    receipts={}
    for role in ROLES:
        ref=REF["workers"][role]
        jobs={}
        for arm,(origin,lr) in dict(CELLS,early_low=(4,.0003/5)).items():
            folder=(base/"e41" if arm=="early_low" else out/arm)/role
            r=read(folder/"reference.json")
            if any(r[k]!=ref[k] for k in ("role","rows","order_hash","device","epoch_batches","last_batch","inference_rows")):
                raise ValueError("unpaired receipt")
            if (r["weights_from_epoch"],r["lr"],r["unique_rows_visited"],r["executed_batches"])!=(origin,lr,ref["rows"],ref["epoch_batches"]):
                raise ValueError("unpaired treatment")
            jobs[arm]={k:r[k] for k in ("score_hash","weights_from_epoch","lr")}
        receipts[role]=dict(device=ref["device"],rows=ref["rows"],last_batch=ref["last_batch"],
                            order_hash=ref["order_hash"],batches=ref["epoch_batches"],arms=jobs)
    return receipts


def run(mode,src,base,out):
    global MARKET,RISK,REF,BASE
    BASE=base
    REF=read(BASE/"result-41.json")
    if REF!=read(ROOT/"docs/work_plan/626_boundary_recovery/EPOCH41.json"): raise ValueError("wrong 626")
    checked(PARENT/"RISK.json",read(ROOT/"docs/work_plan/620_h4_inputs/MANIFEST.json")["risk"]["sha256"])
    RISK=read(PARENT/"RISK.json")
    MARKET=market_for(PARENT,read(PARENT/"SPEC.json"),read(BUNDLE/"RECIPE.json"))
    with np.load(src/"H4.npz") as z: native.TS=z["time"]
    if mode=="hybrids":
        jobs=[(f"open{o}_close{c}",[base/f"e{o}"]*2+[base/f"e{c}"]*2) for o in (4,40) for c in (4,40)]
    elif mode=="factorial":
        jobs=[(k,[out/k]*4) for k in CELLS]+[("early_low",[base/"e41"]*4)]
    else: raise ValueError(mode)
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("fork")) as pool: cells=dict(pool.map(account,jobs))
    data=dict(scope="NON_GOVERNING_SINGLE_BOUNDARY",cells=cells)
    if mode=="factorial":
        data["net_usd_effects"]={s:effects(cells,s) for s in ("fit","monitor")}
        data["paired_workers"]=pairing(base,out)
    (out/(mode.upper()+".json")).write_text(json.dumps(data,indent=2,allow_nan=False))


if __name__=="__main__":run(sys.argv[1],*map(Path,sys.argv[2:]))
