"""Reprice strict-clock counterfactuals without dispatching a training run."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
import json
import os
import sys
import tempfile
import numpy as np
from tools import role620_label_replay as replay
from tools.role628_h8 import BUNDLE,HISTORY,compare
from tools.role631_books import ROLES,ROOT,MON,FIT,PARENT,assemble,checked,read,digest
from app.frozen_recipe_inputs import file_sha


def task(row):
    year,h=row["year"],row["horizon"]
    fname=row["file"]; old=DATA/"labels"/fname; checked(old,row["sha256"])
    replay.MARKET=JOINED if year<2020 else REAL
    end="2024-12-30" if year==2024 else f"{year+1}-01-01"
    new=replay.simulate((h,f"{year}-01-01",end))
    stats={}
    with np.load(old) as z:
        for r in ROLES:
            ids=new[r+"_id"]
            if not np.isin(ids[:,:2],KEPT).all(): raise ValueError("strict window bypass")
            stats[r]=compare(z[r+"_id"],z[r],ids,new[r])
    np.savez_compressed(OUT/fname,**new)
    return dict(year=year,horizon=h,file=fname,sha256=file_sha(OUT/fname),roles=stats)


def run(dest,base):
    global DATA,JOINED,REAL,KEPT,OUT
    DATA=base/"data";man=read(ROOT/"docs/work_plan/629_pre2016_risk/LABELS.json")
    checked(DATA/"RISK.json",man["risk_sha256"]);replay.RISK=read(DATA/"RISK.json")
    support=read(dest/"SUPPORT.json")
    with np.load(dest/"mask.npz") as z: KEPT=z["time"][~z["affected"]]
    for name,sel in (("prefix",KEPT<FIT),("common",(KEPT>=FIT)&(KEPT<MON)),("monitor",KEPT>=MON)):
        if digest(KEPT[sel])!=support["stats"][name]["retained_clock_sha256"]: raise ValueError("clock mismatch")
    JOINED,REAL=assemble(PARENT,BUNDLE,HISTORY)
    for market,times in ((JOINED,KEPT[KEPT<MON]),(REAL,KEPT[KEPT>=FIT])):
        v=market.inputs;valid=np.isin(v.row_ts_ns,times)
        np.testing.assert_array_equal(v.row_ts_ns[valid],times)
        market.inputs=replace(v,valid=valid)
    if (dest/"strict-labels").exists(): raise ValueError("existing destination")
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        OUT=Path(tmp)/"labels";OUT.mkdir()
        with ProcessPoolExecutor(max_workers=min(8,len(os.sched_getaffinity(0))),mp_context=get_context("fork")) as pool:
            rows=list(pool.map(task,man["rows"]))
        if len({(r["year"],r["horizon"]) for r in rows})!=36: raise ValueError("incomplete coverage")
        (OUT/"LABELS.json").write_text(json.dumps(dict(risk_sha256=man["risk_sha256"],clock_sha256=digest(KEPT),
            scope="candidate labels only; no training",rows=rows),indent=2)+"\n")
        OUT.rename(dest/"strict-labels")


if __name__=="__main__": run(*map(Path,sys.argv[1:]))
