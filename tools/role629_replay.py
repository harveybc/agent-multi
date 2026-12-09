"""Replay annual specialist targets under a single pre-2016 risk profile."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tools import role620_label_replay as native
from tools.account397 import assemble
from tools.role628_h8 import BUNDLE,HISTORY,STATE
from tools.role620_h4_manifest import END,FIT,MON,PARENT,ROOT,ROLES,checked,file_sha,read
from tools.verify_horizon_risk_rules import make_config
from tools.zigzag_opportunity_deap import write


def verify_risk(folder):
    profile=read(folder/"PROFILES.json")
    checked(folder/"DATA_CHECK.json",profile["source_identity"])
    data=read(folder/"DATA_CHECK.json")
    pins=read(ROOT/"docs/work_plan/619_pit_inputs/RESULT.json")["source_hashes"]
    if (data["input_source_sha256"]!={k:pins[k] for k in ("h1","m30","recipe")}
        or data["budget"]!=dict(population=20,generations=300,seeds=[7,19,43],horizons=[3,6,12,24],pivots=3)
        or set(data["hours_by_year"])!={"2012","2013","2014","2015"}):
        raise ValueError("unsealed calibration contract")
    if profile["train"]!=["2012-01-01","2016-01-01"] or [r["horizon"] for r in profile["rows"]]!=[3,6,12,24]:
        raise ValueError("calibration period or horizon mismatch")
    for r in profile["rows"]:
        checked(folder/f"h{r['horizon']}-records.npz",r["records_sha256"])
    risk=read(folder/"RISK.json")
    if risk!=make_config(profile,file_sha(folder/"PROFILES.json")):
        raise ValueError("risk not derived from verified profiles")
    return risk


def task(args):
    y,h,control=args
    native.MARKET=JOINED if y<2020 or control else REAL
    end="2024-12-30" if y==2024 else f"{y+1}-01-01"
    out=native.simulate((h,f"{y}-01-01",end))
    p=DEST/f"{y}-h{h}{'-control' if control else ''}.npz"
    counts={}
    for r in ROLES:
        ids,v=out[r+"_id"],out[r]
        if not np.isin(ids[:,:2],CLOCK).all() or not (v[:,-2]>0).any() or not (v[:,-2]<=0).any():
            raise ValueError(f"support or sign: {y}, {h}, {r}")
        counts[r]=dict(rows=len(v), ticks=len(np.unique(ids[:,0])),positive=int(sum(v[:,-2]>0)))
    np.savez_compressed(p,**out)
    print(f"verified {p.name}",flush=True)
    return dict(file=p.name,year=y,horizon=h,control=control,sha256=file_sha(p),roles=counts)


def run(folder,dest):
    global JOINED,REAL,DEST,CLOCK
    DEST=dest
    native.RISK=verify_risk(folder)
    checked(PARENT/"SPEC.json","6f2eac163a338d5f3e24ad96f1571688e196e30900e5d007075054cb1b1008c1")
    h8=STATE/"628-h8-replica/H8.npz"
    checked(h8,read(ROOT/"docs/work_plan/628_h8_admission/AUDIT.json")["h8_sha256"])
    with np.load(h8) as bank:
        CLOCK=bank["time"]
    JOINED,REAL=assemble(PARENT,BUNDLE,HISTORY)
    for market,want in [(JOINED,CLOCK[CLOCK<MON]),(REAL,CLOCK[(CLOCK>=FIT)&(CLOCK<END)])]:
        v=market.inputs
        mask=np.isin(v.row_ts_ns,want)
        np.testing.assert_array_equal(v.row_ts_ns[mask],want)
        market.inputs=replace(v,valid=mask)
    with ProcessPoolExecutor(max_workers=6,mp_context=get_context("fork")) as pool:
        rows=list(pool.map(task,[(y,h,False) for y in range(2016,2025) for h in (3,6,12,24)]+[(2023,3,True)]))
    with np.load(dest/"2023-h3.npz") as a,np.load(dest/"2023-h3-control.npz") as b:
        if set(a.files)!=set(b.files):
            raise ValueError("different common columns")
        for k in a.files:
            np.testing.assert_array_equal(a[k],b[k])
    rows=[r for r in rows if not r["control"]]
    def subset(lo,hi): return [r["file"] for r in rows if lo<=r["year"]<hi]
    write(dest/"LABELS.json",dict(scope="NON_GOVERNING_PAIRED_TARGETS",risk_sha256=file_sha(folder/"RISK.json"),
        h8_sha256=file_sha(h8),replay_code=file_sha(Path(native.__file__)),
        parity="2023 H3 all roles: joined/real id, geometry, target, maturity exact",
        fit4=subset(2020,2024),fit8=subset(2016,2024),monitor=subset(2024,2025),rows=rows,training=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile",type=Path)
    a=p.parse_args()
    target=a.profile/"paired-labels"
    if target.exists(): p.error("destination exists")
    with TemporaryDirectory(dir=a.profile) as tmp:
        stage=Path(tmp)/"labels"; stage.mkdir()
        run(a.profile,stage)
        stage.rename(target)
