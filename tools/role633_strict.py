"""Non-governing input contract and complete-epoch witness for fold zero."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from app.rl_subset import seal_recipe
from tools.role620_h4_manifest import FIT,MON,END,ROLES,checked,digest,read
from tools.role630_trainer import Witness,targets
from tools.role622_restart import run

PINS={
    "SUPPORT.json":"bb37cf44101613c822066af9e39d76757b3d1deef29f041dd09ba01e72bb288d",
    "strict-labels/LABELS.json":"898887351a6255996792a2e250f37567f1815fd23a600811a5227a93531f917b",
    "folds.csv":"a54ecd592b61800df2f1963b46108915964835d2c7d852c9ef18baaef1fa81e6",
    "prefix-closures.json":"86aa56a14ef19b47857e04a790b65884efa00c6f175c9ed1b48411018fee14ba",
    "common-closures.json":"71078e8f9a95c4438405a9fa3dafdffdc0f44183bbf27ba828168c18065e8350",
    "scaler-manifest.json":"1bc565ecfc055d9dfdfcfa459250528c242706c36d4fcb0f6914307c47bd744a",
    "RECIPE.json":"96a5fb87d843d49f80274aff90e68de9de955101d99823e8f2b5b227f01d3021",
    "MODEL_CONFIG.json":"ec4220fd36ccac2b5cc127ebb4b121dfa0043d7d019b5485c4b0cdc87f166e9c"}


def key(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def contract(root,y,role,seed):
    if y not in (4,8) or role not in ROLES or seed not in (7,19,43): raise ValueError("unknown arm")
    for name,sha in PINS.items(): checked(root/name,sha)
    man=read(root/"strict-labels/LABELS.json")
    support=read(root/"SUPPORT.json")
    checked(root/"H8.npz",support["original_h8_sha256"]);checked(root/"RISK.json",man["risk_sha256"])
    rec=read(root/"RECIPE.json");cfg=read(root/"scaler-manifest.json")
    rec["scaler"]=cfg["scaler"];rec=seal_recipe(rec)
    if rec["identity"]!=cfg["recipe"] or len(rec["list"]["columns"])!=61: raise ValueError("effective scaler")
    rows=man["rows"]
    if {(r["year"],r["horizon"]) for r in rows}!={(a,b) for a in range(2016,2025) for b in (3,6,12,24)} or len(rows)!=36:
        raise ValueError("label inventory")
    for r in rows: checked(root/"strict-labels"/r["file"],r["sha256"])
    with np.load(root/"H8.npz") as z,np.load(root/"mask.npz") as mask:
        np.testing.assert_array_equal(z["time"],mask["time"])
        if mask["affected"].dtype!=np.bool_ or mask["affected"].shape!=z["time"].shape: raise ValueError("mask")
        keep=~mask["affected"]; t=z["time"][keep]; x=z["windows"][keep]
    if digest(t)!=man["clock_sha256"] or not np.all(np.diff(t)>0) or not (t<END).all(): raise ValueError("label clock")
    for name,m in (("prefix",t<FIT),("common",(t>=FIT)&(t<MON)),("monitor",t>=MON)):
        s=support["stats"][name]
        if digest(t[m])!=s["retained_clock_sha256"] or digest(x[m])!=s["retained_tensor_sha256"]: raise ValueError("tensor clock")
    # The two histories share random initialization/order seeds but not checkpoint identity.
    seeds=[int(key(["strict-v1",seed,"2024-12-30",role,p])[:14],16) for p in ("init","shuffle")]
    ident=dict(schema="strict-633-v1",pins=key(PINS),risk=man["risk_sha256"],recipe=rec["identity"],
               clock=man["clock_sha256"],years=y,role=role,seed=seed,initial_seed=seeds[0],shuffle_seed=seeds[1])
    m=(t<MON)&((t>=FIT) if y==4 else True)
    t,x=t[m],x[m]
    parts=[]
    for r in rows:
        yr=r["year"]
        if not 2024-y<=yr<2024: continue
        lo,hi=[pd.Timestamp(str(k),tz="UTC").value for k in (yr,yr+1)]
        with np.load(root/"strict-labels"/r["file"]) as z:
            ix,g,v=targets(t,z[role+"_id"],z[role],lo,hi)
        if len(v)!=r["roles"][role]["new"]: raise ValueError("incomplete labels")
        parts.append((ix,np.full(len(ix),(3,6,12,24).index(r["horizon"])),g,v))
    ix,h,g,v=map(np.concatenate,zip(*parts))
    means=np.array([[v[(h==j)&(v<=0)].mean(),v[(h==j)&(v>0)].mean()] for j in range(4)])
    if not np.isfinite(means).all(): raise ValueError("missing sign")
    arch=read(root/"MODEL_CONFIG.json")["architecture"].copy()
    if arch.pop("head_width")!=8: raise ValueError("architecture")
    return ident,(rec,arch,x,ix,h,g,v,means)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("out",type=Path);p.add_argument("role",choices=ROLES)
    p.add_argument("years",type=int);p.add_argument("seed",type=int);p.add_argument("expect_gpu")
    p.add_argument("mode",choices=("reference","resume"))
    a=p.parse_args();a.real_cuda=True;a.fixture=False
    binding,arrays=contract(a.source,a.years,a.role,a.seed)
    a.out.mkdir(parents=True,exist_ok=True)
    w=Witness() if a.mode=="reference" else None
    run(a,load_arrays=lambda *_: arrays,witness=w,binding=binding)
    if w: (a.out/"wiring.json").write_text(json.dumps(w.report(),allow_nan=False)+"\n")
    receipt=read(a.out/(a.mode+".json"))
    (a.out/(a.mode+"-binding.json")).write_text(json.dumps(dict(contract=binding,clock_rows=len(arrays[2]),
        train_rows=receipt["rows"],epoch_batches=receipt["epoch_batches"],executed_batches=receipt["executed_batches"],
        fit_seconds=receipt["timings_s"]["fit_including_anchor"],score_hash=receipt["score_hash"]),indent=2)+"\n")


if __name__=="__main__": main()
