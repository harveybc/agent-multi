"""Measure direct history sensitivity only on committed snapshots, separate from training."""
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn
from tools.role620_h4_manifest import MON,checked,read
from tools.role648_model import build,GROUPS


@torch.inference_mode()
def inspect(root,arm,s,e,x,rec,arch,geometry):
    path=root/arm/str(s);entry=read(path/"journal"/f"{e:04d}.json")
    clock=entry["record"]["curve"]
    result=dict(epoch=e,arm=arm,seed=s,account=clock,roles={})
    groups=rec["representation"]["resolved"]
    for r in ("CLOSE_BUY","CLOSE_SELL"):
        q=entry["roles"][r];ck=path/"artifacts"/r/"4"/str(e)/"reference.pt";checked(ck,q["checkpoint"])
        state=torch.load(ck,map_location="cpu",weights_only=True)["state"]
        if state["epoch"]!=e or state["input_contract"]!=q["input_contract"]:raise ValueError("wrong weights")
        enc,head=build(rec,arch,r,arm);nn.ModuleList([enc,head]).eval().load_state_dict(state["net"])
        per={}
        for k,(group,cols) in enumerate(zip(groups["names"],groups["indices"],strict=True)):
            if group not in GROUPS:continue
            z=x[:,cols,:].contiguous();branch=enc.branches[k]
            before=branch(z)[:,:,-1]
            for j,c in enumerate(cols):
                for lag in (1,2):
                    v=z.clone();v[:,j,-1-lag]=v[:,j,-1].clone()
                    valid=z[:,j,-1-lag]!=z[:,j,-1]
                    diff=(branch(v)[:,:,-1]-before).abs().amax(1)
                    if (arm=="point" or e==0) and diff.count_nonzero():raise ValueError("memory in negative control")
                    per[f"{rec['list']['columns'][c]}:lag{lag}"]=dict(n=int(valid.sum()),
                        mean_max_abs=float(diff[valid].mean()) if valid.any() else None,
                        changed=int((valid & (diff>0)).sum()))
        metrics={k:q["stats"]["monitor"][k] for k in ("bce","brier","rows")}
        base=geometry[r]["results"]["monitor"]["geometry"]
        if metrics["rows"]!=base["rows"]:raise ValueError("different monitor exposure")
        result["roles"][r]=dict(monitor=metrics,geometry_delta={k:metrics[k]-base[k] for k in ("bce","brier")},
                                temporal_sensitivity=per)
    return result


def main(root,reference):
    os.umask(0o077);torch.set_num_threads(1)
    rec=read(Path("/var/tmp/role638.dst-01/recipe.json"))
    arch=read(Path("/var/tmp/role633.strict-01/data/MODEL_CONFIG.json"))["architecture"].copy();arch.pop("head_width")
    panel=root/"panels";manifest=read(panel/"manifest.json");geometry=read(reference)
    checked(panel/"time.npy",manifest["clock"]);checked(panel/"A.npy",manifest["arms"]["A"]["file"])
    t=np.load(panel/"time.npy");ix=np.random.default_rng(648).choice(np.flatnonzero(t>=MON),512,replace=False)
    x=torch.from_numpy(np.load(panel/"A.npy",mmap_mode="r")[ix]).transpose(1,2)
    dest=root/"readouts";dest.mkdir(exist_ok=True)
    for e in (0,1,5,10,20,50):
        for s in (7,19,43):
            out=dest/f"{s}-{e:04d}.json"
            if out.exists():continue
            while not all((root/a/str(s)/"journal"/f"{e:04d}.json").exists() for a in ("point","causal")):time.sleep(15)
            rows=[inspect(root,a,s,e,x,rec,arch,geometry) for a in ("point","causal")]
            temp=out.with_suffix(".tmp");temp.write_text(json.dumps(rows,allow_nan=False));temp.replace(out)


if __name__=="__main__":main(*map(Path,sys.argv[1:]))
