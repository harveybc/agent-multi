"""Non-governing per-input readout audit on sealed E20 checkpoints; never fits the policy."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys

import numpy as np
import torch
from tools.role620_h4_manifest import MON, checked, read
from tools.role646_model import build


def fidelity(raw, encoded):
    d=np.diff(raw[:,-3:],axis=1);dq=np.diff(encoded[:,-3:],axis=1)
    moves=d[:,-1]!=0
    turns=(d[:,0]*d[:,1])<0
    return dict(moves=int(moves.sum()),turns=int(turns.sum()),
                moves_retained=int(((dq[:,-1]*d[:,-1]>0)&moves).sum()),
                turns_retained=int(((dq[:,0]*dq[:,1]<0)&turns).sum()))


@torch.inference_mode()
def examine(job):
    root,arm,seed,role=job
    torch.set_num_threads(1)
    rec=read(Path("/var/tmp/role638.dst-01/recipe.json"));names=rec["list"]["columns"]
    arch=read(Path("/var/tmp/role633.strict-01/data/MODEL_CONFIG.json"))["architecture"].copy()
    arch.pop("head_width")
    enc,head=build(rec,arch,role,arm)
    node=root/arm/str(seed);q=read(node/"journal/0020.json")["roles"][role]
    p=node/"artifacts"/role/"4/20/reference.pt";checked(p,q["checkpoint"])
    st=torch.load(p,weights_only=True,map_location="cpu")["state"]
    if st["input_contract"]!=q["input_contract"] or st["epoch"]!=20:raise ValueError("checkpoint identity")
    torch.nn.ModuleList([enc,head]).eval().load_state_dict(st["net"])
    raw=np.load(root/"panels/A.npy",mmap_mode="r");times=np.load(root/"panels/time.npy")
    years=times.astype("datetime64[ns]").astype("datetime64[Y]").astype(str)
    rng=np.random.default_rng(647)
    ix=np.concatenate([np.sort(rng.choice(np.flatnonzero(years==y),256,replace=False))
                       for y in ("2020","2021","2022","2023","2024")])
    x=torch.from_numpy(raw[ix]).transpose(1,2).contiguous();tr=times[ix]<MON
    books=read(root/"panels/manifest.json")["config"]["books"]
    g=rec["representation"]["resolved"];out=[]
    for branch,inds,kind,name in zip(enc.branches,g["indices"],g["kinds"],g["names"],strict=True):
        local=x[:,inds,:];base=branch(local);feat=base[:,:,-1].numpy().astype(float)
        # Fixed ridge probe: fit scale, intercept and decoder on FIT, score on monitor.
        mu=feat[tr].mean(0);sd=feat[tr].std(0);feat=(feat-mu)/np.where(sd>1e-8,sd,1)
        delta=(local[:,:,-1]-local[:,:,-2]).numpy();avg=delta[tr].mean(0)
        w=np.linalg.solve(feat[tr].T@feat[tr]+np.eye(feat.shape[1]),feat[tr].T@(delta[tr]-avg))
        y=delta[~tr];err=((feat[~tr]@w+avg-y)**2).sum(0);null=((y-avg)**2).sum(0)
        for j,i in enumerate(inds):
            # Only intervene on a single coordinate. Never move timestamps or shared channels.
            alter=local[~tr].clone();ref=branch(alter)[:,:,-1]
            alter[:,j,-2]=alter[:,j,-1].clone()
            effect=(branch(alter)[:,:,-1]-ref).abs().amax(1)
            if kind=="pointwise" and torch.count_nonzero(effect):raise ValueError("unexpected temporal dependence")
            changes=(delta[~tr,j]!=0)
            details={}
            for b in ("4","8"):
                values=local[~tr,j,:].numpy()
                book=books.get(names[i],{}).get(b)
                z=(np.asarray(book["centers"],values.dtype)[np.searchsorted(book["cuts"],values,side="right")]
                   if book else values)
                info=fidelity(values,z)
                alt=local[~tr].clone();alt[:,j,:]=torch.from_numpy(z)
                details.update({f"b{b}_{k}":v for k,v in info.items()})
                details[f"b{b}_mean_abs_max_activation"]=float((branch(alt)[:,:,-1]-ref).abs().amax(1).mean())
            out.append(dict(arm=arm,seed=seed,role=role,feature=names[i],group=name,kind=kind,
                            protected=names[i] not in books,**details,
                            changed_probe_rows=int(changes.sum()),monitor_rows=len(y),
                            mean_abs_max_activation=float(effect[changes].mean()) if changes.any() else None,
                            delta_linear_skill=float(1-err[j]/null[j]) if null[j]>1e-10 else None))
    if sorted(v["feature"] for v in out)!=sorted(names):raise ValueError("coverage")
    return out


if __name__=="__main__":
    root,out=map(Path,sys.argv[1:]);os.umask(0o077)
    panels=read(root/"panels/manifest.json")
    checked(root/"panels/A.npy",panels["arms"]["A"]["file"]);checked(root/"panels/time.npy",panels["clock"])
    jobs=[(root,a,s,r) for a in ("last","window") for s in (7,19,43) for r in ("CLOSE_BUY","CLOSE_SELL")]
    with ProcessPoolExecutor(max_workers=3) as pool: rows=sum(pool.map(examine,jobs),[])
    with out.open("x") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
