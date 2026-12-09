"""Non-governing complete-epoch wiring and restart witness for the two 629 arms."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tools.role622_restart import ROLES, align, checked, digest, eligible, read, run


def targets(ts,ids,values,lo,hi):
    decision,origin,maturity=ids.T
    if not eligible(origin,decision,maturity,lo,hi).all() or not np.isfinite(values).all():
        raise ValueError("unpurged or nonfinite targets")
    ticks=align(ts,decision,np.ones(len(ts),bool))
    align(ts,origin,np.ones(len(ts),bool))
    return ticks, values[:,:3], values[:,-2]


def loader(years):
    def load(root,role,fixture):
        if fixture: raise ValueError("real labels required")
        man=read(root/"LABELS.json")
        checked(root/"LABELS.json","51ee8cd205319201badc1d21541407058de22c209e8ff5dd28c185b3be5cc076")
        checked(root/"RISK.json",man["risk_sha256"])
        checked(root/"H8.npz",man["h8_sha256"])
        checked(root/"MODEL_CONFIG.json","ec4220fd36ccac2b5cc127ebb4b121dfa0043d7d019b5485c4b0cdc87f166e9c")
        checked(root/"RECIPE.json","96a5fb87d843d49f80274aff90e68de9de955101d99823e8f2b5b227f01d3021")
        rec=read(root/"RECIPE.json")
        arch=read(root/"MODEL_CONFIG.json")["architecture"].copy()
        if arch.pop("head_width")!=8 or not arch["temporal_attention"]: raise ValueError("architecture")
        year=lambda n:pd.Timestamp(str(n),tz="UTC").value
        with np.load(root/"H8.npz") as z:
            t=z["time"]; mask=(t>=year(2024-years)) & (t<year(2024))
            x,ts=z["windows"][mask],t[mask]
        if x.shape!=({4:24026,8:48066}[years],13,61) or not np.isfinite(x).all():
            raise ValueError("incomplete raw inputs")
        parts=[]
        files=man[f"fit{years}"]
        if set(files)&set(man["monitor"]) or len(files)!=4*years: raise ValueError("split")
        for row in man["rows"]:
            if row["file"] not in files: continue
            p=root/"labels"/row["file"]
            checked(p,row["sha256"])
            with np.load(p) as z:
                ix,g,v=targets(ts,z[role+"_id"],z[role],year(row["year"]),year(row["year"]+1))
            if len(v)!=row["roles"][role]["rows"]: raise ValueError("missing rows")
            parts.append((ix,np.full(len(v),(3,6,12,24).index(row["horizon"])),g,v))
        ix,h,g,v=map(np.concatenate,zip(*parts))
        means=np.array([[v[(h==j)&(v<=0)].mean(),v[(h==j)&(v>0)].mean()] for j in range(4)])
        if not np.isfinite(means).all(): raise ValueError("class missing")
        return rec,arch,x,ix,h,g,v,means
    return load


def group(name):
    parts=name.split(".")
    return ".".join(parts[:3] if parts[1] in ("branches","core") else parts[:2])


class Witness:
    def initialize(self,net,steps):
        self.watch={0,steps//2,steps-1}
        self.groups={}
        self.input_grad={}
        self.initial=hashlib.sha256("".join(digest(p.detach().cpu().numpy()) for p in net.parameters()).encode()).hexdigest()

    def selected(self,n):
        return n in self.watch

    def before(self,net,x,n):
        if not all(m.training for m in net.modules()) or x.shape[1:]!=(13,61) or x.grad is None:
            raise ValueError("detached raw input or evaluation mode")
        g=x.grad.detach()
        if not g.isfinite().all() or not g.abs().max()>0: raise ValueError("no raw-input gradient")
        self.input_grad[n]=float(g.norm())
        self.snapshot={}
        for name,p in net.named_parameters():
            if not p.requires_grad or p.grad is None or not p.grad.isfinite().all():
                raise ValueError("inactive parameter: "+name)
            self.snapshot[name]=p.detach().clone()
            pair=self.groups.setdefault(group(name),[0.,0.])
            pair[0]+=float(p.grad.norm())**2

    def after(self,net,n):
        for name,p in net.named_parameters():
            if not p.isfinite().all(): raise ValueError("nonfinite update")
            self.groups[group(name)][1]+=float((p.detach()-self.snapshot[name]).norm())**2
        self.snapshot.clear()

    def report(self):
        if set(self.input_grad)!=self.watch or not self.groups or any(min(pair)<=0 for pair in self.groups.values()):
            raise ValueError("missing gradient or weight change")
        return dict(initial=self.initial,raw_input_gradients=self.input_grad,
                    group_gradient_delta_l2={g:np.sqrt(pair).tolist() for g,pair in self.groups.items()})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("role",choices=ROLES)
    ap.add_argument("years",type=int,choices=(4,8))
    ap.add_argument("expect_gpu")
    ap.add_argument("mode",choices=("reference","resume"))
    a=ap.parse_args()
    a.real_cuda=True; a.fixture=False
    a.out.mkdir(parents=True,exist_ok=True)
    w=Witness() if a.mode=="reference" else None
    run(a,load_arrays=loader(a.years),witness=w)
    if w:
        (a.out/"wiring.json").write_text(json.dumps(w.report(),indent=2,allow_nan=False)+"\n")
