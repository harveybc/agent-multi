"""Recover a corrected H4 trajectory by replaying only committed, complete epochs."""
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import torch

from tools.role618_curve_review import review
from tools.role620_h4_manifest import ROOT, ROLES, checked, digest, read
from tools.role633_strict import key
from tools.role634_barrier import CheckpointRef, Plateau
from tools.role637_selector import observe


def terminal(rows, wait):
    epoch=len(rows)-1
    if epoch==2000:
        return "cap"
    if epoch>=180 and wait>=80 and review(rows,"patience").get("representative_epoch") is not None:
        return "patience"
    return "continue"


def publish(path, payload):
    # Publish without clobbering another writer or exposing a partial JSON file.
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        try:
            json.dump(payload,f,sort_keys=True,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
            os.link(tmp,path)
            fd=os.open(path.parent,os.O_DIRECTORY)
            try: os.fsync(fd)
            finally: os.close(fd)
        finally: tmp.unlink(missing_ok=True)


class Timeline:
    def __init__(self,seed,preflight,clocks):
        self.seed=seed
        self.roles=next(x["roles"] for x in preflight["runs"] if x["seed"]==seed)
        self.clocks=clocks
        self.rows=[]
        self.history={}
        self.gate=Plateau()
        self.status="continue"
        self.last=None

    def accept(self,row,artifacts):
        epoch=len(self.rows)
        if self.status!="continue" or (row["epoch"],row["seed"],row["years"])!=(epoch,self.seed,4):
            raise ValueError("terminal or wrong timeline")
        roles=row["roles"]
        if set(roles)!=set(ROLES) or row["quartet"]!=key({r:q["checkpoint"] for r,q in roles.items()}):
            raise ValueError("wrong quartet")
        lr=self.opts[0].param_groups[0]["lr"] if epoch else .0003
        for r in ROLES:
            q=roles[r]; expected=self.roles[r]
            if (q["role"],q["epoch"],q["seed"],q["years"],q["contract"],key(q["input_contract"]))!=(
                    r,epoch,self.seed,4,expected["contract"],expected["contract"]):
                raise ValueError("mixed training contract")
            rows=expected["rows"] if epoch else 0
            steps=(rows+511)//512
            if (q["visits"],q["steps"],q["lr"])!=(rows,steps,lr): raise ValueError("coverage or LR")
            path=artifacts/r/"4"/str(epoch)
            checked(path/"reference.pt",q["checkpoint"])
            checked(path/"bank.npz",q["bank"])
            st=torch.load(path/"reference.pt",weights_only=True,map_location="cpu")["state"]
            if (st["input_contract"],st["cursor"],st["role"],st["epoch"],st["batch"])!=(
                    q["input_contract"],steps,r,epoch,512):
                raise ValueError("wrong checkpoint contents")
            if (not st["net"] or bool(st["adam"]["state"])!=bool(epoch) or
                    not all(st[k].numel() for k in ("rng","cpu")) or
                    any(g["lr"]!=lr for g in st["adam"]["param_groups"])):
                raise ValueError("incomplete restart state")
            order=torch.randperm(expected["rows"],generator=torch.Generator().manual_seed(
                q["input_contract"]["shuffle_seed"]+100*(epoch-1)))
            if not torch.equal(st["order"],order) or q["order"]!=digest(order.numpy()):
                raise ValueError("order mismatch")
        curve={"epoch":epoch}
        if set(row["splits"])!={"fit","monitor"}: raise ValueError("missing account")
        for split,b in row["splits"].items():
            if any(b[k]!=self.clocks[split][k] for k in ("interval","input_clock","consulted_clock")):
                raise ValueError("wrong account clock")
            p=float(b["annual_pp"]); a=float(b["entries_week"])
            if not math.isfinite(p) or not math.isfinite(a) or p<=-100 or a<0:
                raise ValueError("invalid account")
            name="train" if split=="fit" else "monitor"
            curve[name+"_pp"]=p
            curve[name+"_entries_week"]=a
        if not epoch:
            self.mods,self.opts=([CheckpointRef(roles[r]) for r in ROLES] for _ in range(2))
        for r,m,o in zip(ROLES,self.mods,self.opts,strict=True):
            for ref in (m,o):
                ref.epoch=epoch
                ref.checkpoint=roles[r]["checkpoint"]
        sel=observe(self.gate,self.mods,self.opts,epoch,curve["monitor_pp"],
                    curve["monitor_entries_week"],row["quartet"],self.history)
        self.rows.append(curve)
        self.status=terminal(self.rows,sel["wait_es"])
        record=dict(previous=self.last,account=key(row["splits"]),curve=curve,seed=self.seed,
                    contracts={r:self.roles[r]["contract"] for r in ROLES},selector=sel,status=self.status)
        self.last=key(record)
        return record


def replay(archive,dest,artifacts):
    preflight=read(ROOT/"docs/work_plan/639_multiseed_preflight/PREFLIGHT.json")
    rows=archive["runs"]["4"]
    dest.mkdir(parents=True,exist_ok=True,mode=0o700)
    t=Timeline(7,preflight,rows["0"]["splits"])
    files=sorted(dest.glob("epoch-*.json"))
    if [p.name for p in files]!=[f"epoch-{e:04}.json" for e in range(len(files))] or len(files)>len(rows):
        raise ValueError("unknown epoch or journal gap")
    for e in range(len(rows)):
        r=rows[str(e)]
        record=t.accept(r,artifacts)
        if record["selector"]!=r["selector"]: raise ValueError("native selector disagreement")
        path=dest/f"epoch-{e:04}.json"
        if path.exists():
            if record!=read(path): raise ValueError("committed epoch changed")
        else: publish(path,record)
    return t


if __name__=="__main__":
    replay(read(ROOT/"docs/work_plan/638_corrected_clock_pair/RESULT.json"),Path(sys.argv[1]),Path(sys.argv[2]))
