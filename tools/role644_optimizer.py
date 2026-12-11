"""Distinguish a small accumulated update from an optimizer that never stepped."""
import os
from pathlib import Path
import sys
import numpy as np
import torch
from tools.role644_analysis import ROLES,read,checked,save_json,group


def main(src,out):
    os.umask(0o077);torch.set_num_threads(1);result={}
    for seed,plan in read(src/"plan.json").items():
        for a,b in sorted({tuple(plan[k]) for k in ("matched","current")}):
            for role in ROLES:
                def load(epoch):
                    d=src/seed/str(epoch);j=read(d/"journal.json")
                    f=d/(role+".pt");checked(f,j["roles"][role]["checkpoint"])
                    return torch.load(f,weights_only=True,map_location="cpu")["state"],j
                x,j=load(a);y,k=load(b)
                if j["record"]["selector"]["next_weights_epoch"]!=a:raise ValueError("rollback boundary")
                old=x["adam"]["state"];new=y["adam"]["state"]
                if set(old)!=set(new) or not new:raise ValueError("Adam identity")
                advances={int(new[n]["step"]-old[n]["step"]) for n in new}
                if advances!={k["roles"][role]["steps"]}:raise ValueError("unexpected Adam steps")
                by={}
                for n,arr in x["net"].items():
                    if not n.endswith((".weight",".bias","_weight","_bias",".gate")):continue
                    p=by.setdefault(group(n),[0,0])
                    p[0]+=int((y["net"][n]==arr).sum());p[1]+=arr.numel()
                same,total=np.sum(list(by.values()),axis=0)
                result[f"{seed}-{role}-{b}"]=dict(unchanged=float(same/total),by=by,
                    adam_steps=advances.pop(),lr=k["roles"][role]["lr"])
    save_json(out,result)


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
