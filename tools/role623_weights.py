"""Verify actual parameter movement across the last five real optimizer steps."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def inspect(path):
    load = lambda p: torch.load(path/p, map_location="cpu", weights_only=True)
    a, b = load("anchor.pt"), load("reference.pt")["state"]
    if b["cursor"]-a["cursor"] != 5 or a["role"] != b["role"] or a["order_hash"] != b["order_hash"]:
        raise ValueError("unpaired weights")
    groups = {}
    for name, x in a["net"].items():
        key = name.split(".")
        if key[1] not in {"branches","core","fusion","post_fusion","net"} or name.endswith(("positions","causal_mask")):
            continue
        group = ".".join(key[1:3]) if key[1]=="branches" else key[1]
        y = b["net"][name]
        u = x.double()
        d = y.double()-u
        entry = groups.setdefault(group,[0.,0.])
        entry[0] += float(d.square().sum())
        entry[1] += float(u.square().sum())
    branches = [k for k in groups if k.startswith("branches.")]
    if not branches or not {"net","core","fusion","post_fusion"}.issubset(groups):
        raise ValueError("missing module")
    rel = {k:float(np.sqrt(d/max(s,1e-30))) for k,(d,s) in groups.items()}
    if not all(np.isfinite(v) and v>0 for v in rel.values()):
        raise ValueError("nonfinite or unchanged module")
    return dict(role=a["role"],branches=len(branches),steps=5,relative_l2=rel)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("roles",nargs="+")
    args=p.parse_args()
    torch.set_num_threads(1)
    for role in args.roles:
        result=inspect(args.out/role)
        (args.out/role/"WEIGHTS.json").write_text(json.dumps(result,indent=2,allow_nan=False))
