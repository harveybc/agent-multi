"""Require complete real history, shared initialization and exact suffix restart."""
import argparse
import json
from pathlib import Path

from tools.role620_h4_manifest import ROLES,read


def summarize(root):
    m=read(root/"data/LABELS.json")
    rows=[]
    for role in ROLES:
        initial=None
        for y in (4,8):
            d=root/"results"/role/str(y)
            a,b,w=(read(d/f) for f in ("reference.json","resume.json","wiring.json"))
            n=sum(r["roles"][role]["rows"] for r in m["rows"] if r["file"] in m[f"fit{y}"])
            if not (a["unique_rows_visited"]==a["rows"]==n and a["executed_batches"]==a["epoch_batches"]==(n+511)//512
                    and b["executed_batches"]==5 and b["unique_rows_visited"]==n-512*a["cut"]
                    and a["score_hash"]==b["score_hash"] and a["order_hash"]==b["order_hash"]
                    and a["real_cuda"] and b["real_cuda"] and a["pid"]!=b["pid"]
                    and a["role"]==b["role"]==role and not a["fixture"] and not b["fixture"]):
                raise ValueError("incomplete or different replay")
            if initial is not None and w["initial"]!=initial: raise ValueError("unpaired weights")
            initial=w["initial"]
            rows.append(dict(role=role,years=y,gpu=a["device"],rows=n,updates=a["executed_batches"],
                             elapsed_s=a["elapsed_seconds"],resume_s=b["elapsed_seconds"],scores=a["score_hash"],**w))
    return dict(scope="NON_GOVERNING_WIRING_AND_RESTART_NO_VALIDATION_OR_B0",rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path)
    a=p.parse_args()
    (a.root/"RESULT.json").write_text(json.dumps(summarize(a.root),indent=2,allow_nan=False)+"\n")
