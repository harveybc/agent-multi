"""Reject a changed clock, incomplete branch, changed scores or a changed book."""
import json
import sys
from pathlib import Path
from tools.role622_restart import ROLES, read


def compare(a,b):
    labels={"e1","e2","e3","rollback3"}
    if set(a["epochs"])!=labels or set(b["epochs"])!=labels:
        raise ValueError("missing branch")
    for k in labels:
        x,y=a["epochs"][k],b["epochs"][k]
        if x["books"]!=y["books"] or len(x["books"])!=2:
            raise ValueError("native book changed: "+k)
        if set(x["workers"])!=set(ROLES) or set(y["workers"])!=set(ROLES):
            raise ValueError("incomplete quartet")
        for role in ROLES:
            for field in ("device","rows","score_hash","inference_rows","executed_batches"):
                if x["workers"][role][field]!=y["workers"][role][field]:
                    raise ValueError("changed worker: "+role+" "+field)
    if a["real_curve"]!=b["real_curve"] or a["forced_scheduler_event"]!=b["forced_scheduler_event"]:
        raise ValueError("scheduler trajectory changed")
    return dict(matched_branches=4,matched_books=8,matched_role_projections=16,
                first_epoch_shared=True,independent_seeds=False)


if __name__=="__main__":
    a,b,out=map(Path,sys.argv[1:])
    res=compare(read(a/"RESULT.json"),read(b/"RESULT.json"))
    with out.open("x") as f: json.dump(res,f,indent=2)
