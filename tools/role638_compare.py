"""Seal a completed contrast only after the original panel also reproduced its trained state."""
from pathlib import Path
import sys
import numpy as np
from tools.role635_folds import key,publish
from tools.role620_h4_manifest import ROOT,ROLES,MON,checked,read,file_sha


def main(dest,control,old):
    source=read(dest/"RESULT.json");summary={};receipts=[]
    for y in (4,8):
        summary[y]={}
        for e in (0,1):
            r=source["runs"][str(y)][str(e)]
            ref=read(ROOT/f"docs/work_plan/636_epoch_evidence/h{y}/epoch-{e}.json")
            if key(ref)!=r["control"]:raise ValueError("changed control ledger")
            deltas={}
            for role in ROLES:
                role_row=r["roles"][role];old_role=ref["roles"][role]
                if e:
                    receipt=read(control/"results"/role/str(y)/"CONTROL.json")
                    if ((receipt["role"],receipt["years"],receipt["checkpoint"],receipt["full_state_identical"])!=
                            (role,y,old_role["checkpoint"],True) or receipt["visits"]!=role_row["visits"]):
                        raise ValueError("original state not reproduced")
                    receipts.append(receipt)
                src=dest/"results"/role/str(y)/str(e)/"bank.npz";parent=old/f"{role}-{y}-{e}.npz"
                checked(src,role_row["bank"]);checked(parent,old_role["bank"])
                with np.load(src) as a,np.load(parent) as b:
                    np.testing.assert_array_equal(a["time"],b["time"]);mon=a["time"]>=MON
                    dif=np.abs(a["scores"][mon].astype(np.float64)-b["scores"][mon])
                deltas[role]=dict(max_abs=float(dif.max()),mean_abs=float(dif.mean()),
                    changed_ticks=int((dif!=0).any(axis=(1,2)).sum()),ticks=len(dif))
            summary[y][e]=dict(comparison=r["comparison"],monitor_logit_deltas=deltas,
                exact_book_hashes={s:{k:r["splits"][s][k]==ref["splits"][s][k] for k in
                    ("actions_sha256","ledger_sha256","equity_sha256")} for s in ("fit","monitor")})
    publish(dest/"PAIRED.json",dict(seed=7,source=file_sha(dest/"RESULT.json"),results=summary,
                retrained_control_receipts=receipts,convergence="not_evaluable_from_E0_E1"))


if __name__=="__main__":main(*map(Path,sys.argv[1:]))
