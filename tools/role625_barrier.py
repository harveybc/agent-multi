"""Offline integration witness: sealed decisions between real distributed epochs."""
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from tools.role622_restart import ROLES, read, run
from tools.role621_plateau import Plateau
from tools.role624_fixture import Ref


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put(path,data):
    if path.exists(): raise FileExistsError(path)
    pending=path.with_suffix(".tmp")
    pending.write_text(json.dumps(data,indent=2,allow_nan=False))
    pending.replace(path)


def instruction(root,e,role):
    if e not in (1,2,3) or role not in ROLES: raise ValueError("outside witness scope")
    gate=read(root/f"decision-{e}.json")
    result=root/f"result-{e-1}.json"
    if (gate["run"]!=root.name or gate["next"]!=e or gate["previous_book_digest"]!=checksum(result)
            or set(gate["parents"])!=set(ROLES)):
        raise ValueError("invalid epoch barrier")
    history=read(result)
    if (len(history["books"])!=2 or history["epoch"]!=e-1 or
            gate["parents"]!={r:history["workers"][r]["snapshot_sha256"] for r in ROLES}):
        raise ValueError("invalid parent quartet")
    parent=root/f"e{e-1}"/role
    if checksum(parent/"reference.pt")!=gate["parents"][role]: raise ValueError("checkpoint changed")
    if gate["event"] not in ("start","continue","champion") or gate["lr"]!=.0003:
        raise ValueError("out-of-scope action in three-epoch witness")
    return parent


def worker(src,out,e,role,card):
    parent=instruction(out,e,role) if e else None
    dest=out/f"e{e}"/role
    dest.mkdir(parents=True,exist_ok=False)
    run(SimpleNamespace(source=src,out=dest,role=role,fixture=False,expect_gpu=card,real_cuda=True,
                        mode="reference",technical_epoch=e,initial_eval=e==0,timeline=parent,anchor=None))
    put(dest/"snapshot.json",dict(epoch=e,sha256=checksum(dest/"reference.pt"),
                                 grant_sha256=checksum(out/f"decision-{e}.json") if e else None))


def ledger(src,out,e):
    from tools.role623_check import run as replay
    from tools.role624_review import metrics
    from tools.role620_h4_manifest import ROOT
    prev=read(ROOT/"docs/work_plan/624_continuation/RESULT.json")["epochs"]
    dest=out/f"e{e}"
    r=replay("reference",src,dest,time.time(),initial_eval=e==0)
    books=r["books"]
    for role,w in r["workers"].items():
        s=read(dest/role/"snapshot.json")
        if (w["technical_epoch"]!=e or s["epoch"]!=e or
                s["grant_sha256"]!=(checksum(out/f"decision-{e}.json") if e else None)):
            raise ValueError("wrong grant used")
        w["snapshot_sha256"]=s["sha256"]
        if e and w["score_hash"]!=prev[f"e{e}"]["workers"][role]["score_hash"]:
            raise ValueError("diverged from sealed policy")
    if e and books!=prev[f"e{e}"]["books"]: raise ValueError("economic regression")
    report=dict(epoch=e,books=books,workers=r["workers"])
    result=out/f"result-{e}.json"
    put(result,report)
    gate=Plateau()
    models,opts=([Ref() for _ in ROLES] for _ in range(2))
    event="start"
    for j in range(1,e+1):
        for ref in models+opts: ref.epoch=j
        val,activity=metrics(read(out/f"result-{j}.json")["books"][1])
        event=gate.observe(models,opts,j,val,activity)
    decision=dict(run=out.name,next=e+1,previous_book_digest=checksum(result),event=event,
                  champion=gate.anchor_epoch,lr=opts[0].param_groups[0]["lr"],lr_wait=gate.waits,
                  es_wait=gate.es_waits,parents={k:w["snapshot_sha256"] for k,w in r["workers"].items()})
    put(out/(f"decision-{e+1}.json" if e<3 else "END.json"),decision)
    print(e,event,books[1]["net_usd"],flush=True)


if __name__=="__main__":
    cmd,src,out,e,*args=sys.argv[1:]
    (worker if cmd=="worker" else ledger)(Path(src),Path(out),int(e),*args)
