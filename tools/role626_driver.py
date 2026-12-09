"""Online control, one committed epoch per position in an immutable journal."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tools.role620_h4_manifest import ROOT
from tools.role621_plateau import Plateau
from tools.role622_restart import ROLES,read
from tools.role623_check import run as replay
from tools.role624_fixture import Ref
from tools.role624_review import metrics
from tools.role625_barrier import checksum,put


class Control:
    def __init__(self):
        self.p=Plateau()
        self.models=[Ref() for _ in ROLES]
        self.opts=[Ref() for _ in ROLES]

    def observe(self,e,books):
        for ref in self.models+self.opts: ref.epoch=e
        val,activity=metrics(books[1])
        event=self.p.observe(self.models,self.opts,e,val,activity)
        return dict(event=event,champion=self.p.anchor_epoch,best=self.p.best,lr=self.opts[0].param_groups[0]["lr"],
                    lr_wait=self.p.waits,es_wait=self.p.es_waits)


def decide(out,e,state,history):
    c=state["champion"] if state["event"]=="restore_and_reduce" else e
    hashes=lambda j:{r:history[j]["workers"][r]["snapshot_sha256"] for r in ROLES}
    return dict(run=out.name,next=e+1,**state,timeline=hashes(e),weights=hashes(c))


def wave(src,base,out,e,br):
    start=time.time()
    subprocess.run(["bash","tools/run_role626.sh","wave",str(src),str(base),str(out),str(e),br],check=True)
    dest=out/f"{br}{e}"
    r=replay("reference",src,dest,start)
    for role,w in r["workers"].items():
        snap=read(dest/role/"snapshot.json")
        if w["technical_epoch"]!=e or snap["grant"]!=checksum(out/f"grant-{e}.json"):
            raise ValueError("wrong grant")
        w.update(snapshot_sha256=snap["sha256"],same_reference_state=snap["same_reference_state"])
    return dict(epoch=e,workers=r["workers"],books=r["books"],elapsed_s=time.time()-start)


def match(a,b):
    if a["books"]!=b["books"] or a["epoch"]!=b["epoch"]: raise ValueError("account/cursor divergence")
    for role in ROLES:
        x,y=a["workers"][role],b["workers"][role]
        if not y["same_reference_state"] or any(x[k]!=y[k] for k in
                ("device","executed_batches","unique_rows_visited","order_hash","score_hash","lr","weights_from_epoch")):
            raise ValueError("incomplete or divergent recovery: "+role)


def drive(src,base,out):
    p=Control(); hist={}
    for e in range(1,4):
        original=base/f"result-{e}.json"
        if checksum(original)!=checksum(ROOT/f"docs/work_plan/625_epoch_barrier/result-{e}.json"):
            raise ValueError("wrong H4 base")
        hist[e]=read(original)
        state=p.observe(e,hist[e]["books"])
    for e in range(4,102):
        g=decide(out,e-1,state,hist)
        f=out/f"grant-{e}.json"
        if f.exists():
            if read(f)!=g: raise ValueError("controller reconstruction changed")
        else: put(f,g)
        journal=out/f"result-{e}.json"
        interrupt=e==4 or state["event"]=="restore_and_reduce"
        ref=out/f"boundary-{e}.json"
        if not journal.exists():
            if interrupt and not ref.exists():
                put(ref,dict(pid=os.getpid(),epoch=e,grant_sha256=checksum(f),result=wave(src,base,out,e,"ref")))
                print("intentional process exit at sealed boundary",e,flush=True)
                return 75
            r=wave(src,base,out,e,"e")
            if interrupt:
                refdata=read(ref)
                if refdata["pid"]==os.getpid() or refdata["grant_sha256"]!=checksum(f):
                    raise ValueError("no independent controller recovery")
                match(refdata["result"],r)
                r["restored_process_verified"]=True
            put(journal,r)
        hist[e]=read(journal)
        state=p.observe(e,hist[e]["books"])
        print(json.dumps(dict(epoch=e,monitor_net=hist[e]["books"][1]["net_usd"],**state)),flush=True)
        if (interrupt and e>4) or (e>=100 and state["event"]!="restore_and_reduce"):
            from tools.role626_report import report
            report(base,out)
            put(out/"FINAL.json",dict(scope="NON_GOVERNING_H4_BOUNDARY_RECOVERY",epoch=e,
                                     natural_restore_verified=interrupt and e>4,early_restart_verified=hist[4]["restored_process_verified"],
                                     restored_champion=g["champion"] if interrupt else None,lr_used=g["lr"],
                                     books=hist[e]["books"],qualification=False))
            return 0
    raise RuntimeError("exceeded witness budget")


if __name__=="__main__":
    sys.exit(drive(*map(Path,sys.argv[1:])))
