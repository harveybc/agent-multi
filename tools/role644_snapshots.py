"""Private content-verified snapshots of the running 643 experiment; read-only upstream."""
import argparse
import os
import shutil
import time
from pathlib import Path

from tools.role620_h4_manifest import ROLES, checked, read
from tools.role633_strict import key
from tools.role642_epoch_journal import publish


def capture(src,dst,seed,e):
    j=src/str(seed)/"journal"/f"{e:04}.json"
    entry=read(j);r=entry["record"]
    if (r["seed"],r["curve"]["epoch"],key(entry["roles"]))!=(seed,e,entry["role_seal"]):
        raise ValueError("journal identity")
    where=dst/str(seed)/str(e);where.mkdir(parents=True,exist_ok=True)
    for role in ROLES:
        ck=src/str(seed)/"artifacts"/role/"4"/str(e)/"reference.pt"
        copy=where/(role+".pt")
        if not copy.exists():
            shutil.copyfile(ck,copy)
        checked(copy,entry["roles"][role]["checkpoint"])
    journal=where/"journal.json"
    if not journal.exists():publish(journal,entry)
    if read(journal)!=entry:raise ValueError("journal changed")
    return entry


def main(src,dst):
    os.umask(0o077);dst.mkdir(mode=0o700,parents=True,exist_ok=False)
    plan={}
    for seed in (7,19,43):
        latest=int(sorted((src/str(seed)/"journal").glob("*.json"))[-1].stem)
        a=read(src/str(seed)/"journal"/f"{latest:04}.json")["record"]
        pair=[latest,latest+1] if a["status"]=="continue" else [latest-1,latest]
        plan[str(seed)]={"matched":[179,180],"current":pair,"status_at_capture":a["status"]}
        for e in sorted({0,179,180,*[n for n in pair if n<=latest]}):capture(src,dst,seed,e)
    publish(dst/"plan.json",plan)
    deadline=time.monotonic()+1200
    for seed,info in plan.items():
        e=info["current"][1]
        while not (src/seed/"journal"/f"{e:04}.json").exists():
            if time.monotonic()>deadline:raise TimeoutError("next epoch not committed: "+seed)
            time.sleep(2)
        capture(src,dst,int(seed),e)
    publish(dst/"complete.json",{"plan":key(plan)})


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("dest",type=Path)
    a=p.parse_args();main(a.source,a.dest)
