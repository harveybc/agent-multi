"""Receipt-driven dispatcher for registered plan jobs; no implicit model promotion."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

REPO=Path(__file__).resolve().parents[1]
QUEUE=REPO/"docs/work_plan/569_plan_queue/queue.json"
STATE=Path.home()/".local/state/agent-multi/master-queue"


def validate(jobs):
    seen=set()
    for j in jobs:
        key=j["id"]
        if not re.fullmatch(r"[a-z0-9-]+",key) or key in seen or not (
            set(j.get("after",[]))|set(j.get("requires",{})))<=seen:
            raise ValueError(f"invalid job or dependency: {key}")
        seen.add(key)


def dispatch(jobs,state_dir,run):
    validate(jobs)
    state_dir.mkdir(parents=True,exist_ok=True)
    state={}
    with (state_dir/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for j in jobs:
            key=j["id"]
            path=state_dir/(key+".json")
            sig=hashlib.sha256(json.dumps(j,sort_keys=True).encode()).hexdigest()
            row=json.loads(path.read_text()) if path.exists() else dict(spec=sig,attempts=0)
            if row["spec"]!=sig:
                raise ValueError("changed registered job: allocate a new ID: "+key)
            if row.get("status") in ("done","skipped") or row["attempts"]>=3:
                state[key]=row
                continue
            deps=set(j.get("after",[]))|set(j.get("requires",{}))
            if any(state.get(k,{}).get("status") not in ("done","skipped") for k in deps):
                continue
            if any(state[k].get("verdict")!=v for k,v in j.get("requires",{}).items()):
                row.update(status="skipped",reason="required verdict not present")
            else:
                try:
                    row["attempts"]+=1
                    verdict=run(j)
                    if not isinstance(verdict,str) or not verdict:
                        raise ValueError("missing verdict")
                    row.update(status="done",verdict=verdict)
                    row.pop("error",None)
                except Exception as exc:
                    row.update(status="failed",error=str(exc))
            temp=path.with_suffix(".tmp")
            temp.write_text(json.dumps(row,indent=2)+"\n")
            os.replace(temp,path)
            state[key]=row
    return state


def run(j):
    if "receipt" in j:
        return json.loads((REPO/j["receipt"]).read_text())["decision"]
    dest=STATE/j["id"]
    dest.mkdir(exist_ok=True)
    with (dest/"job.log").open("a") as log:
        subprocess.run([sys.executable,"-m",j["module"],*j.get("args",[]),str(dest)],
                       cwd=REPO,stdout=log,stderr=log,check=True)
    return json.loads((dest/"result.json").read_text())["decision"]


if __name__=="__main__":
    jobs=json.loads(QUEUE.read_text())
    result=dispatch(jobs,STATE,run)
    missing=[j["id"] for j in jobs if j["id"] not in result]
    failed=[k for k,v in result.items() if v["status"]=="failed"]
    status=dict(state="failure_or_dependency" if missing or failed else "registered_queue_exhausted",
                failed=failed,waiting=missing,done=[k for k,v in result.items() if v["status"]=="done"],
                skipped=[k for k,v in result.items() if v["status"]=="skipped"])
    tmp=STATE/"QUEUE_STATUS.tmp"
    tmp.write_text(json.dumps(status,indent=2)+"\n")
    tmp.replace(STATE/"QUEUE_STATUS.json")
    if any(r["status"]=="failed" for r in result.values()):
        sys.exit(1)
