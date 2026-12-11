"""Paired retrospective training with a local native evaluator and two remote GPU workers."""
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

import numpy as np
import torch
from tools.role643_campaign import (DOC, BUNDLE, BASE, PY, PARENT, ROOT, ROLES, SEEDS, Timeline,
    checked, checkpoint, compare, key, market_for, native_books, publish, read, restore, run_remote, same, send)
from tools.role620_h4_manifest import file_sha


def final_report(timelines):
    arms={a:compare([(s,timelines[a,s].rows,timelines[a,s].status) for s in SEEDS]) for a in "ABC"}
    pairs={}
    for a in "BC":
        if any(arms[b]["state"]!="repeatable_curve" for b in ("A",a)):
            pairs[a]={"state":"inconclusive_nonrepeatable"}
            continue
        diffs={s:arms[a]["seeds"][s]["representative_monitor_pp"]-
                 arms["A"]["seeds"][s]["representative_monitor_pp"] for s in SEEDS}
        pairs[a]=dict(state="consistent_positive_difference" if min(diffs.values())>0 else "no_consistent_gain",
                      paired_monitor_delta_pp=diffs)
    return dict(arms=arms,paired_vs_A=pairs,promotion=False)


def main(dest,host,control):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+",host):raise ValueError("invalid SSH alias")
    os.umask(0o077);dest.mkdir(parents=True,exist_ok=True)
    lock=(dest/"lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=read(dest/"panels/manifest.json");seal=key(manifest)
    devices=run_remote(host,"nvidia-smi","--query-gpu=name,uuid","--format=csv,noheader").splitlines()
    if len(devices)!=2:raise ValueError("two pinned GPU devices required")
    devices=[line.split(", ") for line in devices]
    files=sorted(p for d in ("tools","app","agent_plugins","env_plugins") for p in (ROOT/d).rglob("*.py")
                 if "__pycache__" not in p.parts)
    inputs=key({str(p.relative_to(ROOT)):file_sha(p) for p in files})
    remote="/var/tmp/role645-"+inputs[:16]
    req=dict(panel=seal,sources=inputs,devices=devices,arms=list("ABC"),seeds=SEEDS,scope="retrospective")
    if (dest/"effective.json").exists():
        if key(read(dest/"effective.json"))!=key(req):raise ValueError("run signature changed")
    else:publish(dest/"effective.json",req)
    run_remote(host,"mkdir","-m700","-p",remote+"/src",remote+"/panels")
    sp.run(["rsync","-a","--files-from=-",str(ROOT)+"/",host+":"+remote+"/src/"],
           input="\n".join(str(p.relative_to(ROOT)) for p in files)+"\n",text=True,check=True)
    send(str(dest/"panels")+"/",host+":"+remote+"/panels/")
    archive=read(DOC/"638_corrected_clock_pair/RESULT.json")
    clocks=archive["runs"]["4"]["0"]["splits"]
    real=market_for(PARENT,read(PARENT/"SPEC.json"),read(BUNDLE/"RECIPE.json"))
    risk=read(BASE/"data/RISK.json")
    checked(BASE/"data/RISK.json",archive["runs"]["4"]["1"]["roles"][ROLES[0]]["input_contract"]["risk"])
    ts=np.load(dest/"panels/time.npy"); torch.set_num_threads(1)
    timelines={}; logs={}
    for a in "ABC":
        pre=read(DOC/"639_multiseed_preflight/PREFLIGHT.json")
        for run in pre["runs"]:
            s=run["seed"];base=read(control/str(s)/"journal/0000.json")
            for r,q in run["roles"].items():
                ident=dict(base["roles"][r]["input_contract"])
                if key(ident)!=q["contract"]:raise ValueError("mismatched control")
                q["base_contract"]=q["contract"]
                if a!="A":ident.update(encoding=a,panel=manifest["arms"][a]["file"],panel_seal=seal)
                q["contract"]=key(ident)
            t=timelines[a,s]=Timeline(s,pre,clocks)
            log=dest/a/str(s)/"journal";log.mkdir(parents=True,exist_ok=True)
            paths=sorted(log.glob("*.json"))
            if [p.name for p in paths]!=[f"{i:04}.json" for i in range(len(paths))]:raise ValueError("journal gap")
            entries=logs[a,s]=[read(p) for p in paths];restore(t,entries)
    while any(t.status=="continue" for t in timelines.values()):
        # Verify E0 -> E1 and replay for each encoding before filling the other timelines.
        _,e,s,a=min((0 if s==7 and len(t.rows)<2 else 1,len(t.rows),s,a)
                    for (a,s),t in timelines.items() if t.status=="continue")
        t=timelines[a,s];entries=logs[a,s];root=dest/a/str(s)
        parent=entries[-1]["record"]["selector"]["next_weights_epoch"] if e else -1
        def hashes(n):return {r:q["checkpoint"] for r,q in entries[n]["roles"].items()} if e else {}
        job=dict(seed=s,epoch=e,arm=a,panel_seal=seal,expected=t.roles,parent_epoch=parent,previous=hashes(e-1),
                 anchor=hashes(parent),lr=entries[-1]["record"]["selector"]["lr"] if e else .0003,
                 gpu={r:devices[i%2][0] for i,r in enumerate(ROLES)})
        print(f"dispatch arm={a} seed={s} epoch={e}",flush=True)
        def shard(i):
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                stage=Path(tmp);src=stage/"input";src.mkdir();publish(src/"job.json",job)
                for r in ROLES[i::2]:
                    if not e:continue
                    for n,label in [(e-1,"previous")]+([(parent,"anchor")] if parent!=e-1 else []):
                        ck=checkpoint(root,r,n);checked(ck,hashes(n)[r])
                        dst=src/r/label;dst.mkdir(parents=True);os.link(ck,dst/"reference.pt")
                work=run_remote(host,"mktemp","-d",remote+"/tmp.XXXXXXXX")
                if not re.fullmatch(re.escape(remote)+r"/tmp\.[A-Za-z0-9]+",work):raise ValueError("unexpected workspace")
                try:
                    send(str(src),host+":"+work+"/")
                    for r in ROLES[i::2]:
                        def invoke(name):
                            run_remote(host,"env","OPENBLAS_NUM_THREADS=1","OMP_NUM_THREADS=2","MKL_NUM_THREADS=1",
                                "CUBLAS_WORKSPACE_CONFIG=:4096:8","CUDA_VISIBLE_DEVICES="+devices[i][1],
                                f"PYTHONPATH={remote}/src:{remote}/src/tools",PY,remote+"/src/tools/role645_worker.py",
                                work+"/input",work+"/"+name,r,remote+"/panels")
                            path=stage/name;path.mkdir()
                            for f in ("role.json","bank.npz","reference.pt"):send(host+":"+work+"/"+name+"/"+f,path)
                            return path
                        path=invoke(r)
                        if s==7 and e==1:
                            second=invoke("repeat_"+r);p,q=(read(d/"role.json") for d in (path,second))
                            if any(p[k]!=q[k] for k in ("fit_scores","gradient_samples","stats","order","weight_space")):
                                raise ValueError("restart divergence")
                            with np.load(path/"bank.npz") as z,np.load(second/"bank.npz") as z2:
                                for k in z.files:np.testing.assert_array_equal(z[k],z2[k])
                            if not same(*(torch.load(d/"reference.pt",weights_only=True,map_location="cpu")["state"]
                                          for d in (path,second))):raise ValueError("divergent optimizer state")
                        target=checkpoint(root,r,e).parent;target.mkdir(parents=True,exist_ok=True)
                        for f in path.iterdir():
                            os.replace(f,target/f.name)
                            with (target/f.name).open("rb") as h:os.fsync(h.fileno())
                        fd=os.open(target,os.O_DIRECTORY)
                        try:os.fsync(fd)
                        finally:os.close(fd)
                finally:run_remote(host,"rm","-rf","--",work)
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(shard,(0,1)))
        roles={};values=[];means=[]
        for r in ROLES:
            path=checkpoint(root,r,e).parent;roles[r]=q=read(path/"role.json")
            checked(path/"bank.npz",q["bank"])
            with np.load(path/"bank.npz") as z:
                np.testing.assert_array_equal(z["time"],ts);values.append(z["scores"]);means.append(z["means"])
        books=native_books(ts,values,means,clocks,real,real,risk,False)
        row=dict(years=4,seed=s,epoch=e,roles=roles,splits=books,quartet=key({r:q["checkpoint"] for r,q in roles.items()}))
        entry=dict(record=t.accept(row,root/"artifacts"),books=books,roles=roles,role_seal=key(roles))
        publish(root/"journal"/f"{e:04}.json",entry);entries.append(entry)
        print(f"committed arm={a} seed={s} epoch={e} status={t.status}",flush=True)
        for r in ROLES:
            (checkpoint(root,r,e).parent/"bank.npz").unlink()
            for old in {e-21,entries[-2]["record"]["selector"]["champion"] if e else None}:
                if old and old>1 and old<e-20 and old!=t.gate.anchor_epoch:checkpoint(root,r,old).unlink(missing_ok=True)
        if t.status!="continue":
            with (root/"curves.csv").open("w") as f:
                w=csv.DictWriter(f,fieldnames=list(t.rows[0]));w.writeheader();w.writerows(t.rows)
            sp.run([sys.executable,"-m","tools.role618_curve_review",str(root/"curves.csv"),str(root/"plot"),
                    "--stop",t.status],check=True)
    if not (dest/"comparison.json").exists():
        report=final_report(timelines)
        report["representatives"]={}
        for (a,s),entries in logs.items():
            i=report["arms"][a].get("seeds",{}).get(s,{}).get("representative_epoch")
            if i is None:continue
            item=entries[i]
            report["representatives"][f"{a}-{s}"]=dict(epoch=i,books=item["books"],
                role_metrics={r:q["stats"] for r,q in item["roles"].items()})
        publish(dest/"comparison.json",report)


if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
