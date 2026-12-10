"""Durable retrospective H4 supervisor. One fixed device per role across all seeds."""
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from app.selected_input_market import market_for
from tools.role620_h4_manifest import FIT, MON, ROOT, ROLES, PARENT, checked, read
from tools.role622_restart import same
from tools.role628_h8 import BUNDLE
from tools.role633_strict import key
from tools.role634_barrier import CheckpointRef
from tools.role636_epoch_log import native_books
from tools.role637_selector import observe
from tools.role639_seed_preflight import SEEDS, compare
from tools.role642_epoch_journal import Timeline, publish, terminal

BASE=Path("/var/tmp/role633.strict-01")
CLOCK=Path("/var/tmp/role638.dst-01")
PY="/var/tmp/discrete-sac-probe-venv/bin/python"
REMOTE_CODE="/var/tmp/am-h4-643-"
DOC=ROOT/"docs/work_plan"


def out(cmd):
    return sp.check_output(cmd,text=True).strip()


def send(src,dst):
    sp.run(["rsync","-a",str(src),str(dst)],check=True)


def checkpoint(root,role,epoch):
    return root/"artifacts"/role/"4"/str(epoch)/"reference.pt"


def restore(t,entries):
    for epoch,entry in enumerate(entries):
        r=entry["record"]; b=entry["books"]; roles=entry["roles"]
        if (t.status!="continue" or r["previous"]!=t.last or r["seed"]!=t.seed or
            r["curve"]["epoch"]!=epoch or key(b)!=r["account"] or set(roles)!=set(ROLES) or
            r["contracts"]!={k:v["contract"] for k,v in t.roles.items()} or
            any(roles[k]["contract"]!=r["contracts"][k] for k in ROLES)):
            raise ValueError("corrupt epoch chain")
        if not epoch:
            t.mods,t.opts=([CheckpointRef(roles[k]) for k in ROLES] for _ in range(2))
        for k,m,o in zip(ROLES,t.mods,t.opts):
            for a in (m,o): a.epoch=epoch;a.checkpoint=roles[k]["checkpoint"]
        q=key({k:v["checkpoint"] for k,v in roles.items()})
        curve={"epoch":epoch}
        for s,n in (("fit","train"),("monitor","monitor")):
            if any(b[s][k]!=t.clocks[s][k] for k in ("interval","input_clock","consulted_clock")):
                raise ValueError("wrong clock on recovery")
            curve.update({n+"_pp":b[s]["annual_pp"],n+"_entries_week":b[s]["entries_week"]})
        sel=observe(t.gate,t.mods,t.opts,epoch,curve["monitor_pp"],curve["monitor_entries_week"],q,t.history)
        t.rows.append(curve);t.status=terminal(t.rows,sel["wait_es"])
        if (r["selector"],r["status"],r["curve"])!=(sel,t.status,curve) or key(entry["roles"])!=entry["role_seal"]:
            raise ValueError("journal/selector disagreement")
        t.last=key(r)


def run_remote(host,*args):
    return out(["ssh","-oBatchMode=yes","-oConnectTimeout=8",host,*map(str,args)])


def main(dest,host):
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+",host):raise ValueError("host alias")
    os.umask(0o077);dest.mkdir(parents=True,exist_ok=True)
    lock=(dest/"lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1)
    bootstrap={"role643_kernel.py":"role622_restart.py","role638_worker.py":"role638_worker.py",
               "role636_worker.py":"role636_worker.py","role643_worker.py":"role643_worker.py"}
    code=dest/"code";code.mkdir(exist_ok=True)
    for target,source in bootstrap.items():
        data=(ROOT/"tools"/source).read_bytes()
        p=code/target
        if p.exists() and p.read_bytes()!=data: raise ValueError("worker code changed")
        if not p.exists(): p.write_bytes(data)
    pre=read(DOC/"639_multiseed_preflight/PREFLIGHT.json")
    archive=read(DOC/"638_corrected_clock_pair/RESULT.json")
    clocks=archive["runs"]["4"]["0"]["splits"]
    gpu_args=["nvidia-smi","--id=0","--query-gpu=name,uuid","--format=csv,noheader"]
    devices=[out(gpu_args),run_remote(host,*gpu_args)]
    req=dict(recipe=key(archive["correction"]),code=key({k:hashlib.sha256((code/k).read_bytes()).hexdigest() for k in bootstrap}),
             sources=key({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in [Path(__file__).resolve(),ROOT/"tools/role642_epoch_journal.py",ROOT/"tools/role636_epoch_log.py",
                           ROOT/"tools/role637_selector.py",ROOT/"tools/role621_plateau.py",ROOT/"tools/role621_epoch.py"]}),
             seeds=list(SEEDS),devices=devices,preflight=key(pre),
             split_by_role={r:i%2 for i,r in enumerate(ROLES)},source=str(BASE),scope="retrospective H4 only")
    config=dest/"effective.json"
    if config.exists():
        if read(config)!=req:raise ValueError("campaign signature changed")
    else:publish(config,req)
    remote=REMOTE_CODE+req["code"][:16]
    run_remote(host,"mkdir","-p","-m700",remote)
    send(str(code)+"/",host+":"+remote+"/")
    real=market_for(PARENT,read(PARENT/"SPEC.json"),read(BUNDLE/"RECIPE.json"))
    checked(BASE/"data/RISK.json",archive["runs"]["4"]["1"]["roles"][ROLES[0]]["input_contract"]["risk"])
    risk=read(BASE/"data/RISK.json")
    with np.load(BASE/"data/H8.npz") as z,np.load(BASE/"data/mask.npz") as m:
        ts=z["time"][~m["affected"]];ts=ts[ts>=FIT]
    timelines={}; logs={}
    for seed in SEEDS:
        root=dest/str(seed);log=root/"journal";log.mkdir(parents=True,exist_ok=True)
        files=sorted(log.glob("*.json"))
        if [p.name for p in files]!=[f"{i:04}.json" for i in range(len(files))]:raise ValueError("journal gap")
        logs[seed]=entries=[read(p) for p in files]
        t=timelines[seed]=Timeline(seed,pre,clocks); restore(t,entries)
    env=["env","OPENBLAS_NUM_THREADS=1","MKL_NUM_THREADS=1","OMP_NUM_THREADS=2","CUBLAS_WORKSPACE_CONFIG=:4096:8",
         "CUDA_VISIBLE_DEVICES=0",f"PYTHONPATH={BASE}/src"]
    while any(t.status=="continue" for t in timelines.values()):
        # Earliest unfinished epoch first, including after a power loss.
        seed=min((len(t.rows),s) for s,t in timelines.items() if t.status=="continue")[1]
        t=timelines[seed]; root=dest/str(seed);e=len(t.rows);entries=logs[seed]
        parent=entries[-1]["record"]["selector"]["next_weights_epoch"] if e else -1
        def hashes(n):return {k:v["checkpoint"] for k,v in entries[n]["roles"].items()} if e else {}
        gpu={r:devices[i%2].split(",")[0].strip() for i,r in enumerate(ROLES)}
        job=dict(seed=seed,epoch=e,expected=t.roles,gpu=gpu,parent_epoch=parent,previous=hashes(e-1),anchor=hashes(parent),
                 lr=entries[-1]["record"]["selector"]["lr"] if e else .0003)
        def shard(i):
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                stage=Path(tmp);src=stage/"input";src.mkdir()
                publish(src/"job.json",job)
                for r in ROLES[i::2]:
                    if not e:continue
                    for n,label in [(e-1,"previous")]+([(parent,"anchor")] if parent!=e-1 else []):
                        dst=src/r/label;dst.mkdir(parents=True)
                        ck=checkpoint(root,r,n)
                        checked(ck,hashes(n)[r]);os.link(ck,dst/"reference.pt")
                temp=run_remote(host,"mktemp","-d",remote+"/run.XXXXXXXX") if i else str(stage)
                if i:send(str(src),host+":"+temp+"/")
                try:
                    for r in ROLES[i::2]:
                        def invoke(name):
                            data=stage/name
                            call=[*env,PY,(remote if i else str(code))+"/role643_worker.py",temp+"/input",temp+"/"+name,r]
                            if i:
                                run_remote(host,*call)
                                data.mkdir()
                                for f in ("reference.pt","bank.npz","role.json"):
                                    send(host+":"+temp+"/"+name+"/"+f,data)
                            else:sp.run(call,check=True,stdout=sp.DEVNULL,cwd=BASE/"src")
                            return data
                        packet=invoke(r)
                        if seed==7 and e==1:
                            repeat=invoke("repeat_"+r)
                            a,b=(read(p/"role.json") for p in (packet,repeat))
                            for field in ("stats","gradient_samples","visits","steps","order","fit_scores"):
                                if a[field]!=b[field]:raise ValueError("restart diverged: "+field)
                            with np.load(packet/"bank.npz") as x,np.load(repeat/"bank.npz") as y:
                                for k in x.files:np.testing.assert_array_equal(x[k],y[k])
                            states=[torch.load(p/"reference.pt",weights_only=True,map_location="cpu")["state"] for p in (packet,repeat)]
                            if not same(*states):raise ValueError("restart state diverged")
                        final=checkpoint(root,r,e).parent;final.mkdir(parents=True,exist_ok=True)
                        for f in ("reference.pt","bank.npz","role.json"):
                            os.replace(packet/f,final/f)
                            with (final/f).open("rb") as handle: os.fsync(handle.fileno())
                        fd=os.open(final,os.O_DIRECTORY)
                        try:os.fsync(fd)
                        finally:os.close(fd)
                finally:
                    if i and re.fullmatch(re.escape(remote)+r"/run\.[a-zA-Z0-9]+",temp):
                        run_remote(host,"rm","-rf","--",temp)
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(shard,range(2)))
        roles={};values=[];means=[]
        for r in ROLES:
            d=checkpoint(root,r,e).parent
            roles[r]=q=read(d/"role.json");checked(d/"bank.npz",q["bank"])
            with np.load(d/"bank.npz") as z:
                np.testing.assert_array_equal(z["time"],ts);values.append(z["scores"]);means.append(z["means"])
        books=native_books(ts,values,means,clocks,real,real,risk,False)
        row=dict(years=4,seed=seed,epoch=e,roles=roles,splits=books,quartet=key({r:q["checkpoint"] for r,q in roles.items()}))
        record=t.accept(row,root/"artifacts")
        entry=dict(record=record,books=books,roles=roles,role_seal=key(roles))
        publish(root/"journal"/f"{e:04}.json",entry); entries.append(entry)
        print(f"committed seed={seed} epoch={e} status={t.status}",flush=True)
        # Keep the late representative window and champion weights. Banks are regenerable.
        for r in ROLES:
            d=checkpoint(root,r,e).parent
            (d/"bank.npz").unlink()
            for old in {e-21,entries[-2]["record"]["selector"]["champion"] if e else None}:
                if old and old<e-20 and old!=t.gate.anchor_epoch:
                    checkpoint(root,r,old).unlink(missing_ok=True)
        if t.status!="continue":
            from tools.role618_curve_review import main as export
            curve=root/"curves.csv"
            with curve.open("w") as f:
                w=csv.DictWriter(f,fieldnames=list(t.rows[0]));w.writeheader();w.writerows(t.rows)
            old=sys.argv;sys.argv=["review",str(curve),str(root/"plot"),"--stop",t.status]
            try:export()
            finally:sys.argv=old
    if not (dest/"comparison.json").exists():
        publish(dest/"comparison.json",compare([(s,t.rows,t.status) for s,t in timelines.items()]))


if __name__=="__main__": main(Path(sys.argv[1]).resolve(),sys.argv[2])
