"""Audit a real historical restore and exercise the strict checkpoints under a forced plateau."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import sys
import torch
from gymnasium import spaces
import numpy as np
from tools.role622_restart import ClassHead,DoubleTCNExtractor,same
from tools.role624_review import metrics
from tools.role634_barrier import Plateau,CheckpointRef
from tools.role635_folds import publish,key
from tools.role637_selector import observe
from tools.role620_h4_manifest import ROOT,ROLES,checked,read
from app.rl_subset import seal_recipe

DOC=ROOT/"docs/work_plan"


def historical(early,late):
    known=DOC/"626_boundary_recovery";gate=Plateau();history={};chain=[]
    mods,opts=([CheckpointRef({"checkpoint":""}) for _ in ROLES] for _ in range(2))
    for e in range(42):
        row=read((early if e<4 else late)/f"result-{e}.json")
        if e in (4,41) and row!=read(known/f"EPOCH{e}.json"):raise ValueError("foreign run")
        w=row["workers"]; hashes={r:w[r]["snapshot_sha256"] for r in ROLES}
        if row["epoch"]!=e or any(w[r]["technical_epoch"]!=e for r in ROLES):raise ValueError("epoch")
        for r,model,opt in zip(ROLES,mods,opts):
            for ref in (model,opt):ref.epoch=e;ref.checkpoint=hashes[r]
            if e and (w[r]["lr"]!=chain[-1]["selector"]["lr"] or
                      w[r]["weights_from_epoch"]!=chain[-1]["selector"]["next_weights_epoch"]):
                raise ValueError("wrong update parent or LR")
        score,activity=metrics(row["books"][1])
        sel=observe(gate,mods,opts,e,score,activity,key(hashes),history)
        chain.append(dict(epoch=e,record=key(row),previous=key(chain[-1]) if chain else None,selector=sel))
        if 3<=e<41:
            grant=read(late/f"grant-{e+1}.json")
            for k,v in dict(next=e+1,event=sel["event"],lr=sel["lr"],champion=sel["champion"],
                            lr_wait=sel["wait_lr"],es_wait=sel["wait_es"],timeline=hashes).items():
                if grant[k]!=v:raise ValueError("original grant mismatch: "+k)
            if key(grant["weights"])!=sel["next_weights_quartet"]:raise ValueError("wrong next weights")
    restores=[d["epoch"] for d in chain if d["selector"]["restored"]]
    if restores!=[40] or read(late/"grant-41.json")!=read(known/"GRANT41.json"):raise ValueError("restore event changed")
    return dict(scope="626 legacy clock; actual archived observations",restores=restores,chain=chain)


def strict(args):
    y,root,data=args;torch.set_num_threads(1)
    rec=read(data/"RECIPE.json");rec["scaler"]=read(data/"scaler-manifest.json")["scaler"]
    rec=seal_recipe(rec)
    arch=read(data/"MODEL_CONFIG.json")["architecture"].copy();assert arch.pop("head_width")==8
    actual=read(DOC/f"636_epoch_evidence/h{y}/epoch-1.json");nets=[];opts=[];states=[]
    for r in ROLES:
        p=root/r/str(y)/"reference.pt"; checked(p,actual["roles"][r]["checkpoint"])
        st=torch.load(p,map_location="cpu",weights_only=True)["state"]
        if st["epoch"]!=1 or st["role"]!=r or key(st["input_contract"])!=actual["roles"][r]["contract"]:
            raise ValueError("wrong checkpoint")
        enc=DoubleTCNExtractor(spaces.Dict({"features":spaces.Box(-np.inf,np.inf,(13,61),np.float32)}),rec,**arch)
        n=torch.nn.ModuleList([enc,ClassHead(enc.features_dim,r.startswith("CLOSE"))])
        o=torch.optim.AdamW(n.parameters());n.load_state_dict(st["net"]);o.load_state_dict(deepcopy(st["adam"]))
        nets.append(n);opts.append(o);states.append(st)
    gate=Plateau();history={0:"initial_control"};m=actual["splits"]["monitor"];q=actual["quartet"]
    observe(gate,nets,opts,1,m["annual_pp"],m["entries_week"],q,history)
    # Deliberate diagnostic perturbation, not a market gradient or an additional FIT epoch.
    for n,o in zip(nets,opts):
        for p in n.parameters():p.grad=torch.ones_like(p)
        o.step()
    if not all(not same(n.state_dict(),s["net"]) and not same(o.state_dict()["state"],s["adam"]["state"])
               for n,o,s in zip(nets,opts,states)):raise ValueError("insensitive perturbation")
    rng=torch.get_rng_state().clone()
    for e in range(2,41):
        d=observe(gate,nets,opts,e,m["annual_pp"]-1,m["entries_week"],"perturbed_fixture",history)
    if not d["restored"] or d["next_weights_quartet"]!=q or not torch.equal(torch.get_rng_state(),rng):
        raise ValueError("rollback changed timeline")
    for n,o,s in zip(nets,opts,states):
        want=deepcopy(s["adam"]);want["param_groups"][0]["lr"]/=5
        if not same(n.state_dict(),s["net"]) or not same(o.state_dict(),want):raise ValueError("inexact rollback")
    return dict(years=y,scope="strict E1 weights and Adam; injected observations E2-E40, not training",
                roles=list(ROLES),complete_model_adam_match=True,rng_preserved=True,selector=d)


def main(out,weights,data,early,late):
    out.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        old=pool.submit(historical,early,late)
        current=[pool.submit(strict,(y,weights,data)) for y in (4,8)]
        publish(out/"HISTORICAL.json",old.result())
        publish(out/"STRICT.json",dict(checks=[f.result() for f in current]))


if __name__=="__main__":main(*map(Path,sys.argv[1:]))
