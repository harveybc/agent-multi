"""Read-only within-lineage interventions on the real H4 specialist checkpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gymnasium import spaces
from torch import nn

from tools.role620_h4_manifest import ROLES,FIT,MON,END,ROOT,PARENT,checked,read,digest
from tools.role622_restart import ClassHead,DoubleTCNExtractor
from tools.role628_h8 import BUNDLE
from tools.role630_trainer import targets
from tools.role633_strict import contract,key
from tools.role636_worker import measures
from tools.role636_epoch_log import native_books
from tools.role638_worker import corrected
from tools.role641_components import save_json
from app.selected_input_market import market_for

DATA=Path("/var/tmp/role633.strict-01/data")
CLOCK=Path("/var/tmp/role638.dst-01")


def group(k):
    p=k.split(".")
    if p[:2] in (["0","branches"],["0","core"]):return ".".join(p[:3])
    return ".".join(p[:2]) if p[0]=="0" else "head"


def project(a,ix,h,g):
    z=a[ix,h]
    if z.shape[-1]==1:return z[:,0]
    frac=g/(g+np.array([1,1,24],dtype=g.dtype))
    w=np.ones((len(g),1),g.dtype)
    for c in frac.T:w=np.concatenate((w*(1-c[:,None]),w*c[:,None]),axis=1)
    return (z*w).sum(axis=1)


def beta_fit(logits,y):
    # Include identity; never use monitor labels for calibration.
    beta=(1.,.125,.25,.5,.75,1.25,1.5,2.,4.)
    return min(beta,key=lambda b:np.mean(np.logaddexp(0.,b*logits)-y*(b*logits)))


def code(train,x,bits):
    levels=2**bits
    observed=np.unique(train)
    if observed.size<=levels:
        return observed[np.searchsorted((observed[:-1]+observed[1:])/2,x)]
    cuts=np.quantile(train,np.arange(1,levels)/levels)
    fit=np.searchsorted(cuts,train,side="right")
    sums=np.bincount(fit,weights=train,minlength=levels)
    counts=np.bincount(fit,minlength=levels)
    occupied=np.flatnonzero(counts)
    centers=np.interp(np.arange(levels),occupied,sums[occupied]/counts[occupied])
    return centers[np.searchsorted(cuts,x,side="right")]


def distance(a,b):
    d=b-a;n=np.linalg.norm(a)
    return {"l2":float(np.linalg.norm(d)),"relative":float(np.linalg.norm(d)/n) if n else None,
            "max_abs":float(np.max(abs(d))),"n":len(d)}


def effective_rank(m):
    m=np.asarray(m,np.float64)
    s=np.linalg.svd(m,compute_uv=False)**2
    if not s.sum():return 0.
    p=s[s>0]/s.sum()
    return float(np.exp(-np.dot(p,np.log(p))))


def setup(src,dst,native):
    global SNAP,OUT,NATIVE,REC,ARCH,X,TS,PROBE,PROBE_SPLITS,IX,Q,LABELS,EXPECTED
    SNAP=src;OUT=dst;NATIVE=native
    REC,t,x=corrected(CLOCK,DATA);scope=t>=FIT
    TS=t[scope];X=torch.from_numpy(x[scope]);del x
    pre=read(ROOT/"docs/work_plan/639_multiseed_preflight/PREFLIGHT.json")
    EXPECTED={r["seed"]:r["roles"] for r in pre["runs"]}
    fit=TS<MON;n=int(fit.sum())
    sample=lambda idx:idx[np.linspace(0,len(idx)-1,128,dtype=int)]
    IX=np.concatenate([sample(np.flatnonzero(m)) for m in (fit,~fit)])
    PROBE=X[IX];PROBE_SPLITS={"fit":slice(0,128),"monitor":slice(128,None)}
    Q={b:PROBE.clone() for b in (4,8)}
    rows=[]
    for i,name in enumerate(REC["list"]["columns"]):
        f=X[:n,:,i].numpy().ravel();v=X[n:,:,i].numpy().ravel()
        protected=name.startswith(("cal.","ev.","rg.gmm.","hb.r1.phase","px.hours_since_session"))
        row=dict(name=name,protected=protected,n_unique_fit=len(np.unique(f)),
                 fit_q=np.quantile(f,[0,.01,.5,.99,1]).tolist(),monitor_q=np.quantile(v,[0,.01,.5,.99,1]).tolist(),
                 outside_fit=float(np.mean((v<f.min())|(v>f.max()))),
                 within_window_change=float(np.mean(np.diff(X[:n,:,i].numpy(),axis=1)!=0)))
        for b in Q:
            if not protected:Q[b][:,:,i]=torch.from_numpy(code(f,PROBE[:,:,i].numpy(),b))
            row[f"mae{b}"]=float((Q[b][:,:,i]-PROBE[:,:,i]).abs().mean())
        rows.append(row)
    save_json(OUT/"inputs.json",dict(features=rows,window=REC["tensor"]["window"],fit=n,monitor=len(fit)-n,
              probe_clock=digest(TS[IX]),columns=REC["list"]["columns"],scale="actual normalized model units"))
    labels=read(DATA/"strict-labels/LABELS.json");LABELS={}
    for role in ROLES:
        _,(_,ARCH,raw,ix,h,g,v,means)=contract(DATA,4,role,7);del raw
        if key([digest(a) for a in (ix,h,g,v,means)])!=EXPECTED[7][role]["targets"]:raise ValueError("FIT labels")
        mon=[]
        for r in labels["rows"]:
            if r["year"]==2024:
                with np.load(DATA/"strict-labels"/r["file"]) as z:
                    j,gg,vv=targets(TS,z[role+"_id"],z[role],MON,END)
                mon.append((j,np.full(len(j),(3,6,12,24).index(r["horizon"])),gg,vv))
        LABELS[role]=dict(fit=(ix,h,g,v),monitor=tuple(map(np.concatenate,zip(*mon))),means=means)


def snapshots(seed,role,e):
    d=SNAP/str(seed)/str(e); entry=read(d/"journal.json"); receipt=entry["roles"][role]
    p=d/(role+".pt");checked(p,receipt["checkpoint"])
    st=torch.load(p,map_location="cpu",weights_only=True)["state"]
    if st["epoch"]!=e or key(st["input_contract"])!=EXPECTED[seed][role]["contract"]:
        raise ValueError("snapshot identity")
    return st["net"],entry


def logits(net,x):
    head=net[1];return head.net(net[0]({"features":x})).reshape(len(x),4,head.n)


def change(a,b):
    return {s:float((a[k]-b[k]).abs().mean()) for s,k in PROBE_SPLITS.items()}


@torch.inference_mode()
def analyze(task):
    seed,role=task
    plan=read(SNAP/"plan.json")[str(seed)]
    enc=DoubleTCNExtractor(spaces.Dict({"features":spaces.Box(-np.inf,np.inf,(13,61),np.float32)}),REC,**ARCH)
    head=ClassHead(enc.features_dim,role.startswith("CLOSE"));net=nn.ModuleList([enc,head]).eval()
    params=dict(net.named_parameters()); groups=sorted({group(n) for n in params})
    init,_=snapshots(seed,role,0)
    def vector(s,k):return np.concatenate([s[n].reshape(-1).numpy() for n in params if group(n)==k]).astype(float)
    results={}
    for first,last in sorted({tuple(plan[k]) for k in ("matched","current")}):
        a,old=snapshots(seed,role,first);b,entry=snapshots(seed,role,last)
        if old["record"]["selector"]["next_weights_epoch"]!=first:raise ValueError("pair crosses a rollback")
        net.load_state_dict(a);before=logits(net,PROBE)
        net.load_state_dict(b);after=logits(net,PROBE)
        changes={}
        for k in groups:
            va,vb=vector(a,k),vector(b,k)
            mixed={n:(b[n] if group(n)==k else v) for n,v in a.items()}
            net.load_state_dict(mixed)
            changes[k]=dict(step=distance(va,vb),from_init=distance(vector(init,k),vb),
                            transplant_logits=change(before,logits(net,PROBE)))
        net.load_state_dict(b)
        signals={}
        def hook(k):
            def record(m,args,val):
                for split,sl in PROBE_SPLITS.items():
                    v=val[sl].numpy()
                    mat=v.transpose(0,2,1).reshape(-1,v.shape[1]) if v.ndim==3 else v
                    signals.setdefault(k,{})[split]=dict(effective_rank=effective_rank(mat-mat.mean(0)),
                         rms=float(np.sqrt(np.mean(mat**2))),width=mat.shape[1])
            return record
        mods={**{f"branch:{k}":m for k,m in zip(REC["representation"]["resolved"]["names"],enc.branches)},
              "fusion":enc.fusion,"attention":enc.post_fusion,"core":enc.core,"head_hidden":head.net[1]}
        hooks=[m.register_forward_hook(hook(k)) for k,m in mods.items()]
        logits(net,PROBE)
        for h in hooks:h.remove()
        results[str(last)]=dict(a=first,b=last,groups=changes,full_change=change(before,after),
            quantized_logits={str(k):change(after,logits(net,v)) for k,v in Q.items()},signals=signals,
            gate=float(enc.post_fusion.gate),lr=entry["roles"][role]["lr"],
            architecture=enc.resolved_architecture)
    # Same matched epoch for the three shadow campaigns.
    b,entry=snapshots(seed,role,plan["matched"][1]);net.load_state_dict(b)
    bank=np.load(NATIVE/f"{seed}-{role}-native.npy")
    if digest(bank[TS<MON])!=entry["roles"][role]["fit_scores"]:raise ValueError("native FIT hash")
    unedited=logits(net,PROBE).clone()
    labels=LABELS[role];stats={};beta=None
    for s in ("fit","monitor"):
        ix,h,g,v=labels[s]
        z=project(bank,ix,h,g).astype(float);y=v>0
        if beta is None:beta=beta_fit(z,y)
        base,scaled=measures(z,y),measures(z*beta,y)
        native=entry["roles"][role]["stats"][s]
        if any(abs(base[k]-native[k])>2e-5 for k in ("bce","brier")) or base["rows"]!=native["rows"]:
            raise ValueError(("different frozen evaluator",seed,role,s,base["bce"],native["bce"]))
        stats[s]={k:[base[k],scaled[k]] for k in ("bce","brier")}
    head.net[-1].weight.mul_(beta);head.net[-1].bias.mul_(beta)
    np.testing.assert_allclose(logits(net,PROBE).numpy(),unedited.numpy()*beta,rtol=2e-5,atol=5e-5)
    torch.save(dict(net=net.state_dict(),input_contract=entry["roles"][role]["input_contract"],
               parent=entry["roles"][role]["checkpoint"],beta=beta,scope="shadow inference only"),
               OUT/f"{seed}-{role}-shadow.pt")
    np.save(OUT/f"{seed}-{role}-logits.npy",bank)
    save_json(OUT/f"{seed}-{role}.json",dict(role=role,seed=seed,pairs=results,
              cpu_native_probe_max=float(np.max(abs(unedited.numpy()-bank[IX]))),
              stats=stats,beta=beta,means=labels["means"].tolist()))


def accounts(seed):
    args=[read(OUT/f"{seed}-{r}.json") for r in ROLES]
    values=[np.load(OUT/f"{seed}-{r}-logits.npy") for r in ROLES]
    means=[np.array(q["means"]) for q in args]
    real=market_for(PARENT,read(PARENT/"SPEC.json"),read(BUNDLE/"RECIPE.json"))
    gold=read(SNAP/str(seed)/"180/journal.json")
    checked(DATA/"RISK.json",gold["roles"][ROLES[0]]["input_contract"]["risk"])
    risk=read(DATA/"RISK.json")
    result={}
    for name,arr in (("control",values),("calibrated",[v*q["beta"] for v,q in zip(values,args)])):
        result[name]=native_books(TS,arr,means,gold["books"],real,real,risk,False)
    result["control_parity"]={s:{k:gold["books"][s][k]==result["control"][s][k]
        for k in ("actions_sha256","equity_sha256","entries","net_usd")} for s in ("fit","monitor")}
    save_json(OUT/f"{seed}-accounts.json",result)


def main():
    p=argparse.ArgumentParser();p.add_argument("snap",type=Path);p.add_argument("native",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();os.umask(0o077);a.out.mkdir(parents=True,exist_ok=False)
    if read(a.snap/"complete.json")["plan"]!=key(read(a.snap/"plan.json")):raise ValueError("incomplete snapshot")
    torch.set_num_threads(1);setup(a.snap,a.out,a.native)
    with ProcessPoolExecutor(max_workers=3,mp_context=get_context("fork")) as pool:
        list(pool.map(analyze,[(s,r) for s in (7,19,43) for r in ROLES]))
        list(pool.map(accounts,(7,19,43)))
    save_json(a.out/"complete.json",dict(scope="diagnostic only",seeds=[7,19,43],roles=ROLES))


if __name__=="__main__":main()
