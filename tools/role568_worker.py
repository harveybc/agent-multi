"""Persistent sequential GPU worker. One seed per device; verify before advancing."""
import argparse
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

ARMS=("original","extended","updates")


def h(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path,value):
    tmp=path.with_suffix(".tmp")
    if path.suffix==".pt":
        torch.save(value,tmp)
    else:
        tmp.write_text(json.dumps(value,indent=2)+"\n")
    os.replace(tmp,path)


def order_for(arm,seed,ep):
    rng=np.random.default_rng([seed,ep])
    if arm=="extended":
        return rng.permutation(7701)
    ix=rng.permutation(5600)+2101
    return np.r_[ix,rng.permutation(5600)[:2101]+2101] if arm=="updates" else ix


class Net(nn.Module):
    def __init__(self,spec):
        super().__init__()
        import gymnasium as gym
        from agent_plugins.double_tcn_probe import DoubleTCNExtractor
        recipe=spec["recipe"]
        cfg=dict(spec["cfg"])
        cfg.pop("head_width")
        shape=(recipe["tensor"]["window"]["observations"],recipe["list"]["n"])
        space=gym.spaces.Dict({"features":gym.spaces.Box(-np.inf,np.inf,shape,np.float32)})
        self.enc=DoubleTCNExtractor(space,recipe,**cfg)
        self.head=nn.Linear(208,2)
        self.scale=spec["scale"]

    def forward(self,x):
        return self.head(self.enc({"features":x})/self.scale)


def run(root,seed,arm,spec,x,y,mu,sd,t):
    dest=root/f"{seed}-{arm}"
    dest.mkdir(exist_ok=True)
    ck=dest/"resume.pt"
    if (dest/"done.json").exists():
        done=json.loads((dest/"done.json").read_text())
        assert all(h(dest/k)==v for k,v in done["files"].items())
        return
    net=Net(spec)
    net.load_state_dict(torch.load(root/"init.pt",weights_only=True,map_location="cpu"))
    net.cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.004)
    history=[]
    best,champ,wait,lwait,lr=np.inf,0,0,0,3e-4
    if ck.exists():
        c=torch.load(ck,weights_only=False,map_location="cuda")
        net.load_state_dict(c["net"])
        opt.load_state_dict(c["opt"])
        history,best,champ,wait,lwait,lr,bw,ba=[c[k] for k in
            ("history","best","champ","wait","lwait","lr","bw","ba")]
    start=0 if arm=="extended" else 2101
    @torch.inference_mode()
    def pred(lo,hi):
        net.eval()
        return torch.cat([net(v) for v in x[lo:hi].split(256)])
    for ep in range(len(history)+1,2001):
        if wait>=80:
            break
        began=time.monotonic()
        torch.manual_seed(seed*10000+ep)
        net.train()
        for ix in np.array_split((order:=order_for(arm,seed,ep)),np.arange(256,len(order),256)):
            opt.zero_grad(set_to_none=True)
            (net(x[ix])-y[ix]).abs().mean().backward()
            opt.step()
        tr=(pred(start,7701)-y[start:7701]).abs().mean().item()
        val=(pred(7701,len(x))-y[7701:]).abs().mean().item()
        assert np.isfinite([tr,val]).all()
        used,restored=lr,0
        if val<best-1e-8:
            best,champ,wait,lwait=val,ep,0,0
            bw,ba=deepcopy(net.state_dict()),deepcopy(opt.state_dict())
        else:
            wait+=ep>=100
            lwait+=ep>=20
            if lwait>=20 and lr/5>=4.8e-7-1e-15:
                net.load_state_dict(bw)
                opt.load_state_dict(deepcopy(ba))
                lr=max(4.8e-7,lr/5)
                opt.param_groups[0]["lr"]=lr
                lwait,restored=0,champ
        row=dict(epoch=ep,train=tr,monitor=val,best=best,champ=champ,wait=wait,lwait=lwait,
                 lr=used,next_lr=lr,restored=restored,seconds=time.monotonic()-began)
        history.append(row)
        atomic(ck,dict(net=net.state_dict(),opt=opt.state_dict(),history=history,best=best,
                       champ=champ,wait=wait,lwait=lwait,lr=lr,bw=bw,ba=ba))
        atomic(dest/"progress.json",row)
    atomic(dest/"champion.pt",dict(net=bw,mu=mu.tolist(),sd=sd.tolist(),champ=champ))
    net.load_state_dict(torch.load(dest/"champion.pt",weights_only=True)["net"])
    v=pred(7701,len(x))
    assert (v-y[7701:]).abs().mean().item()==best
    raw=v.cpu().numpy().astype(float)*sd+mu
    pd.DataFrame(dict(t=t[7701:],buy=raw[:,0],sell=raw[:,1])).to_csv(dest/"pred.csv",index=False)
    pd.DataFrame(history).to_csv(dest/"epochs.csv",index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots()
    for key in ("train","monitor"):
        ax.plot([r["epoch"] for r in history],[r[key] for r in history],label=key)
    ax.axvline(champ,linestyle=":",color="black")
    ax.set(xlabel="Epoch",ylabel="Normalized MAE")
    ax.legend()
    fig.tight_layout();fig.savefig(dest/"curves.png");plt.close(fig)
    atomic(dest/"done.json",dict(seed=seed,arm=arm,device=torch.cuda.get_device_name(),
        stop="patience" if wait>=80 else "cap",epochs=len(history),monitor=best,
        champ=champ,init=spec["init"],files={k:h(dest/k) for k in ("champion.pt","epochs.csv","pred.csv","curves.png")}))


def summarize(root):
    with (root/"summary.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not all((root/f"{s}-{a}/done.json").exists() for s in (7,31) for a in ARMS):
            return
        with np.load(root/"data.npz") as d:
            y,t=d["y"],d["t"][7701:]
        sd=y[2101:7701].std(0)
        errors={}
        scores=[]
        for s in (7,31):
            for a in ARMS:
                dest=root/f"{s}-{a}"
                done=json.loads((dest/"done.json").read_text())
                assert all(h(dest/k)==v for k,v in done["files"].items())
                p=pd.read_csv(dest/"pred.csv",float_precision="round_trip")
                np.testing.assert_array_equal(p.t,t)
                err=abs(p[["buy","sell"]].to_numpy()-y[7701:])
                errors[s,a]=(err/sd).mean(1)
                scores.append(dict(seed=s,arm=a,mae=errors[s,a].mean(),buy_bp=err[:,0].mean(),
                                   sell_bp=err[:,1].mean(),epochs=done["epochs"],champ=done["champ"]))
        weeks=pd.to_datetime(t,unit="s",utc=True).strftime("%G-%V")
        comparisons=[]
        for a in ("original","updates"):
            deltas=[errors[s,"extended"]-errors[s,a] for s in (7,31)]
            groups=pd.Series(np.mean(deltas,axis=0)).groupby(weeks).agg(["sum","size"]).to_numpy()
            boot=groups[np.random.default_rng(568).integers(len(groups),size=(5000,len(groups)))].sum(1)
            lo,hi=np.quantile(boot[:,0]/boot[:,1],[.025,.975])
            comparisons.append(dict(reference=a,mean=np.mean(deltas),lo=lo,hi=hi,
                passes=bool(hi<0 and all(v.mean()<0 for v in deltas))))
        atomic(root/"RESULT.json",dict(scores=scores,comparisons=comparisons,decision=(
            "independent_confirmation_only" if all(v["passes"] for v in comparisons) else "stop_no_promotion")))


def main(root,seed):
    assert seed in (7,31)
    spec=json.loads((root/"spec.json").read_text())
    for k,v in spec["files"].items():
        assert h(root/k)==v
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    with np.load(root/"data.npz") as d:
        x=torch.from_numpy(d["x"]).cuda()
        raw,t=d["y"],d["t"]
    assert x.shape==(9105,13,66) and raw.shape==(9105,2)
    mu,sd=raw[2101:7701].mean(0),raw[2101:7701].std(0)
    y=torch.from_numpy(((raw-mu)/sd).astype("float32")).cuda()
    for a in ARMS:
        run(root,seed,a,spec,x,y,mu,sd,t)
    summarize(root)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int)
    a=p.parse_args()
    main(a.root,a.seed)
