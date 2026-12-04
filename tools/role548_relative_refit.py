"""Paired CPU refits. No validation updates or independent trading claims."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from tools.role541_shared_encoder import BASE, ROOT, configure, network, sha

OUT = ROOT/"548_relative_refit"
ARMS = ("original","relative")


def digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def fit(job):
    path,arm = job
    a = configure(SimpleNamespace(runtime=Path("/var/tmp/sac399-series/runtime"),
        jobs=BASE/"experiments/509-refit-v2",models=BASE/"experiments/512-usdjpy",
        data=BASE/"datasets/option3-clock-v2-508/usdjpy.npz",out=OUT,device="cpu"))
    net = network(a,66,7)
    ck = ROOT/"532_paired_e2e/7_66/champion.pt"
    assert sha(ck)==pd.read_csv(ROOT/"534_matched_encoder/runs.csv").query("seed==7 and arm=='full'").sha256.iloc[0]
    net.load_state_dict(torch.load(ck,weights_only=True,map_location="cpu")["net"])
    net.head = torch.nn.Linear(208,2)
    torch.nn.init.zeros_(net.head.weight)
    torch.nn.init.zeros_(net.head.bias)
    init = {k:v.detach().clone() for k,v in net.named_parameters()}
    def forward(x):
        return net.head(net.enc({"features":x})/net.scale)
    with np.load(path) as d:
        x = torch.from_numpy(d[arm])
        y = d["y"]
        dates = d["t"]
    mu,sd = y[:5600].mean(0),y[:5600].std(0)
    target = torch.from_numpy(((y-mu)/sd).astype("float32"))
    opt = torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.004)
    best,wait,lwait,lr,champ = np.inf,0,0,3e-4,0
    epochs = []
    orders = hashlib.sha256()
    for ep in range(1,2001):
        net.train()
        order = np.random.default_rng([7,ep]).permutation(5600)
        orders.update(order.tobytes())
        torch.manual_seed(70000+ep)
        for ix in np.array_split(order, [i for i in range(256,len(order),256)]):
            opt.zero_grad(set_to_none=True)
            (forward(x[ix])-target[ix]).abs().mean().backward()
            opt.step()
        with torch.inference_mode():
            net.eval()
            pred = torch.cat([forward(v) for v in x.split(256)])
            tr,val = [float((pred[s]-target[s]).abs().mean()) for s in [slice(5600),slice(5600,None)]]
        assert np.isfinite([tr,val]).all()
        used,restored = lr,0
        if val < best-1e-8:
            best,champ,wait,lwait = val,ep,0,0
            state,adam = deepcopy(net.state_dict()),deepcopy(opt.state_dict())
        else:
            wait += ep>=100
            lwait += ep>=20
            if lwait>=20 and lr/5>=4.8e-7-1e-15:
                net.load_state_dict(state)
                opt.load_state_dict(deepcopy(adam))
                lr = max(4.8e-7, lr/5)
                opt.param_groups[0]["lr"] = lr
                lwait,restored = 0,champ
        epochs.append(dict(epoch=ep,train=tr,monitor=val,best=best,champion=champ,
                           wait=wait,lrwait=lwait,lr=used,next_lr=lr,restored=restored,
                           order_sha=orders.hexdigest()))
        if ep==1 or ep%25==0 or wait>=80:
            print(arm,ep,champ,best,wait,flush=True)
        if wait>=80:
            break
    net.load_state_dict(state)
    with torch.inference_mode():
        net.eval()
        pred = torch.cat([forward(v) for v in x.split(256)])
        assert float((pred[5600:]-target[5600:]).abs().mean())==best
    output = pred.numpy().astype(float)*sd+mu
    movement = {k:float((p.detach()-init[k]).norm()) for k,p in net.named_parameters()}
    for g in ["enc.branches."+str(i) for i in range(4)]+["enc.core","enc.fusion","enc.post_fusion","head"]:
        assert any(v>0 for k,v in movement.items() if k.startswith(g+"."))
    dest = OUT/arm
    dest.mkdir(exist_ok=True)
    torch.save(dict(net=state,mu=torch.tensor(mu),sd=torch.tensor(sd),scale=net.scale,
                    epoch=champ),dest/"champion.pt")
    pd.DataFrame(epochs).to_csv(dest/"epochs.csv",index=False)
    pd.DataFrame(dict(t=dates,buy=output[:,0],sell=output[:,1])).to_csv(dest/"pred.csv.gz",
        index=False,compression={"method":"gzip","mtime":0})
    (dest/"receipt.json").write_text(json.dumps(dict(epochs=ep,champion=champ,stop="patience" if wait>=80 else "cap",
        init=digest(init.values()),seed_encoder=sha(ck),weights=sha(dest/"champion.pt"),
        tensor=digest([x]),change_norm=movement),indent=2)+"\n")


def summary():
    f = pd.read_csv(ROOT/"539_target_pair/labelled.csv.gz",float_precision="round_trip")
    y = f[["buy","sell"]].to_numpy()
    sd = y[:5600].std(0)
    ref = pd.read_csv(ROOT/"544_deterministic_lad/predictions.csv.gz")
    np.testing.assert_array_equal(ref.t,f.t)
    pred = {"median":np.broadcast_to(np.median(y[:5600],axis=0),y.shape),
            "lad544":ref[["real_buy_fit","real_sell_fit"]].to_numpy()}
    curves = []
    for arm in ARMS:
        p = pd.read_csv(OUT/arm/"pred.csv.gz",float_precision="round_trip")
        np.testing.assert_array_equal(p.t,f.t)
        pred[arm] = p[["buy","sell"]].to_numpy()
        curves.append(pd.read_csv(OUT/arm/"epochs.csv"))
    n = min(map(len,curves))
    np.testing.assert_array_equal(curves[0].order_sha[:n],curves[1].order_sha[:n])
    assert len({json.loads((OUT/a/"receipt.json").read_text())["init"] for a in ARMS})==1
    err = {k:abs(v-y)/sd for k,v in pred.items()}
    scores,ci = [],[]
    weeks = pd.to_datetime(f.t[5600:],unit="s",utc=True).dt.tz_localize(None).dt.to_period("W-SUN")
    inv = np.unique(weeks,return_inverse=True)[1]
    counts = np.bincount(inv)
    draws = np.random.default_rng(548).integers(len(counts),size=(10000,len(counts)))
    for k,e in err.items():
        for split,es in [("train",e[:5600]),("monitor",e[5600:])]:
            scores.append(dict(arm=k,split=split,buy=es[:,0].mean(),sell=es[:,1].mean(),mean=es.mean()))
        if k=="relative":
            continue
        for i,side in enumerate(["buy","sell"]):
            delta = (err["relative"]-e)[5600:,i]
            g = np.bincount(inv,weights=delta)
            lo,hi = np.quantile(g[draws].sum(1)/counts[draws].sum(1),[.025,.975])
            ci.append(dict(reference=k,side=side,delta=delta.mean(),lo=lo,hi=hi))
    pd.DataFrame(scores).to_csv(OUT/"scores.csv",index=False)
    pd.DataFrame(ci).to_csv(OUT/"contrasts.csv",index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(9,3.4),sharey=True)
    for ax,a,c in zip(axs,ARMS,curves,strict=True):
        ax.plot(c.epoch,c.train,label="TRAIN")
        ax.plot(c.epoch,c.monitor,label="2022")
        ax.axvline(c.champion.iloc[-1],ls=":",color="black",label="champion")
        ax.set(title=a,xlabel="Epoch");ax.legend()
    axs[0].set_ylabel("Normalized MAE")
    fig.tight_layout();fig.savefig(OUT/"curves.png");plt.close(fig)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path",type=Path)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(fit,[(args.path,a) for a in ARMS]))
    summary()
