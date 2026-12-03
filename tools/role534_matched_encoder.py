"""Match the full-network 532 runs with genuinely identical fixed-encoder starts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tools.role532_paired_e2e import ROOT, SEEDS, configure, network, predict, read, run_one, sha

PRIOR=ROOT/"532_paired_e2e"


def digest(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode());h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def preflight(a,seed,previous):
    net,fixed=(network(a,66,seed).to(a.device) for _ in range(2))
    fixed.enc.requires_grad_(False)
    initial=digest(net.state_dict())
    assert initial==digest(fixed.state_dict())
    x,y=a.fit; v,vy=a.monitor
    for b in (x,v):
        assert torch.equal(predict(net,b,a),predict(fixed,b,a))
    order=np.random.default_rng([seed,1]).permutation(len(x))
    target=((y.double()-a.meta["target_mean"])/a.meta["target_std"]).float()
    opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.004)
    opt_fixed=torch.optim.AdamW(fixed.parameters(),lr=3e-4,weight_decay=.004)
    torch.manual_seed(10000*seed+1)
    net.train();fixed.train()
    for i,idx in enumerate(torch.as_tensor(order,device=a.device).split(256)):
        opt.zero_grad(set_to_none=True)
        p=net(x[idx])
        (p-target[idx]).abs().mean().backward()
        if i==0:
            q=fixed(x[idx]); assert torch.equal(q,p)
            (q-target[idx]).abs().mean().backward()
            for u,w in zip(net.head.parameters(),fixed.head.parameters(),strict=True):
                assert torch.equal(u.grad,w.grad)
            opt_fixed.step()
        opt.step()
        if i==0:
            assert digest(net.head.state_dict())==digest(fixed.head.state_dict())
            assert digest(net.enc.state_dict())!=digest(fixed.enc.state_dict())
    train=float((predict(net,x,a)-y).abs().mean())
    monitor=float((predict(net,v,a)-vy).abs().mean())
    epoch=previous.query("seed==@seed and inputs==66 and epoch==1").iloc[0]
    assert train==epoch.train and monitor==epoch.monitor,(seed,train,monitor,epoch)
    order_sha=hashlib.sha256(order.tobytes()).hexdigest()
    return dict(seed=seed,initial=initial,encoder=digest(fixed.enc.state_dict()),order=order_sha,
                epoch1_train=train,epoch1_monitor=monitor,exact=True)


def run(a):
    configure(a)
    receipt=read(PRIOR/"cold_replay.json")
    assert all(sha(a.runtime/file)==expected for file,expected in receipt["runtime_sha256"].items())
    assert receipt["torch"]==str(torch.__version__) and receipt["inputs_sha256"]==sha(a.data)
    previous=pd.read_csv(PRIOR/"epochs.csv.gz",float_precision="round_trip")
    anchor=[preflight(a,seed,previous) for seed in SEEDS]
    orders=pd.read_csv(PRIOR/"gradients.csv").query("inputs==66 and module=='head'").set_index("seed").order
    assert all(r["order"]==orders.loc[r["seed"]] for r in anchor)
    pd.DataFrame(anchor).to_csv(a.out/"starts.csv",index=False)
    for seed in SEEDS:
        run_one(a,66,seed,fixed=True)
    full_runs=pd.read_csv(PRIOR/"runs.csv",float_precision="round_trip").query("arm==66").set_index("seed")
    pred_file=PRIOR/"predictions.csv.gz"
    ref=pd.read_csv(pred_file,float_precision="round_trip")
    with np.load(a.data) as d:
        t=d["ts"]; h6=pd.Timedelta(hours=6).value
        start,stop=[pd.Timestamp(s,tz="UTC").value for s in ("2021-01","2021-07")]
        ix=np.flatnonzero(d["valid"]&d["input_ok"]&(t>=start)&(t+h6<stop)&np.isfinite(d["y"].ravel()))
        np.testing.assert_array_equal(t[ix],ref.t_ns); y=d["y"].ravel()[ix].astype(float)
        np.testing.assert_array_equal(y,ref.actual)
        cols=[d["names"].tolist().index(k) for k in a.recipe["list"]["columns"]]
        x=torch.from_numpy(np.ascontiguousarray(d["windows"][ix][:,:,cols])).to(a.device)
    assert len(y)==1084
    log=ref[["t_ns","actual"]].copy()
    runs=[]; curves=[]; comp={}
    for arm in ("full","fixed"):
        losses=[]; penalties=[]
        for seed,init in zip(SEEDS,anchor,strict=True):
            full=arm=="full"
            dest=PRIOR/f"{seed}_66" if full else a.out/f"{seed}_fixed"
            ck=dest/"champion.pt"
            row=full_runs.loc[seed] if full else read(dest/"done.json")
            assert sha(ck)==row["sha256"]
            net=network(a,66,seed).to(a.device)
            before=digest(net.head.state_dict())
            net.load_state_dict(torch.load(ck,weights_only=True,map_location=a.device)["net"])
            assert before!=digest(net.head.state_dict())
            assert (digest(net.enc.state_dict())==init["encoder"]) != full
            p=predict(net,x,a).cpu().numpy()
            if full:
                np.testing.assert_array_equal(p,ref[f"p66_{seed}"])
                hist=previous.query("seed==@seed and inputs==66").drop(columns=["seed","inputs"])
            else:
                hist=pd.read_csv(dest/"epochs.csv",float_precision="round_trip")
                gr=read(dest/"gradient.json")
                assert gr["order_sha256"]==init["order"] and list(gr["norm"])==["head"] and gr["update"]["head"]>0
            err=abs(p-y); losses.append(err)
            sg=2*np.minimum(abs(p),abs(y))*(np.sign(p)*np.sign(y)<0);penalties.append(sg)
            log[f"{arm}_{seed}"]=p
            curves.append(hist.assign(arm=arm,seed=seed))
            runs.append(dict(arm=arm,seed=seed,mae=err.mean(),sign_penalty=sg.mean(),
                             epoch=int(row["epoch"]),champ=int(row["champ"]),stop=row["stop"],
                             monitor=row["best"],reductions=(hist.next_lr<hist.lr).sum(),sha256=sha(ck)))
        comp[arm]=(np.mean(losses,axis=0),np.mean(penalties,axis=0))
    dates=pd.to_datetime(ref.t_ns,utc=True)
    week=dates.dt.normalize()-pd.to_timedelta(dates.dt.weekday,unit="D")
    diff=comp["full"][0]-comp["fixed"][0]; sign=comp["full"][1]-comp["fixed"][1]
    metrics={}
    for name,v in [("delta",diff),("sign",sign),("magnitude",diff-sign),
                   ("saving_full",abs(y)-comp["full"][0]),("saving_fixed",abs(y)-comp["fixed"][0])]:
        g=pd.Series(v).groupby(week).agg(["sum","size"])
        i=np.random.default_rng(534).integers(len(g),size=(10000,len(g)))
        draws=g["sum"].to_numpy()[i].sum(1)/g["size"].to_numpy()[i].sum(1)
        metrics[name]=dict(mean=v.mean(),ci=np.quantile(draws,[.025,.975]).tolist())
    result=dict(scored=len(y),weeks=week.nunique(),naive=abs(y).mean(),metrics=metrics,
                full_predictions_sha256=sha(pred_file))
    pd.DataFrame(runs).to_csv(a.out/"runs.csv",index=False)
    pd.concat(curves).to_csv(a.out/"curves.csv.gz",index=False)
    log.to_csv(a.out/"predictions.csv.gz",index=False)
    (a.out/"result.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("runtime","data","jobs","models","out"):
        p.add_argument(name,type=lambda x:Path(x).resolve())
    p.add_argument("--device",default="cuda")
    run(p.parse_args())
