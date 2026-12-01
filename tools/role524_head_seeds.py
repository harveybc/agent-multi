"""Train only the H6 linear readout on identical archived encoder features."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
from itertools import combinations
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

from tools.role509_refit import sha

SPLITS=("fit","early_stop","family_selection")
RUNS=("7","31","71","123","251","123_repeat")


def prepare(a,path):
    sys.path.insert(0,str(a.src))
    import train_option3_select as opt
    import train_phase2_step3 as step
    prior=json.loads((a.export/"result.json").read_text())
    mask=json.loads((a.models/"mask.json").read_text())
    pt=a.models/"prep/champion.pt"
    for file,digest in [(a.export/"encoder66.pt",prior["encoder_sha256"]),
                        (a.models/"mask.json",prior["mask_sha256"]),(pt,prior["head_source_sha256"]),
                        (a.data,mask["dataset"]),(a.models/"recipe.json",prior["recipe_sha256"])]:
        assert sha(file)==digest
    for name,digest in mask["sources"].items():
        assert sha(a.src/name)==digest
    ck=torch.load(pt,map_location="cpu",weights_only=False)
    r=ck["record"]
    cfg=json.loads((a.jobs/"usdjpy/run.json").read_text())
    assert cfg["npz"]==mask["dataset"]
    model=step.build_model(json.loads((a.models/"recipe.json").read_text()),cfg["effective"],seed=7,device="cpu")
    enc=model.actor_net.encoder.eval()
    sd=torch.load(a.export/"encoder66.pt",map_location="cpu",weights_only=True)
    asset=opt.load_asset(a.data,opt.load_plan(a.src/"OPTION3_SELECT_PLAN.md"))
    ix=[asset["names"].index(n) for n in mask["columns"]]
    head=torch.nn.Linear(208,1);head.load_state_dict(ck["head"])
    data=dict(mu=r["target_mean"][0],std=r["target_std"][0])
    control={}
    with model.loss.actor_network_params.to_module(model.actor), torch.no_grad():
        enc.load_state_dict(sd,strict=True)
        assert not enc.training
        for k in SPLITS:
            span=mask["spans"][k];t=asset["ts"]
            pos=np.flatnonzero(asset["valid"]&(t>=span["first_ns"])&(t<=span["last_ns"]))
            assert len(pos)==span["n"]
            z=torch.cat([enc({"features":torch.from_numpy(asset["windows"][j][:,:,ix])})
                         for j in np.array_split(pos,np.arange(256,len(pos),256))])/r["embedding_scale"]
            y=asset["y"][pos,0].copy()
            if k=="fit":
                np.testing.assert_allclose([y.mean(),y.std()],[data["mu"],data["std"]],rtol=1e-6)
            pred=head(z).numpy().ravel().astype(float)*data["std"]+data["mu"]
            mae=float(np.abs(pred-y).mean())
            if k!="fit":
                np.testing.assert_allclose(mae,prior[k]["exported_mae"],atol=2e-6,rtol=0)
            control[k]=dict(n=len(y),baseline=mae,naive=float(np.abs(y.astype(float)).mean()),
                first_utc=str(pd.Timestamp(t[pos[0]],tz="UTC")),last_utc=str(pd.Timestamp(t[pos[-1]],tz="UTC")),
                embedding_sha256=hashlib.sha256(z.numpy().tobytes()).hexdigest())
            data.update({k:z.numpy(),k+"_y":y,k+"_t":t[pos]})
    np.savez(path,**data)
    return dict(splits=control,encoder_sha256=prior["encoder_sha256"],dataset_sha256=mask["dataset"],
                target_mean=data["mu"],target_std=data["std"],embedding_scale=r["embedding_scale"],
                torch=str(torch.__version__),numpy=np.__version__,torch_threads=1)


def train(args):
    tag,path,out,seed,shuffle=args
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng=np.random.default_rng(shuffle)
    with np.load(path) as a:
        x={k:torch.from_numpy(a[k]) for k in SPLITS}
        y={k:a[k+"_y"].astype(float) for k in SPLITS}
        mu,sd=float(a["mu"]),float(a["std"])
    target=torch.tensor((y["fit"]-mu)/sd,dtype=torch.float32)
    h=torch.nn.Linear(208,1)
    torch.nn.init.normal_(h.weight,std=.05);torch.nn.init.zeros_(h.bias)
    initial=hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in h.parameters())).hexdigest()
    opt=torch.optim.AdamW(h.parameters(),lr=3e-4,weight_decay=.004)
    def pred(k):
        with torch.no_grad():
            return h(x[k]).numpy().ravel().astype(float)*sd+mu
    def err(k):
        return float(abs(pred(k)-y[k]).mean())
    best=np.inf;wait=lrwait=reductions=0;lr=3e-4;history=[]
    for epoch in range(1,2001):
        order=rng.permutation(len(target))
        if epoch==1:
            first_order=hashlib.sha256(order.tobytes()).hexdigest()
        for j in range(0,len(order),256):
            i=order[j:j+256]
            opt.zero_grad(set_to_none=True)
            torch.abs(h(x["fit"][i]).flatten()-target[i]).mean().backward()
            opt.step()
        tr,val=err("fit"),err("early_stop");used_lr=lr
        reduced=False
        if val < best-1e-8:
            best,champ,wait,lrwait=val,epoch,0,0
            state,adam=deepcopy(h.state_dict()),deepcopy(opt.state_dict())
        else:
            wait+=int(epoch>=100);lrwait+=int(epoch>=20)
            if lrwait>=20 and lr/5>=4.8e-7-1e-15:
                h.load_state_dict(state);opt.load_state_dict(deepcopy(adam))
                lr=max(4.8e-7,lr/5);opt.param_groups[0]["lr"]=lr
                lrwait=0;reductions+=1;reduced=True
        history.append(dict(epoch=epoch,train=tr,monitor=val,champ=champ,wait=wait,lr=used_lr,
                            next_lr=lr,restored=reduced))
        if wait>=80:
            break
    h.load_state_dict(state);assert err("early_stop")==best
    predictions={k:pred(k) for k in SPLITS}
    w=np.r_[h.weight.detach().numpy().ravel(),h.bias.detach().numpy()]
    np.savez(out/f"head_{tag}.npz",weight=w[:-1].reshape(1,-1),bias=w[-1:])
    return (dict(run=tag,seed=seed,shuffle=shuffle,initial_sha256=initial,first_order_sha256=first_order,
                 epoch=epoch,champion=champ,stop="patience" if wait>=80 else "cap",
                 wait=wait,lr=lr,reductions=reductions,**{k:err(k) for k in SPLITS}),history,predictions,w)


def verify_anchor(result,prior,cache):
    row,hist,pred,w=result
    with np.load(prior/"head_123.npz") as saved:
        np.testing.assert_array_equal(w,np.r_[saved["weight"].ravel(),saved["bias"]])
    curves=pd.read_csv(prior/"epochs.csv.gz",float_precision="round_trip",dtype={"run":str})
    expected=curves[curves.run=="123"].drop(columns="run").reset_index(drop=True)
    pd.testing.assert_frame_equal(pd.DataFrame(hist),expected,check_exact=True)
    with np.load(cache) as data:
        for k in SPLITS:
            f=pd.read_csv(prior/f"pred_{k}.csv.gz",float_precision="round_trip")
            np.testing.assert_array_equal(f.t_ns,data[k+"_t"])
            np.testing.assert_array_equal(f.actual.to_numpy(dtype=np.float32),data[k+"_y"])
            np.testing.assert_array_equal(pred[k],f["123"])


def run(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    torch.set_num_threads(1)
    a.out.mkdir(parents=True,exist_ok=True)
    prior=getattr(a,"order_control",None)
    tags=RUNS if prior is None else ("20261123",*RUNS)
    unique_tags=RUNS[:-1]
    if prior is not None and a.out.resolve()==prior.resolve():
        raise ValueError("cannot write into the control archive")
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"cache.npz"
        meta=prepare(a,path)
        def job(tag):
            variable=int(tag.split("_")[0])
            return tag,path,a.out,variable if prior is None else 123,20261123 if prior is None else variable
        anchor=[]
        if prior is not None:
            previous=json.loads((prior/"audit.json").read_text())
            for key,value in meta.items():
                assert value==previous[key], key
            anchor=[train(job(tags[0]))]
            verify_anchor(anchor[0],prior,path)
            meta["control_524_exact"]=True
        with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context("spawn")) as pool:
            results=anchor+list(pool.map(train,[job(s) for s in RUNS]))
        with np.load(path) as data:
            for k in SPLITS:
                pd.DataFrame({"t_ns":data[k+"_t"],"actual":data[k+"_y"],
                              **{s:p[k] for s,(_,_,p,_) in zip(tags,results,strict=True)}}).to_csv(a.out/f"pred_{k}.csv.gz",index=False)
    first,rep=results[tags.index("123")],results[-1]
    assert first[1]==rep[1] and np.array_equal(first[3],rep[3])
    assert all(np.array_equal(first[2][k],rep[2][k]) for k in SPLITS)
    frame=pd.DataFrame([row for row,*_ in results]);frame.to_csv(a.out/"runs.csv",index=False)
    unique=frame[frame.run.isin(unique_tags)]
    if prior is not None:
        assert frame.initial_sha256.nunique()==1 and frame.iloc[:-1].first_order_sha256.nunique()==len(tags)-1
        assert first[0]["first_order_sha256"]==rep[0]["first_order_sha256"]
    meta["duplicate_exact"]=True
    for field in ["naive","baseline"]:
        meta["both_better_than_"+field]=int(np.logical_and.reduce(
            [unique[k]<meta["splits"][k][field] for k in SPLITS[1:]]).sum())
    pairs=[]
    for i,j in combinations(range(5),2):
        p,q=results[tags.index(unique_tags[i])],results[tags.index(unique_tags[j])]
        pairs.append(dict(a=RUNS[i],b=RUNS[j],weight_l2=float(np.linalg.norm(p[3]-q[3])),
                    **{k:float(abs(p[2][k]-q[2][k]).mean()) for k in SPLITS}))
    pd.DataFrame(pairs).to_csv(a.out/"pairs.csv",index=False)
    curves=pd.concat([pd.DataFrame(hist).assign(run=s) for s,(_,hist,_,_) in zip(tags,results,strict=True)])
    curves.to_csv(a.out/"epochs.csv.gz",index=False)
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for ax,k in zip(axes,["train","monitor"]):
        for s in unique_tags:
            g=curves[curves.run==s];ax.plot(g.epoch,g[k],label=s,lw=1)
        ax.set(xlabel="Epoch",ylabel="MAE H6",title=k);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(a.out/"curves.png",dpi=130);plt.close(fig)
    (a.out/"audit.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--order-control",type=lambda s:Path(s).resolve(),help="524 archive for the 525 fixed-initialization batch-order contrast")
    for k in ("src","data","jobs","models","export","out"):
        p.add_argument(k,type=lambda s:Path(s).resolve())
    run(p.parse_args())
