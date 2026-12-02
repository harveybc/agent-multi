"""Refit matched linear readouts after physically removing one encoder input."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch

from tools.role509_refit import sha
from tools.role524_head_seeds import SPLITS, prepare, train
from tools.role526_frozen_forward import HEADS, load_frozen
from tools.role527_paired_ablation import CHANNEL


def make_caches(a,tmp):
    meta=prepare(a,tmp/"66.npz")
    parent,enc,sd,heads,prior,mask,_,hashes=load_frozen(a)
    import train_phase2_step3 as step
    from app.rl_subset import subset_recipe
    assert meta["splits"]==prior["splits"]
    old=json.loads((a.control/"audit.json").read_text())
    assert old["heads_sha256"]==hashes and old["encoder_sha256"]==meta["encoder_sha256"]
    names=mask["columns"]
    assert names[:2]==[CHANNEL,"technical.log_return_1"]
    recipe=subset_recipe(json.loads((a.models/"recipe.json").read_text()),names[1:])
    assert recipe["list"]["columns"]==names[1:]
    dest=a.out/"65"; (dest/"recipe.json").write_text(json.dumps(recipe,indent=2)+"\n")
    cfg=json.loads((a.jobs/"usdjpy/run.json").read_text())["effective"]
    small=step.build_model(recipe,cfg,seed=7,device="cpu")
    narrow=small.actor_net.encoder.eval()
    parity={}
    with np.load(tmp/"66.npz") as full, np.load(a.data) as data, torch.inference_mode(), \
         parent.loss.actor_network_params.to_module(parent.actor),small.loss.actor_network_params.to_module(small.actor):
        enc.load_state_dict(sd,strict=True)
        assert enc.shape==(13,66) and narrow.shape==(13,65)
        assert enc.indices_0[0].item()==0 and len(enc.branches)==len(narrow.branches)
        # Index buffers describe the new input layout; all learned tensors come from 523.
        projection={k:(v if k.startswith("indices_") else sd[k][:,1:,:]
                       if k=="branches.0.0.conv.weight" else sd[k]) for k,v in narrow.state_dict().items()}
        assert set(projection)==set(sd)
        narrow.load_state_dict(projection,strict=True)
        torch.save(narrow.state_dict(),dest/"encoder65.pt")
        narrow.load_state_dict(torch.load(dest/"encoder65.pt",weights_only=True,map_location="cpu"),strict=True)
        ts=data["ts"]; windows=data["windows"]
        ix=[data["names"].tolist().index(n) for n in names]
        cache={k:full[k] for k in full.files if k not in SPLITS}
        for split in SPLITS:
            pos=np.searchsorted(ts,cache[split+"_t"])
            np.testing.assert_array_equal(ts[pos],cache[split+"_t"])
            emb=[];worst=0.
            for p in np.array_split(pos,np.arange(256,len(pos),256)):
                x=torch.from_numpy(windows[p][:,:,ix]); x[:,:,0]=0
                z=narrow({"features":torch.from_numpy(windows[p][:,:,ix[1:]])})
                ref=enc({"features":x})
                torch.testing.assert_close(z,ref,rtol=0,atol=2e-6)
                worst=max(worst,float((z-ref).abs().max()));emb.append(z)
            features=torch.cat(emb)/meta["embedding_scale"]
            cache[split]=features.numpy()
            parity[split]=dict(embedding_max=worst,n=len(pos))
            if split!="fit":
                ref=pd.read_csv(a.control/f"paired_{split}.csv.gz",float_precision="round_trip")
                np.testing.assert_array_equal(ts[pos],ref.t_ns)
                pred=np.column_stack([heads[h](features).numpy().ravel().astype(float)*cache["std"]+cache["mu"]
                                      for h in HEADS])
                delta=abs(pred-ref[["drop_"+h for h in HEADS]].to_numpy()).max()
                assert delta<=2e-6
                parity[split]["prediction_max_vs_527"]=float(delta)
        np.savez(tmp/"65.npz",**cache)
    return dict(parity=parity,encoder65=sha(dest/"encoder65.pt"),encoder66=meta["encoder_sha256"],
                recipe65=sha(dest/"recipe.json"),dataset=meta["dataset_sha256"],target_mean=meta["target_mean"],
                target_std=meta["target_std"],embedding_scale=meta["embedding_scale"])


def run(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    torch.set_num_threads(1)
    for arm in ("65","66"):
        (a.out/arm).mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp)
        audit=make_caches(a,tmp)
        jobs=[(h,tmp/(arm+".npz"),a.out/arm,123,int(h)) for arm in ("66","65") for h in HEADS]
        with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context("spawn")) as pool:
            results=list(pool.map(train,jobs))
        curves=[];runs=[]; preds={};deltas=[];checks={}
        old_curves=pd.read_csv(a.prior/"epochs.csv.gz",float_precision="round_trip",dtype={"run":str})
        for (h,_,dest,_,_), (r,curve,p,w) in zip(jobs,results,strict=True):
            arm=dest.name;cur=pd.DataFrame(curve)
            if arm=="66":
                pd.testing.assert_frame_equal(cur,old_curves[old_curves.run==h].drop(columns="run").reset_index(drop=True),check_exact=True)
                with np.load(a.prior/f"head_{h}.npz") as old:
                    np.testing.assert_array_equal(w,np.r_[old["weight"].ravel(),old["bias"]])
            curves.append(cur.assign(arm=arm,order=h));runs.append(dict(arm=arm,**r));preds[arm,h]=p
        runs=pd.DataFrame(runs)
        assert runs.initial_sha256.nunique()==1 and runs.groupby("shuffle").first_order_sha256.nunique().eq(1).all()
        runs.to_csv(a.out/"runs.csv",index=False)
        history=pd.concat(curves);history.to_csv(a.out/"epochs.csv.gz",index=False)
        fig,axes=plt.subplots(2,2,figsize=(9,6),sharex=True,sharey="col")
        for line,arm in zip(axes,["66","65"],strict=True):
            for ax,key in zip(line,["train","monitor"],strict=True):
                for h in HEADS:
                    g=history[(history.arm==arm)&(history.order==h)]
                    ax.plot(g.epoch,g[key],lw=.8,label=h)
                ax.set(title=f"{arm} inputs: {key}",xlabel="Epoch",ylabel="H6 MAE")
                ax.legend(fontsize=6)
        fig.tight_layout();fig.savefig(a.out/"curves.png",dpi=130);plt.close(fig)
        with np.load(tmp/"66.npz") as data:
            for split in SPLITS:
                ref=pd.read_csv(a.prior/f"pred_{split}.csv.gz",float_precision="round_trip")
                log=pd.DataFrame(dict(t_ns=data[split+"_t"],actual=data[split+"_y"].astype(float)))
                np.testing.assert_array_equal(log.t_ns,ref.t_ns)
                delta=[]
                for h in HEADS:
                    b=preds["66",h][split];d=preds["65",h][split]
                    np.testing.assert_array_equal(b,ref[h])
                    log["full_"+h]=b; log["small_"+h]=d
                    diff=abs(d-log.actual)-abs(b-log.actual);delta.append(diff)
                    deltas.append(dict(split=split,order=h,full=abs(b-log.actual).mean(),
                                       small=abs(d-log.actual).mean(),delta=diff.mean()))
                log.to_csv(a.out/f"paired_{split}.csv.gz",index=False)
                dt=pd.to_datetime(log.t_ns,utc=True)
                week=dt.dt.normalize()-pd.to_timedelta(dt.dt.weekday,unit="D")
                s=pd.concat(delta,axis=1).mean(axis=1).groupby(week).agg(["sum","size"])
                idx=np.random.default_rng(529).integers(len(s),size=(10000,len(s)))
                draws=s["sum"].to_numpy()[idx].sum(axis=1)/s["size"].to_numpy()[idx].sum(axis=1)
                checks[split]=dict(weeks=len(s),delta=float(s["sum"].sum()/len(log)),
                          no_worse=int(sum(x.mean()<=0 for x in delta)),ci=np.quantile(draws,[.025,.975]).tolist(),
                          exact_tie=all(np.array_equal(log["full_"+h],log["small_"+h]) for h in HEADS))
        pd.DataFrame(deltas).to_csv(a.out/"summary.csv",index=False)
    audit.update(control525_exact=True,checks=checks)
    (a.out/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("src","data","jobs","models","export","prior","control","out"):
        p.add_argument(k,type=lambda s:Path(s).resolve())
    run(p.parse_args())
