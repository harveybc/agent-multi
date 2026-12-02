"""One predeclared channel intervention; no fitting or later-period scoring."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tools.role526_frozen_forward import HEADS, H6, load_frozen

CHANNEL="technical.return_1"


def masked(x, columns):
    view=x.clone(memory_format=torch.preserve_format)
    for j in columns:
        view[:,:,j]=0
    return view


def run(a):
    model,enc,sd,heads,meta,mask,_,hashes=load_frozen(a)
    j=mask["columns"].index(CHANNEL)
    assert j==0 and len(set(mask["columns"]))==66
    rows=[];weekly=[];checks={}
    a.out.mkdir(parents=True,exist_ok=True)
    with np.load(a.data) as data, model.loss.actor_network_params.to_module(model.actor), torch.inference_mode():
        enc.load_state_dict(sd,strict=True)
        names=data["names"].tolist()
        ix=[names.index(name) for name in mask["columns"]]
        windows=data["windows"]; ts=data["ts"]
        for split in ("early_stop","family_selection"):
            ref=pd.read_csv(a.prior/f"pred_{split}.csv.gz",float_precision="round_trip")
            pos=np.searchsorted(ts,ref.t_ns)
            np.testing.assert_array_equal(ts[pos],ref.t_ns)
            span=mask["spans"][split]
            assert (len(pos)==span["n"] and np.all(np.diff(pos)>0) and ts[pos[0]]==span["first_ns"]
                    and ts[pos[-1]]==span["last_ns"] and (ts[pos]+H6<pd.Timestamp("2020",tz="UTC").value).all())
            actual=data["y"][pos].reshape(-1).astype(float)
            np.testing.assert_array_equal(actual,ref.actual.to_numpy(dtype=np.float32).astype(float))
            chunks=[[],[],[]];changed=0
            for part in np.array_split(pos,np.arange(256,len(pos),256)):
                x=torch.from_numpy(windows[part][:,:,ix])
                n=masked(x,());m=masked(x,(j,))
                assert x.shape[1:]==(13,66) and torch.equal(x,n) and not m[:,:,j].any()
                assert torch.equal(x[:,:,1:],m[:,:,1:])
                changed+=int(x[:,:,j].ne(0).any(dim=1).sum())
                for group,v in zip(chunks,(x,n,m),strict=True):
                    group.append(enc({"features":v}))
            assert changed>0
            forecasts=[]
            for group in chunks:
                z=torch.cat(group)/meta["embedding_scale"]
                forecasts.append(np.column_stack([heads[k](z).numpy().ravel().astype(float)
                                 *meta["target_std"]+meta["target_mean"] for k in HEADS]))
            base,null,drop=forecasts
            assert np.isfinite(forecasts).all() and base.tobytes()==null.tobytes()
            parity=float(abs(base-ref[list(HEADS)].to_numpy()).max())
            assert parity<=2e-7
            t=pd.to_datetime(ts[pos],utc=True)
            week=(t.normalize()-pd.to_timedelta(t.weekday,unit="D")).strftime("%Y-%m-%d")
            log=pd.DataFrame(dict(t_ns=ts[pos],actual=actual,week=week))
            loss0=abs(base-actual[:,None]);loss1=abs(drop-actual[:,None])
            delta=loss1-loss0
            for i,k in enumerate(HEADS):
                log["base_"+k]=base[:,i];log["drop_"+k]=drop[:,i]
                rows.append(dict(split=split,head=k,n=len(t),baseline=loss0[:,i].mean(),
                                 ablated=loss1[:,i].mean(),delta=delta[:,i].mean(),
                                 prediction_shift=abs(drop[:,i]-base[:,i]).mean()))
            log.to_csv(a.out/f"paired_{split}.csv.gz",index=False)
            s=pd.DataFrame(dict(week=week,n=1,loss_sum=delta.mean(axis=1))).groupby("week").sum()
            weeks=s.loss_sum/s.n
            weekly.append(s.assign(delta=weeks,split=split).reset_index())
            draws=np.random.default_rng(527).integers(len(s),size=(10000,len(s)))
            ci=np.quantile(s.loss_sum.to_numpy()[draws].sum(axis=1)/s.n.to_numpy()[draws].sum(axis=1),[.025,.975])
            vals=delta.mean(axis=0)
            checks[split]=dict(n=len(t),changed_windows=changed,null_bit_exact=True,parity_max=parity,
                delta=float(vals.mean()),ci=ci.tolist(),heads_positive=int((vals>0).sum()),
                heads_negative=int((vals<0).sum()),functional_tie=bool(np.array_equal(base,drop)),
                weeks_positive=int((weeks>0).sum()),weeks_negative=int((weeks<0).sum()),weeks=len(s))
    pd.DataFrame(rows).to_csv(a.out/"summary.csv",index=False)
    pd.concat(weekly).to_csv(a.out/"weekly.csv",index=False)
    (a.out/"audit.json").write_text(json.dumps(dict(channel=CHANNEL,checks=checks,heads_sha256=hashes,
        encoder_sha256=meta["encoder_sha256"],dataset_sha256=meta["dataset_sha256"]),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("src","data","jobs","models","export","prior","out"):
        p.add_argument(k,type=lambda s:Path(s).resolve())
    run(p.parse_args())
