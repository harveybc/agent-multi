"""Forward-only H6 seasonal MAE for the five archived 525 heads."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from tools.role509_refit import sha

HEADS=("7","31","71","123","251")
START=pd.Timestamp("2020-01-01",tz="UTC").value
STOP=pd.Timestamp("2020-07-01",tz="UTC").value
H6=pd.Timedelta(hours=6).value


def compare(g):
    errors=g[["naive","old",*HEADS]].sub(g.actual,axis=0).abs()
    means=errors.mean()
    return [dict(model=k,n=len(g),mae=v,skill_pct=100*(1-v/means["naive"]),
                 saving_naive=means["naive"]-v,saving_old=means["old"]-v) for k,v in means.items()]


def intervals(g):
    loss=g[list(HEADS)].sub(g.actual,axis=0).abs().mean(axis=1)
    t=pd.to_datetime(g.t_ns,utc=True)
    week=t.dt.normalize()-pd.to_timedelta(t.dt.weekday,unit="D")
    sums=pd.DataFrame(dict(n=1,vs_naive=g.actual.abs()-loss,vs_old=(g.old-g.actual).abs()-loss)
                      ).groupby(week).sum().to_numpy()
    rng=np.random.default_rng(526)
    draws=sums[rng.integers(len(sums),size=(10000,len(sums)))].sum(axis=1)
    ci=np.quantile(draws[:,1:]/draws[:,:1],[.025,.975],axis=0)
    return dict(weeks=len(sums),**{key:dict(saving=float(sums[:,j+1].sum()/len(g)),
                  lo=float(ci[0,j]),hi=float(ci[1,j])) for j,key in enumerate(["vs_naive","vs_old"])})


def load_frozen(a):
    sys.path.insert(0,str(a.src))
    import train_phase2_step3 as step
    audit=json.loads((a.prior/"audit.json").read_text())
    export=json.loads((a.export/"result.json").read_text())
    mask=json.loads((a.models/"mask.json").read_text())
    cfg=json.loads((a.jobs/"usdjpy/run.json").read_text())
    assert sha(a.data)==mask["dataset"]==audit["dataset_sha256"]==cfg["npz"]
    assert sha(a.models/"mask.json")==export["mask_sha256"]
    assert sha(a.models/"recipe.json")==export["recipe_sha256"]
    assert sha(a.export/"encoder66.pt")==audit["encoder_sha256"]==export["encoder_sha256"]
    assert sha(a.models/"prep/champion.pt")==export["head_source_sha256"]
    for name,want in mask["sources"].items():
        assert sha(a.src/name)==want
    torch.set_num_threads(1)
    sd=torch.load(a.export/"encoder66.pt",map_location="cpu",weights_only=True)
    old=torch.load(a.models/"prep/champion.pt",map_location="cpu",weights_only=False)
    recipe=json.loads((a.models/"recipe.json").read_text())
    model=step.build_model(recipe,cfg["effective"],seed=7,device="cpu")
    enc=model.actor_net.encoder.eval()
    heads={k:torch.nn.Linear(208,1).eval() for k in ["old",*HEADS]}
    heads["old"].load_state_dict(old["head"])
    hashes={}
    for k in HEADS:
        p=a.prior/f"head_{k}.npz"
        hashes[k]=sha(p)
        with np.load(p) as w:
            heads[k].load_state_dict({n:torch.from_numpy(w[n]) for n in ("weight","bias")})
    return model,enc,sd,heads,audit,mask,export,hashes


def run(a, start=START, stop=STOP):
    model,enc,sd,heads,audit,mask,export,hashes=load_frozen(a)
    parity={}
    a.out.mkdir(parents=True,exist_ok=True)
    with np.load(a.data) as data, model.loss.actor_network_params.to_module(model.actor), torch.inference_mode():
        enc.load_state_dict(sd,strict=True)
        ts=data["ts"]
        assert np.all(np.diff(ts)>0)
        ix=[list(data["names"]).index(n) for n in mask["columns"]]
        assert len(ix)==len(set(ix))==66
        windows=data["windows"]
        def forecast(pos):
            z=torch.cat([enc({"features":torch.from_numpy(windows[j][:,:,ix])}) for j in
                         np.array_split(pos,np.arange(256,len(pos),256))])/audit["embedding_scale"]
            return pd.DataFrame(dict(t_ns=ts[pos],naive=0.,**{
                k:h(z).numpy().ravel().astype(float)*audit["target_std"]+audit["target_mean"]
                for k,h in heads.items()}))
        for split in ["early_stop","family_selection"]:
            ref=pd.read_csv(a.prior/f"pred_{split}.csv.gz",float_precision="round_trip")
            pos=np.searchsorted(ts,ref.t_ns)
            np.testing.assert_array_equal(ts[pos],ref.t_ns)
            assert (ts[pos]+H6<start).all()
            estimates=forecast(pos)
            delta=(estimates[list(HEADS)]-ref[list(HEADS)]).abs().to_numpy()
            np.testing.assert_allclose(delta,0,atol=2e-7,rtol=0)
            parity[split]=dict(origins=len(pos),max_abs=float(delta.max()))
        in_period=(ts>=start)&(ts<stop)
        pos=np.flatnonzero(in_period & data["input_ok"])
        f=forecast(pos)
        f.to_csv(a.out/"signals.csv.gz",index=False)
        actual=data["y"][pos].reshape(-1).astype(float)
        mature=ts[pos]+H6<stop
        ok=data["valid"][pos] & mature & np.isfinite(actual)
        g=f[ok].assign(actual=actual[ok]).copy()
        coverage=dict(rows_in_period=int(in_period.sum()),input_ok=len(f),scored=len(g),
                      past_maturity_cut=int((~mature).sum()),
                      unavailable_within_cut=int((mature & ~ok).sum()),
                      unavailable_without_target_timestamp=int((~np.isin(ts[pos[mature & ~ok]]+H6,ts)).sum()),
                      unavailable_utc_slots=pd.to_datetime(ts[pos[mature & ~ok]],utc=True)
                      .strftime("%a %H").value_counts().sort_index().to_dict())
    g["month"]=pd.to_datetime(g.t_ns,utc=True).dt.strftime("%Y-%m")
    g.to_csv(a.out/"evaluated.csv.gz",index=False)
    summary=pd.DataFrame(compare(g))
    summary.to_csv(a.out/"summary.csv",index=False)
    pd.DataFrame([dict(month=m,**r) for m,b in g.groupby("month") for r in compare(b)]).to_csv(
        a.out/"months.csv",index=False)
    refits=summary[summary.model.isin(HEADS)]
    result=dict(coverage=coverage,parity=parity,heads_sha256=hashes,encoder_sha256=audit["encoder_sha256"],
                dataset_sha256=audit["dataset_sha256"],beat_naive=int((refits.saving_naive>0).sum()),
                beat_old=int((refits.saving_old>0).sum()),block_bootstrap=intervals(g))
    (a.out/"audit.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("src","data","jobs","models","export","prior","out"):
        p.add_argument(k,type=lambda s:Path(s).resolve())
    p.add_argument("--semester",choices=["2020-H1","2020-H2"],default="2020-H1")
    a=p.parse_args()
    if a.semester=="2020-H2":
        run(a,STOP,pd.Timestamp("2021-01-01",tz="UTC").value)
    else:
        run(a)
