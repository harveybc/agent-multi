"""Development-only H6 reselection/refit using the frozen Option 3 training implementation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def cuts(ts,valid):
    cut=np.array(["2016","2022-07","2023","2023-07","2024"],dtype="datetime64[ns]").astype("int64")
    if len(ts)!=len(valid) or not np.all(np.diff(ts)>0) or ts.min()<cut[0] or ts.max()>=cut[-1]:
        raise ValueError("development archive only")
    out={}
    for k,i,j in [("fit",0,1),("es",1,2),("score",2,3),("refit",0,3),("monitor",3,4)]:
        mask=valid&(ts>=cut[i])&(ts<cut[j])
        if np.any(ts[mask]+6*3600*10**9>=cut[j]):
            raise ValueError("label crosses split: "+k)
        out[k]=np.flatnonzero(mask)
    return out


def job(a):
    import pandas as pd
    import torch
    from train_option3_select import (load_plan,load_asset,make_recipe,prep_fit,load_head,select_families,
        subset_recipe,whole_families,slice_windows,effective_config)
    import train_phase2_step4 as step4
    step3=step4.step3
    plan=load_plan(a.src/"OPTION3_SELECT_PLAN.md")
    manifest=json.loads((a.data/"bundle.json").read_text())
    record=next(r for r in manifest["assets"] if r["asset"]==a.asset)
    data=a.data/(a.asset+".npz")
    if manifest["schema"]!="option3.h6.corrected_clock.v2" or sha(data)!=record["file_sha256"]:
        raise ValueError("v2 identity")
    x=load_asset(data,plan);parts=cuts(x["ts"],x["valid"])
    with np.load(data) as z:
        origins=np.flatnonzero(z["input_ok"]&(x["ts"]>=np.datetime64("2023-07","ns").astype("int64")))
    eff=effective_config()
    decl=dict(asset=a.asset,npz=sha(data),rows={k:len(i) for k,i in parts.items()},gpu=torch.cuda.get_device_name(),
              inputs_sha={p.name:sha(p) for p in [*a.src.glob("train*.py"),a.src/"OPTION3_SELECT_PLAN.md",
                         Path(step3.MODEL_CONFIG),Path(__file__)]},effective=eff,plan=plan)
    a.out.mkdir(parents=True,exist_ok=True)
    def save(name,obj):
        p=a.out/name;tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(obj,indent=2)+"\n");tmp.replace(p)
    if (a.out/"run.json").exists() and json.loads((a.out/"run.json").read_text())!=decl:
        raise ValueError("refuse mixed lineage")
    save("run.json",decl)
    print("ROWS",decl["rows"],flush=True)
    recipe=make_recipe(a.asset,x["groups"],plan)
    model=step3.fresh_model(recipe,eff)
    prep=a.out/"prep"
    if not step3.job_done(prep):
        head=step4.make_head("linear",model.actor_net.encoder.features_dim,[6],6.)
        prep_fit(model,head,x["windows"],x["y"],parts["fit"],parts["es"],plan,prep,a.asset+"_prep",step3)
    bundle=torch.load(prep/"champion.pt",map_location="cpu",weights_only=False)
    head=load_head(model,bundle["head"])
    mask=select_families(model,head,x,parts["score"],bundle,plan,step3)
    save("mask.json",mask)
    cols=whole_families(x["names"],x["groups"],mask["selected"])
    selected=subset_recipe(recipe,cols)
    save("selected.json",selected)
    windows=slice_windows(x["windows"],x["names"],cols)
    del model,head,bundle
    model=step3.fresh_model(selected,eff)
    head=step4.make_head("linear",model.actor_net.encoder.features_dim,[6],6.)
    refit=a.out/"refit"
    if not step3.job_done(refit):
        step4.train_cell(model,head,step4.encoder_trainable(model,"full_encoder"),windows,x["y"],
            parts["refit"],parts["monitor"],plan,refit,a.asset+"_v2",[6],plan["refit_encoder_lr"])
    ck=torch.load(refit/"champion.pt",map_location="cpu",weights_only=False)
    step4.restore_encoder(model,ck["encoder"]);head.load_state_dict(ck["head"]);head.eval()
    rec=ck["record"]
    p=step3.predict(model,model.loss.actor_network_params,head,rec["embedding_scale"],windows,origins,plan["batch"])
    preds=p[:,0].astype(float)*rec["target_std"][0]+rec["target_mean"][0]
    ii=parts["monitor"]
    loc=pd.Index(origins).get_indexer(ii)
    assert (loc>=0).all() and np.isfinite(preds).all()
    truth=x["y"][ii,0]
    mae=float(np.abs(preds[loc]-truth).mean());naive=float(np.abs(truth).mean())
    np.testing.assert_allclose(mae,rec["champion_val_mae"],rtol=1e-5,atol=1e-8)
    pd.DataFrame(dict(asset=a.asset.upper(),t=x["ts"][origins]//10**9,pred=preds)).to_csv(a.out/"forecasts.csv",index=False)
    save("result.json",dict(asset=a.asset,checkpoint=sha(refit/"champion.pt"),npz=decl["npz"],selected=len(cols),
        families=sorted(set(c.split(".")[0] for c in cols)),epoch=rec["epoch"],best_epoch=rec["best_epoch"],
        naive=naive,mae=mae,skill=1-mae/naive,monitor=len(ii),forecasts=len(origins)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("src","data","out"):
        p.add_argument(name,type=lambda v:Path(v).resolve())
    p.add_argument("asset",choices=["usdchf","usdjpy","nzdusd"])
    args=p.parse_args()
    sys.path.insert(0,str(args.src))
    job(args)
