"""First-half-2023 temporal control, prior to the final 509 refit. No mask selection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from tools.role506_price_edge import outcomes,read_quotes
from tools.role506_quotes import get
from tools.role509_refit import sha,cuts
from tools.role509_slot import replay
from tools.role510_attribution import attribute


def run(a):
    sys.path.insert(0,str(a.src))
    import train_option3_select as opt
    import train_phase2_step3 as step
    plan=opt.load_plan(a.src/"OPTION3_SELECT_PLAN.md")
    torch.set_num_threads(2)
    ks=("nzdusd","usdchf","usdjpy")
    a.cache.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(4) as ex:
        manifest=pd.DataFrame(ex.map(get,[(a.cache,k.upper(),w) for k in ks for w in range(1,27)]))
    manifest.to_csv(a.out/"inner_quotes.csv",index=False)
    closures=json.loads(a.closures.read_text())
    info=[];rows=[]
    for k in ks:
        job=a.jobs/k;config=json.loads((job/"run.json").read_text());path=a.bundle/(k+".npz")
        if sha(path)!=config["npz"]:raise ValueError("wrong corrected dataset")
        loaded=opt.load_asset(path,plan)
        parts=cuts(loaded["ts"],loaded["valid"]);ts=pd.to_datetime(loaded["ts"],utc=True)
        with np.load(path) as z:
            ix=np.flatnonzero((ts>=pd.Timestamp("2023",tz="UTC"))&(ts<pd.Timestamp("2023-07",tz="UTC"))&z["input_ok"])
        pt=job/"prep/champion.pt";state=torch.load(pt,map_location="cpu",weights_only=False)
        r=state["record"]
        if state["encoder"] or r["unfrozen_parameters"]!=0:raise ValueError("expected frozen encoder")
        recipe=opt.make_recipe(k,loaded["groups"],plan)
        model=step.build_model(recipe,config["effective"],seed=7,device="cpu")
        head=torch.nn.Linear(model.actor_net.encoder.features_dim,1);head.load_state_dict(state["head"]);head.eval()
        def predict(idx):
            with torch.inference_mode():
                p=np.concatenate([head(step.embed(model,model.loss.actor_network_params,
                    torch.from_numpy(loaded["windows"][idx[i:i+256]]))/r["embedding_scale"]).numpy().ravel()
                    for i in range(0,len(idx),256)])
            return p.astype(float)*r["target_std"][0]+r["target_mean"][0]
        es=parts["es"]
        chk=np.mean(abs(predict(es)-loaded["y"][es,0]))
        np.testing.assert_allclose(chk,r["champion_val_mae"],atol=1e-8,rtol=1e-5)
        f=pd.DataFrame(dict(asset=k.upper(),t=loaded["ts"][ix]//10**9,pred=predict(ix)))
        q,_=read_quotes(k.upper(),a.cache,manifest)
        _,x=outcomes(k.upper(),f,q,closures)
        y=pd.Series(loaded["y"][:,0],index=loaded["ts"]//10**9,name="seasonal")
        x=attribute(x.set_index("t").join(y,validate="one_to_one"),allow_missing_target=True)
        info.append(dict(asset=k,prep_sha256=sha(pt),npz=config["npz"],train=r["train_rows"],inner_es=len(es),
            saved_mae=r["champion_val_mae"],reproduced_mae=chk,forecast_origins=len(f),eligible=len(x),
            missing_seasonal_labels=int(x.seasonal.isna().sum())))
        for arm in ("all","strong"):
            _,ledger=replay(k.upper(),f,q,closures,arm)
            for scope,z in [("opportunity",x if arm=="all" else x.loc[x.strong]),
                            ("one_position",x.loc[ledger.t])]:
                if scope=="one_position":np.testing.assert_allclose(z.net,ledger.net,atol=1e-9,rtol=0)
                rows.append(dict(asset=k.upper(),arm=arm,scope=scope,n=len(z),hits=int((z.gross>0).sum()),
                                gain=z.gain.mean(),loss=z.loss.mean(),gross=z.gross.mean(),
                                spread_fx=z.spread_fx.mean(),fee=z.fee.mean(),net=z.net.mean()))
    pd.DataFrame(info).to_csv(a.out/"inner_lineage.csv",index=False)
    pd.DataFrame(rows).to_csv(a.out/"inner_control.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("src","jobs","bundle","cache","closures","out"):p.add_argument(k,type=lambda v:Path(v).resolve())
    run(p.parse_args())
