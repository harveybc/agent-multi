"""Describe frozen votes on the 539 validation origins, without revising the policy."""
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from tools.role539_target_pair import ARMS, BASE, OUT as SRC, ROOT, SEEDS, configure, network, sha, side

OUT = ROOT/"540_vote_geometry"


def geometry(p):
    # Axes: origin, paired seed, BUY/SELL output (NOP is fixed at zero).
    assert p.ndim==3 and p.shape[2]==2 and np.isfinite(p).all()
    b,s = p[:,:,0],p[:,:,1]
    top = np.maximum(b,s)
    pref = np.sign(b-s)
    v = side(p.reshape(-1,2)).reshape(top.shape)
    r = np.where(v!=0,np.minimum(top,abs(b-s)/2),np.maximum(-top,0))
    buy,sell,nop = [(v==k).sum(1) for k in (1,-1,0)]
    category = np.select([nop==v.shape[1],(buy==v.shape[1])|(sell==v.shape[1]),
                          (buy>0)&(sell>0)],["all_nop","all_active","opposed"],default="active_nop")
    common = (pref==pref[:,:1]).all(1)&(pref[:,0]!=0)
    strength = np.minimum(np.where(v==1,r,-np.inf).max(1),np.where(v==-1,r,-np.inf).max(1))
    frames = pd.DataFrame(dict(buy=buy,sell=sell,nop=nop,category=category,common_pref=common,
                               min_top=top.min(1),max_top=top.max(1),
                               opposed_radius=np.where(category=="opposed",strength,np.nan)))
    return frames,v,r


def infer():
    assert sha(SRC/"runs.csv")=="ffa4b8a4e0dffd0cbc5366cf33d9125b139b77c4c2eb63f4afb2af16ffb9f193"
    assert sha(SRC/"labelled.csv.gz")=="fec10b24e1cd545f8053707d103084664f0baa7d9068267ed6eba5310cace76e"
    f=pd.read_csv(SRC/"labelled.csv.gz",float_precision="round_trip").query("year==2022")
    assert len(f)==1404 and f.t.is_unique and f.t.is_monotonic_increasing
    a=configure(SimpleNamespace(runtime=Path("/var/tmp/sac399-series/runtime"),jobs=BASE/"experiments/509-refit-v2",
        models=BASE/"experiments/512-usdjpy",data=BASE/"datasets/option3-clock-v2-508/usdjpy.npz",out=OUT,device="cpu"))
    with np.load(a.data) as d:
        ix=f.ix.to_numpy()
        np.testing.assert_array_equal(d["ts"][ix],f.t.to_numpy()*10**9)
        assert d["input_ok"][ix].all()
        cols=[d["names"].tolist().index(c) for c in a.recipe["list"]["columns"]]
        x=torch.from_numpy(np.ascontiguousarray(d["windows"][ix][:,:,cols]))
    ref=pd.read_csv(ROOT/"534_matched_encoder/runs.csv").set_index(["arm","seed"])
    runs=pd.read_csv(SRC/"runs.csv").set_index(["seed","arm"])
    forecasts={k:[] for k in ARMS}
    receipts=[]
    for seed in SEEDS:
        path=ROOT/f"532_paired_e2e/{seed}_66/champion.pt"
        assert sha(path)==ref.loc[("full",seed),"sha256"]
        net=network(a,66,seed)
        net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["net"])
        net.eval().requires_grad_(False)
        with torch.no_grad():
            z=torch.cat([net.enc({"features":batch})/net.scale for batch in x.split(256)])
        for k in ARMS:
            head=SRC/f"head_{seed}_{k}.npz"
            row=runs.loc[(seed,k)]
            assert sha(head)==row.weights
            with np.load(head) as h:
                raw=torch.nn.functional.linear(z,torch.from_numpy(h["w"]),torch.from_numpy(h["b"]))
                pred=raw.numpy().astype(float)*h["sd"]+h["mu"]
                y=np.column_stack([f.season_y,-f.season_y]) if k=="season" else f[["buy","sell"]].to_numpy()
                mae=float((raw-torch.tensor((y-h["mu"])/h["sd"],dtype=torch.float32)).abs().mean())
            np.testing.assert_allclose(mae,row.normalized_val_mae,atol=2e-6,rtol=0)
            forecasts[k].append(pred)
            receipts.append(dict(seed=seed,arm=k,mae=mae,ref=row.normalized_val_mae,delta=mae-row.normalized_val_mae))
    pd.DataFrame(receipts).to_csv(OUT/"parity.csv",index=False)
    return f.t.to_numpy(),{k:np.stack(p,axis=1) for k,p in forecasts.items()}


def describe(times, forecasts, *, out=OUT):
    dt=pd.to_datetime(times,unit="s",utc=True)
    masks={"monitor":np.ones(len(dt),bool),"clock09":dt.weekday.isin([1,2,3])&(dt.hour==9)}
    totals=[];pairs=[];seeds=[];quantiles=[];scores=[];events=[]
    for arm,p in forecasts.items():
        f,v,r=geometry(p)
        events.append(f.assign(t=times,arm=arm))
        for i,seed in enumerate(SEEDS):
            scores.append(pd.DataFrame(dict(t=times,arm=arm,seed=seed,buy=p[:,i,0],sell=p[:,i,1],
                                             action=v[:,i],radius=r[:,i])))
        for sample,sel in masks.items():
            g=f[sel]
            opp=g[g.category=="opposed"]
            threshold=g[(g.category=="active_nop")&g.common_pref]
            def count(k): return int(g.category.eq(k).sum())
            totals.append(dict(arm=arm,sample=sample,n=len(g),all_active=count("all_active"),all_nop=count("all_nop"),
                opposed=len(opp),active_nop=count("active_nop"),threshold_only=len(threshold),
                hidden_pref_split=count("active_nop")-len(threshold),
                opposed_gt_fee=(opp.opposed_radius>.8).sum() if arm=="economic" else np.nan,
                threshold_beyond_fee=((threshold.min_top<-.8)&(threshold.max_top>.8)).sum() if arm=="economic" else np.nan))
            for metric,series in [("opposed_radius",opp.opposed_radius),("threshold_min_top",threshold.min_top),
                                  ("threshold_max_top",threshold.max_top)]:
                quantiles.append(dict(arm=arm,sample=sample,metric=metric,n=len(series),
                    **{f"p{q}":series.quantile(q/100) for q in [25,50,75]}))
            for i,seed in enumerate(SEEDS):
                a=v[sel,i]
                seeds.append(dict(arm=arm,sample=sample,seed=seed,buy=(a==1).sum(),sell=(a==-1).sum(),nop=(a==0).sum()))
            for i,j in combinations(range(len(SEEDS)),2):
                a,b=v[sel,i],v[sel,j]
                pairs.append(dict(arm=arm,sample=sample,i=SEEDS[i],j=SEEDS[j],n=len(a),
                                  equal=(a==b).sum(),opposed=(a*b<0).sum(),active_nop=((a==0)!=(b==0)).sum()))
    for name,rows in [("summary",totals),("quantiles",quantiles),("pairs",pairs),("seeds",seeds)]:
        pd.DataFrame(rows).to_csv(out/f"{name}.csv",index=False)
    for name,tables in [("origins",events),("votes",scores)]:
        pd.concat(tables).to_csv(out/f"{name}.csv.gz",index=False,compression=dict(method="gzip",mtime=0))


if __name__=="__main__":
    describe(*infer())
