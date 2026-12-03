import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from tools.role539_target_pair import ARMS, BASE, OUT, ROOT, SEEDS, configure, network, sha, side


def test_payoff_rule_and_temporal_separation():
    assert side(np.array([[1,1],[-1,-2],[0,-1],[.01,-1],[-1,.01]])).tolist()==[0,0,0,1,-1]
    f=pd.read_csv(OUT/"labelled.csv.gz")
    assert f.groupby("year").size().to_dict()=={2018:1425,2019:1376,2020:1379,2021:1420,2022:1404}
    assert f.t.is_unique and f.t.is_monotonic_increasing
    assert f[f.year<2022].exit.max()<f[f.year==2022].t.min()
    assert f.exit.max()<pd.read_csv(OUT/"signals.csv").t.min()
    for k,d in [("buy",f.b1-f.a0),("sell",f.b0-f.a1)]:
        np.testing.assert_allclose(f[k],10000*d/np.where(d>=0,f.a1,f.b1)-.8,atol=1e-9)


def test_saved_heads_and_consensus():
    a=configure(SimpleNamespace(runtime=Path("/var/tmp/sac399-series/runtime"),
        jobs=BASE/"experiments/509-refit-v2",models=BASE/"experiments/512-usdjpy",
        data=BASE/"datasets/option3-clock-v2-508/usdjpy.npz",out=OUT,device="cpu"))
    f=pd.read_csv(OUT/"signals.csv")
    with np.load(a.data) as d:
        ix=pd.Index(d["ts"]).get_indexer(f.t.to_numpy()*10**9)
        assert (ix>=0).all() and d["input_ok"][ix].all()
        cols=[d["names"].tolist().index(c) for c in a.recipe["list"]["columns"]]
        x=torch.from_numpy(np.ascontiguousarray(d["windows"][ix][:,:,cols]))
    runs=pd.read_csv(OUT/"runs.csv").set_index(["seed","arm"])
    for seed in SEEDS:
        net=network(a,66,seed)
        net.load_state_dict(torch.load(ROOT/f"532_paired_e2e/{seed}_66/champion.pt",map_location="cpu",weights_only=True)["net"])
        with torch.no_grad():
            net.eval()
            z=net.enc({"features":x})/net.scale
        assert runs.loc[seed].embedding_sha.nunique()==1
        for k in ARMS:
            path=OUT/f"head_{seed}_{k}.npz"
            assert sha(path)==runs.loc[(seed,k),"weights"]
            with np.load(path) as d:
                p=torch.nn.functional.linear(z,torch.from_numpy(d["w"]),torch.from_numpy(d["b"])).numpy().astype(float)*d["sd"]+d["mu"]
            np.testing.assert_allclose(p,f[[f"{k}_{seed}_buy",f"{k}_{seed}_sell"]],atol=1e-8)
            np.testing.assert_array_equal(side(p),f[f"{k}_{seed}"])
    for k in ARMS:
        a=f[[f"{k}_{s}" for s in SEEDS]].to_numpy()
        np.testing.assert_array_equal(f[k],np.select([(a==1).all(1),(a==-1).all(1)],[1,-1]))


def test_account_receipt():
    b=pd.read_csv(OUT/"book.csv")
    r=json.loads((OUT/"result.json").read_text())
    assert (b.t.values[1:]>b.exit.values[:-1]).all()
    for k in ARMS:
        delta=np.where(b[k]>0,b.b1-b.a0,b.b0-b.a1)
        net=np.where(b[k]!=0,10000*delta/np.where(delta>=0,b.a1,b.b1)-.8,0)
        np.testing.assert_allclose(net,b[k+"_net"],atol=1e-9)
        assert abs(net.sum()-r[k]["year"]["net"])<1e-8
    assert r["ci"][0]<0<r["ci"][1] and not r["passes"]
