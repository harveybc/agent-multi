import numpy as np
import pandas as pd
import torch

from tools.role541_shared_encoder import OUT, PREVIOUS, SOURCE, data, sha


def test_reload_all_economic_heads_on_same_embedding():
    f,z=data()
    f=f[f.year==2022]
    x=torch.from_numpy(z[-len(f):])
    votes=pd.read_csv(OUT/"votes.csv.gz",float_precision="round_trip")
    runs=pd.read_csv(OUT/"runs.csv")
    assert len(runs)==5 and runs.embedding_sha.nunique()==1
    assert sha(OUT/"head_7_economic.npz")==sha(SOURCE/"head_7_economic.npz")
    for row in runs.itertuples():
        path=OUT/f"head_{row.seed}_economic.npz"
        assert sha(path)==row.weights
        u=votes[votes.seed==row.seed]
        np.testing.assert_array_equal(u.t,f.t)
        with np.load(path) as ck:
            raw=torch.nn.functional.linear(x,torch.from_numpy(ck["w"]),torch.from_numpy(ck["b"]))
            p=raw.numpy().astype(float)*ck["sd"]+ck["mu"]
            y=(f[["buy","sell"]].to_numpy()-ck["mu"])/ck["sd"]
            np.testing.assert_allclose(row.normalized_val_mae,abs(raw.numpy()-y).mean(),atol=3e-7,rtol=0)
        np.testing.assert_allclose(u[["buy","sell"]],p,atol=1e-11,rtol=0)


def test_paired_conflict_receipts():
    def get(out):
        f=pd.read_csv(out/"votes.csv.gz").query("arm=='economic'")
        return f.pivot(index="t",columns="seed",values="action")
    old,new=get(PREVIOUS),get(OUT)
    pd.testing.assert_index_equal(old.index,new.index)
    pd.testing.assert_series_equal(old[7],new[7])
    t=pd.to_datetime(old.index,unit="s",utc=True)
    for r in pd.read_csv(OUT/"paired.csv").itertuples():
        sel=np.ones(len(t),bool) if r.sample=="monitor" else t.weekday.isin([1,2,3])&(t.hour==9)
        a,b=((v[sel].eq(1).any(axis=1)&v[sel].eq(-1).any(axis=1)) for v in (old,new))
        assert len(b)==r.n and (a&~b).sum()==r.resolved and (~a&b).sum()==r.new_conflicts
        assert abs((b.mean()-a.mean())-r.delta)<1e-12
        assert (new[sel]==1).all(axis=1).sum()==r.all_buy and (new[sel]==-1).all(axis=1).sum()==r.all_sell
