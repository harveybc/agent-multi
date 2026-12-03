import hashlib
import json

import numpy as np
import pandas as pd
import torch

from tools.role542_init_order import ARMS, OUT, REF, SEEDS, sha


def test_seeds_act_on_actual_data_and_weights():
    r=pd.read_csv(OUT/"runs.csv")
    assert len(r)==10 and r.embedding_sha.nunique()==1
    for run in r.itertuples():
        d=OUT/run.contrast
        trace=json.loads((d/f"trace_{run.seed}_economic.json").read_text())
        torch.manual_seed(run.init_seed)
        w=torch.randn(1,208)*.05
        init=torch.cat([w.flatten(),-w.flatten(),torch.zeros(2)])
        assert hashlib.sha256(init.numpy().tobytes()).hexdigest()==trace["initial_sha"]
        gen=np.random.default_rng(run.order_seed)
        assert trace["orders"]==[hashlib.sha256(gen.permutation(5600).tobytes()).hexdigest() for _ in range(run.epoch)]
        assert sha(d/f"head_{run.seed}_economic.npz")==run.weights
    for arm in ARMS:
        sub=r[r.contrast==arm]
        assert set(sub.init_seed)==(set(SEEDS) if arm=="init" else {7})
        assert set(sub.order_seed)==(set(SEEDS) if arm=="order" else {7})
        assert sha(OUT/arm/"head_7_economic.npz")==sha(REF/"head_7_economic.npz")


def test_conflicts_from_saved_margins():
    counts={}
    for name,path in [("541",REF),*((a,OUT/a) for a in ARMS)]:
        f=pd.read_csv(path/"votes.csv.gz")
        v=np.select([(f.buy>0)&(f.buy>f.sell),(f.sell>0)&(f.sell>f.buy)],[1,-1])
        np.testing.assert_array_equal(v,f.action)
        x=f.pivot(index="t",columns="seed",values="action")
        assert x.shape==(1404,5)
        counts[name]=x.eq(1).any(axis=1)&x.eq(-1).any(axis=1)
    for row in pd.read_csv(OUT/"paired.csv").itertuples():
        a,b=counts[row.a].align(counts[row.b],join="inner")
        t=pd.to_datetime(a.index,utc=True,unit="s")
        use=np.ones(len(t),bool) if row.sample=="monitor" else (t.weekday.isin([1,2,3])&(t.hour==9))
        assert (a&~b)[use].sum()==row.a_only and (~a&b)[use].sum()==row.b_only
        assert row.n==use.sum() and abs(row.delta-(a[use].mean()-b[use].mean()))<1e-12
