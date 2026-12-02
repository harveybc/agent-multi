from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]/"docs/work_plan"
OUT=ROOT/"528_return_pair"
HEADS=["7","31","71","123","251"]


@pytest.mark.parametrize("split",["early_stop","family_selection"])
def test_factorial_receipt(split):
    def load(p):
        return pd.read_csv(p,float_precision="round_trip")
    f=load(OUT/f"paired_{split}.csv.gz")
    prior=load(ROOT/"527_paired_ablation"/f"paired_{split}.csv.gz")
    pd.testing.assert_frame_equal(f[["week","actual","t_ns"]],prior[["week","actual","t_ns"]])
    c=json.loads((OUT/"audit.json").read_text())["splits"][split]
    t=pd.to_datetime(f.t_ns,utc=True)
    assert c["n"]==len(f) and t.is_unique and t.is_monotonic_increasing and (t.dt.year==2019).all()
    by_head=load(OUT/"by_head.csv").query("split==@split")
    summary=load(OUT/"summary.csv").query("split==@split").set_index("contrast")
    ma={}
    for arm in ["B","R","L","RL"]:
        pred=f[[arm+"_"+h for h in HEADS]].to_numpy()
        if arm in ("B","R"):
            prefix={"B":"base_","R":"drop_"}[arm]
            np.testing.assert_array_equal(pred,prior[[prefix+h for h in HEADS]].to_numpy())
        ma[arm]=abs(pred-f.actual.to_numpy()[:,None])
        np.testing.assert_allclose(ma[arm].mean(),c["arm_mae"][arm],atol=1e-14,rtol=0)
    for label,r in summary.iterrows():
        if label=="interaction":
            delta=ma["RL"]+ma["B"]-ma["L"]-ma["R"]
        else:
            a,b=label.split("-")
            delta=ma[a]-ma[b]
        head_deltas=delta.mean(axis=0)
        np.testing.assert_allclose(head_deltas,by_head[by_head.contrast==label].set_index("head")
                                   .loc[list(map(int,HEADS)),"delta"],atol=1e-14,rtol=0)
        np.testing.assert_allclose(head_deltas.mean(),r["mean"],atol=1e-14,rtol=0)
        w=pd.Series(delta.mean(axis=1)).groupby(f.week).agg(["sum","size"])
        draws=np.random.default_rng(528).integers(len(w),size=(10000,len(w)))
        dist=w["sum"].to_numpy()[draws].sum(axis=1)/w["size"].to_numpy()[draws].sum(axis=1)
        np.testing.assert_allclose(np.quantile(dist,[.025,.975]),[r.lo,r.hi],atol=1e-14,rtol=0)
