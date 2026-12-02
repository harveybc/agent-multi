import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]/"docs/work_plan"
OUT=ROOT/"527_paired_ablation"
HEADS=["7","31","71","123","251"]


@pytest.mark.parametrize("split",["early_stop","family_selection"])
def test_reconstruct_paired_ablation(split):
    audit=json.loads((OUT/"audit.json").read_text())
    assert audit["channel"]=="technical.return_1"
    c=audit["checks"][split]
    paired=pd.read_csv(OUT/f"paired_{split}.csv.gz",float_precision="round_trip")
    ref=pd.read_csv(ROOT/"525_batch_order"/f"pred_{split}.csv.gz",float_precision="round_trip")
    summary=pd.read_csv(OUT/"summary.csv",dtype={"head":str}).query("split==@split").set_index("head")
    assert len(paired)==c["n"]==c["changed_windows"] and c["null_bit_exact"]
    assert paired.t_ns.is_unique and paired.t_ns.is_monotonic_increasing
    np.testing.assert_array_equal(paired.t_ns,ref.t_ns)
    assert pd.to_datetime(paired.t_ns,utc=True).dt.year.eq(2019).all()
    diff=[]
    for head in HEADS:
        b,m=paired["base_"+head],paired["drop_"+head]
        np.testing.assert_array_equal(b,ref[head])
        d=abs(m-paired.actual)-abs(b-paired.actual)
        np.testing.assert_allclose(d.mean(),summary.loc[head,"delta"],rtol=0,atol=1e-14)
        diff.append(d)
    avg=pd.concat(diff,axis=1).mean(axis=1)
    per=avg.groupby(paired.week).agg(["sum","size","mean"])
    weeks=pd.read_csv(OUT/"weekly.csv").query("split==@split").set_index("week").loc[per.index]
    np.testing.assert_allclose(per["mean"],weeks.delta,atol=1e-14,rtol=0)
    draws=np.random.default_rng(527).integers(len(per),size=(10000,len(per)))
    dist=per["sum"].to_numpy()[draws].sum(axis=1)/per["size"].to_numpy()[draws].sum(axis=1)
    np.testing.assert_allclose(np.quantile(dist,[.025,.975]),c["ci"],rtol=0,atol=1e-14)
