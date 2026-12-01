"""Independently reconcile the archived 524 curves and predictions without torch."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

OUT=Path(__file__).resolve().parents[1]/"docs/work_plan/524_head_seeds"
ORDER=OUT.parent/"525_batch_order"


@pytest.mark.parametrize("root",[OUT,ORDER])
def test_all_champions_and_reported_errors(root):
    receipt=json.loads((root/"audit.json").read_text())
    runs=pd.read_csv(root/"runs.csv").set_index("run")
    for split,info in receipt["splits"].items():
        p=pd.read_csv(root/f"pred_{split}.csv.gz",float_precision="round_trip")
        assert len(p)==info["n"] and p.t_ns.is_monotonic_increasing and p.t_ns.is_unique
        # The archived labels originate in float32; compare their exact stored values.
        actual=p.actual.to_numpy(dtype=np.float32).astype(float)
        np.testing.assert_allclose(abs(actual).mean(),info["naive"],rtol=0,atol=1e-14)
        for run in runs.index:
            np.testing.assert_allclose(abs(p[run]-actual).mean(),runs.loc[run,split],rtol=0,atol=1e-14)
        np.testing.assert_array_equal(p["123"],p["123_repeat"])


@pytest.mark.parametrize("root",[OUT,ORDER])
def test_restart_and_stop_receipts(root):
    runs=pd.read_csv(root/"runs.csv").set_index("run")
    curves=pd.read_csv(root/"epochs.csv.gz")
    for name,g in curves.groupby("run"):
        r=runs.loc[name]
        assert len(g)==r.epoch and g.iloc[-1].wait==r.wait==80
        assert len(g[g.restored])==r.reductions
        assert g.iloc[-1].champ==r.champion and g.iloc[-1].next_lr==r.lr
        np.testing.assert_allclose(g.set_index("epoch").loc[r.champion,"monitor"],r.early_stop,atol=1e-14,rtol=0)
        np.testing.assert_allclose(g[g.restored].next_lr,g[g.restored].lr/5,atol=1e-16,rtol=0)
    first=curves[curves.run=="123"].drop(columns="run").reset_index(drop=True)
    pd.testing.assert_frame_equal(first,curves[curves.run=="123_repeat"].drop(columns="run").reset_index(drop=True))
    with np.load(root/"head_123.npz") as a,np.load(root/"head_123_repeat.npz") as b:
        for k in ("weight","bias"):
            np.testing.assert_array_equal(a[k],b[k])


def test_order_only_and_cross_experiment_control():
    r=pd.read_csv(ORDER/"runs.csv",dtype={"run":str}).set_index("run")
    assert (r.seed==123).all() and r.initial_sha256.nunique()==1
    assert (r.groupby("shuffle").first_order_sha256.nunique()==1).all()
    assert r.shuffle.nunique()==r.first_order_sha256.nunique()==6
    with np.load(OUT/"head_123.npz") as a,np.load(ORDER/"head_20261123.npz") as b:
        for k in ("weight","bias"):
            np.testing.assert_array_equal(a[k],b[k])
    for split in ("fit","early_stop","family_selection"):
        src=pd.read_csv(OUT/f"pred_{split}.csv.gz",float_precision="round_trip")
        dst=pd.read_csv(ORDER/f"pred_{split}.csv.gz",float_precision="round_trip")
        np.testing.assert_array_equal(src[["t_ns","actual","123"]],dst[["t_ns","actual","20261123"]])
