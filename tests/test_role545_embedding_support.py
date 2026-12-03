import json

import numpy as np
import pandas as pd

from tools.role545_embedding_support import OUT, compare, support


def test_fixed_bounds_include_endpoints():
    t = np.array([[0, 3], [1, 3]])
    lo,hi,out,clip = support(t,np.array([[1,3],[2,2],[-1,4]]))
    np.testing.assert_array_equal(out,[[0,0],[1,1],[1,1]])
    np.testing.assert_array_equal(clip,[[1,3],[1,3],[0,3]])
    np.testing.assert_array_equal(lo,[0,3])
    np.testing.assert_array_equal(hi,[1,3])


def test_paired_week_resampling_and_empty_group():
    inv = np.repeat(np.arange(8),3)
    mask = np.tile([True,False,False],8)
    losses = inv.astype(float) + mask*3
    draws = np.random.default_rng(545).integers(8,size=(100,8))
    c = compare(losses,losses,mask,inv,draws)
    np.testing.assert_allclose(c["ci95"], [3,3], atol=1e-12)
    assert compare(losses,losses,mask|True,inv,draws)["ci95"] is None


def test_reconcile_exports_to_frozen_control():
    rows = pd.read_csv(OUT/"windows.csv.gz")
    axes = pd.read_csv(OUT/"axes.csv")
    prev = pd.read_csv(OUT.parent/"544_deterministic_lad/predictions.csv.gz")
    cur = json.loads((OUT/"result.json").read_text())
    tr,va = prev[prev.year<2022],prev[prev.year==2022]
    np.testing.assert_array_equal(rows.t,va.t)
    np.testing.assert_array_equal(rows.outside, rows.outside_axes>0)
    assert rows.outside_axes.sum() == axes.outside_count.sum()
    for side in ["buy","sell"]:
        y = "real_"+side
        scale = tr[y].std(ddof=0)
        np.testing.assert_allclose(rows["lad_"+side],abs(va[y]-va[y+"_fit"])/scale,atol=1e-12)
        np.testing.assert_allclose(rows["median_"+side],abs(va[y]-tr[y].median())/scale,atol=1e-12)
        m = ~rows.outside
        np.testing.assert_allclose(rows.loc[m,"clip_"+side],rows.loc[m,"lad_"+side],atol=1e-12)
    diff = rows[["lad_buy","lad_sell"]].mean(axis=1)-rows[["median_buy","median_sell"]].mean(axis=1)
    for g in cur["groups"]:
        ix = rows[g["split"]]==(g["group"]=="high")
        assert ix.sum()==g["n"]
        np.testing.assert_allclose(diff[ix].sum()/diff.sum(),g["net_excess_share"])
