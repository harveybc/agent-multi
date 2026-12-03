import numpy as np
import pandas as pd

from tools.role546_stage_shift import OUT, scores


def test_range_is_per_channel_and_position_and_constants_are_visible():
    ref = np.array([[[0,5],[2,3]],[[2,5],[4,3]]])
    val = np.array([[[2,5],[2,3]],[[3,7],[2,3]]])
    out,rms,constant,n = scores(ref,val)
    np.testing.assert_array_equal(out.sum(1),[0,2])
    np.testing.assert_array_equal(constant,[False,True])
    np.testing.assert_allclose(rms,[0,1/np.sqrt(2)])
    assert n==2


def test_stage_and_branch_receipts():
    rows = pd.read_csv(OUT/"windows.csv.gz")
    stages = pd.read_csv(OUT/"stages.csv")
    features = pd.read_csv(OUT/"features.csv")
    for (ref,year),sub in rows.groupby(["reference_end","year"]):
        assert sub.t.is_unique and sub.t.is_monotonic_increasing
        assert len(sub)==(1420 if year==2021 else 1404)
        inputs = sub.filter(regex=r"^input\..*\.hit$").any(axis=1)
        np.testing.assert_array_equal(sub.first_hit=="input",inputs)
        for row in stages.query("reference_end==@ref and year==@year").itertuples():
            assert row.n_hit==sub[row.stage+".hit"].sum()
            np.testing.assert_allclose(row.mean_rms, sub[row.stage+".rms"].mean())
            if row.stage.startswith("input."):
                fam = features.query("reference_end==@ref and year==@year and stage==@row.stage")
                assert row.dims==len(fam)*13 and fam.n_hit.max()<=row.n_hit<=fam.n_hit.sum()
    pre = rows.query("reference_end==2020 and year==2022")
    full = rows.query("reference_end==2021")
    # Adding 2021 can only widen coordinate bounds, never create new violations.
    np.testing.assert_array_equal(full.t,pre.t)
    hits = full.filter(regex=r"\.hit$").columns
    assert not (full[hits].to_numpy() & ~pre[hits].to_numpy()).any()
    old = pd.read_csv(OUT.parent/"545_embedding_support/windows.csv.gz")
    np.testing.assert_array_equal(full.t,old.t)
    np.testing.assert_array_equal(full["embedding.hit"],old.raw_outside_axes>0)
