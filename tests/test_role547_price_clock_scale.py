import json

import numpy as np
import pandas as pd

from tools.role547_price_clock_scale import OUT, independent_z


def test_expanding_uses_only_prior_finite_observations():
    x = pd.DataFrame({"a":[2.,np.nan,4.,8.,10000.]})
    z = independent_z(x,2)
    assert np.isnan(z[:3]).all() and z[3,0]==5
    np.testing.assert_array_equal(z[:4],independent_z(x.iloc[:4],2))


def test_receipts_and_pre_scaler_discrepancies():
    a,b = [pd.read_csv(p/"feature_replay.csv").dropna(subset=["z_out"]).set_index("feature")
           for p in (OUT,OUT/"pandas3")]
    assert len(a)==66
    np.testing.assert_array_equal(a.index,b.index)
    np.testing.assert_array_equal(a.z_out,b.replay_z_out)
    np.testing.assert_array_equal(a.before_z_sha256!=b.before_z_sha256,b.replay_mismatch>0)
    for path,f,exact in [(OUT,a,True),(OUT/"pandas3",b,False)]:
        r = json.loads((path/"result.json").read_text())
        assert r["values"]==7004*13*66 and r["prefix_values"]==1420*13*66
        assert r["max_independent_diff"]<=1e-5
        assert f.replay_mismatch.sum()==r["exact_mismatches"]
        assert (r["exact_mismatches"]==0)==exact
        c = pd.read_csv(path/"clock.csv")
        np.testing.assert_array_equal(c.common,[1420,1404])
        assert (c.r>.97).all() and ((c.r-c[["early","late"]].max(axis=1))>.2).all()
