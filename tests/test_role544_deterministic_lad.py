import json

import numpy as np
import pandas as pd

from tools.role544_deterministic_lad import OUT, basis, lad


def test_basis_uses_only_train():
    x = np.random.default_rng(7).normal(size=(30, 4))
    x[:, 3] = x[:, 1]
    a = basis(x, 20)
    x[20:] += 100
    b = basis(x, 20)
    assert a[0].shape == (30, 4)
    np.testing.assert_array_equal(a[0][:20], b[0][:20])
    np.testing.assert_array_equal(a[2], b[2])


def test_lad_outlier_does_not_shift_median():
    d = np.ones((5,1))
    w, u, cert = lad(d,np.array([1,2,3,4,1000.]))
    np.testing.assert_allclose(w,[3])
    assert abs(u.sum()) < 1e-8 and cert["gap"] < 1e-8


def test_rebuild_and_certify_export():
    from tools.role541_shared_encoder import data
    f, x = data()
    n = 5600
    p = pd.read_csv(OUT/"predictions.csv.gz")
    log = json.loads((OUT/"result.json").read_text())
    np.testing.assert_array_equal(f.t,p.t)
    with np.load(OUT/"weights_and_duals.npz") as a:
        d = np.column_stack((np.ones(len(f)), (x.astype(float)-a["center"]) @ a["transform"]))
        for name in ["plant","real"]:
            pred = d @ a[name+"_w"]
            for k, side in enumerate(["buy","sell"]):
                mu,sd = a[name+"_mu"][k],a[name+"_sd"][k]
                target = p[name+"_"+side].to_numpy()
                if name == "real":
                    np.testing.assert_allclose(f[side],target)
                np.testing.assert_allclose(p[name+"_"+side+"_fit"],pred[:,k]*sd+mu,atol=1e-10)
                y = (target-mu)/sd
                u = a[name+"_"+side+"_u"]
                assert abs(u).max() <= 1+1e-10
                assert abs(d[:n].T @ u).max()/n <= 1e-7
                assert abs(abs(pred[:n,k]-y[:n]).mean()-y[:n]@u/n) <= 1e-6
                np.testing.assert_allclose(abs(pred[n:,k]-y[n:]).mean(),
                    log[name+"_"+side]["monitor"],atol=1e-10)
