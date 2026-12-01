import numpy as np
import pytest

from tools.role518_upstream import pca,raw_views


def test_raw_order_and_last_observation():
    w=np.arange(24).reshape(2,3,4)
    last,full=raw_views(w)
    np.testing.assert_array_equal(full.reshape(w.shape),w)
    np.testing.assert_array_equal(last,full[:,-4:])
    with pytest.raises(ValueError):
        raw_views(np.array([[[np.nan]]]))


def test_pca_never_fits_future_and_handles_constant_columns():
    x=np.array([[1.,4.,9.],[2.,8.,9.],[3.,12.,9.]])
    a,b,v=pca(x,x[:1],1)
    c,d,w=pca(x,np.vstack([x[:1],[1e8,1.,9.]]),1)
    np.testing.assert_allclose(a,c)
    np.testing.assert_allclose(b,d[:1])
    np.testing.assert_allclose(a.mean(),0,atol=1e-12)
    assert v==pytest.approx(1.) and w==pytest.approx(v)
