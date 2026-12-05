import numpy as np
import pandas as pd

from tools.role565_train_margin_transfer import design, interval, split


def test_projection_fit_ignores_future_and_preserves_planted_signal():
    x=np.random.default_rng(565).normal(size=(60,5,3))
    tr=np.arange(40)
    d=design(x,tr,1,4)
    altered=x.copy()
    altered[45:]+=100
    np.testing.assert_allclose(d[:45],design(altered,tr,1,4)[:45])
    w=np.linalg.lstsq(d[tr],10*d[tr,-1],rcond=None)[0]
    np.testing.assert_allclose(d[40:]@w,10*d[40:,-1],atol=1e-10)


def test_boundary_excludes_unresolved_previous_year():
    cut=int(pd.Timestamp("2020",tz="UTC").timestamp())
    f=pd.DataFrame(dict(t=[cut-100,cut-50,cut+10],exit=[cut-1,cut,cut+100],year=[2019,2019,2020]))
    fit,ev=split(f,2020)
    assert fit.tolist()==[0] and ev.tolist()==[2]


def test_week_interval_constant():
    f=pd.DataFrame(dict(year=[2019,2019,2020],week=["a","b","c"],delta=[.5]*3))
    np.testing.assert_array_equal(interval(f),[.5,.5])
