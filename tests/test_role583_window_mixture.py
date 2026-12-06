import numpy as np
import pytest

from tools.role583_window_mixture import assign, quotas, equal_w1
from tools.role585_mixture_excursions import excursions


def test_quotas_and_class_routes():
    counts=np.array([684,171,278,758])
    need=quotas(counts,1010)
    assert need.sum()==1010
    assert np.max(abs(need-counts/counts.sum()*1010))<1
    actual=np.repeat([0,1],[700,310])
    classes=assign(actual,need,42)
    assert np.array_equal(need,np.bincount(classes,minlength=4))
    assert (classes[classes<2]==actual[classes<2]).all()
    np.testing.assert_array_equal(classes,assign(actual,need,42))


def test_no_fallback_for_missing_synthetic_support():
    with pytest.raises(ValueError):
        assign(np.zeros(5,int),np.array([1,1,1,2]),1)


def test_weighted_comparison_uses_common_observations():
    from scipy.stats import wasserstein_distance
    a=np.array([2.,0.,4.,13.])
    b=np.array([4.,1.,3.,11.])
    assert equal_w1(a,b)==pytest.approx(wasserstein_distance(a,b))


def test_excursions_use_both_sides_and_no_future_exit_extrema():
    bars=np.tile([100.,101.,99.,100.,101.,102.,100.,101.],(7,1))
    bars[6]=[103,200,10,104,104,210,11,105]
    obs=excursions(bars,np.array([0]))[0]
    np.testing.assert_allclose(obs[1:],1e4*np.array([2/101,2/101,0,4/100]))
