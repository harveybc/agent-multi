import numpy as np
from tools.role641_components import pivot_metrics, transform


def test_gap_resets_and_prefix_is_immutable():
    h=np.arange(1700)
    x=np.sin(h/19)+np.cos(h/4)
    x[600]=np.nan
    z=transform(x,h,(2,1,24,.5))
    assert np.isnan(z[600:1081]).all() and np.isfinite(z[1081:]).all()
    np.testing.assert_allclose(z[:1183],transform(x[:1183],h[:1183],(2,1,24,.5)),atol=1e-12)


def test_exact_periodic_plus_linear():
    h=np.arange(1400)
    season=np.sin(2*np.pi*h/24)
    x=.003*h+season
    z=transform(x,h,(1,0,24,.5))[480:]
    np.testing.assert_allclose(z[:,1],season[480:],atol=1e-10)
    np.testing.assert_allclose(z[:,0],.003*h[480:],atol=1e-10)
    np.testing.assert_allclose(z[:,4],x[480:],atol=1e-10)


def test_lag_sign_and_missing_extrema():
    h=np.arange(400)
    x=np.cos(2*np.pi*h/32)
    q=pivot_metrics(x,np.roll(x,2),h,.4)
    assert q["lag_p90"]==2 and q["lag_signed_mean"]==2
    q=pivot_metrics(x,np.zeros(len(h)),h,.4)
    assert q["matched"]==0 and q["lag_p90"] is None
