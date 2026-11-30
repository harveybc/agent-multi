import numpy as np

from tools.role507_spectral import endpoint, last_stop


def test_refresh_is_available_at_close():
    assert [last_stop(n) for n in [255,256,257,351,352,353]] == [None,256,256,256,352,352]


def test_endpoint_does_not_read_the_following_bar():
    def spectrum(x):
        return np.fft.rfftfreq(len(x)), abs(np.fft.rfft(x))**2
    rng=np.random.default_rng(507)
    x=rng.normal(size=500)
    before=endpoint(x,352,spectrum)
    x[352:]=1e6
    assert endpoint(x,352,spectrum)==before
    x[351]=1e6
    assert endpoint(x,352,spectrum)!=before
