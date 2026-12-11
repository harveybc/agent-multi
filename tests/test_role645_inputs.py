import numpy as np
import pytest

from tools.role645_inputs import encode, fit_book
from tools.role644_analysis import code


@pytest.mark.parametrize("bits",[4,8])
def test_training_only_scalar_reconstruction(bits):
    rng=np.random.default_rng(7)
    train=rng.normal(size=1000).astype("float32")
    future=rng.normal(size=1000).astype("float32")
    book=fit_book(train,2**bits)
    expected=code(train,future,bits).astype("float32")
    np.testing.assert_array_equal(encode(future,book),expected)
    extended=encode(np.r_[future,-1e9,1e9].astype("float32"),book)
    np.testing.assert_array_equal(expected,extended[:-2])
    assert len(np.unique(extended))<=2**bits and extended.min()>=train.min() and extended.max()<=train.max()


def test_constant_sparse_and_repeated_quantiles():
    for f in (np.ones(20),np.tile([0.,1.,4.],20),np.r_[np.ones(1000),np.arange(30)]):
        result=encode(f,fit_book(f,16))
        assert np.isfinite(result).all() and len(np.unique(result))<=16
        if len(np.unique(f))<=16:np.testing.assert_array_equal(f,result)
    with pytest.raises(ValueError):fit_book(np.array([np.nan]),16)
