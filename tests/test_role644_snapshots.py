import numpy as np
import pytest
from tools.role644_analysis import beta_fit,code,distance,project
from tools.role644_topology import retained
from tools.role404_account import lookup


def test_position_readout_matches_native_corners():
    gen=np.random.default_rng(644)
    bank=gen.normal(size=(12,4,8));g=gen.uniform(.1,3,(12,3));h=np.arange(12)%4
    vals=project(bank,np.arange(12),h,g)
    np.testing.assert_allclose(vals,[lookup(bank[i,h[i]],v) for i,v in enumerate(g/(g+[1,1,24]))])


def test_quantization_uses_fit_not_future():
    train=np.linspace(-1,1,1200)
    x=code(train,np.r_[train,-20.,40.],4)
    assert len(np.unique(x))==16 and min(x)>-1 and max(x)<1
    np.testing.assert_array_equal(x[:-2],code(train,train,4))


def test_uninformative_overconfidence_shrinks():
    assert beta_fit(np.array([8,8,-8,-8]),np.array([1,0,0,1]))<1
    assert distance(np.zeros(5),np.ones(5))["relative"] is None


def test_fusion_decoding_detects_lost_train_axis():
    gen=np.random.default_rng(643)
    x=gen.normal(size=(250,2))*[10,1];y=gen.normal(size=(260,2))*[10,1]
    z=retained(x,y,np.array([[0.,1.]]))
    assert max(z["learned"])<.1 and min(z["pca"])>.9
