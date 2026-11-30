import numpy as np
import pytest

from tools.role511_paired import fit
from tools.role516_positive import passed,plant,standardize


def test_scaling_uses_fit_only_and_clips_forward_outliers():
    tr=np.array([-1.,0.,1.])
    a,b,mu,sd=standardize(tr,np.array([1.,1000.]))
    np.testing.assert_allclose(a,(tr-mu)/sd)
    assert b[0]==a[-1] and b[1]==3 and mu==0
    with pytest.raises(ValueError):
        standardize(np.ones(5),tr)


def test_intervention_is_antisymmetric_and_linear_signal_is_recovered():
    rng=np.random.default_rng(516)
    x=rng.normal(size=(250,4)); xf=rng.normal(size=(75,4))
    y=rng.normal(size=(250,2)); pristine=y.copy()
    s,sf,_,_=standardize(x[:,1],xf[:,1])
    aug=plant(y,s,20)
    np.testing.assert_allclose(aug.sum(axis=1),y.sum(axis=1))
    np.testing.assert_array_equal(y,pristine)
    np.testing.assert_array_equal(plant(y,s,0),y)
    ref,_=fit(x,y,xf);pred,_=fit(x,aug,xf)
    assert np.corrcoef(pred[:,1]-ref[:,1],sf)[0,1]>.99


def test_gate_is_conjunctive():
    assert passed(6,.1,.8)
    assert not any([passed(5,1,.99),passed(7,0,.99),passed(7,1,.79)])
