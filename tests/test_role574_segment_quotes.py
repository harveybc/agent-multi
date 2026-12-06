import numpy as np
import pandas as pd

from tools.role574_segment_quotes import FIELDS, decode, energy, groups, pivots, valid


def test_confirmed_only():
    assert list(pivots([0.,2.,1.,4.,2.],1.5))==[0,3]


def test_no_leg_crosses_market_gap():
    t=pd.date_range("2020",periods=30,freq="2h",tz="UTC")
    p=np.exp(np.arange(len(t))%2)
    q=pd.DataFrame(np.tile(p[:,None],(1,8)),index=t,columns=FIELDS)
    assert groups(q,.1)==[]


def test_decode_anchors_without_collapsing_spread():
    q=np.array([[1,1.02,1,1.01,1.001,1.021,1.001,1.011],
                [1.01,1.03,1.004,1.02,1.011,1.031,1.005,1.021]])
    target=np.repeat(np.log(q),2,axis=0)*2
    out=decode(target,[np.log(q)],np.random.default_rng(1))
    assert len(out)==4
    np.testing.assert_allclose(out[-1,3],target[-1,3])
    assert valid(pd.DataFrame(np.exp(out),columns=FIELDS)).all()
    assert energy(np.zeros((3,2)),np.zeros(2))==0
