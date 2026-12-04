import numpy as np
import pandas as pd
import pytest

from tools.role556_margin_transfer import breakdown, scored, BASE


@pytest.mark.parametrize("cal,test,expected",[
    ([("hold",0),("low",4)],[("hold",0),("low",4),("low",4)],(2/3,0,0)),
    ([("hold",0),("low",4)],[("hold",0),("low",-2)],(0,-3,0)),
    ([("hold",0)],[("high",5)],(0,0,5)),
])
def test_transfer_identity(cal,test,expected):
    frames=[pd.DataFrame(x,columns=["band","delta"]) for x in (cal,test)]
    ans=breakdown(*frames,"delta")
    np.testing.assert_allclose(ans[["mix","within","unsupported"]].sum(),expected)


def test_score_uses_only_frozen_features_not_outcome():
    frame=pd.DataFrame([[1.,2.,3.,4.]],columns=BASE)
    model=dict(arm="state",features=BASE,mean=[1.]*4,scale=[2.]*4,coeff=[1.]*4,intercept=.5)
    for delta in (-100.,200.):
        assert scored(frame.assign(delta=delta),model).score.iloc[0]==3.5
