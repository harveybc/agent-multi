import numpy as np
import pandas as pd
from tools.role559_weekly_closer_refit import weekly_fit


def test_weekly_refit_parity_cutoff_and_future_invariance():
    fit=pd.DataFrame(dict(opened=[0,1],settled=[1,2],x=[-1.,1.],value_r=[-1.,1.]))
    test=pd.DataFrame(dict(opened=[3,4,7],settled=[5,6,8],x=[1.,2.,3.],value_r=[2.,3.,4.]))
    m=dict(features=["x"],mean=[0.],scale=[1.],coeff=[2/3],intercept=0.)
    initial,empty=weekly_fit(fit,test,5,m)
    assert empty.empty
    reg,new=weekly_fit(fit,test,6,m)
    assert new.index.tolist()==[0] and not np.allclose(reg.coef_,initial.coef_)
    test.loc[test.settled>=6,["x","value_r"]]=10000.
    repeated,_=weekly_fit(fit,test,6,m)
    np.testing.assert_array_equal(repeated.coef_,reg.coef_)
    assert repeated.intercept_==reg.intercept_
