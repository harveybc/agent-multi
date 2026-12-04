import numpy as np
import pandas as pd
import pytest

from tools.role555_exit_value import first, margin, targets


def test_risk_does_not_depend_on_direction_or_outcome():
    orders=pd.DataFrame(dict(year=2020,entry=[1,2],entry_price=2.,sl=[1.9,2.1],units=100.))
    rows=pd.DataFrame(dict(year=2020,entry=[1,2,1],delta=[5.,-5.,2.]))
    out=targets(rows,orders)
    np.testing.assert_allclose(out.risk_usd,[10,10,10])
    np.testing.assert_allclose(out.value_r,[.5,-.5,.2])
    with pytest.raises(AssertionError):
        targets(rows,orders.assign(sl=2.))


def test_strict_positive_first_exit_and_hold_tie_break():
    df=pd.DataFrame(dict(year=2021,entry=[1,1,1,2],delta=[50.,-2.,70.,-1.]))
    pred=np.array([0.,.2,.3,.1])
    assert first(df,pred,0).delta.tolist()==[-2.,-1.]
    assert np.isinf(margin(np.zeros(8),df,pred))
