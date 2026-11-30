import numpy as np
import pytest

from tools.role506_price_edge import cash
from tools.role511_paired import fit, signal, targets


@pytest.mark.parametrize("asset", ["NZDUSD", "USDJPY"])
def test_only_the_directional_component_is_replaced(asset):
    b0,a0,b1,a1 = [np.array(v) for v in ([1.,2.],[1.01,2.01],[.95,2.1],[.96,2.11])]
    gross,buy,sell,fee=cash(asset,b0,a0,b1,a1)
    equivalent=gross*(a0+b0)/2e4
    season,econ=targets(asset,equivalent,b0,a0,b1,a1)
    np.testing.assert_allclose(season,econ)
    np.testing.assert_allclose(econ,np.column_stack([buy-fee,sell-fee]))
    zero,_=targets(asset,0*equivalent,b0,a0,b1,a1)
    np.testing.assert_allclose(zero.sum(axis=1),econ.sum(axis=1))
    assert np.all(signal(zero)==0)


def test_arbitration_and_independent_monitor_predictions():
    np.testing.assert_array_equal(signal([[2,1],[-1,3],[1,1],[-1,0],[-3,-2]]),[2,-3,0,0,0])
    with pytest.raises(ValueError):
        signal([[0,np.nan]])
    x=np.column_stack([np.arange(10),np.ones(10)])
    y=np.column_stack([x[:,0],-x[:,0]])
    first,_=fit(x,y,x[:1])
    more,_=fit(x,y,np.vstack((x[:1],[1e9,1])))
    np.testing.assert_allclose(first,more[:1])
