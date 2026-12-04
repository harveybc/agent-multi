from types import SimpleNamespace

import numpy as np
import pytest

from tools.role551_exit_slot import passive


@pytest.mark.parametrize("side,deadline,expected", [(1,3,(1,"sl_dual",-16.)),(-1,1,(1,"calendar",-6.))])
def test_passive_fill(side,deadline,expected):
    t = np.arange(3)
    op = np.array([100.,100.,100.])
    data = [t,op,op+[0,20,0],op-[0,20,0],op,None,None,None,None,np.full(3,deadline)]
    profile = dict(limit_through=1.,slippage_stop=2.,slippage_market=1.,
                   lot_units=1.,swap_long_per_lot=-2.,swap_short_per_lot=-1.,
                   commission_per_lot_side=1.)
    row = SimpleNamespace(entry_index=0,side=side,entry_price=100.,units=1.,
                          sl=100-side*10,tp=100+side*10)
    assert passive(row,data,(profile,np.full(3,2.),t),2)==expected
