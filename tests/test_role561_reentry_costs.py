from types import SimpleNamespace

import pytest
from tools.role561_reentry_costs import decompose


PROFILE=dict(lot_units=10,commission_per_lot_side=.5,slippage_market=.1,
             slippage_stop=.2,swap_long_per_lot=-2.,swap_short_per_lot=1.)


@pytest.mark.parametrize("side,reason,sl,tp,bid_exit,spread,slippage,swap",[
    (1,"sl_gap",98,107,97.,2.,3.,-4.),
    (-1,"tp",105,98,97.5,5.,1.,2.),
    (-1,"sl_dual",105,98,104.5,5.,3.,2.),
    (1,"early_value",90,110,97.,2.,2.,-4.),
])
def test_reference_quotes_and_friction(side,reason,sl,tp,bid_exit,spread,slippage,swap):
    r=SimpleNamespace(side=side,reason=reason,sl=sl,tp=tp,units=10.)
    d=decompose(r,100.,97.,.2,.5,2,PROFILE)
    assert d["bid_exit"]==bid_exit
    assert d["spread_usd"]==pytest.approx(spread)
    assert d["slippage_usd"]==pytest.approx(slippage)
    assert d["swap_usd"]==swap
    assert d["pnl"]==pytest.approx(side*10*(bid_exit-100)-spread-slippage-1+swap)
