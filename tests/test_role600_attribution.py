import pytest

from tools.role600_attribution import COST, difference


def trade(net,cost=0):
    return dict(net_usd=net,gross_usd=net+cost,**{k:cost if k=='spread_usd' else 0 for k in COST})


def test_open_position_not_confused_with_reentry_or_sizing():
    old=(7,-1)
    a={old:trade(4,1),(12,1):trade(3),(20,-1):trade(7)}
    b={old:trade(-5,2),(13,-1):trade(8),(20,-1):trade(8)}
    d=difference(a,b,10,old)
    assert [d[k] for k in ('direct','later_fixed_only','later_native_only','other_matched','net')]==[9,3,-8,-1,3]
    assert d['spread_usd']==-1


def test_flat_decision_fill_next_bar_and_identical_control():
    q={(11,1):trade(-9,2)}
    d=difference({},q,10,None)
    assert d['net']==9 and d['direct_native']==-9 and d['direct_count_fixed']==0
    assert difference(q,q,10,None)['net']==0
    with pytest.raises(AssertionError):
        difference(q,{},15,None)
