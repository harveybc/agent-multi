import pandas as pd

from tools.role557_margin_week import compare, complement


def test_purge_until_last_held_position_settles():
    cal=pd.DataFrame(dict(opened=[0,4,6,12,15],settled=[5,7,15,13,18]))
    held=cal.iloc[[2]]
    assert complement(cal,held,5,12).index.tolist()==[0,4]


def test_timing_change_not_counted_as_new_close_and_no_turn_is_hold():
    held=pd.DataFrame(dict(year=2022,entry=[1,2,3]))
    turns=pd.DataFrame(dict(year=2022,entry=[1,1,2],bar=[5,6,7],score=[.2,.5,.3],delta=[4.,2.,-3.]))
    x=compare(held,turns,.1,.3)
    assert x.retimed.tolist()==[True,False,False]
    assert x.new_hold.tolist()==[False,True,False]
    assert x.new_close.sum()==0
    assert x.omitted_usd.tolist()==[2.,0.,0.]
