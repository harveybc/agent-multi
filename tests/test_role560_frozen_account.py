import numpy as np
import pandas as pd
import pytest

from tools import role461_seasonal_account as eng
from tools.role560_frozen_account import BASE, closer


@pytest.mark.parametrize("side",[-1,1])
def test_rule_uses_side_adjusted_distances_and_strict_margin(side):
    m=dict(features=BASE,mean=[0.]*4,scale=[1.]*4,coeff=[1.,2.,0.,0.],intercept=0.)
    args=(side,100.,100.-side,100.+2*side,1.,8.)
    assert not closer(m,5.)(*args)
    assert closer(m,4.99)(*args)


@pytest.mark.parametrize("gap,expected",[(False,"early_value"),(True,"sl_gap")])
def test_no_entry_bar_exit_no_stale_signal_and_gap_priority(monkeypatch,gap,expected):
    t=pd.Timestamp("2022",tz="UTC").value+np.arange(6)*eng.NS
    o=np.ones(6)*100
    if gap:o[3]=95
    sig=np.zeros((6,8));sig[1]=np.nan
    gate=np.zeros(6,bool);gate[1]=True
    data=[t,o,o,o,o,np.ones(6),sig,sig,gate,np.full(6,t[-1])]
    monkeypatch.setattr(eng,"entry",lambda *args:(1,3.,3.,.5,6))
    seen=[]
    def act(*args):
        seen.append(args)
        return True
    _,rows=eng.simulate(data,(None,None),{},2022,"bridge",False,position_exit=act)
    assert len(rows)==1 and rows[0]["exit_index"]==3 and rows[0]["reason"]==expected
    assert len(seen)==(0 if gap else 1)
