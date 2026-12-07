import pandas as pd
import pytest

from tools.role601_report import COST, stats


def test_rejections_not_breakeven_trades_and_effects_not_summed():
    d=pd.DataFrame(dict(week=['w1','w2','w3'],filled=[1,1,0],direct=[20.,-4.,0.],
                        net=[-10.,.005,0.],downstream=[-30.,4.005,0.],gross=[-10.,.005,0.]))
    d[COST]=0.
    s=stats(d)
    assert (s['attempts'],s['fills'],s['weeks'])==(3,2,2)
    assert (s['sign_opposite'],s['wins'],s['neutral'],s['losses'])==(1,0,1,1)
    assert s['net']==pytest.approx(-9.995/2)
    assert stats(d.iloc[2:])==dict(attempts=1,fills=0,weeks=0)
