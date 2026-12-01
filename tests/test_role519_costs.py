import numpy as np
import pandas as pd

from tools.role519_costs import METRICS,decompose,extrema


def test_bid_ask_and_settlement_on_both_sides_of_zero():
    d=decompose(np.array([100.,100.]),np.array([100.02,100.02]),
                np.array([99.,101.]),np.array([99.02,101.02]))
    np.testing.assert_allclose(d.before_fee,[1e4*.98/99.02,-1e4*1.02/101.])
    assert (d.spread>0).all() and (d.conversion>0).all()
    np.testing.assert_allclose(d.gross-d.spread-d.conversion-4,d.net)
    np.testing.assert_array_equal(d.gross_win,[True,False])


def test_tied_scores_weight_extrema_equally_within_cells():
    d=pd.DataFrame(dict(block=["A"]*5,cluster=[0]*5,hour=[2,2,2,3,3],score=[0,1,1,1,1]))
    for k in METRICS:d[k]=[7.,1.,3.,10.,100.]
    c=extrema(d).set_index("rank")
    assert list(c.hour)==[2,2] and c.loc["high","net"]==2 and c.loc["low","net"]==7
