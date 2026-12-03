import json

import numpy as np
import pandas as pd

from tools.role538_direction_bridge import OUT, SRC, control, settle


def test_roundtrip_flat_market_and_zero_direction():
    q = pd.DataFrame({"b0":[100.]*3,"b1":[100.]*3,"a0":[100.02]*3,"a1":[100.02]*3})
    a = settle(q,pd.Series([1,-1,0]))
    np.testing.assert_allclose(a.gross,0)
    np.testing.assert_allclose(a.net,[-2.8,-2.8,0],atol=1e-10)
    np.testing.assert_allclose(a.net,a.gross-a.spread-a.conversion-a.fee)


def test_same_book_and_oracle_no_abstention_trades():
    d = pd.read_csv(OUT/"attribution.csv").set_index("t")
    src = pd.read_csv(SRC/"slots.csv").set_index("t")
    pd.testing.assert_index_equal(d.index,src.index)
    np.testing.assert_array_equal(d.side,src.side)
    a = d[d.side!=0]
    np.testing.assert_allclose(a.net,src.loc[a.index,"net"],atol=1e-10)
    assert d.loc[d.side==0,"oracle_net"].isna().all()
    assert a.seasonal.notna().all()
    expected = np.where(a.seasonal>0,a.buy,a.sell)
    np.testing.assert_allclose(a.oracle_net,expected,atol=1e-10)
    seasonal_right = a.side==np.sign(a.seasonal)
    bridge_right = np.sign(a.seasonal)==np.sign((a.b1+a.a1)-(a.b0+a.a0))
    assert [(seasonal_right&bridge_right).sum(),(~seasonal_right&~bridge_right).sum()]==[19,6]
    assert ((a.gross>0)&(a.net<=0)).sum()==2
    np.testing.assert_allclose(a.gross-a.spread-a.conversion-a.fee,a.net,atol=1e-10)
    n = control(a)
    ref = json.loads((OUT/"control.json").read_text())
    for key,val in [("net",a.net.sum()),("hits",(a.gross>0).sum())]:
        assert (n[key]>=val-1e-10).sum()==ref[key]["ge"]
