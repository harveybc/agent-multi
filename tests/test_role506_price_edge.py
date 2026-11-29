import numpy as np
import pandas as pd
import pytest

from tools.role506_price_edge import cash, outcomes, score


@pytest.mark.parametrize("asset,bid,ask", [("EURUSD", 1., 1.0001), ("USDJPY", 150., 150.01)])
def test_flat_mid_loses_spread_and_commission(asset, bid, ask):
    gross, buy, sell, fee = cash(asset, bid, ask, bid, ask)
    assert gross == 0
    assert buy == pytest.approx(sell)
    assert buy == pytest.approx(-1e4*(ask-bid)/(bid if asset.startswith("USD") else (ask+bid)/2))
    assert fee == pytest.approx(4)


def test_session_rollover_and_later_forecasts():
    t=pd.date_range("2023-09-04",periods=150,freq="h",tz="UTC").as_unit("ns")
    q=pd.DataFrame({"BidOpen":1., "AskOpen":1.0001},index=t.union(t+pd.Timedelta(minutes=1)))
    g=pd.DataFrame({"t":t.asi8//10**9,"pred":np.arange(len(t))+1.})
    closures=[("2023-09-01T21:00Z","2023-09-03T21:00Z"),("2023-09-08T21:00Z","2023-09-10T21:00Z")]
    _,x=outcomes("EURUSD",g,q,closures)
    seen=pd.to_datetime(x.t,unit="s",utc=True)
    assert pd.Timestamp("2023-09-05T14:00Z") in set(seen)
    assert pd.Timestamp("2023-09-05T15:00Z") not in set(seen)
    _,z=outcomes("EURUSD",g.assign(pred=g.pred.where(g.index<65,0)),q,closures)
    pd.testing.assert_series_equal(x.strong[x.index<65],z.strong[z.index<65])
    assert score(x,"all")["vs_clock"] == pytest.approx(0)
