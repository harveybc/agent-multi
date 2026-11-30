import numpy as np
import pandas as pd

from tools.role508_clock import align, session, clock_check


def test_dst_and_boundaries():
    t=pd.to_datetime(["2016-01-05 02:00","2016-01-05 03:00","2023-08-01 04:00","2023-08-04 05:00"],utc=True)
    close=align(t)+pd.Timedelta(hours=1)
    assert close.hour.tolist()==[8,9,9,10]
    assert session(close).tolist()==[False,True,True,False]


def test_wrong_clock_fails_even_with_good_coverage():
    t=pd.date_range("2019-07-01",periods=24*16,freq="h",tz="UTC")
    x=pd.Series(np.random.default_rng(508).normal(size=len(t)).cumsum(),index=t)
    assert clock_check(x,x.set_axis(align(t)))[0]["passed"]
    assert not clock_check(x,x)[0]["passed"]


def test_distinct_dst_weeks_across_eras():
    t=pd.to_datetime(["2016-03-16 12:00","2019-03-20 12:00"],utc=True)
    assert align(t).hour.tolist()==[16,17]
