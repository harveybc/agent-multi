import numpy as np
import pytest
import pandas as pd

from tools.role509_refit import cuts
from tools.role509_slot import replay


def stamp(*args):
    return np.array(args,dtype="datetime64[ns]").astype("int64")


def test_development_only_and_target_embargo():
    for t in [stamp("2024-01-01"),stamp("2023-06-30T20"),stamp("2022-06-30T18")]:
        with pytest.raises(ValueError):cuts(t,np.ones(t.size,bool))
    t=stamp("2022-05-01","2022-08-01","2023-02-01","2023-06-30T20","2023-08-01")
    s=cuts(t,np.array([True,True,True,False,True]))
    assert [s[k].tolist() for k in ["fit","es","score","refit","monitor"]]==[[0],[1],[2],[0,1,2],[4]]


def test_single_slot_delayed_exit_does_not_cancel_entry():
    q=pd.DataFrame(dict(BidOpen=1.,AskOpen=1.0001),index=pd.date_range(
        "2023-09-05T09:00Z",periods=730,freq="min")).drop(pd.Timestamp("2023-09-05T15:00Z"))
    t=pd.date_range("2023-09-05T09:00Z",periods=7,freq="h")
    f=pd.DataFrame(dict(t=t.as_unit("s").asi8,pred=1.))
    s,d=replay("EURUSD",f,q,[("2023-09-01T21:00Z","2023-09-03T21:00Z"),
                              ("2023-09-08T21:00Z","2023-09-10T21:00Z")],"all")
    assert s["trades"]==1 and s["busy"]==5 and s["delayed_exits"]==1
    assert d.net.iloc[0]<-4
