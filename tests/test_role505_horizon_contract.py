import numpy as np
import pytest
from tools.role461_seasonal_account import DEFAULT, H, entry


def test_missing_long_points_are_not_an_implicit_scalar_strategy():
    path=np.full(8,np.nan);path[H==6]=.002
    assert entry(path,path,.0002,None,DEFAULT) is None
    pick=entry(path,path,.0002,None,dict(DEFAULT,entry_hours=[6]))
    assert pick[0]==1 and pick[-1]==6 and 0<pick[3]<=1
    assert entry(-path,-path,.0002,None,dict(DEFAULT,entry_hours=[6]))[0]==-1
    assert entry(path,path,.0002,None,dict(DEFAULT,entry_hours=[6,24])) is None


def test_no_short_or_unknown_horizon_as_opening_input():
    path=np.ones(8)
    for invalid in ([],[1,6],[6,9]):
        with pytest.raises(ValueError):entry(path,path,.0002,None,dict(DEFAULT,entry_hours=invalid))
