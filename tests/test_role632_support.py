import numpy as np
import pytest
from tools.role632_support import exposures


def test_warmup_inclusive_no_future_no_double_count():
    grid=np.arange(600)
    bad=grid==260
    slots=np.array([[259,258],[260,258],[516,514],[517,518]])
    d,a=exposures(grid,slots,bad)
    np.testing.assert_array_equal(d,[False,True,False,False])
    np.testing.assert_array_equal(a,[False,True,True,False])


def test_refuses_missing_slot_or_missing_warmup():
    grid=np.arange(0,600,2);bad=grid<0
    for slot in [511,510,602]:
        with pytest.raises(ValueError): exposures(grid,np.array([[slot]]),bad)
