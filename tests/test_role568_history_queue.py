import numpy as np
import pytest

from tools.role568_worker import order_for


@pytest.mark.parametrize("seed",[7,31])
def test_update_matched_control_never_introduces_prefix(seed):
    original,extended,updates=[order_for(a,seed,3) for a in ("original","extended","updates")]
    np.testing.assert_array_equal(np.sort(original),np.arange(2101,7701))
    np.testing.assert_array_equal(np.sort(extended),np.arange(7701))
    np.testing.assert_array_equal(updates[:5600],original)
    assert updates.min()>=2101 and len(np.unique(updates[5600:]))==2101
    assert len(updates)==len(extended)
