import numpy as np
import pytest

from tools.role586_continuous import ownership, render
from tools.role589_tape_provenance import provenance


def test_first_claim_includes_synthetic_and_cannot_be_overwritten():
    got=ownership(14,[0,3,7],[False,True,False])
    np.testing.assert_array_equal(got,[0]*7+[1]*3+[2]*4)
    alt=ownership(14,[0,3,7],[False,True,False],real_first=True)
    np.testing.assert_array_equal(alt,[0]*3+[1]*7+[2]*4)
    with pytest.raises(ValueError):
        ownership(8,[3],[True])


def test_rebase_preserves_ohlc_spread_and_original_opening_jump():
    base=np.tile([10,12,9,11,11,13,10,12.],(10,1))
    donor=base*3
    owner=ownership(10,[2],[True])
    bars,si=render(base,donor,owner,np.array([2]),np.array([1]),11.)
    np.testing.assert_allclose(bars,base)
    np.testing.assert_array_equal(si,[-1,-1,1,2,3,4,5,6,7,-1])
    # Alter the selected source's predecessor, not its opening candle.
    donor[0,3]*=2
    changed,_=render(base,donor,owner,np.array([2]),np.array([1]),11.)
    np.testing.assert_allclose(changed[2:9],base[2:9]*.5)
    np.testing.assert_allclose(changed[9],base[9]*.5)


def test_discontinuous_real_source_is_not_a_pure_historical_window():
    si=np.arange(20)
    si[6]=10
    c=provenance(si,np.array([0,7]),np.zeros(20,int),np.zeros(20,int))
    assert c["inside"]==1 and c["composite"]==1 and sum(c.values())==2
