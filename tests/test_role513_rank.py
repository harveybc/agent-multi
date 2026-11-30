import numpy as np
import pandas as pd
import pytest

from tools.role513_rank import cells,slot_free,summarize


def test_ties_equal_cell_weight_and_no_cross_hours():
    d=pd.DataFrame(dict(block=["A"]*8,cluster=[0]*6+[1]*2,
        hour=[1,1,1,2,2,3,1,1],score=[1,2,2,5,6,7,0,0],net=[1,3,5,2,2,100,10,11]))
    c=cells(d)
    assert list(c.n)==[3,2] and list(c.pairs)==[2,1]
    assert list(c.high)==[4,2] and list(c.low)==[1,2]
    s=summarize(c,d)
    assert s["delta"]==1.5 and s["clusters"]==2
    assert s["concordance"]==pytest.approx(2.5/3)


def test_slot_free_matches_replay_at_entry_and_exit():
    b=pd.DataFrame(dict(t=[10,30],exit=pd.to_datetime([20,40],unit="s",utc=True)))
    np.testing.assert_array_equal(slot_free(np.array([9,10,11,20,21,30,40,41]),b),
                                  [True,True,False,False,True,True,False,True])
