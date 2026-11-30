import numpy as np
import pandas as pd
import pytest

from tools.role513_rank import cells
from tools.role517_direct import bypass,paired


def test_bypass_preserves_history_and_raw_unclipped_value():
    x=np.arange(6).reshape(3,2)
    raw=np.array([4.,-7.,2.])
    out=bypass(x,raw)
    np.testing.assert_array_equal(out[:,:-1],x)
    np.testing.assert_array_equal(out[:,-1],raw)
    with pytest.raises(ValueError):
        bypass(x,raw[::-2])


def test_paired_difference_tracks_same_cells_even_when_reordered():
    g=pd.DataFrame(dict(block=["A"]*4,cluster=[0,0,1,1],hour=[1]*4,
                        score=[0.,1.,0.,1.],net=[-2.,1.,0.,3.]))
    c=cells(g)
    np.testing.assert_allclose(list(paired(c,c,g).values()),0)
    d=cells(g.assign(score=-g.score)).iloc[::-1]
    np.testing.assert_allclose(list(paired(c,d,g).values()),-6.)
    with pytest.raises(AssertionError):
        paired(c,d.iloc[:1],g)
