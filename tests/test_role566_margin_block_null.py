import numpy as np
import pandas as pd

from tools.role566_margin_block_null import mapping, summarize, weeks


def test_block_rotation_and_clock_singletons():
    origin = pd.Timestamp("2018-01-01",tz="UTC").timestamp()
    offsets = [0,1,7*24,7*24+1,14*24,21*24,21*24+1]
    blocks=weeks(np.array(offsets)*3600+origin)
    np.testing.assert_array_equal(mapping(blocks,"rotate",1,4,2018),[2,3,4,5,6,0,1])
    rows=mapping(blocks,"clock",1,4,2018)
    np.testing.assert_array_equal(np.sort(rows),np.arange(7))
    np.testing.assert_array_equal(np.array(offsets)[rows]%168,np.array(offsets)%168)
    assert rows[4]==4 and np.count_nonzero(rows!=np.arange(7))==6
    paired=np.column_stack((np.arange(7),-np.arange(7)))
    assert (paired[rows].sum(axis=1)==0).all()
    for idx,_ in blocks:
        assert (np.diff(rows[idx])==1).all()


def test_rank_counts_equal_gains_against_real():
    result=summarize(np.array([1.,2.,3.]),2.)
    assert result["exceed"]==2 and result["tail"]==.75
