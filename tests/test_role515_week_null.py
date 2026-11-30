import numpy as np
import pandas as pd

from tools.role512_timing import MONDAY,WEEK
from tools.role513_rank import cells
from tools.role515_week_null import cell_index,spread,week_pairs,null_summary


def test_pairing_maximizes_common_clock_without_reading_returns():
    df=pd.DataFrame([(MONDAY+w*WEEK+3600*h,"A",0,h) for w,hours in enumerate(
        [[30,31],[32,33],[30,31],[32,33]]) for h in hours],columns=["t","block","cluster","hour"])
    expected=[(0,2,[0,1],[4,5]),(1,3,[2,3],[6,7])]
    assert week_pairs(df)==expected
    assert week_pairs(df.assign(net=np.arange(len(df))[::-1]))==expected


def test_batched_statistic_handles_ties_matches_reference():
    d=pd.DataFrame(dict(block=["A"]*8,cluster=[0]*8,hour=[1,1,1,2,2,3,4,4],
                        score=[1,2,2,5,6,7,0,0],net=[1,3,5,2,2,100,10,11]))
    i=cell_index(d)
    scores=np.stack([d.score,-d.score],axis=1)
    for j,res in enumerate(spread(i,scores,d.net.to_numpy()[:,None])):
        c=cells(d.assign(score=scores[:,j]))
        np.testing.assert_allclose(res,(c.high-c.low).mean())
    assert null_summary(10,np.array([1.,2.]))["p_ge"]==1/3
