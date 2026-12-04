import numpy as np
import pandas as pd

from tools.role558_weekly_forward import WEEK, history, weekly_margin


def test_history_by_whole_settled_week_and_excludes_cutoff():
    book=pd.DataFrame(dict(entry=range(6),monday=np.array([1,2,13,13,14,15])*WEEK,
                           settled=np.array([2,3,14,15,14.5,16])*WEEK))
    # At week 15 include 2..14, but exclude both positions of week 13.
    assert history(book,15*WEEK).entry.tolist()==[1,4]


def test_margin_invariant_to_future_outcomes_and_cold_start():
    book=pd.DataFrame(dict(entry=[1,2,3],monday=np.array([0,1,2])*WEEK,
                           settled=np.array([.5,1.5,2.5])*WEEK))
    turns=book.assign(year=2020,score=[.2,.4,.3],delta=[5.,-20.,-40.])
    train=np.array([0.,.1,.2,.3,.4])
    before=weekly_margin(train,turns,book,WEEK)[0]
    turns.loc[turns.monday>=WEEK,"delta"]=10000.
    assert np.isfinite(before) and before==weekly_margin(train,turns,book,WEEK)[0]
    assert np.isinf(weekly_margin(train,turns,book,0)[0])
