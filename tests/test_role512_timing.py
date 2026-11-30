import numpy as np
import pandas as pd

from tools.role512_timing import WEEK,describe,opportunity,schedules


def test_exact_weekly_count_slot_duration_and_costs():
    weeks=[0,WEEK]
    sells=[100,WEEK+200]
    q={100:(10,1.),200:(10,2.),WEEK+100:(10,3.),WEEK+200:(10,4.)}
    observed,p,n,m=schedules(weeks,sells,[],q,True)
    assert (observed,n,m)==(5.,2,2)
    np.testing.assert_array_equal(p,[5.,5.])
    for buys,quotes in [([(190,200)],q),([],{**q,200:(11,2.)}),([],{k:v for k,v in q.items() if k!=200})]:
        _,p,_,m=schedules(weeks,sells,buys,quotes,True)
        assert len(p)==1 and m==0


def test_timing_effect_and_zero_week():
    weeks=[0,WEEK]
    q={100:(10,3.),WEEK+100:(10,-1.)}
    strict=schedules(weeks,[100],[],q,True)
    loose=schedules(weeks,[100],[],q,False)
    assert strict[3]==0 and loose[3]==1
    assert describe([loose])["clock"]==1.
    assert describe([loose])["edge"]==2.
    assert describe([schedules(weeks,[],[],q,True)])["sells"]==0


def test_missing_exit_settles_at_next_minute_not_at_origin():
    t=pd.Timestamp("2023-08-02 09:00",tz="UTC")
    quote_t=t+pd.to_timedelta([1,361],unit="min")
    q=pd.DataFrame({"BidOpen":[130.,129.],"AskOpen":[130.01,129.01]},index=quote_t)
    calendar=[("2023-07-28T22:00Z","2023-07-30T22:00Z"),("2023-08-04T22:00Z","2023-08-06T22:00Z")]
    origin=t.value//10**9
    candidate=opportunity(pd.DataFrame({"t":[origin]}),q,calendar)
    assert candidate[origin][0]==361*60 and candidate[origin][1]>0
