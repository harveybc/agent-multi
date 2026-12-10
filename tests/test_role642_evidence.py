import json
import numpy as np
import pandas as pd
import pytest

from tools.role642_epoch_journal import publish, terminal
from tools.role642_parent_pit import activity_lookahead, differences, since
from tools.role642_encoding import encode, measure


def test_civil_fix_uses_both_days_offsets():
    # At London 15:00 local on the clock-change Sundays: compare against 16:00 yesterday.
    t=pd.to_datetime(["2024-03-31 13:00Z","2024-10-27 14:00Z","2024-11-04 15:00Z"])
    np.testing.assert_array_equal(since(t,"Europe/London",16),[22,24,0])


def test_dispatch_including_fallback():
    b=dict(times_ns=np.arange(7),fit_rows=[[0,1],[4,5]],prediction_rows=[[1,2,3]])
    assert activity_lookahead(b,7).tolist()==[True,True,True,True,False,False,False]
    for bad in ([-1],[7],[2,2]):
        with pytest.raises(ValueError): activity_lookahead(dict(b,prediction_rows=[bad]),7)


def test_alignment_is_not_silent():
    a=pd.DataFrame({"x":[1.,np.nan]},index=[1,2])
    assert differences(a,a)=={"x":0}
    with pytest.raises(ValueError): differences(a,a.iloc[::-1])


def test_atomic_records(tmp_path):
    p=tmp_path/"a.json"
    with pytest.raises(ValueError): publish(p,dict(v=float("nan")))
    assert list(tmp_path.iterdir())==[]
    publish(p,dict(v=1))
    with pytest.raises(FileExistsError): publish(p,dict(v=2))
    assert json.loads(p.read_text())==dict(v=1)


def test_stop_needs_current_patience_and_active_stable_curve():
    rows=[dict(epoch=e,train_pp=-3,monitor_pp=-4,train_entries_week=3,monitor_entries_week=4)
          for e in range(2001)]
    assert terminal(rows[:180],80)=="continue"
    assert terminal(rows[:181],79)=="continue"
    assert terminal(rows[:181],80)=="patience"
    rows[170]["monitor_pp"]=float("nan")
    assert terminal(rows[:181],80)=="continue"
    rows[170]["monitor_pp"]=-4
    for r in rows[161:181]: r["monitor_entries_week"]=0
    assert terminal(rows[:181],80)=="continue"
    assert terminal(rows,0)=="cap"


def test_gray_adjacency_not_linear_distance():
    code=encode(np.arange(16),4,"gray")
    np.testing.assert_array_equal(abs(np.diff(code,axis=0)).sum(1),np.ones(15))
    assert np.count_nonzero(code[0]!=code[-1])==1


def test_encoding_calibration_is_prefix_only_and_no_gap_crossing():
    t=np.r_[np.arange(90),np.arange(92,125)]
    x=np.sin(t/3)
    a=measure(x,t,np.ones(len(x),bool),65)
    x[t>=65]+=20
    b=measure(x,t,np.ones(len(x),bool),65)
    assert a["4"]["cuts_scaled"]==b["4"]["cuts_scaled"]
    assert a["4"]["arms"]["gray"]["fit"]==b["4"]["arms"]["gray"]["fit"]
    assert a["windows"]==[63,54]
    assert b["continuous"]["rank"]<b["continuous"]["columns"]
    assert max(b["continuous"]["monitor"])>.1
    x=np.random.default_rng(642).normal(size=len(t))
    x[t>=65]+=20
    full=measure(x,t,np.ones(len(x),bool),65)["continuous"]
    assert full["rank"]==full["columns"] and max(full["monitor"])<1e-11
