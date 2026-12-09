import numpy as np
import pandas as pd
from tools.role629_risk import admissible, eligible_offsets


def sample(start):
    idx=pd.date_range(start,periods=120,freq="h",tz="UTC")
    h=pd.DataFrame(np.tile([1.,2.,.5,1.5],(120,1)),index=idx,
                   columns=["Open","High","Low","Close"])
    m=h.reindex(idx.union(idx+pd.Timedelta(minutes=30))).ffill()
    return h,m


def test_dst_and_complete_pairs():
    h,m=sample("2012-03-11 21:00")
    bars,_,_=admissible(h,m)
    assert bars.index.equals(h.index)
    assert np.flatnonzero(eligible_offsets(120)).tolist()==list(range(12,108))
    for bad in (m.iloc[1:],m.assign(High=3)):
        assert admissible(h,bad)[0].empty


def test_holiday_and_future_data_cannot_supply_support():
    h,m=sample("2012-12-23 22:00")
    assert admissible(h,m)[0].empty
    h,m=sample("2015-07-05 21:00")
    a,b=sample("2016-07-03 21:00")
    assert admissible(pd.concat([h,a]),pd.concat([m,b]))[0].equals(h)


def test_replay_rejects_old_fit_even_with_matching_profile_receipt(tmp_path):
    from tools.role629_replay import verify_risk
    from tools.role629_risk import ROOT, sha, write
    import json
    import pytest
    pins=json.loads((ROOT/"docs/work_plan/619_pit_inputs/RESULT.json").read_text())["source_hashes"]
    write(tmp_path/"DATA_CHECK.json",dict(
        input_source_sha256={k:pins[k] for k in ("h1","m30","recipe")},
        budget=dict(population=20,generations=300,seeds=[7,19,43],horizons=[3,6,12,24],pivots=3),
        hours_by_year=dict.fromkeys(("2012","2013","2014","2015"),120)))
    write(tmp_path/"PROFILES.json",dict(source_identity=sha(tmp_path/"DATA_CHECK.json"),train=["2020-01-01","2024-01-01"]))
    with pytest.raises(ValueError,match="period"):
        verify_risk(tmp_path)
