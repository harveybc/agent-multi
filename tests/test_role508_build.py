import numpy as np
import pandas as pd
import pytest

from tools.role508_build import STL, endpoint_series, seasonal, targets, verified


def test_targets_never_cross_a_split_or_use_gapped_six_hours():
    t=pd.date_range("2023-06-30 14:00", periods=30, freq="h",tz="UTC").delete(23)
    x=np.arange(len(t),dtype=float)
    y=targets(x,t)
    for i in range(len(t)):
        ok=(i+6<len(t) and (t[i+6]-t[i])==pd.Timedelta(hours=6)
            and t[i].month==t[i+6].month)
        assert y[i]==6 if ok else np.isnan(y[i])


def test_chunked_stl_preserves_exact_endpoint_at_every_origin():
    v=np.random.default_rng(508).normal(size=417).cumsum()
    np.testing.assert_array_equal(seasonal(v,2),endpoint_series(v,STL))


def test_reject_missing_duplicate_or_failed_evidence():
    frame=pd.DataFrame(dict(asset=["k","k"],year=[2016,2017],passed=[True,True]))
    verified(frame,"k",[2016,2017],"year")
    for bad in (frame.iloc[:1],pd.concat([frame,frame]),frame.assign(passed=[True,False])):
        with pytest.raises(ValueError):verified(bad,"k",[2016,2017],"year")
