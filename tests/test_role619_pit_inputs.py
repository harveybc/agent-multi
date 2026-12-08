import pandas as pd
import pytest

from tools.role619_pit_inputs import checked, digest, fit_rows, ordered
from tools.role619_clock import windows


def test_calibration_uses_closed_bars_strictly_before_first_origin():
    frame = pd.DataFrame(index=pd.to_datetime([
        "2014-12-31T23:00Z", "2015-01-01T00:00Z", "2015-12-31T22:00Z",
        "2015-12-31T23:00Z", "2016-01-01T00:00Z"]))
    assert fit_rows(frame).index.equals(frame.index[1:3])


def test_clock_does_not_silently_sort_or_deduplicate():
    idx = pd.date_range("2015-01-01", periods=3, freq="h", tz="UTC")
    for bad in (idx[::-1], idx[[0,1,1]], idx.tz_localize(None)):
        with pytest.raises(ValueError):
            ordered(pd.DataFrame(index=bad))


def test_source_replacement_is_rejected(tmp_path):
    path = tmp_path / "source"
    path.write_bytes(b"original")
    h = digest(path)
    checked(path,h)
    path.write_bytes(b"replacement")
    with pytest.raises(ValueError):
        checked(path,h)


def test_missing_slot_does_not_compress_the_clock():
    data=pd.DataFrame({"f":[1.0, float("nan"), 3.0, 4.0, 5.0]})
    assert windows(data,[-2,0]).tolist()==[False,False,True,False,True]
