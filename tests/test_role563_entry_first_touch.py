import numpy as np
import pandas as pd
import pytest

from tools.role563_entry_first_touch import H, features, train_before
from tools.role461_seasonal_account import hit


@pytest.mark.parametrize("side,sl,tp,expected",[(1,9.,12.,[1.,2.]),(-1,12.,9.,[1.75,1.25])])
def test_entry_uses_liquidation_side_and_signed_tape(side,sl,tp,expected):
    x=features(side,10.,.25,sl,tp,1.,8,np.ones(len(H)))
    assert [x["sl_atr"],x["tp_atr"]]==expected
    assert x["hours_left"]==8 and all(x[f"s{h}"]==side for h in H)


def test_unsettled_labels_excluded_even_for_prior_entries():
    cutoff=pd.Timestamp("2022",tz="UTC").value
    d=pd.DataFrame(dict(year=[2021,2021,2022],settled=[cutoff-1,cutoff,cutoff+1]))
    assert list(train_before(d,2022).index)==[0]


@pytest.mark.parametrize("side,sl,tp",[(1,8,12),(-1,12,8)])
def test_intrabar_dual_is_not_a_tp_success(side,sl,tp):
    assert hit(side,10,13,7,sl,tp,.1)==("sl_dual",sl)
