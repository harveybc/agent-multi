import numpy as np
import pandas as pd

from tools.role603_clock import HOUR, assign, volatility
from tools.role603_report import ROOT, report


def test_maximum_pairs_before_distance_and_exact_clock():
    # Case 1 can use only control 2; a greedy choice by case 0 would lose it.
    frame = pd.DataFrame(dict(vol=[1., .8, .96, 1.20, .8], clock=[1,1,1,1,2],
                              t=np.arange(5)*HOUR))
    assert assign(frame,[0,1],[2,3,4]) == {0:3,1:2}
    frame.loc[2,'t'] = 43*24*HOUR
    assert assign(frame,[0,1],[2,3,4]) == {0:3}


def test_causal_volatility_omits_gap_return():
    t = np.arange(60)*HOUR
    t[30:] += 48*HOUR
    price = np.exp(np.arange(60)*.001)
    price[30:] *= 2
    v = volatility(t,price)
    assert np.isnan(v[:24]).all()
    np.testing.assert_allclose(v[24:],.001)
    price[36:] *= 5
    np.testing.assert_allclose(v[:36],volatility(t,price)[:36])


def test_published_pairs_reconcile_and_match_prior_cases():
    result = report(ROOT/'603_matched_clock')
    assert sum(result['coverage'].values()) == 148
    assert result['both_filled'] == result['coverage']['matched']
    for s,row in result['overall'].items():
        assert row['n']+result['unmatched_executable'][s]['n'] == 102
        np.testing.assert_allclose(row['case']-row['control'],row['direct']+row['downstream'])
