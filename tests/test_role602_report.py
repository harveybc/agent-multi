import pandas as pd
import pytest

from tools.role602_report import COST, summarize


def panel():
    rows=[]
    for i,(a,b,filled) in enumerate(((1,0,1),(0,1,1),(1,1,1),(1,1,0))):
        for s in (7,19):
            value=((3 if a else -2)+(1 if s==19 else 0))*filled
            rows.append(dict(utc_ns=i,side='BUY',origin7=a,origin19=b,continuation=s,
                             filled=filled,net=value,direct=value,downstream=0,gross=value,
                             open_balance=10000+value,wait_balance=10000,**dict.fromkeys(COST,0)))
    return pd.DataFrame(rows)


def test_common_panel_counts_and_paired_rather_than_pooled_return():
    report=summarize(panel())
    assert report['union']['fills']==3
    assert report['both']['attempts']==2 and report['both']['fills']==1
    assert report['origin7']['paired_7_minus_19']==-1
    d=report['diagonal']
    assert d['gap']==pytest.approx(d['composition']+d['continuation'])


def test_requires_identical_fills_and_both_continuations():
    x=panel()
    with pytest.raises(AssertionError):
        summarize(x.iloc[1:])
    x.loc[0,'filled']=0
    with pytest.raises(AssertionError):
        summarize(x)
