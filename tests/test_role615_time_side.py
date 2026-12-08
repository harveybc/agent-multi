from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/work_plan/615_time_side'


def test_closed_forms_against_exhaustive_permutation(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'tools'))
    from role615_time_side import cells
    for cmd in ([0,1,2,1],[1,2,2,1],[0,0,1,1],[0,0,0,0]):
        frame=pd.DataFrame(dict(cmd=cmd,b=[5.,3.,-6.,4.],s=[-2.,1.,7.,0.],
                           clock=1,band=0,quarter='Q'))
        c=cells(frame).iloc[0]
        def value(a):
            return np.where(a==1,frame.b,np.where(a==2,frame.s,0.)).sum()
        all_assign=[np.array(p) for p in set(permutations(cmd))]
        same_times=[p for p in all_assign if np.array_equal(p!=0,np.array(cmd)!=0)]
        np.testing.assert_allclose([c.blind,c.time_fixed,c.observed],
                    [np.mean([value(a) for a in all_assign]),np.mean([value(a) for a in same_times]),value(np.array(cmd))])


def test_economic_identity_and_coverage():
    r=pd.read_csv(OUT/'heads.csv')
    c=pd.read_csv(OUT/'cells.csv.gz')
    q=r.query('bins==4 and block=="period"')
    old=pd.read_csv(ROOT/'docs/work_plan/613_target_parts/added_opens.csv').query('block=="period" and support=="all"')
    for row in q.itertuples():
        d=c[(c['head']==row.head)&(c.period==row.period)]
        prior=old[(old['head']==row.head)&(old.period==row.period)].iloc[0]
        assert row.orders+row.excluded_orders==prior.n and row.orders==row.buys+row.sells
        np.testing.assert_allclose([row.observed,d.observed.sum()/row.orders],prior['first'],atol=1e-7)
        np.testing.assert_allclose(d.time_fixed.sum()/row.orders,row.time_fixed)
    np.testing.assert_allclose(r.timing+r.direction,r.excess,atol=1e-8)
    np.testing.assert_allclose(r.observed-r.mirror,r.vs_mirror,atol=1e-8)
