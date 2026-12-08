import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

DOC=Path(__file__).resolve().parents[1]/'docs/work_plan'
OUT=DOC/'609_matched_opportunities'


def test_seal_clock_volatility_and_no_reuse():
    plan=OUT/'plan.csv'
    assert hashlib.sha256(plan.read_bytes()).hexdigest()==json.loads((OUT/'seal.json').read_text())['plan_sha256']
    z=pd.read_csv(plan,dtype={'partner':'Int64'}).set_index('t')
    p=pd.read_csv(OUT/'pairs.csv')
    assert len(z)==3607 and z.index.is_unique and len(p)==140 and p.usable.all()
    assert len(set(p.t19)|set(p.t7))==2*len(p)
    for r in p.itertuples():
        a,b=z.loc[r.t19],z.loc[r.t7]
        assert a.partner==r.t7 and b.partner==r.t19 and (a.owner,b.owner)==(19,7)
        assert a.legal and b.legal and a.side==b.side
        t,u=pd.to_datetime([r.t19,r.t7],utc=True)
        assert (t.year,t.quarter,t.dayofweek,t.hour)==(u.year,u.quarter,u.dayofweek,u.hour)
        assert abs(t-u)<=pd.Timedelta(days=42) and max(a.vol,b.vol)/min(a.vol,b.vol)<=1.25


def test_pair_signs_and_weekly_report():
    p=pd.read_csv(OUT/'pairs.csv')
    source=DOC/'608_flat_disagreements/cases.csv'
    z=pd.read_csv(source).set_index('utc_ns')
    r=json.loads((OUT/'RESULT.json').read_text())
    assert r['source_sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
    # 608 subtracts 7 from 19 even when 19 waits. To compare two opens
    # against waiting, negate the control's 608 contrast before subtracting.
    for metric in ('direct','later','net'):
        expected=z.loc[p.t19,metric].to_numpy()+z.loc[p.t7,metric].to_numpy()
        np.testing.assert_allclose(p[metric],expected,atol=1e-7)
        np.testing.assert_allclose(r['paired']['means'][metric],expected.mean())
    w=pd.read_csv(OUT/'weeks.csv')
    assert w.pairs.sum()==len(p)
    np.testing.assert_allclose(np.average(w.net,weights=w.pairs),p.net.mean())
