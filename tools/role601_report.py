"""Read-only summary of isolated decisions. Never compound per-case advantages."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]/'docs/work_plan'
COST=['spread_usd','slippage_usd','commission_usd','financing_usd']


def stats(rows):
    valid=rows[rows.filled==1]
    out=dict(attempts=len(rows),fills=len(valid),weeks=int(valid.week.nunique()))
    if len(valid):
        def sign(s):
            return np.where(s>=.01,1,np.where(s<=-.01,-1,0))
        a,b=sign(valid.direct),sign(valid.net)
        out.update(direct=float(valid.direct.mean()),downstream=float(valid.downstream.mean()),
                   net=float(valid.net.mean()),median=float(valid.net.median()),
                   gross=float(valid.gross.mean()),cost=float(valid[COST].sum(axis=1).mean()),
                   wins=int((b>0).sum()),losses=int((b<0).sum()),neutral=int((b==0).sum()),
                   sign_opposite=int((a*b<0).sum()))
    return out


def run(src):
    rows=pd.concat([pd.read_csv(src/f'cases-{y}.csv') for y in range(2020,2024)])
    assert not rows.duplicated(['arm','seed','utc_ns']).any() and rows.filled.isin([0,1]).all()
    times=pd.to_datetime(rows.utc_ns,unit='ns',utc=True)
    np.testing.assert_array_equal(times.dt.year,rows.year)
    rows['week']=times.dt.strftime('%G-%V')
    np.testing.assert_allclose(rows.direct+rows.downstream,rows.net,rtol=0,atol=1e-6)
    np.testing.assert_allclose(rows.gross-rows[COST].sum(axis=1),rows.net,rtol=0,atol=1e-6)
    census=sum([json.loads((src/f'accounts-{y}.json').read_text()) for y in range(2020,2024)],[])
    for rec in census:
        a=rows[(rows.arm==rec['arm'])&(rows.year==rec['year'])&(rows.seed==rec['seed'])]
        assert rec['flat']==len(a) and rec['flat']<=rec['open_wait']<=rec['disagree']
    groups={}
    for col in ('all','year','side','momentum','year_side'):
        keys=['arm','seed']+([] if col=='all' else ['year','side'] if col=='year_side' else [col])
        groups[col]=[dict(zip(keys,k),**stats(v)) for k,v in rows.groupby(keys)]
    overlap={}
    for arm in ('native','fixed'):
        a=rows[(rows.arm==arm)&(rows.filled==1)]
        keys=['utc_ns','side']
        overlap[arm]=len(a[a.seed==7].merge(a[a.seed==19],on=keys,validate='one_to_one'))
    return dict(decision='within_train_diagnostic_no_promotion',shared_time_and_side=overlap,groups=groups)


if __name__=='__main__':
    (Path(sys.argv[1])/'result.json').write_text(json.dumps(run(ROOT/'601_pre2024_open_wait'),
                                                       indent=2,allow_nan=False)+'\n')
