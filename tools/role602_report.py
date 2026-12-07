"""Crossed panel report, with one vote per executable UTC/side opportunity."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]/'docs/work_plan'
KEY=['utc_ns','side']
COST=['spread_usd','commission_usd','slippage_usd','financing_usd']


def summarize(x):
    if x.duplicated(KEY+['continuation']).any():
        raise ValueError('duplicate intervention')
    a,b=(x[x.continuation==s].set_index(KEY).sort_index() for s in (7,19))
    pd.testing.assert_frame_equal(a[['origin7','origin19','filled']],b[['origin7','origin19','filled']])
    if len(a)+len(b)!=len(x) or not (a.origin7|a.origin19).all():
        raise ValueError('invalid origin/continuation')
    np.testing.assert_allclose(x.net,x.open_balance-x.wait_balance,rtol=0,atol=1e-6)
    np.testing.assert_allclose(x.net,x.direct+x.downstream,rtol=0,atol=1e-6)
    np.testing.assert_allclose(x.net,x.gross-x[COST].sum(axis=1),rtol=0,atol=1e-6)
    groups={}
    for key,mask in {'union':a.origin7|a.origin19,'origin7':a.origin7,'origin19':a.origin19,
               'only7':a.origin7&(1-a.origin19),'only19':a.origin19&(1-a.origin7),
               'both':a.origin7&a.origin19}.items():
        ok=(mask&a.filled).astype(bool)
        row=dict(attempts=int(mask.sum()),fills=int(ok.sum()))
        if ok.any():
            for s,v in ((7,a[ok]),(19,b[ok])):
                row[str(s)]={k:float(v[k].mean()) for k in ('net','direct','downstream','gross')}
                row[str(s)]['cost']=float(v[COST].sum(axis=1).mean())
            paired=a.net[ok]-b.net[ok]
            row.update(paired_7_minus_19=float(paired.mean()),wins=int((paired>=.01).sum()),
                       losses=int((paired<=-.01).sum()),ties=int((paired.abs()<.01).sum()))
        groups[key]=row
    if groups['origin7']['fills'] and groups['origin19']['fills']:
        u,v=groups['origin7'],groups['origin19']
        origin=((u['7']['net']-v['7']['net'])+(u['19']['net']-v['19']['net']))/2
        continuation=(u['paired_7_minus_19']+v['paired_7_minus_19'])/2
        diag=u['7']['net']-v['19']['net']
        np.testing.assert_allclose(origin+continuation,diag,atol=1e-8)
        groups['diagonal']=dict(gap=diag,composition=origin,continuation=continuation,
                                 interaction=u['paired_7_minus_19']-v['paired_7_minus_19'])
    return groups


def report(src):
    rows=pd.concat([pd.read_csv(src/f'cases-{y}.csv') for y in range(2020,2024)])
    previous=pd.concat([pd.read_csv(ROOT/f'601_pre2024_open_wait/cases-{y}.csv') for y in range(2020,2024)])
    for s in (7,19):
        source=previous[(previous.arm=='native')&(previous.seed==s)]
        relevant=rows[(rows.continuation==7)&(rows[f'origin{s}']==1)]
        assert set(map(tuple,source[KEY].to_numpy()))==set(map(tuple,relevant[KEY].to_numpy()))
    return dict(decision='crossed_train_diagnostic_no_promotion',overall=summarize(rows),
                by_year={str(y):summarize(d) for y,d in rows.groupby('year')})


if __name__=='__main__':
    (Path(sys.argv[1])/'result.json').write_text(json.dumps(report(ROOT/'602_crossed_open_wait'),indent=2,allow_nan=False)+'\n')
