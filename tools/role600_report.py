"""Summarize chronological swaps; reverse order is a sensitivity, not another sample."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]/'docs/work_plan'
COLS=('net','direct','later_fixed_only','later_native_only','other_matched',
      'gross','spread_usd','slippage_usd','commission_usd','financing_usd')


def sign(x):
    return np.where(x>=.01,1,np.where(x<=-.01,-1,0))


def summarize(folder):
    results=[]
    for seed in (7,19):
        rows={}
        ref=json.loads((ROOT/f'599_critic_fork/seed-{seed}.json').read_text())['steps']['128']
        for k in ('forward','reverse'):
            a=pd.read_csv(folder/f'ledger-{seed}-{k}.csv').set_index('decision').sort_index()
            assert a.index.is_unique and len(a)==ref['different_actions']['VALIDATION']
            rows[k]=a
        f,r=rows.values()
        pd.testing.assert_frame_equal(f[['utc_ns','native','fixed']],r[['utc_ns','native','fixed']])
        out={}
        for k,a in rows.items():
            sums={c:float(a[c].sum()) for c in COLS}
            expected=100*(ref['fixed']['VALIDATION']['ret']-ref['native']['VALIDATION']['ret'])
            np.testing.assert_allclose(sums['net'],expected,atol=1e-6,rtol=0)
            count=sign(a.net)
            examples=[]
            for i in (a.net.idxmax(),a.net.idxmin()):
                row=a.loc[i]
                examples.append(dict(time=pd.Timestamp(int(row.utc_ns),unit='ns',tz='UTC').isoformat(),
                    pos=int(row.position),native=int(row.native),fixed=int(row.fixed),
                    delta=float(row.net),direct=float(row.direct),fixed_direct=float(row.direct_fixed),
                    native_direct=float(row.direct_native)))
            out[k]=dict(sums=sums,positive=int(sum(count==1)),negative=int(sum(count==-1)),
                        neutral=int(sum(count==0)),examples=examples)
        results.append(dict(seed=seed,orders=out,
            changed_attribution_sign=int(sum(sign(f.net)!=sign(r.net))),
            opposite_sign=int(sum(sign(f.net)*sign(r.net)<0)),
            max_usd_order_sensitivity=float(abs(f.net-r.net).max())))
    return dict(decision='paired_ledger_only_no_promotion',capital_usd=10000,rows=results)


if __name__=='__main__':
    (Path(sys.argv[1])/'result.json').write_text(json.dumps(summarize(ROOT/'600_decision_ledger'),
                                                indent=2,allow_nan=False)+'\n')
