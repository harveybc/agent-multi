"""Check archived seasonal strategy with eight real horizons and with H6 alone."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tools.role461_seasonal_account import H, NS, load, simulate, cost_arrays

REF=Path(__file__).resolve().parents[1]/'docs/work_plan/467_forward_gate/cost-paid'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('src','market','recipe','pred','out'): p.add_argument(k,type=Path)
    a=p.parse_args()
    policy=json.loads((REF/'policy.json').read_text())['policy']
    data=list(load(a.src,a.market,policy))
    t=data[0];prof=json.loads(a.recipe.read_text())['business']['evaluation_and_policy']['profile']
    spr,roll=cost_arrays(t,json.loads((a.market/'closures.json').read_text()),prof)
    rows=[]
    with np.load(a.pred) as z:
        ts=z['ts']
        ix=np.searchsorted(t+NS,ts)
        np.testing.assert_array_equal((t+NS)[ix],ts)
        assert len(np.unique(ts))==len(ts)==3627 and np.isfinite(z['tuned']).all()
        for hs in [H,[6],[6,24,48]]:
            path=np.full((len(t),len(H)),np.nan)
            keep=np.isin(H,hs)
            path[np.ix_(ix,keep)]=z['tuned'][:,keep]
            data[6]=path
            result,book=simulate(data,(None,None),policy,2024,'bridge','sl_only',(prof,spr,roll))
            if len(hs)>=3:
                ref=pd.read_csv(REF/'tuned-all_archived_origins.csv.gz')
                frame=pd.DataFrame(book)[ref.columns]
                pd.testing.assert_frame_equal(frame,ref,check_dtype=False,atol=1e-8,rtol=0)
            if list(hs)==[6]:
                assert not book
            rows.append(dict(horizons=list(map(int,hs)),origins=len(ts),**result))
    a.out.write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
