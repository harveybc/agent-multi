"""Explicit H6-only diagnostic on EURUSD; no post-2023 policy comparison."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tools.role461_seasonal_account import load,cost_arrays,simulate,NS,H
from tools.role478_direction import load as predictions
from tools.role505_replay import REF

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('src','market','recipe','folds','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    pol=json.loads((REF/'policy.json').read_text())['policy']
    data=list(load(a.src,a.market,pol)); t=data[0]
    truth=data[6]; col=int(np.flatnonzero(H==6)[0])
    prof=json.loads(a.recipe.read_text())['business']['evaluation_and_policy']['profile']
    costs=(prof,*cost_arrays(t,json.loads((a.market/'closures.json').read_text()),prof))
    records=[]
    for year in range(2020,2024):
        ts,y,_=predictions(a.folds,year)
        use=(ts>=pd.Timestamp(str(year),tz='UTC').value)&(ts>=t[0]+NS)
        ts,y=ts[use],y[use];ix=np.searchsorted(t+NS,ts)
        np.testing.assert_array_equal((t+NS)[ix],ts)
        assert np.isfinite(y).all() and y.shape==(len(np.unique(ts)),8)
        inputs=np.full_like(truth,np.nan);inputs[ix]=y
        for arm in ['original','H6','H6_label_support','H6_ideal_label_support','H6_persistence','H6_H24']:
            data[6]=inputs.copy()
            hours=[6,24] if arm=='H6_H24' else [6]
            if arm!='original':
                data[6][:,~np.isin(H,hours)]=np.nan
                if arm=='H6_persistence':data[6][ix,col]=0
                if 'label_support' in arm:
                    missing=~np.isfinite(truth[ix,col])
                    if 'ideal' in arm:data[6][ix,col]=truth[ix,col]
                    data[6][ix[missing],col]=np.nan
            stats,_=simulate(data,(None,None),pol if arm=='original' else dict(pol,entry_hours=hours),
                             year,'bridge','sl_only',costs)
            records.append(dict(year=year,arm=arm,origins=int(np.isfinite(data[6][:,col]).sum()),
                n=stats['trades'],buy=stats['buy'],wins=stats['wins'],early=stats['reasons'].get('early_sl',0),
                net_pct=stats['return_pct'],dd_pct=stats['dd_close_pct']))
    pd.DataFrame(records).to_csv(a.out,index=False)
