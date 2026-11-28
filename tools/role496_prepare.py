"""Recreate causal opportunity fields; reconcile labels with the sealed 486 tapes."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import argparse
import numpy as np
import pandas as pd
from tools.role481_direction_volatility import evaluate
from tools.role482_net_gate import side_horizon
from tools.role485_cash_wait import durations


def fold(y,a):
    def read(name):
        return pd.read_csv(a.reference/name).set_index(['year','arm','variant']).sort_index()
    def cal(year,t,ex,dead):
        nonlocal med,deadline
        med=durations(t,ex,pd.Timestamp(str(year),tz='UTC').value);deadline=dead
    def take(year,arm,variant,t,direction,net,pnl,ends):
        if (arm,variant)!=('seasonal','no_vol_side'):return
        r,k=side_horizon(direction,net)
        np.testing.assert_array_equal(r,np.arange(len(t)))
        with np.load(a.panels/f'{y}.npz') as old:
            for field,val in [('ts',t),('week',deadline),('exit',ends[r,k]),('pnl',pnl[r,k]),('score',net[r,k])]:
                np.testing.assert_allclose(old[field],val,rtol=0,atol=1e-8)
        np.savez_compressed(a.out/f'{y}.npz',ts=t,cut=deadline,accepted=net[r,k]>0,
            buy=k<3,span=med[k%3],end=ends[r,k],net=pnl[r,k])
    med=deadline=None
    evaluate(a,y,read('accounts.csv'),read('books.csv.gz'),take,cal)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','hist','market','bundle','reference','panels','out'):p.add_argument(k,type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(4) as ex:list(ex.map(fold,range(2020,2024),[a]*4))
