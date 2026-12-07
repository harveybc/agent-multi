"""Outcome-blind calendar/volatility matching followed by sealed native replays."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

HOUR=3600*10**9
BASE=Path(__file__).resolve().parents[1]


def volatility(t,c):
    d=np.diff(np.log(c))
    valid=(np.diff(t)==HOUR)&np.isfinite(d)
    pos=np.flatnonzero(valid)+1
    rms=pd.Series(d[valid]**2).rolling(24,min_periods=24).mean().pow(.5)
    out=np.full(len(t),np.nan)
    out[pos]=rms
    return pd.Series(out).ffill().to_numpy()


def assign(frame,case_ids,pool):
    if not len(case_ids):
        return {}
    a,b=frame.iloc[case_ids],frame.iloc[pool]
    vol=np.abs(np.log(a.vol.to_numpy()[:,None]/b.vol.to_numpy()))
    days=np.abs(a.t.to_numpy()[:,None]-b.t.to_numpy())/(24*HOUR)
    ok=(a.clock.to_numpy()[:,None]==b.clock.to_numpy())&(days<=42)&(vol<=np.log(1.25))
    n=len(a)
    cost=np.c_[np.where(ok,vol+days*1e-10,2*(n+1)),np.full((n,n),n+1)]
    i,j=linear_sum_assignment(cost)
    return {case_ids[k]:pool[h] for k,h in zip(i,j) if h<len(b) and ok[k,h]}


def plan(year,dest):
    from role599_critic_fork import PARENT, ROOT,p,market_for
    from role601_open_wait import PINS
    src=BASE/f'docs/work_plan/601_pre2024_open_wait/cases-{year}.csv'
    rows=pd.read_csv(src,usecols=['arm','seed','utc_ns','side']).query("arm=='native'")
    treated=rows[rows.seed==7].sort_values('utc_ns')
    assert treated.utc_ns.is_unique
    spec=p.read(PARENT/'SPEC.json')
    p.verify_files(PARENT,{k:v for k,v in spec['files'].items() if k.startswith(('data/','engine/')) or k=='SUPPORT_RECIPE.json'})
    m=market_for(PARENT,spec,p.read(ROOT/'model/61/bundle/RECIPE.json'))
    env=p.environment(m,p.read(PARENT/'RISK.json'),6,[f'{year}-01-01',f'{year+1}-01-01'],.99)
    env.reset();e=env.engine
    bars=np.flatnonzero(env.valid[env.bar:e.last])+env.bar
    ids=env.rows[bars]
    t=m.inputs.row_ts_ns[ids]
    np.testing.assert_array_equal(t,e.v[bars]+HOUR)
    tm=pd.to_datetime(t,unit='ns',utc=True)
    seg=e.seg_of[bars]
    legal=(seg>=0)&(t>=e.op[seg])&(t<e.ec[seg])&(t+HOUR<e.ff[seg])
    agree=np.ones(len(ids),bool)
    for seed,h in PINS.items():
        pack=Path.home()/f'.local/state/agent-multi/attribution600/actions-{seed}.npz'
        assert p.file_sha(pack)==h
        with np.load(pack) as f:
            n=f['native'][ids];agree &= n==f['fixed'][ids]
            if seed==7:
                agree &= n==0
    frame=pd.DataFrame(dict(t=t,vol=volatility(e.v,e.c)[bars],clock=tm.quarter*168+tm.dayofweek*24+tm.hour))
    valid=legal&(frame.vol.to_numpy()>0)
    pool=np.flatnonzero(valid&agree&~np.isin(t,rows.utc_ns))
    ix=np.searchsorted(t,treated.utc_ns)
    np.testing.assert_array_equal(t[ix],treated.utc_ns)
    matches=assign(frame,ix[valid[ix]],pool)
    records=[]
    for i,side in zip(ix,treated.side):
        r=dict(year=year,case=int(t[i]),side=side)
        if i in matches:
            j=matches[i]
            r.update(status='matched',control=int(t[j]),vol_case=frame.vol[i],vol_control=frame.vol[j])
        else:
            r['status']='calendar' if not legal[i] else 'no_vol' if not valid[i] else 'no_match'
        records.append(r)
    dest.mkdir(parents=True,exist_ok=True)
    (dest/f'plan-{year}.json').write_text(json.dumps(records,allow_nan=False,indent=2)+'\n')


def seal(dest):
    keys=[f'plan-{y}.json' for y in range(2020,2024)]
    (dest/'seal.json').write_text(json.dumps({k:hashlib.sha256((dest/k).read_bytes()).hexdigest() for k in keys},indent=2)+'\n')


def score(year,dest):
    from role602_crossed_open import run
    key=f'plan-{year}.json'
    data=(dest/key).read_bytes()
    assert hashlib.sha256(data).hexdigest()==json.loads((dest/'seal.json').read_text())[key]
    panel={}
    for r in json.loads(data):
        if r['status']=='matched':
            panel[(r['case'],r['side'])]={7}
            panel[(r['control'],r['side'])]=set()
    run(year,dest,panel=panel)


if __name__=='__main__':
    mode=sys.argv[1];dest=Path(sys.argv[-1])
    if mode=='seal':
        seal(dest)
    else:
        {'plan':plan,'score':score}[mode](int(sys.argv[2]),dest)
