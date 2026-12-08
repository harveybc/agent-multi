"""Match exclusive openings before reading the paired open/wait outcomes."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from role603_clock import HOUR, assign, volatility

DOC = Path(__file__).resolve().parents[1]/'docs/work_plan'
METRICS = ['direct','later','net']


def build_plan(dest):
    from role599_critic_fork import PARENT, ROOT, PERIODS, p, market_for
    from role601_open_wait import PINS
    spec = p.read(PARENT/'SPEC.json')
    p.verify_files(PARENT,{k:v for k,v in spec['files'].items()
                           if k.startswith(('data/','engine/')) or k=='SUPPORT_RECIPE.json'})
    m = market_for(PARENT,spec,p.read(ROOT/'model/61/bundle/RECIPE.json'))
    env = p.environment(m,p.read(PARENT/'RISK.json'),6,PERIODS['TRAIN'],.99)
    env.reset()
    e = env.engine
    bars = np.flatnonzero(env.valid[env.bar:e.last])+env.bar
    ids = env.rows[bars]
    t = m.inputs.row_ts_ns[ids]
    np.testing.assert_array_equal(t,e.v[bars]+HOUR)
    tm = pd.to_datetime(t,utc=True)
    assert len(t)==24025 and tm.year.min()==2020 and tm.year.max()==2023
    actions = {}
    for s in (7,19):
        src = Path.home()/f'.local/state/agent-multi/attribution600/actions-{s}.npz'
        assert p.file_sha(src)==PINS[s]
        with np.load(src) as f:
            actions[s]=f['native'][ids]
    a,b = actions[7],actions[19]
    seg = e.seg_of[bars]
    legal = (seg>=0)&(t>=e.op[seg])&(t<e.ec[seg])&(t+HOUR<e.ff[seg])
    vol = volatility(e.v,e.c)[bars]
    frame = pd.DataFrame(dict(t=t,side=np.maximum(a,b),owner=np.where(a==0,19,7),
                              year=tm.year,clock=tm.quarter*168+tm.dayofweek*24+tm.hour,
                              vol=vol,legal=legal))
    frame = frame[(a==0)^(b==0)].sort_values('t').reset_index(drop=True)
    frame['partner'] = pd.array([None]*len(frame),dtype='Int64')
    eligible = frame.legal & (frame.vol>0) & np.isfinite(frame.vol)
    for _,g in frame[eligible].groupby(['year','side','clock']):
        ix=g.index[g.owner==19].to_numpy()
        pool=g.index[g.owner==7].to_numpy()
        if not len(pool):
            continue
        for i,j in assign(frame,ix,pool).items():
            frame.at[i,'partner']=int(frame.at[j,'t'])
            frame.at[j,'partner']=int(frame.at[i,'t'])
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/'plan.csv'
    frame.to_csv(path,index=False)
    (dest/'seal.json').write_text(json.dumps({'plan_sha256':digest(path)},indent=2)+'\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(dest):
    path=dest/'plan.csv'
    assert digest(path)==json.loads((dest/'seal.json').read_text())['plan_sha256']
    plan=pd.read_csv(path,dtype={'partner':'Int64'})
    ledger=DOC/'608_flat_disagreements/cases.csv'
    x=pd.read_csv(ledger).query('kind!="opposite"').rename(columns={'utc_ns':'t'})
    z=plan.merge(x,on='t',validate='one_to_one')
    assert len(z)==len(x)==len(plan)
    np.testing.assert_array_equal(z.owner,np.where(z.kind=='19_opens',19,7))
    np.testing.assert_array_equal(z.side,np.maximum(z.action19,z.action7))
    z['filled']=(z.filled19+z.filled7)==1
    # Reorient 608 (19 minus 7) into open minus wait on each individual hour.
    z[METRICS]=z[METRICS].mul(np.where(z.owner==19,1,-1),axis=0)
    keys=['t','partner','side','year','clock','vol','filled',*METRICS]
    matched=z[z.partner.notna()]
    pairs=matched[matched.owner==19][keys].merge(matched[matched.owner==7][keys],
              left_on='partner',right_on='t',validate='one_to_one',suffixes=('19','7'))
    assert 2*len(pairs)==len(matched)
    np.testing.assert_array_equal(pairs.partner7,pairs.t19)
    for k in ('side','year','clock'):
        np.testing.assert_array_equal(pairs[k+'19'],pairs[k+'7'])
    assert ((pairs.t19-pairs.t7).abs()<=42*24*HOUR).all()
    assert ((pairs.vol19/pairs.vol7).apply(np.log).abs()<=np.log(1.25)+1e-12).all()
    pairs['usable']=pairs.filled19 & pairs.filled7
    for col in METRICS:
        pairs[col]=pairs[col+'19']-pairs[col+'7']
    np.testing.assert_allclose(pairs.net,pairs.direct+pairs.later,atol=1e-7,rtol=0)
    pairs.to_csv(dest/'pairs.csv',index=False)
    used=pairs[pairs.usable].copy()
    assert len(used)
    used['week19']=pd.to_datetime(used.t19,utc=True).dt.tz_localize(None).dt.to_period('W-SAT').astype(str)
    weekly=used.groupby('week19')[METRICS].mean()
    weekly.assign(pairs=used.groupby('week19').size()).to_csv(dest/'weeks.csv')
    def summary(g):
        return dict(n=len(g),means=g[METRICS].mean().to_dict() if len(g) else None)
    coverage={}
    for s,g in z.groupby('owner'):
        other=g[g.filled & ~g.t.isin(used[f't{s}'])]
        coverage[int(s)]=dict(hours=len(g),filled=int(g.filled.sum()),clock_eligible=int(g.legal.sum()),
                              paired_hours=int(g.partner.notna().sum()),outside=summary(other))
    res=dict(decision='matched_opportunity_train_only_no_promotion',source_sha256=digest(ledger),
             coverage=coverage,paired=summary(used),by_side={int(k):summary(g) for k,g in used.groupby('side19')},
             by_year={int(k):summary(g) for k,g in used.groupby('year19')},
             weekly=dict(n=len(weekly),positive=int((weekly.net>=.005).sum()),
                         negative=int((weekly.net<=-.005).sum()),quantiles=weekly.net.quantile([0,.25,.5,.75,1]).to_dict()),
             mean_open_minus_wait={s:used[[k+s for k in METRICS]].mean().to_list() for s in ('19','7')})
    # Descriptive sensitivity only; keep every pair in the primary result.
    used['week7']=pd.to_datetime(used.t7,utc=True).dt.tz_localize(None).dt.to_period('W-SAT').astype(str)
    def week_range(g):
        leave=[g.loc[(g.week19!=w)&(g.week7!=w),'net'].mean() for w in set(g.week19)|set(g.week7)]
        return [float(min(leave)),float(max(leave))]
    yr=used[used.year19==2021]
    res['sensitivity']=dict(excluding_each_week=week_range(used),year2021_excluding_each_week=week_range(yr),
                            year2021_by_side={int(k):summary(g) for k,g in yr.groupby('side19')},
                            excluding_each_year={int(y):float(used.loc[used.year19!=y,'net'].mean()) for y in used.year19.unique()})
    (dest/'RESULT.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    dest=Path(sys.argv[1])
    build_plan(dest)
    score(dest)
