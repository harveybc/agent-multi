"""Frozen 490 representation; paired specialist target contrast on 502 states."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

DOC = Path(__file__).resolve().parents[1] / 'docs/work_plan'


def aligned(panel, weeks):
    def read(path):
        return json.loads(path.read_text())
    assert hashlib.sha256(panel.read_bytes()).hexdigest() == read(DOC/'490_account.json')['panel_sha256']
    keys = [(w,r['row']) for w in read(DOC/'489_critic_spec.json')['weeks']
            for r in read(weeks/(w+'.json'))['value']['rows']]
    branches = pd.read_csv(DOC/'502_open_target/branches.csv.gz')
    with np.load(panel) as v:
        index = pd.MultiIndex.from_tuples(keys,names=['week','row'])
        assert index.is_unique
        np.testing.assert_array_equal(index.get_level_values('week'),v['w'])
        flat = index[v['side']==0]
        def values(col):
            return branches.pivot(index=['week','row'],columns='action',values=col).loc[:,['BUY','SELL']].reindex(flat).to_numpy()
        assert len(branches)==2*len(flat)
        elig=values('entered')
        assert np.isin(elig,[0,1]).all()
        np.testing.assert_array_equal(elig[:,0],elig[:,1])
        ix = np.flatnonzero(v['side']==0)
        acct=values('account_delta')
        np.testing.assert_allclose(acct,v['cash'][ix,1:]-v['cash'][ix,:1],rtol=0,atol=1e-6)
        np.testing.assert_array_equal(values('actor'),np.repeat(v['actor'][ix,None],2,axis=1))
        use=elig[:,0]==1
        x=v['x'][ix[use]];local=values('local')[use];acct=acct[use]
        assert all(np.isfinite(z).all() for z in (x,local,acct))
        return flat[use].to_frame(index=False).reset_index(drop=True),x,dict(local=local,account=acct)


def bounds(x):
    x=np.asarray(x); samples=np.random.default_rng(503).choice(x,(5000,len(x))).mean(1)
    return [x.mean(),*np.quantile(samples,[.025,.975])]


def run(panel,weeks,out):
    ids,x,y=aligned(panel,weeks)
    fit=ids.week<'2023'
    assert (fit.sum(),(~fit).sum())==(1052,349)
    economic=np.column_stack([np.zeros(len(x)),y['account']])
    rec=[]; decisions=[]
    for label,t in y.items():
        for seed in (7,19,41):
            scores=[]
            for j in range(2):
                model=ExtraTreesRegressor(n_estimators=128,min_samples_leaf=8,max_features=1.,
                                          n_jobs=4,random_state=seed)
                model.fit(x[fit],t[fit,j]);scores.append(model.predict(x))
            action=np.column_stack([np.zeros(len(x)),*scores]).argmax(1)
            val=economic[np.arange(len(x)),action]
            decisions.append(ids.assign(label=label,seed=seed,buy=scores[0],sell=scores[1],action=action,delta=val))
            for w,ii in ids.groupby('week').indices.items():
                counts=np.bincount(action[ii],minlength=3)
                random=counts@economic[ii].mean(0)/len(ii)
                rec.append(dict(label=label,seed=seed,part='fit' if w<'2023' else 'later',week=w,
                    n=len(ii),buy=counts[1],sell=counts[2],vs_nop=val[ii].mean(),
                    random=random,vs_random=val[ii].mean()-random))
    weekly=pd.DataFrame(rec)
    summary=weekly.groupby(['part','label','seed']).agg(n=('n','sum'),buy=('buy','sum'),
        sell=('sell','sum'),vs_nop=('vs_nop','mean'),vs_random=('vs_random','mean')).reset_index()
    intervals=[]
    for part,g in weekly.groupby('part'):
        for measure in ('vs_nop','vs_random'):
            z=g.pivot_table(index='week',columns='label',values=measure,aggfunc='mean')
            for k,s in [('local',z.local),('account',z.account),('account_minus_local',z.account-z.local)]:
                mean,lo,hi=bounds(s)
                intervals.append(dict(part=part,label=k,measure=measure,weeks=len(z),mean=mean,lo=lo,hi=hi))
    out.mkdir(parents=True,exist_ok=True)
    for file,table in [('weekly',weekly),('by_seed',summary),('intervals',pd.DataFrame(intervals))]:
        table.to_csv(out/(file+'.csv'),index=False)
    pd.concat(decisions).to_csv(out/'decisions.csv.gz',index=False,compression={'method':'gzip','mtime':0})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('panel','weeks','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    run(a.panel,a.weeks,a.out)
