"""Enumerate all TRAIN opening counterfactuals with the 608 continuation."""
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from role600_attribution import COST

DOC=Path(__file__).resolve().parents[1]/'docs/work_plan'
NAMES=('wait','buy','sell')
SHARED=None


def branch(env, ids, a, i, stop, act):
    from app.decision_attribution import fork_env
    fork=fork_env(env)
    origin=env.bar+1
    for j in range(i,stop):
        assert fork.rows[fork.bar]==ids[j]
        fork.step(int(act if j==i else a[j]))
    e=fork.engine
    assert not e.pos
    book=e.trades[len(env.engine.trades):]
    initial=book[0] if book and book[0]['entry_bar_abs']==origin else None
    if initial:
        assert initial['direction']=={1:1,2:-1}[act]
    direct=initial['net_usd'] if initial else 0.
    later=sum(t['net_usd'] for t in book[int(bool(initial)):])
    costs=sum(sum(t[k] for k in COST) for t in book)
    assert env.engine.pos is None
    net=e.balance-env.engine.balance
    assert max(abs(direct+later-net),abs(sum(t['gross_usd'] for t in book)-costs-net))<1e-7
    return dict(fill=int(bool(initial)),first=direct,later=later,net=net,cost=costs,
                later_n=len(book)-int(bool(initial)))


def shard(span):
    env,ids,ts,a,ends=SHARED
    env.reset()
    rows=[]
    for i in range(span[1]):
        assert env.rows[env.bar]==ids[i]
        if i>=span[0]:
            assert env.engine.pos is None and env.engine.balance==10000 and not env.engine.trades
            stop=ends[i]
            r=dict(utc_ns=int(ts[i]),stop_utc_ns=int(ts[stop-1]),input_row=int(ids[i]))
            books=[branch(env,ids,a,i,stop,k) for k in range(3)]
            for name,v in zip(NAMES,books):
                r.update({name+'_'+k:x for k,x in v.items()})
                if name!='wait':
                    r['adv_'+name]=v['net']-books[0]['net'] if v['fill'] else np.nan
            r['buy_minus_sell']=r['adv_buy']-r['adv_sell']
            rows.append(r)
        env.step(0)
    return rows


def generate(workers):
    global SHARED
    from role599_critic_fork import PARENT,ROOT,PERIODS,p,market_for
    from role601_open_wait import PINS
    spec=p.read(PARENT/'SPEC.json')
    p.verify_files(PARENT,{k:v for k,v in spec['files'].items()
                           if k.startswith(('data/','engine/')) or k=='SUPPORT_RECIPE.json'})
    m=market_for(PARENT,spec,p.read(ROOT/'model/61/bundle/RECIPE.json'))
    env=p.environment(m,p.read(PARENT/'RISK.json'),6,PERIODS['TRAIN'],.99)
    env.reset()
    sl=slice(env.bar,env.engine.last)
    ids=env.rows[sl][env.valid[sl]]
    ts=m.inputs.row_ts_ns[ids]
    assert len(ids)==24025 and np.all(np.diff(ts)>0)
    assert np.datetime64('2020','ns').astype(int)<=ts[0]<=ts[-1]<np.datetime64('2024','ns').astype(int)
    src=Path.home()/'.local/state/agent-multi/attribution600/actions-7.npz'
    assert p.file_sha(src)==PINS[7]
    with np.load(src) as f:
        a=f['native'][ids]
    weeks=(ts//86400000000000-3)//7
    SHARED=(env,ids,ts,a,np.searchsorted(weeks,weeks,side='right'))
    spans=[(int(x[0]),int(x[-1])+1) for x in np.array_split(np.arange(len(ids)),workers)]
    with mp.get_context('fork').Pool(workers) as pool:
        z=pd.DataFrame([r for rows in pool.map(shard,spans) for r in rows])
    env.reset()
    occupied=[]
    for i,act in enumerate(a):
        assert env.rows[env.bar]==ids[i]
        occupied.append(env.engine.pos is not None)
        env.step(int(act))
    ref=json.loads((DOC/'608_flat_disagreements/RESULT.json').read_text())['accounts']['7']
    assert len(env.engine.trades)==ref['trades'] and env.engine.balance-env.engine.cfg.capital==ref['net']
    z['baseline_occupied']=occupied
    z['baseline_signal']=a
    return z


def audit(z,dest):
    assert len(z)==24025 and z.utc_ns.is_unique and z.utc_ns.is_monotonic_increasing
    ref=pd.read_csv(DOC/'608_flat_disagreements/cases.csv')
    assert len(ref)==3648 and ref.utc_ns.is_unique
    x=ref.merge(z,on=['utc_ns','stop_utc_ns'],validate='one_to_one')
    assert len(x)==len(ref)
    for actor in ('7','19'):
        for k,name in enumerate(NAMES):
            s=x[x['action'+actor]==k]
            for old,new in [('filled','fill'),('order','first'),('total','net'),('later_trades','later_n')]:
                np.testing.assert_allclose(s[old+actor],s[name+'_'+new],atol=1e-7,rtol=0)
    assert not z.wait_fill.any()
    t=pd.to_datetime(z.utc_ns,utc=True)
    ends=pd.to_datetime(z.stop_utc_ns,utc=True)
    assert (t<=ends).all() and ends.max().year==2023 and t.min().year==2020
    both=(z.buy_fill==1)&(z.sell_fill==1)
    for name in NAMES[1:]:
        assert (z['adv_'+name].notna()==z[name+'_fill'].astype(bool)).all()
    g=z.loc[both].copy()
    values=g[[n+'_net' for n in NAMES]].to_numpy()
    costs=g[[n+'_cost' for n in NAMES]].to_numpy()
    def rank(v):
        ix=v.argmax(axis=1)
        gap=np.diff(np.sort(v,axis=1)[:,-2:],axis=1).ravel()
        return np.where(gap<.005,3,ix),gap
    best,gap=rank(values)
    g['winner']=np.array([*NAMES,'tie'])[best]
    g['gap']=gap
    g['sensitive']=(best!=3)&((rank(values-.25*costs)[0]!=best)|(rank(values+.25*costs)[0]!=best))
    z['winner']=g.winner.reindex(z.index)
    z['best_second_gap']=g.gap.reindex(z.index)
    z['year']=t.dt.year
    z['week']=t.dt.tz_localize(None).dt.to_period('W-SAT').astype(str)
    def summarize(d):
        counts=d.winner.value_counts()
        return dict(hours=len(d),executable=int(counts.sum()),**{k:int(counts.get(k,0)) for k in (*NAMES,'tie')})
    for col in ('year','week'):
        pd.DataFrame([{col:k,**summarize(d)} for k,d in z.groupby(col)]).to_csv(dest/(col+'.csv'),index=False)
    path=dest/'labels.csv.gz'
    z.to_csv(path,index=False,compression={'method':'gzip','mtime':0})
    result=dict(decision='dense_opening_labels_audited_no_training',**summarize(z),weeks=z.week.nunique(),
                one_side_only=int((z.buy_fill!=z.sell_fill).sum()),verified_608=len(x),
                executable_while_occupied=int(g.baseline_occupied.sum()),
                executable_while_flat_wait=int((~g.baseline_occupied & (g.baseline_signal==0)).sum()),
                mean_advantages=g[['adv_buy','adv_sell']].mean().to_dict(),
                margin_quantiles=g.gap.quantile([.1,.25,.5,.75,.9]).to_dict(),
                near_tie_1usd=int((gap<=1.).sum()),stress_changed=int(g.sensitive.sum()),
                file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (dest/'RESULT.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dest',type=Path)
    parser.add_argument('--workers',type=int,choices=range(1,17),default=4)
    args=parser.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    audit(generate(args.workers),args.dest)
