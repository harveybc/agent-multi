"""Single flat intervention with native continuation, not a chained strategy."""
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from role610_dense import branch,NAMES
from role611_selector import DOC,action,head,write

SHARED=None


def replay(span):
    env,ids,ts,a,ends=SHARED
    rows=[]
    for panel in ('standard','native_flat'):
        env.reset()
        for i in range(span[1]):
            assert env.rows[env.bar]==ids[i]
            if i>=span[0] and env.engine.pos is None:
                stop=ends[i]
                row=dict(panel=panel,i=i,t=int(ts[i]),stop=int(ts[stop-1]),base=int(a[i]),balance=env.engine.balance)
                for cmd,name in enumerate(NAMES):
                    d=branch(env,ids,a,i,stop,cmd)
                    row.update({name+'_'+k:v for k,v in d.items()})
                rows.append(row)
            env.step(0 if panel=='standard' else int(a[i]))
    return rows


def score(g,pred,chosen):
    ix=g.i.to_numpy()
    base=g.base.to_numpy()
    sel=chosen[ix]
    index=np.arange(len(g))
    outcome={}
    for key in ('first','later','net'):
        v=g[[k+'_'+key for k in NAMES]].to_numpy()
        outcome[key]=v[index,sel]-v[index,base]
    np.testing.assert_allclose(outcome['first']+outcome['later'],outcome['net'],atol=1e-7,rtol=0)
    changed=sel!=base
    values=np.column_stack((np.zeros(len(ix)),pred[ix]))
    outcome['predicted']=values[index,sel]-values[index,base]
    def stat(mask):
        return dict(n=int(mask.sum()),**{k:float(v[mask].mean()) if mask.any() else None for k,v in outcome.items()})
    res={k:stat(mask) for k,mask in [('eligible',np.ones(len(ix),bool)),('changed',changed),
                ('adds',changed&(base==0)),('skips',changed&(sel==0)),('opposites',changed&(base!=0)&(sel!=0))]}
    for j,k in enumerate(NAMES[1:]):
        y=(g[k+'_net']-g.wait_net).to_numpy()
        yhat=pred[ix,j]
        res[k]=dict(observed=float(y.mean()),predicted=float(yhat.mean()),
                    rmse=float(np.mean((y-yhat)**2)**.5),zero_rmse=float(np.mean(y**2)**.5),
                    correlation=float(np.corrcoef(y,yhat)[0,1]))
    t=pd.to_datetime(g.t,utc=True)
    quarters=t.dt.quarter.to_numpy()
    res['quarters']={int(q):stat(quarters==q) for q in np.unique(quarters)}
    return res


def run(dest):
    global SHARED
    from role599_critic_fork import PARENT,ROOT,PERIODS,p,market_for
    from role601_open_wait import PINS
    from role605_sequential import simulate
    from app.frozen_actor_compaction import effective_actor
    from app.frozen_signal_masks import prepared_signals
    prev=DOC/'611_dense_selector'
    ref=p.read(prev/'RESULT.json')
    spec=p.read(PARENT/'SPEC.json')
    p.verify_files(PARENT,{k:v for k,v in spec['files'].items()
                           if k.startswith(('data/','engine/')) or k=='SUPPORT_RECIPE.json'})
    base=ROOT/'model/61/bundle'
    m=market_for(PARENT,spec,p.read(base/'RECIPE.json'))
    env=p.environment(m,p.read(PARENT/'RISK.json'),6,PERIODS['VALIDATION'],.99)
    env.reset()
    sl=slice(env.bar,env.engine.last)
    ids=env.rows[sl][env.valid[sl]]
    ts=m.inputs.row_ts_ns[ids]
    assert len(ts)==6207 and (pd.to_datetime(ts,utc=True).year==2024).all()
    f=Path.home()/'.local/state/agent-multi/attribution600/actions-7.npz'
    assert p.file_sha(f)==PINS[7]
    with np.load(f) as data:
        a=data['native'][ids]
    weeks=(ts//86400000000000-3)//7
    SHARED=(env,ids,ts,a,np.searchsorted(weeks,weeks,side='right'))
    spans=[(int(x[0]),int(x[-1])+1) for x in np.array_split(np.arange(len(ts)),6)]
    with mp.get_context('fork').Pool(6) as pool:
        z=pd.DataFrame([r for rows in pool.map(replay,spans) for r in rows])
    dest.mkdir(parents=True,exist_ok=True)
    assert len(z[z.panel=='standard'])==len(ids) and not z.duplicated(['panel','t']).any()
    # The unmodified branch must end at the actual native balance each week.
    env.reset()
    balances=[]
    for cmd in a:
        env.step(int(cmd))
        balances.append(env.engine.balance)
    n=z[z.panel=='native_flat']
    nets=n[[k+'_net' for k in NAMES]].to_numpy()
    np.testing.assert_allclose(n.balance+nets[np.arange(len(n)),n.base],np.array(balances)[np.searchsorted(ts,n.stop)],
                               atol=1e-7,rtol=0)
    assert (z.buy_fill==z.sell_fill).all() and not z.wait_fill.any()
    z.to_csv(dest/'branches.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    p.configure(7)
    torch.backends.cudnn.allow_tf32=False
    ck=Path.home()/'.local/state/agent-multi/forward606/7-native.pt'
    assert p.file_sha(ck)==ref['encoder']
    model,_=p.load_bundle(base,'cuda')
    model.load(ck)
    actor=effective_actor(model)
    chunks=[]
    with torch.inference_mode():
        for start in range(0,len(ids),256):
            ix=ids[start:start+256]
            v=actor.encoder({'features':torch.tensor(m.inputs.windows[ix],device='cuda')})
            np.testing.assert_array_equal(prepared_signals(actor.head(v).cpu().numpy())[0],a[start:start+len(ix)])
            chunks.append(v.cpu())
        features=torch.cat(chunks)
    out={}
    predictions=pd.DataFrame(dict(t=ts,base=a))
    for r in ref['runs']:
        key=f"{r['arm']}-{r['seed']}"
        c=r['history'][-1]
        path=prev/f"{key}-15000.npz"
        assert c['step']==15000 and p.file_sha(path)==c['sha256']
        h=head().eval()
        with np.load(path) as data:
            h.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files})
        with torch.inference_mode():
            pred=h(features).numpy()*ref['scale']
        sel=action(pred)
        for j,k in enumerate(NAMES[1:]):
            predictions[key+'_'+k]=pred[:,j]
        stats,_=simulate(env,ids,ts,sel,np.zeros_like(a),'native',position_actions=a)
        assert all(stats[k]==c['VALIDATION'][k] for k in ('net','trades','dd','gross','costs'))
        out[key]={panel:score(g,pred,sel) for panel,g in z[z.buy_fill==1].groupby('panel')}
        out[key]['chained_net']=stats['net']
    predictions.to_csv(dest/'predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    coverage={k:dict(hours=len(g),executable=int(g.buy_fill.sum())) for k,g in z.groupby('panel')}
    write(dest/'RESULT.json',dict(decision='single_open_validation_no_promotion',
          native_net=ref['references']['7/7']['VALIDATION']['net'],coverage=coverage,results=out))


if __name__=='__main__':
    run(Path(sys.argv[1]))
