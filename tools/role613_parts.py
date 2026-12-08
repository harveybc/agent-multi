"""Component association of the frozen total opening score, by origin quarter."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from role611_selector import DOC, action, head, write


def association(pred,first,later):
    y=first+later
    sd=pred.std()
    if not sd>0 or not y.std()>0:
        raise ValueError('constant score or target')
    std=(pred-pred.mean())/sd
    slopes=[float(np.mean(std*v)) for v in (first,later,y)]
    np.testing.assert_allclose(slopes[0]+slopes[1],slopes[2],atol=1e-8)
    return dict(n=len(y),first=slopes[0],later=slopes[1],total=slopes[2],
                corr=slopes[2]/y.std(),rmse=np.mean((pred-y)**2)**.5,
                zero_rmse=np.mean(y**2)**.5)


def train_predictions(z,ref):
    from role599_critic_fork import PARENT,ROOT,p,market_for
    from role601_open_wait import PINS
    from app.frozen_actor_compaction import effective_actor
    from app.frozen_signal_masks import prepared_signals
    p.configure(7)
    torch.backends.cudnn.allow_tf32=False
    bundle=ROOT/'model/61/bundle'
    spec=p.read(PARENT/'SPEC.json')
    p.verify_files(PARENT,{k:v for k,v in spec['files'].items()
                           if k.startswith(('data/','engine/')) or k=='SUPPORT_RECIPE.json'})
    m=market_for(PARENT,spec,p.read(bundle/'RECIPE.json'))
    ids=z.input_row.to_numpy()
    np.testing.assert_array_equal(m.inputs.row_ts_ns[ids],z.t)
    assert m.inputs.valid[ids].all() and (pd.to_datetime(z.t,utc=True).dt.year<2024).all()
    ck=Path.home()/'.local/state/agent-multi/forward606/7-native.pt'
    assert p.file_sha(ck)==ref['encoder']
    path=Path.home()/'.local/state/agent-multi/attribution600/actions-7.npz'
    assert p.file_sha(path)==PINS[7]
    with np.load(path) as f:
        np.testing.assert_array_equal(f['native'][ids],z.base)
    model,_=p.load_bundle(bundle,'cuda')
    model.load(ck)
    actor=effective_actor(model)
    pred=pd.DataFrame(dict(t=z.t,base=z.base))
    with torch.inference_mode():
        chunks=[]
        for i in range(0,len(ids),256):
            features=torch.tensor(m.inputs.windows[ids[i:i+256]],device='cuda')
            emb=actor.encoder({'features':features})
            np.testing.assert_array_equal(prepared_signals(actor.head(emb).cpu().numpy())[0],z.base.iloc[i:i+256])
            chunks.append(emb.cpu())
        x=torch.cat(chunks)
        for run in ref['runs']:
            key=f"{run['arm']}-{run['seed']}"
            check=run['history'][-1]
            weights=DOC/f'611_dense_selector/{key}-15000.npz'
            assert check['step']==15000 and p.file_sha(weights)==check['sha256']
            net=head().eval()
            with np.load(weights) as f:
                net.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
            v=net(x).numpy()*ref['scale']
            mask=z.buy_fill.astype(bool)
            if run['arm']=='flat':
                mask &= ~z.baseline_occupied
            assert mask.sum()==run['unique_train']
            y=z.loc[mask,['adv_buy','adv_sell']].to_numpy()
            np.testing.assert_allclose(np.mean((v[mask]-y)**2)**.5,check['train_rmse_usd'],rtol=1e-6)
            pred[key+'_buy'],pred[key+'_sell']=v.T
    return pred


def run(dest):
    import json
    import hashlib
    ref=json.loads((DOC/'611_dense_selector/RESULT.json').read_text())
    src=DOC/'610_dense_openings/labels.csv.gz'
    assert hashlib.sha256(src.read_bytes()).hexdigest()==ref['labels']
    train=pd.read_csv(src).rename(columns={'utc_ns':'t','baseline_signal':'base'})
    train['flat']=~train.baseline_occupied
    pred=train_predictions(train,ref)
    valdir=DOC/'612_single_open'
    old=json.loads((valdir/'RESULT.json').read_text())['results']
    v=pd.read_csv(valdir/'branches.csv.gz')
    val=v[v.panel=='standard'].copy()
    val['flat']=val.t.isin(v.loc[v.panel=='native_flat','t'])
    vp=pd.read_csv(valdir/'predictions.csv.gz')
    assoc=[];adds=[]
    for tag,data,preds in [('TRAIN',train,pred),('VALIDATION',val,vp)]:
        g=data.merge(preds,on=['t','base'],validate='one_to_one')
        assert len(g)==len(data)==len(preds)
        np.testing.assert_array_equal(g.buy_fill,g.sell_fill)
        g=g.loc[g.buy_fill==1].copy()
        g['quarter']=pd.to_datetime(g.t,utc=True).dt.tz_localize(None).dt.to_period('Q').astype(str)
        assert len(g)==(19197 if tag=='TRAIN' else 4912)
        for support,s in [('all',g),('flat',g[g.flat])]:
            for block,d in [('period',s),*s.groupby('quarter')]:
                for key in old:
                    meta=dict(period=tag,support=support,block=block,head=key)
                    scores=d[[key+'_buy',key+'_sell']].to_numpy()
                    sides=action(scores)
                    include=(d.base.to_numpy()==0)&(sides!=0)
                    realized={}
                    for j,side in enumerate(('buy','sell')):
                        vals={k:(d[side+'_'+k]-d['wait_'+k]).to_numpy() for k in ('first','later','net')}
                        np.testing.assert_allclose(vals['first']+vals['later'],vals['net'],atol=1e-7,rtol=0)
                        res=association(scores[:,j],vals['first'],vals['later'])
                        assoc.append(dict(**meta,side=side,**res))
                        if tag=='VALIDATION' and support=='all' and block=='period':
                            np.testing.assert_allclose(res['rmse'],old[key]['standard'][side]['rmse'])
                        for k in vals:
                            realized.setdefault(k,[]).append(vals[k])
                    n=int(include.sum())
                    row=dict(**meta,n=n,predicted=float(scores[include].max(1).mean()) if n else None)
                    for k,vs in realized.items():
                        row[k]=float(np.column_stack(vs)[include,sides[include]-1].mean()) if n else None
                    if tag=='VALIDATION' and support=='all' and block=='period':
                        check=old[key]['standard']['adds']
                        assert n==check['n']
                        np.testing.assert_allclose([row[k] for k in ('first','later','net','predicted')],
                                                   [check[k] for k in ('first','later','net','predicted')],atol=1e-6)
                    adds.append(row)
    dest.mkdir(parents=True,exist_ok=True)
    pred.to_csv(dest/'train_scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    a,b=pd.DataFrame(assoc),pd.DataFrame(adds)
    a.to_csv(dest/'association.csv',index=False)
    b.to_csv(dest/'added_opens.csv',index=False)
    summary={}
    for (tag,support),g in a[a.block=='period'].groupby(['period','support']):
        h=b[(b.period==tag)&(b.support==support)&(b.block=='period')]
        summary[tag+'/'+support]=dict(association=g[['first','later','total','corr']].mean().to_dict(),
                                      added=h[['first','later','net','predicted']].mean().to_dict())
    write(dest/'RESULT.json',dict(decision='target_parts_diagnostic_no_promotion',
                                  summary=summary,train_rmse_checks=6,validation_adds_checks=6))


if __name__=='__main__':
    run(Path(sys.argv[1]))
