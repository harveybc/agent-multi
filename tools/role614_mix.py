"""Fixed TRAIN cells for the change in first-order net of additional openings."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

from role603_clock import HOUR,volatility

DOC=Path(__file__).resolve().parents[1]/'docs/work_plan'
KEY=['side','score_bin','vol_bin']


def vol_clock():
    from role599_critic_fork import ROOT,PARENT,PERIODS,p,market_for
    spec=p.read(PARENT/'SPEC.json')
    p.verify_files(PARENT,{k:v for k,v in spec['files'].items()
                           if k.startswith(('data/','engine/')) or k=='SUPPORT_RECIPE.json'})
    m=market_for(PARENT,spec,p.read(ROOT/'model/61/bundle/RECIPE.json'))
    # Keep the trailing history continuous across the TRAIN/validation boundary.
    e=p.environment(m,p.read(PARENT/'RISK.json'),6,[PERIODS['TRAIN'][0],PERIODS['VALIDATION'][1]],.99)
    e.reset()
    bars=np.arange(e.bar,e.engine.last)[e.valid[e.bar:e.engine.last]]
    t=e.engine.v[bars]+HOUR
    np.testing.assert_array_equal(t,m.inputs.row_ts_ns[e.rows[bars]])
    return pd.Series(volatility(e.engine.v,e.engine.c)[bars],index=t)


def opportunities():
    from role611_selector import action
    vol=vol_clock()
    tr=pd.read_csv(DOC/'610_dense_openings/labels.csv.gz').rename(columns={'utc_ns':'t','baseline_signal':'base'})
    va=pd.read_csv(DOC/'612_single_open/branches.csv.gz').query('panel=="standard"')
    old=pd.read_csv(DOC/'613_target_parts/added_opens.csv').query('support=="all" and block=="period"')
    groups=[]
    for tag,z,file in [('TRAIN',tr,DOC/'613_target_parts/train_scores.csv.gz'),
                       ('VALIDATION',va,DOC/'612_single_open/predictions.csv.gz')]:
        pred=pd.read_csv(file)
        g=z.merge(pred,on=['t','base'],validate='one_to_one')
        assert len(g)==len(z)==len(pred) and g.t.isin(vol.index).all()
        g=g[(g.buy_fill==1)&(g.sell_fill==1)&(g.base==0)].copy()
        for head in sorted(old['head'].unique()):
            scores=g[[head+'_buy',head+'_sell']].to_numpy()
            side=action(scores)
            use=side!=0
            v=g.loc[use]
            group=pd.DataFrame(dict(period=tag,head=head,t=v.t,side=side[use],score=scores[use].max(1),
                         vol=vol.loc[v.t].to_numpy(),week=(v.t//(24*HOUR)-3)//7,
                         net=np.where(side[use]==1,v.buy_first,v.sell_first)-v.wait_first))
            ref=old[(old.period==tag)&(old['head']==head)].iloc[0]
            assert len(group)==ref.n
            np.testing.assert_allclose(group.net.mean(),ref['first'],atol=1e-7,rtol=0)
            groups.append(group)
    return pd.concat(groups,ignore_index=True)


def assign_bins(values,edges):
    if not np.all(np.diff(edges)>0):
        raise ValueError('collapsed TRAIN quantiles')
    return np.where(np.isfinite(values)&(values>=edges[0])&(values<=edges[-1]),
                    np.searchsorted(edges[1:-1],values,side='right'),-1)


def decompose(cells):
    p=cells.n_t/cells.n_t.sum()
    q=cells.n_v/cells.n_v.sum()
    a,b=cells.mean_t,cells.mean_v
    t,v=p@a,q@b
    mix=(q-p)@((a+b)/2)
    within=((q+p)/2)@(b-a)
    np.testing.assert_allclose(v-t,mix+within,rtol=0,atol=1e-9)
    return dict(train=t,validation=v,delta=v-t,mix=mix,within=within,train_at_val_mix=q@a,
                val_at_train_mix=p@b)


def run(dest):
    frame=opportunities()
    dest.mkdir(parents=True,exist_ok=True)
    edges_out=[]; cells_out=[]; results=[]
    for bins in (4,3,5):
        for head,group in frame.groupby('head'):
            parts=[]
            for side,g in group.groupby('side'):
                g=g.copy()
                train=g[g.period=='TRAIN'].dropna(subset=['vol','score'])
                for col in ('score','vol'):
                    edges=train[col].quantile(np.linspace(0,1,bins+1)).to_numpy()
                    g[col+'_bin']=assign_bins(g[col].to_numpy(),edges)
                    edges_out.extend(dict(bins=bins,head=head,side=side,variable=col,edge=i,value=v)
                                     for i,v in enumerate(edges))
                parts.append(g)
            item=pd.concat(parts)
            inside=(item.vol_bin>=0)&(item.score_bin>=0)
            c=item[inside].groupby([*KEY,'period']).agg(n=('t','size'),weeks=('week','nunique'),
                                                       mean=('net','mean')).unstack('period')
            c.columns=[k+('_t' if tag=='TRAIN' else '_v') for k,tag in c.columns]
            c['used']=(c.n_t>=10)&(c.n_v>=10)&(c.weeks_t>=5)&(c.weeks_v>=5)
            c=c.reset_index()
            cells_out.append(c.assign(bins=bins,head=head))
            kept=c[c.used]
            assert len(kept)
            record=dict(bins=bins,head=head,cells=len(kept),**decompose(kept))
            item=item.merge(c[KEY+['used']],on=KEY,how='left',validate='many_to_one')
            for tag,suffix in [('TRAIN','t'),('VALIDATION','v')]:
                allrows=item[item.period==tag]
                mask=allrows.used.eq(True)
                record.update({f'n_{suffix}':len(allrows),f'kept_{suffix}':int(mask.sum()),
                               f'coverage_{suffix}':mask.mean(),f'full_{suffix}':allrows.net.mean(),
                               f'excluded_{suffix}':allrows.loc[~mask,'net'].mean(),
                               f'outside_range_{suffix}':int(((allrows.vol_bin<0)|(allrows.score_bin<0)).sum())})
            results.append(record)
    pd.DataFrame(edges_out).to_csv(dest/'train_edges.csv',index=False)
    pd.concat(cells_out).to_csv(dest/'cells.csv',index=False)
    r=pd.DataFrame(results)
    r.to_csv(dest/'heads.csv',index=False)
    fields=['train','validation','delta','mix','within','train_at_val_mix','val_at_train_mix',
            'coverage_t','coverage_v','full_t','full_v']
    summary=r.groupby('bins')[fields].mean().to_dict('index')
    (dest/'RESULT.json').write_text(json.dumps(dict(decision='within_cell_train_validation_diagnostic_no_promotion',
            primary_bins=4,summary=summary),allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]))
