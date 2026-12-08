"""Frozen side preferences on the native actor's actual entry clock."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

from role605_sequential import simulate
from role610_dense import branch,DOC


def directions(b,s,native):
    if not (np.isfinite(b).all() and np.isfinite(s).all() and np.isin(native,[1,2]).all()):
        raise ValueError('invalid side or score')
    return np.where(b>s,1,np.where(s>b,2,native))


def metrics(g):
    flipped=g.cmd!=g.base
    def avg(k):
        return float(g[k].mean()) if len(g) else None
    return dict(n=len(g),changed=int(flipped.sum()),buy=int((g.cmd==1).sum()),
                positive_flips=int((flipped & (g.top>0)).sum()),nonpositive_flips=int((flipped & (g.top<=0)).sum()),
                native=avg('native_first'),chosen=avg('chosen_first'),delta=avg('delta'),later=avg('later'),
                weekly=avg('weekly'),delta_changed=float(g.loc[flipped,'delta'].mean()) if flipped.any() else None)


def run(dest):
    from role599_critic_fork import PARENT,ROOT,PERIODS,p,market_for
    from role601_open_wait import PINS
    ref=p.read(DOC/'611_dense_selector/RESULT.json')
    spec=p.read(PARENT/'SPEC.json')
    p.verify_files(PARENT,{k:v for k,v in spec['files'].items()
                           if k.startswith(('data/','engine/')) or k=='SUPPORT_RECIPE.json'})
    market=market_for(PARENT,spec,p.read(ROOT/'model/61/bundle/RECIPE.json'))
    src=Path.home()/'.local/state/agent-multi/attribution600/actions-7.npz'
    assert p.file_sha(src)==PINS[7]
    with np.load(src) as f:
        stream=f['native']
    reports=[]; accounts=[]; ledgers=[]
    for tag,src in [('TRAIN','613_target_parts/train_scores.csv.gz'),('VALIDATION','612_single_open/predictions.csv.gz')]:
        e=p.environment(market,p.read(PARENT/'RISK.json'),6,PERIODS[tag],.99)
        e.reset()
        bars=np.flatnonzero(e.valid[e.bar:e.engine.last])+e.bar
        ids=e.rows[bars]
        t=market.inputs.row_ts_ns[ids]
        a=stream[ids]
        scores=pd.read_csv(DOC/src)
        np.testing.assert_array_equal(t,scores.t)
        np.testing.assert_array_equal(a,scores.base)
        zero=np.zeros_like(a)
        stats,_=simulate(e,ids,t,a,zero,'native',position_actions=a)
        native_book={v['entry_bar_abs']:v.copy() for v in e.engine.trades}
        reference=ref['references']['7/7'][tag]
        assert all(stats[k]==reference[k] for k in ('net','trades','gross','dd','costs'))
        eligible=np.isin(bars+1,list(native_book))
        assert eligible.sum()==len(native_book)==reference['trades']
        weeks=(t//86400000000000-3)//7
        ends=np.searchsorted(weeks,weeks,side='right')
        e.reset()
        rows=[]
        for i,act in enumerate(a):
            if eligible[i]:
                assert e.engine.pos is None and e.bar==bars[i]
                row=dict(t=int(t[i]),i=i,base=int(act),balance=e.engine.balance)
                for side,code in [('buy',1),('sell',2)]:
                    v=branch(e,ids,a,i,ends[i],code)
                    assert v['fill']
                    if code==act:
                        trade=native_book[e.bar+1]
                        assert trade['direction']==(1 if code==1 else -1)
                        np.testing.assert_allclose(v['first'],trade['net_usd'],atol=1e-7,rtol=0)
                    row.update({side+'_'+k:v[k] for k in ('first','later','net')})
                rows.append(row)
            e.step(int(act))
        base=pd.DataFrame(rows).merge(scores,on=['t','base'],validate='one_to_one')
        assert len(base)==len(native_book)
        base['quarter']=pd.to_datetime(base.t,utc=True).dt.tz_localize(None).dt.to_period('Q').astype(str)
        base['native_first']=np.where(base.base==1,base.buy_first,base.sell_first)
        np.testing.assert_allclose(base.native_first.sum(),stats['net'],atol=1e-7,rtol=0)
        if tag=='VALIDATION':
            old=pd.read_csv(DOC/'612_single_open/branches.csv.gz').query('panel=="native_flat" and base!=0 and buy_fill==1')
            np.testing.assert_array_equal(old.t,base.t)
            for k in ('buy_first','sell_first','buy_later','sell_later','buy_net','sell_net'):
                np.testing.assert_allclose(old[k],base[k],atol=1e-7,rtol=0)
        for name in ['native','mirror',*[f"{r['arm']}-{r['seed']}" for r in ref['runs']]]:
            g=base.copy()
            g['top']=np.nan
            if name in ('native','mirror'):
                g['cmd']=g.base if name=='native' else 3-g.base
            else:
                b,s=g[name+'_buy'],g[name+'_sell']
                g['cmd']=directions(b,s,g.base)
                g['top']=np.maximum(b,s)
            for k,d in [('first','delta'),('later','later'),('net','weekly')]:
                l,r=g['buy_'+k],g['sell_'+k]
                g[d]=np.where(g.cmd==1,l,r)-np.where(g.base==1,l,r)
            g['chosen_first']=g.native_first+g.delta
            np.testing.assert_allclose(g.weekly,g.delta+g.later,atol=1e-7,rtol=0)
            for block,v in [('period',g),*g.groupby('quarter'),('native_buy',g[g.base==1]),('native_sell',g[g.base==2])]:
                reports.append(dict(period=tag,head=name,block=block,**metrics(v)))
            ledgers.append(g[['t','base','balance','cmd','top','native_first','chosen_first','delta','later','weekly']].assign(period=tag,head=name))
            schedule=np.zeros_like(a)
            schedule[g.i]=g.cmd
            st,_=simulate(e,ids,t,schedule,zero,'native',position_actions=a)
            executed={v['entry_bar_abs']:v for v in e.engine.trades}
            assert set(executed)<=set(native_book)
            for k,cmd in zip(bars[g.i]+1,g.cmd):
                if k in executed:
                    assert executed[k]['direction']==(1 if cmd==1 else -1)
            if name=='native':
                assert executed==native_book
            accounts.append(dict(period=tag,head=name,openings=len(base),missed=len(base)-len(executed),
                                 **{k:st[k] for k in ('trades','net','ret','dd','gross','costs')}))
    dest.mkdir(parents=True,exist_ok=True)
    pd.concat(ledgers).to_csv(dest/'orders.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    summary=pd.DataFrame(reports)
    summary.to_csv(dest/'paired.csv',index=False)
    (dest/'RESULT.json').write_text(json.dumps(dict(decision='native_entry_side_diagnostic_no_promotion',
        accounts=accounts,paired=summary.query('block=="period"').drop(columns='delta_changed').to_dict('records')),
        allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]))
