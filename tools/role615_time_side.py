"""Exact expectation of within-stratum permutations of the frozen commands."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from role614_mix import DOC,assign_bins,vol_clock
from role611_selector import action


def cells(frame):
    """Dollar sums, not per-cell means: later aggregation weights each order once."""
    g=frame.copy()
    chosen=g.cmd!=0
    buy=g.cmd==1
    sell=g.cmd==2
    g=g.assign(n=1,orders=chosen.astype(int),buys=buy.astype(int),sells=sell.astype(int),
               selected_buy=chosen*g.b,selected_sell=chosen*g.s,
               observed=buy*g.b+sell*g.s,mirror=buy*g.s+sell*g.b)
    totals=['n','orders','buys','sells','b','s','selected_buy','selected_sell','observed','mirror']
    c=g.groupby(['quarter','clock','band'],as_index=False)[totals].sum()
    c['blind']=(c.buys*c.b+c.sells*c.s)/c.n
    c['time_fixed']=(c.buys*c.selected_buy+c.sells*c.selected_sell)/c.orders.clip(lower=1)
    c['timing']=c.time_fixed-c.blind
    c['direction']=c.observed-c.time_fixed
    c['time_support']=np.where(c.n>c.orders,c.orders,0)
    c['side_support']=np.where((c.buys>0)&(c.sells>0),c.orders,0)
    np.testing.assert_allclose(c.loc[c.time_support==0,'timing'],0,atol=1e-8)
    np.testing.assert_allclose(c.loc[c.side_support==0,'direction'],0,atol=1e-8)
    return c


def summarize(c):
    k=c.orders.sum()
    values={col:float(c[col].sum()/k) for col in ('observed','blind','time_fixed','timing','direction','mirror')}
    values.update(excess=values['observed']-values['blind'],vs_mirror=values['observed']-values['mirror'])
    np.testing.assert_allclose(values['timing']+values['direction'],values['excess'],atol=1e-8)
    return dict(n=int(c.n.sum()),orders=int(k),buys=int(c.buys.sum()),sells=int(c.sells.sum()),
                time_support=float(c.time_support.sum()/k),side_support=float(c.side_support.sum()/k),**values)


def run(dest):
    clock=vol_clock()
    tr=pd.read_csv(DOC/'610_dense_openings/labels.csv.gz').rename(columns={'utc_ns':'t','baseline_signal':'base'})
    va=pd.read_csv(DOC/'612_single_open/branches.csv.gz').query('panel=="standard"')
    ref=pd.read_csv(DOC/'613_target_parts/added_opens.csv').query('support=="all" and block=="period"')
    rows=[]; ledgers=[]; edges_out={}
    for tag,labels,src in [('TRAIN',tr,DOC/'613_target_parts/train_scores.csv.gz'),
                           ('VALIDATION',va,DOC/'612_single_open/predictions.csv.gz')]:
        scores=pd.read_csv(src)
        g=labels.merge(scores,on=['t','base'],validate='one_to_one')
        assert len(g)==len(scores)==len(labels)
        g=g[(g.base==0)&(g.buy_fill==1)&(g.sell_fill==1)].copy()
        g['vol']=clock.loc[g.t].to_numpy()
        tm=pd.to_datetime(g.t,utc=True)
        g['quarter']=tm.dt.tz_localize(None).dt.to_period('Q').astype(str)
        g['clock']=tm.dt.dayofweek*24+tm.dt.hour
        g['b']=g.buy_first-g.wait_first
        g['s']=g.sell_first-g.wait_first
        for bins in (4,3,5):
            if tag=='TRAIN':
                edges_out[bins]=np.quantile(g.loc[np.isfinite(g.vol),'vol'],np.linspace(0,1,bins+1)).tolist()
            g['band']=assign_bins(g.vol.to_numpy(),np.array(edges_out[bins]))
            for hd in sorted(ref['head'].unique()):
                g['cmd']=action(g[[hd+'_buy',hd+'_sell']].to_numpy())
                sel=g[g.cmd!=0]
                rr=ref[(ref['head']==hd)&(ref.period==tag)].iloc[0]
                assert len(sel)==rr.n
                np.testing.assert_allclose(np.where(sel.cmd==1,sel.b,sel.s).mean(),rr['first'],atol=1e-7)
                c=cells(g[g.band>=0])
                if bins==4:
                    ledgers.append(c.assign(head=hd,period=tag))
                for block,d in [('period',c),*c.groupby('quarter')]:
                    elig=g if block=='period' else g[g.quarter==block]
                    rows.append(dict(bins=bins,period=tag,head=hd,block=block,
                                     excluded_orders=int(((elig.band<0)&(elig.cmd!=0)).sum()),
                                     excluded_hours=int((elig.band<0).sum()),**summarize(d)))
    dest.mkdir(exist_ok=True,parents=True)
    pd.concat(ledgers).to_csv(dest/'cells.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    data=pd.DataFrame(rows)
    data.to_csv(dest/'heads.csv',index=False)
    summary={str(bins):g.groupby('period')[['observed','blind','time_fixed','timing','direction','excess',
              'mirror','vs_mirror','time_support','side_support']].mean().to_dict('index')
             for bins,g in data[data.block=='period'].groupby('bins')}
    (dest/'RESULT.json').write_text(json.dumps(dict(decision='time_side_diagnostic_no_promotion',
                primary_bins=4,edges=edges_out,summary=summary),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]))
