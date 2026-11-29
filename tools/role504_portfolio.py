"""Offline A/B replay for sealed major-FX proposals and proportional net marks."""
import argparse
import itertools
import math
from pathlib import Path

import pandas as pd

USD = {'EURUSD': -1, 'NZDUSD': -1, 'USDCHF': 1, 'USDJPY': 1}


def choose(rows, held, closed, balance, equity, cap, scale):
    used = sum(v[2] for v in held.values())
    exposure = sum(v[3] for v in held.values())
    options = []
    for r in sorted(rows, key=lambda r:r.asset):
        if r.asset in held or r.asset in closed or r.buy == r.sell or max(r.buy,r.sell)<=0:
            continue
        side = 1 if r.buy>r.sell else -1
        margin = balance*.10*r.weight*r.q*scale
        if margin>0:
            options.append((r.asset,side,margin,margin*r.leverage*USD[r.asset]*side,margin*max(r.buy,r.sell)))
    free = max(0.,min(.10*balance,equity)-used)
    best,score=(),0.
    for k in range(1,len(options)+1):
        for subset in itertools.combinations(options,k):
            if sum(o[2] for o in subset)>free+1e-8:continue
            net=exposure+sum(o[3] for o in subset)
            if cap is not None and abs(net)>max(abs(exposure),cap*equity)+1e-8:continue
            value=sum(o[4] for o in subset)
            if value>score: best,score=subset,value
    return best,options


def prepare(proposals,marks):
    cols=['t','known','weight','q','buy','sell','leverage']
    if not proposals[cols].map(math.isfinite).all().all() or (proposals.known>proposals.t).any():
        raise ValueError('invalid/as-yet unpublished proposal')
    if not (proposals[['weight','q']].ge(0)&proposals[['weight','q']].le(1)).all().all() or (proposals.leverage<=0).any():
        raise ValueError('invalid size')
    if not marks.net.map(math.isfinite).all() or not marks.final.isin([0,1]).all():
        raise ValueError('invalid trade marks')
    clock=[]
    for t,g in proposals.groupby('t',sort=True):
        if len(g)!=4 or set(g.asset)!=set(USD) or g.weight.sum()>1+1e-9:
            raise ValueError('invalid synchronized proposal snapshot')
        clock.append((t,list(g.itertuples(index=False))))
    if len(clock)<2:raise ValueError('empty replay')
    mi=marks.set_index(['origin','asset','side','t'])
    if not mi.index.is_unique:raise ValueError('duplicate mark')
    return clock,{k:(r.net,bool(r.final)) for k,r in zip(mi.index,mi.itertuples())}


def replay(clock,marks,cap=None,scale=1.):
    bal=10000.; held={}; curve=[]; orders=[]
    for t,rows in clock:
        floating=0.;closed=set()
        for asset,(origin,side,m,_) in list(held.items()):
            ret,final=marks[origin,asset,side,t]
            if final:
                bal+=ret*m
                del held[asset]
                closed.add(asset)
            else: floating+=ret*m
        eq=bal+floating
        if eq<=0 or bal<=0:raise ValueError('account requires liquidation')
        picks,opts=choose(rows,held,closed,bal,eq,cap,scale)
        allowed={o[0] for o in picks}
        base={o[0] for o in choose(rows,held,closed,bal,eq,None,scale)[0]} if cap is not None else allowed
        for asset,side,m,usd,_ in opts:
            reason='open' if asset in allowed else 'usd_veto' if asset in base else 'shared_margin'
            orders.append((t,asset,side,m,reason,asset in allowed))
            if asset not in allowed:continue
            ret,final=marks[t,asset,side,t]
            if final:raise ValueError('intra-origin exits not supported')
            held[asset]=(t,side,m,usd)
            eq+=m*ret
        if eq<=0:raise ValueError('account requires liquidation')
        curve.append((t,bal,eq,sum(p[2] for p in held.values())/eq,len(held)))
    if held:raise ValueError('open position at end of comparison')
    c=pd.DataFrame(curve,columns=['t','balance','equity','fraction','positions'])
    # Time-weighted margin as a fraction of NAV between successive snapshots.
    dt=c.t.diff().shift(-1).fillna(0)
    metrics=dict(return_pct=100*(bal/10000-1),
        max_dd_pct=100*(1-c.equity/c.equity.cummax().clip(lower=10000)).max(),
        mean_margin_frac=(c.fraction*dt).sum()/dt.sum(),orders=sum(o[-1] for o in orders))
    return metrics,c,pd.DataFrame(orders,columns=['t','asset','side','requested_margin','reason','admitted'])


def compare(p,m,out):
    clock,marks=prepare(p,m)
    a=replay(clock,marks); b=replay(clock,marks,cap=2.5)
    # Sizing can change the feasible subset. Check the achieved match, not just the scale.
    goal=b[0]['mean_margin_frac']
    left,right=0.,1.
    ctrl,scale=a,1.
    for _ in range(22):
        mid=(left+right)/2
        trial=replay(clock,marks,scale=mid); exposure=trial[0]['mean_margin_frac']
        if abs(exposure-goal)<abs(ctrl[0]['mean_margin_frac']-goal):ctrl,scale=trial,mid
        if exposure<goal:left=mid
        else:right=mid
        if abs(ctrl[0]['mean_margin_frac']-goal)<1e-7:break
    out.mkdir(parents=True,exist_ok=True)
    terminal={}
    for (t0,asset,side,t),(net,final) in marks.items():
        if not final:continue
        key=(t0,asset,side)
        if key in terminal:raise ValueError('multiple exits for proposal')
        terminal[key]=(t,net)
    records=[]
    for name,res,s in [('A',a,1.),('B',b,1.),('C',ctrl,scale)]:
        metrics,curve,orders=res
        # Retrospective attribution only; this mapping is never passed to choose().
        ends=[terminal[r.t,r.asset,r.side] for r in orders.itertuples()]
        orders['exit_t']=[v[0] for v in ends]
        orders['standalone_net_usd']=[v[1]*m for v,m in zip(ends,orders.requested_margin)]
        curve.to_csv(out/(name+'_equity.csv'),index=False)
        orders.to_csv(out/(name+'_decisions.csv'),index=False)
        gap=metrics['mean_margin_frac']-goal
        records.append(dict(arm=name,scale=s,**metrics,exposure_minus_B=gap,
                            exposure_matched=abs(gap)<=1e-6))
    pd.DataFrame(records).to_csv(out/'comparison.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('proposals','marks','out'):parser.add_argument(name,type=Path)
    args=parser.parse_args()
    compare(pd.read_csv(args.proposals),pd.read_csv(args.marks),args.out)
