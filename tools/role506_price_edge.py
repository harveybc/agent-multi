"""Matched opportunity study. All edge metrics in bp of initial USD notional."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def cash(asset,b0,a0,b1,a1):
    m0=(b0+a0)/2;m1=(b1+a1)/2
    # For USD-base the trade P&L is in quote currency: buy USD at ask with
    # positive proceeds; sell USD at bid to fund a negative settlement.
    def usd(diff):
        return 1e4*diff/(np.where(diff>=0,a1,b1) if asset.startswith('USD') else m0)
    gross=1e4*(m1-m0)/(m1 if asset.startswith('USD') else m0)
    fee=2*(1+(1 if asset.startswith('USD') else m1/m0))
    return gross,usd(b1-a0),usd(b0-a1),fee


def read_quotes(asset,cache,manifest):
    tables=[]
    for z in manifest.query('asset==@asset').itertuples():
        file=cache/f'{asset}-{z.week}.csv.gz'
        assert hashlib.sha256(file.read_bytes()).hexdigest()==z.sha256
        frame=pd.read_csv(file,usecols=['DateTime','BidOpen','AskOpen'])
        if len(frame):tables.append(frame)
    q=pd.concat(tables).set_index('DateTime')
    q.index=pd.to_datetime(q.index,format='%m/%d/%Y %H:%M:%S.%f',utc=True)
    q=q.sort_index()
    if not q.index.is_unique:raise ValueError('ambiguous minute: '+asset)
    valid=np.isfinite(q).all(axis=1)&(q.AskOpen>=q.BidOpen)&(q.BidOpen>0)
    return q.loc[valid],int((~valid).sum())


def outcomes(asset,g,q,closures):
    g=g.sort_values('t').copy()
    ts=pd.DatetimeIndex(pd.to_datetime(g.t,unit='s',utc=True))
    assert ts.is_unique and ts.year.min()==ts.year.max()==2023
    entry=ts+pd.Timedelta(minutes=1);end=ts+pd.Timedelta(hours=6)
    # Market-hours comparisons do not use realized price, future label or quote availability.
    hours=(ts.dayofweek*24+ts.hour)
    session=(hours>=33)&(hours+6<=105)
    eligible=np.zeros(len(ts),bool)
    for (_,op),(stop,_) in zip(closures,closures[1:]):
        eligible |= (ts>=pd.Timestamp(op)+pd.Timedelta(hours=12))&(end<=pd.Timestamp(stop)-pd.Timedelta(hours=12))
    def rollover_day(x):
        ny=x.tz_convert('America/New_York').tz_localize(None)
        return (ny-pd.Timedelta(hours=17)).normalize()
    no_roll=rollover_day(entry)==rollover_day(end)
    avail=entry.isin(q.index)&end.isin(q.index)
    past=g.pred.abs().shift(1).rolling(168,min_periods=32).quantile(.75)
    g['strong']=g.pred.abs().ge(past)&past.notna()
    mask=session&eligible&no_roll&avail
    coverage=dict(asset=asset,predictions=len(g),session=int(session.sum()),
        calendar=int((session&eligible).sum()),no_roll=int((session&eligible&no_roll).sum()),
        missing=int((session&eligible&no_roll&~avail).sum()),evaluated=int(mask.sum()))
    g=g.loc[mask].copy();o=q.loc[entry[mask]];e=q.loc[end[mask]]
    g['gross_buy'],g['buy'],g['sell'],g['fee']=cash(asset,*[s.to_numpy() for s in (o.BidOpen,o.AskOpen,e.BidOpen,e.AskOpen)])
    g['week']=ts[mask].strftime('%G-%V');g['band']=ts[mask].hour//6
    return coverage,g


def score(g,arm):
    g=g.copy()
    act=np.sign(g.pred).astype(int)
    if arm=='strong':act=act.where(g.strong,0)
    g['act']=act;g['opens']=act.abs()
    g['gross']=act*g.gross_buy
    g['spread_net']=np.select([act>0,act<0],[g.buy,g.sell],0.)
    g['net']=g.spread_net-g.fee*g.opens
    g['hit']=(g.gross>0)&(act!=0)
    pb=(act>0).groupby([g.week,g.band]).transform('mean')
    ps=(act<0).groupby([g.week,g.band]).transform('mean')
    g['clock']=pb*(g.buy-g.fee)+ps*(g.sell-g.fee)
    g['adv']=g.net-g.clock
    weeks=g.groupby('week')[['opens','net','adv']].sum().to_numpy()
    reps=np.random.default_rng(506).choice(len(weeks),(5000,len(weeks)))
    v=weeks[reps].sum(axis=1);ci=np.quantile(v[:,1:]/v[:,:1],[.025,.975],axis=0)
    n=g.opens.sum()
    assert n>0
    return dict(arm=arm,eligible=len(g),n=n,buy=(act>0).sum(),sell=(act<0).sum(),
        hit_pct=100*g.hit.sum()/n,gross=g.gross.sum()/n,spread_net=g.spread_net.sum()/n,
        net=g.net.sum()/n,net_lo=ci[0,0],net_hi=ci[1,0],clock=g.clock.sum()/n,
        vs_clock=g.adv.sum()/n,clock_lo=ci[0,1],clock_hi=ci[1,1],weeks=len(weeks))


def verify_clock(asset,g,q,g10,eurbars):
    t=pd.DatetimeIndex(pd.to_datetime(g.t,unit='s',utc=True))
    if asset=='EURUSD':
        frame=pd.read_parquet(eurbars,columns=['timestamp','BidOpen'])
        price=frame.set_index('timestamp').BidOpen
        shift=np.zeros(len(t),dtype=int)
    else:
        folder=g10/asset.lower()
        assert json.loads((folder/'provenance.json').read_text())['source']=='HistData'
        frame=pd.read_parquet(folder/'1h.parquet',columns=['datetime','open'])
        price=frame.set_index('datetime').open
        # Empirical alignment of this specific archive in 2023, not a live
        # timezone rule. The vendor's fixed EST alone does not fit in summer.
        shift=np.array([5-int(x.dst().total_seconds()/3600) for x in t.tz_convert('Europe/London')])
    h=pd.Timedelta(hours=6)
    def moves(s,ts):return s.reindex(ts+h).to_numpy()-s.reindex(ts).to_numpy()
    local=moves(price,t)
    months=[]
    for m in sorted(set(t.month)):
        loc=t.month==m
        def corr(off):
            v=moves(q.BidOpen,t+pd.to_timedelta(off,unit='h'))
            valid=loc & np.isfinite(local) & np.isfinite(v)
            return np.corrcoef(local[valid],v[valid])[0,1],int(valid.sum())
        r0,_=corr(0);r,n=corr(shift)
        months.append(dict(asset=asset,month=m,offset_hours='/'.join(map(str,sorted(set(shift[loc])))),
                           pairs=n,r_nominal=r0,r_fixed5=corr(5)[0],r_corrected=r))
    if not all(v['pairs']>=25 and v['r_corrected']>.98 for v in months):raise ValueError(('clock_unresolved',months))
    return shift,months


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('pred','cache','manifest','closures','g10','eurbars','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    pred=pd.read_csv(a.pred)
    assert set(pred.asset)=={'USDCHF','USDJPY','NZDUSD','EURUSD'} and np.isfinite(pred.pred).all()
    manifest=pd.read_csv(a.manifest); coverage=[]; rows=[];clocks=[]
    for asset,g in pred.groupby('asset'):
        quotes,invalid=read_quotes(asset,a.cache,manifest)
        shift,monthly=verify_clock(asset,g,quotes,a.g10,a.eurbars)
        clocks.extend(monthly)
        actual=g.assign(t=g.t+shift*3600)
        cov,x=outcomes(asset,actual,quotes,json.loads(a.closures.read_text()))
        cov['invalid_quote_minutes_archive']=invalid
        coverage.append(cov)
        for arm in ('all','strong'):rows.append(dict(asset=asset,**score(x,arm)))
    pd.DataFrame(coverage).to_csv(a.out/'coverage.csv',index=False)
    pd.DataFrame(clocks).to_csv(a.out/'clocks.csv',index=False)
    pd.DataFrame(rows).to_csv(a.out/'metrics.csv',index=False)
