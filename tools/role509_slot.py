"""Chronological single-slot fixed-H6 diagnostic, unit notional, no forecast-based sizing."""
import numpy as np
import pandas as pd

from tools.role506_price_edge import cash


def trading_day(t):
    return (t.tz_convert("America/New_York").tz_localize(None)-pd.Timedelta(hours=17)).date()


def replay(asset,forecasts,q,closures,arm):
    hour=pd.Timedelta(hours=1);minute=pd.Timedelta(minutes=1)
    spans=[(pd.Timestamp(a[1])+12*hour,pd.Timestamp(b[0])-12*hour) for a,b in zip(closures,closures[1:])]
    f=forecasts.sort_values("t").copy()
    f["p75"]=f.pred.abs().shift().rolling(168,min_periods=32).quantile(.75)
    last_exit=None;ledger=[];busy=0;no_entry=0
    for row in f.itertuples():
        t=pd.Timestamp(row.t,unit="s",tz="UTC");entry=t+minute;target=t+6*hour
        side=int(np.sign(row.pred))
        if not side or (arm=="strong" and not abs(row.pred)>=row.p75):continue
        h=24*t.dayofweek+t.hour
        if not 33<=h<=99 or trading_day(entry)!=trading_day(target):continue
        span=next((s for s in spans if s[0]<=t and target<=s[1]),None)
        if span is None:continue
        if last_exit is not None and t<=last_exit:
            busy+=1
            continue
        if entry not in q.index:
            no_entry+=1
            continue
        # Order is already accepted. A missing quote at the scheduled exit
        # delays the liquidation; it cannot retroactively veto the entry.
        i=q.index.searchsorted(target)
        if i>=len(q):raise ValueError("open position at end of quote archive")
        ex=q.index[i]
        if ex>span[1] or trading_day(ex)!=trading_day(entry):
            raise ValueError("exit would require financing / out-of-session price")
        a=q.loc[entry];b=q.iloc[i]
        _,buy,sell,fee=cash(asset,a.BidOpen,a.AskOpen,b.BidOpen,b.AskOpen)
        ledger.append(dict(asset=asset,arm=arm,t=row.t,side=side,entry=str(entry),exit=str(ex),
                           delay_min=(ex-target)/minute,net=float((buy if side>0 else sell)-fee)))
        last_exit=ex
    d=pd.DataFrame(ledger)
    return dict(asset=asset,arm=arm,trades=len(d),buy=int((d.side>0).sum()) if len(d) else 0,
                sell=int((d.side<0).sum()) if len(d) else 0,busy=busy,missing_entry=no_entry,
                delayed_exits=int((d.delay_min>0).sum()) if len(d) else 0,
                net_bp_per_trade=d.net.mean() if len(d) else None,
                wins_pct=100*(d.net>0).mean() if len(d) else None),d
