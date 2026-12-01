"""Separate as-of decisions from execution observations; never calculate P&L."""
import argparse
from collections import defaultdict, deque
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role509_refit import sha
from tools.role521_chrono import session_day


H6 = 6*3600


def intents(origins, quote_seconds):
    """An order request at t may use market observations strictly before t only."""
    past = defaultdict(lambda: deque(maxlen=3))
    decisions = []
    previous = last_request = None
    for r in origins.itertuples():
        t = int(r.t)
        if previous is not None and t <= previous.t+60:
            raise ValueError("expected increasing, hourly origins")
        # Only now may the previous decision minute contribute to history.
        seen = quote_seconds[:np.searchsorted(quote_seconds,t)]
        def observed(stamp):
            idx = np.searchsorted(seen,stamp)
            return idx < len(seen) and seen[idx] == stamp
        if previous is not None and previous.allowed and observed(previous.t+60):
            past[(previous.block,previous.hour)].append(previous.score)
        hist = past[(r.block,r.hour)]
        busy = (last_request is not None and observed(last_request+60)
                and seen[-1]<last_request+H6)
        reason = ("calendar" if not r.allowed else "occupied" if busy else
                  "warmup" if len(hist)<3 else "above_history" if r.score>max(hist) else "below_or_tie")
        if reason=="above_history":
            last_request=t
        decisions.append((r.block,t,r.arm,r.score,"SELL" if reason=="above_history" else "NOP",reason))
        previous=r
    return pd.DataFrame(decisions,columns=["block","t","arm","score","intent","reason"])


def execution(t, ticks):
    """Quote evidence, not a fill confirmation from a broker."""
    i = np.searchsorted(ticks,t+60)
    if i==len(ticks) or ticks[i]!=t+60:
        return "no_entry_quote",None,None
    j = np.searchsorted(ticks,t+H6)
    if j==len(ticks):
        return "exit_unobserved",t+60,None
    return ("on_time" if ticks[j]==t+H6 else "late_exit"),t+60,int(ticks[j])


def run(report,cache,calendar,out):
    archive=pd.read_csv(out/"signals.csv.gz")
    legacy=pd.read_csv(report/"518_upstream/scores.csv.gz",usecols=["block","t","arm","score"])
    keys=["block","t","arm"]
    match=legacy.merge(archive,on=keys,how="left",validate="one_to_one")
    np.testing.assert_allclose(match.score_x,match.score_y,atol=1e-8,rtol=0)
    manifest=pd.read_csv(report/"511_paired/quote_manifest.csv")
    periods=json.loads(calendar.read_text())
    pieces=[]
    for r in manifest.query("asset=='USDJPY' and status==200 and 2020<=year<=2023").itertuples():
        if r.year==2023 and r.week>26:
            continue
        p=cache/f"USDJPY-{r.year}-{r.week}.csv.gz"
        if sha(p)!=r.sha256:
            raise ValueError(p)
        q=pd.read_csv(p,usecols=["DateTime","BidOpen","AskOpen"])
        valid=np.isfinite(q.BidOpen)&np.isfinite(q.AskOpen)&(q.BidOpen>0)&(q.AskOpen>=q.BidOpen)
        pieces.append(pd.to_datetime(q.loc[valid,"DateTime"],format="%m/%d/%Y %H:%M:%S.%f",utc=True)
                      .dt.as_unit("s").astype("int64").to_numpy())
    ticks=np.sort(np.concatenate(pieces))
    assert np.all(np.diff(ticks)>0)
    schedule=archive[["t"]].drop_duplicates().sort_values("t").copy()
    ts=pd.DatetimeIndex(pd.to_datetime(schedule.t,unit="s",utc=True))
    h=pd.Timedelta(hours=1)
    schedule["hour"]=ts.dayofweek*24+ts.hour
    span=np.zeros(len(ts),bool)
    for (_,op),(cl,_) in zip(periods,periods[1:]):
        span |= (ts>=pd.Timestamp(op)+12*h)&(ts+6*h<=pd.Timestamp(cl)-12*h)
    schedule["allowed"]=span & schedule.hour.between(33,99) & (session_day(ts+pd.Timedelta(minutes=1))==session_day(ts+6*h))
    decisions=pd.concat([intents(g.sort_values("t"),ticks) for _,g in
                         archive.merge(schedule,on="t",validate="many_to_one").groupby("arm")])
    assert len(decisions)==len(archive) and not decisions.duplicated(keys).any()
    decisions.to_csv(out/"decisions.csv.gz",index=False)
    # Observation is independent of whether an arm requested the opportunity.
    obs=schedule[schedule.allowed][["t"]].copy()
    obs[["quote_status","entry","exit"]]=[execution(t,ticks) for t in obs.t]
    for col in ["entry","exit"]:
        obs[col]=obs[col].astype("Int64")
    obs.to_csv(out/"quote_observations.csv.gz",index=False)
    orders=decisions[decisions.intent=="SELL"][keys].merge(obs,on="t",how="left",validate="many_to_one")
    assert orders.quote_status.notna().all()
    orders.to_csv(out/"simulated_execution.csv.gz",index=False)
    probe=decisions[decisions.t==1627614000].merge(obs,on="t",validate="many_to_one")
    assert len(probe)==4 and (probe.exit==1627635660).all()
    probe.to_csv(out/"witness.csv",index=False)
    print(len(schedule),len(decisions),len(match),abs(match.score_x-match.score_y).max(),
          obs.quote_status.value_counts().to_dict(),orders.quote_status.value_counts().to_dict())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("report","cache","calendar","out"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
