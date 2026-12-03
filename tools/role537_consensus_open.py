"""USDJPY historical, fixed-nominal entry test; no training or broker access."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from tools.role506_price_edge import cash
from tools.role521_chrono import session_day
from tools.role532_paired_e2e import ROOT, SEEDS, configure, network, predict, sha

OUT = ROOT/"537_consensus_open"
CACHE = Path("/var/tmp/role511-quotes")
CAL = Path("/var/tmp/real-sac-probe-20261031/data/closures.json")
BASE = Path.home()/".local/share/agent-multi"


def agree(p):
    assert np.isfinite(p).all()
    return (p>0).all(axis=1).astype(int)-(p<0).all(axis=1).astype(int)


def signals():
    a = configure(SimpleNamespace(runtime=Path("/var/tmp/sac399-series/runtime"),
        jobs=BASE/"experiments/509-refit-v2",models=BASE/"experiments/512-usdjpy",
        data=BASE/"datasets/option3-clock-v2-508/usdjpy.npz",out=OUT,device="cpu"))
    assert sha(CAL)=="71078e8f9a95c4438405a9fa3dafdffdc0f44183bbf27ba828168c18065e8350"
    slots = pd.date_range("2022-01-01 09:00","2022-12-31 09:00",freq="D",tz="UTC")
    slots = slots[slots.weekday.isin([1,2,3])]
    h = pd.Timedelta(hours=1)
    ranges = json.loads(CAL.read_text())
    ok = np.zeros(len(slots),bool)
    for (_,op),(cl,_) in zip(ranges,ranges[1:]):
        ok |= (slots>=pd.Timestamp(op)+12*h)&(slots+7*h<=pd.Timestamp(cl)-12*h)
    ok &= session_day(slots+pd.Timedelta(minutes=1))==session_day(slots+7*h)
    df = pd.DataFrame(dict(t=slots.as_unit("s").asi8,calendar=ok))
    with np.load(a.data) as d:
        tt = d["ts"]
        ix = pd.Index(tt).get_indexer(slots.as_unit("ns").asi8)
        available = (ix>=0)&d["input_ok"][ix.clip(min=0)]
        df["input_ok"] = available
        cols = [d["names"].tolist().index(c) for c in a.recipe["list"]["columns"]]
        x = torch.from_numpy(np.ascontiguousarray(d["windows"][ix[available]][:,:,cols]))
        assert x.shape==(available.sum(),13,66) and torch.isfinite(x).all()
    ref = pd.read_csv(ROOT/"534_matched_encoder/runs.csv").set_index(["arm","seed"])
    names = []
    for seed in SEEDS:
        path = ROOT/f"532_paired_e2e/{seed}_66/champion.pt"
        assert sha(path)==ref.loc[("full",seed),"sha256"]
        net = network(a,66,seed)
        net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["net"])
        col = f"s{seed}"
        df.loc[available,col] = predict(net,x,a).numpy()
        names.append(col)
    df["intent"] = "unavailable"
    df.loc[~ok,"intent"] = "calendar"
    use = available & ok
    df.loc[use,"intent"] = np.array(["SELL","NOP","BUY"])[agree(df.loc[use,names].to_numpy())+1]
    df.to_csv(OUT/"signals.csv",index=False)
    return df


def settle(df):
    manifest = pd.read_csv(ROOT/"511_paired/quote_manifest.csv")
    parts = []
    for r in manifest.query("asset=='USDJPY' and year==2022 and status==200").itertuples():
        path = CACHE/f"USDJPY-2022-{r.week}.csv.gz"
        assert sha(path)==r.sha256
        parts.append(pd.read_csv(path,usecols=["DateTime","BidOpen","AskOpen"]))
    q = pd.concat(parts)
    q.index = pd.to_datetime(q.pop("DateTime"),format="%m/%d/%Y %H:%M:%S.%f",utc=True)
    q = q[np.isfinite(q).all(axis=1)&(q.BidOpen>0)&(q.AskOpen>=q.BidOpen)].sort_index()
    idx = q.index.as_unit("s").asi8
    assert q.index.is_unique
    v = df[df.intent.isin(["BUY","SELL","NOP"])][["t","intent"]].copy()
    i = np.searchsorted(idx,v.t+60)
    j = np.searchsorted(idx,v.t+21600)
    filed = (i<len(idx))&(idx[i.clip(max=len(idx)-1)]==v.t+60)
    v.loc[~filed].to_csv(OUT/"no_entry_quote.csv",index=False)
    assert (j[filed]<len(idx)).all(), "missing exit"
    v = v[filed].copy()
    e,z = q.iloc[i[filed]], q.iloc[j[filed]]
    v["exit"] = z.index.as_unit("s").asi8
    v["seconds"] = v.exit-(v.t+60)
    assert (z.index<=e.index+pd.Timedelta(hours=7)-pd.Timedelta(minutes=1)).all()
    assert (session_day(e.index)==session_day(z.index)).all()
    assert (v.t.to_numpy()[1:]>v.exit.to_numpy()[:-1]).all()
    v["b0"],v["a0"],v["b1"],v["a1"] = [s.to_numpy() for s in (e.BidOpen,e.AskOpen,z.BidOpen,z.AskOpen)]
    gross,buy,sell,_ = cash("USDJPY",v.b0,v.a0,v.b1,v.a1)
    v["buy"],v["sell"] = buy-.8,sell-.8
    v["side"] = v.intent.map(dict(BUY=1,SELL=-1,NOP=0))
    v["gross"] = gross*v.side
    v["net"] = np.select([v.side==1,v.side==-1],[v.buy,v.sell])
    dates = pd.to_datetime(v.t,unit="s",utc=True)
    v["half"],v["day"],v["week"] = 1+(dates.dt.month>6).astype(int),dates.dt.weekday,dates.dt.isocalendar().week
    v.to_csv(OUT/"slots.csv",index=False)
    return v


def compare(v):
    rng = np.random.default_rng(537)
    clocks = np.zeros(4096)
    for _,g in v.groupby(["half","day","seconds"]):
        sides = rng.permuted(np.tile(g.side.to_numpy(),(4096,1)),axis=1)
        clocks += np.select([sides==1,sides==-1],[g.buy.to_numpy(),g.sell.to_numpy()]).sum(axis=1)
    pd.DataFrame(dict(clock=np.arange(len(clocks)),net=clocks)).to_csv(OUT/"clocks.csv",index=False)
    trades = v[v.side!=0]
    def stats(g):
        equity = np.r_[10000,10000+g.net.cumsum().to_numpy()]
        peak = np.maximum.accumulate(equity)
        return dict(trades=len(g),buys=int((g.side==1).sum()),wins=int((g.net>0).sum()),
            gross=g.gross.sum(),net=g.net.sum(),net_4bp=g.net.sum()-3.2*len(g),
            dd_usd=float((peak-equity).max()),dd_pct=float((100*(peak-equity)/peak).max()))
    weeks = pd.date_range("2022-01-04","2022-12-27",freq="7D")
    boot = np.zeros(10000)
    for half,g in v.groupby("half"):
        calendar = weeks[(weeks.month<=6)==(half==1)].isocalendar().week
        # The June/July boundary falls on a Friday, outside our decision clock.
        a = g.groupby("week").net.sum().reindex(calendar,fill_value=0).to_numpy()
        assert np.isclose(a.sum(),g.net.sum())
        boot += a[rng.integers(len(a),size=(10000,len(a)))].sum(axis=1)
    ci = np.quantile(boot,[.025,.975])
    h = {str(i):stats(trades[trades.half==i]) for i in (1,2)}
    result = dict(total=stats(trades),halves=h,by_side={k:stats(trades[trades.intent==k]) for k in ("BUY","SELL")},
        ci=ci.tolist(),clock_median=float(np.median(clocks)),clock_p95=float(np.quantile(clocks,.95)),
        clocks_ge=int((clocks>=trades.net.sum()).sum()),distinct_clocks=int(len(np.unique(clocks))),
        passes=bool(all(b["net"]>0 for b in h.values()) and ci[0]>0 and trades.net.sum()>np.quantile(clocks,.95)))
    (OUT/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    compare(settle(signals()))
