"""Reconstruct post-entry clocks on the fixed role551 positions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role461_seasonal_account import exit_signal
from tools.role550_execution_years import FULL, H, NS, OUT as Y550, REF, ROOT
from tools.role550_execution_years import cost_arrays, digest, forecasts, load
from tools.role551_exit_slot import OUT as Y551

OUT = ROOT/"552_exit_clock"


def trace(row, data, spread, paths, policy):
    t, op, _, _, close, atr = data[:6]
    s = row.side
    start = row.entry_index
    windows = fresh = reported = projected_stop = 0
    first_fire = horizon = -1
    for i in range(start+1, row.exit_index+1):
        ex = op[i] + (spread[i] if s<0 else 0.)
        if t[i]>=data[9][start] or s*(ex-row.sl)<=0 or s*(ex-row.tp)>=0:
            assert i == row.exit_index
            break
        windows += 1
        if t[i]-t[i-1]!=NS:
            continue
        fresh += 1
        pred = paths[i-1]
        if not np.isfinite(pred).any():
            continue
        assert np.isfinite(pred).all() and np.isfinite(atr[i-1])
        reported += 1
        cur = close[i-1]+(spread[i-1] if s<0 else 0.)
        signal = exit_signal(s,cur,row.sl,row.tp,pred,atr[i-1],policy)
        stop = s*(row.sl-cur)
        stop += min(policy["early_margin_atr"]*atr[i-1], max(-stop,0.))
        projected_stop += int(np.any(s*pred<=stop))
        crosses = np.flatnonzero((s*pred<=stop)|(s*pred>=s*(row.tp-cur)))
        fires = len(crosses)>0 and s*pred[crosses[0]]<=stop
        assert bool(fires) == (signal=="early_sl")
        if fires:
            first_fire, horizon = i, int(H[crosses[0]])
            break
    assert first_fire == (row.exit_index if row.reason=="early_sl" else -1)
    bucket = ("fired" if first_fire>=0 else "report_no_fire" if reported else
              "no_report" if windows else "no_slot")
    return dict(slots=windows,fresh_bars=fresh,reports=reported,bucket=bucket,signal_h=horizon,
                reports_reaching_sl=projected_stop)


def main(src,market,recipe,folds):
    receipt=json.loads((Y550/"receipt.json").read_text())
    policyfile=REF/"cost-paid/policy.json"
    for p in [market/"bars.parquet",market/"closures.json",recipe,policyfile]:
        assert digest(p)==receipt["inputs"][p.name]
    policy=json.loads(policyfile.read_text())["policy"]
    data=load(src,market,policy)
    t=data[0]
    profile=json.loads(recipe.read_text())["business"]["evaluation_and_policy"]["profile"]
    spread,_=cost_arrays(t,json.loads((market/"closures.json").read_text()),profile)
    pairs=pd.read_csv(Y551/"pairs.csv.gz",float_precision="round_trip")
    book=pd.read_csv(Y550/"endpoint_books.csv.gz",float_precision="round_trip").query("mask==@FULL")
    df=book.merge(pairs,left_on=["year","entry_index"],right_on=["year","entry"],
                  validate="one_to_one",suffixes=("","_551"))
    assert len(df)==len(book)==len(pairs)
    for a,b in [("exit_index","actual_exit"),("side","side_551"),("units","units_551"),
                ("reason","actual_reason"),("pnl","actual_usd")]:
        np.testing.assert_array_equal(df[a],df[b])
    rows=[]
    for fold in receipt["folds"]:
        y=fold["year"]
        ts,pred,hashes=forecasts(folds,y)
        assert hashes==fold["hashes"]
        low,end=[pd.Timestamp(str(v),tz="UTC").value for v in (y,y+1)]
        keep=(ts>=max(low,t[0]+NS))&(ts<end)
        ix=np.searchsorted(t+NS,ts[keep])
        np.testing.assert_array_equal(t[ix]+NS,ts[keep])
        assert len(ix)==len(np.unique(ix))==fold["origins"] and np.isfinite(pred[keep]).all()
        paths=np.full((len(t),len(H)),np.nan)
        paths[ix]=pred[keep]
        for r in df.query("year==@y").itertuples():
            rows.append(dict(year=y,entry=r.entry_index,side=r.side,actual=r.reason,
                hold=r.hold_reason,dest=r.hold_reason.split("_")[0],pnl=r.pnl,
                delta=r.delta_usd,age=r.exit_index-r.entry_index,
                remaining_bars=r.hold_exit-r.exit_index,**trace(r,data,spread,paths,policy)))
    detail=pd.DataFrame(rows)
    detail.to_csv(OUT/"positions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    detail.groupby(["year","dest","bucket"]).agg(positions=("entry","size"),
        realized_usd=("pnl","sum"),exit_delta_usd=("delta","sum")).to_csv(OUT/"clock.csv")
    detail.query("bucket=='fired'").groupby(["dest","signal_h"]).agg(positions=("entry","size"),
        median_bars_to_passive=("remaining_bars","median"),delta_usd=("delta","sum")).to_csv(OUT/"fires.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("src","market","recipe","folds"):
        p.add_argument(k,type=Path)
    main(**vars(p.parse_args()))
