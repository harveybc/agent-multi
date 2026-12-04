"""Repeat the sealed EURUSD strategy and execution factorial on the 477 folds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role478_direction import load as forecasts
from tools.role549_execution_bridge import (FACTORS,FULL,H,NS,REF,ROOT,attribute,
                                           cost_arrays,digest,execution,load,simulate)

OUT = ROOT/"550_eurusd_execution_years"
CONTROL = ROOT/"505_horizon_contract/scalar.csv"
YEARS = range(2020,2024)


def annual(job):
    year,src,market,recipe,folds = job
    policy = json.loads((REF/"cost-paid/policy.json").read_text())["policy"]
    prof = json.loads(recipe.read_text())["business"]["evaluation_and_policy"]["profile"]
    data = list(load(src,market,policy))
    t = data[0]
    ts,p,hashes = forecasts(folds,year)
    archived = json.loads((ROOT/"478_direction/audit.json").read_text())
    assert hashes==next(r["hashes"] for r in archived if r["year"]==year)
    end = pd.Timestamp(str(year+1),tz="UTC").value
    assert ts.max()<end and np.all(np.diff(ts)>0)
    keep = (ts>=pd.Timestamp(str(year),tz="UTC").value)&(ts>=t[0]+NS)
    ts,p = ts[keep],p[keep]
    ix = np.searchsorted(t+NS,ts)
    np.testing.assert_array_equal((t+NS)[ix],ts)
    assert p.shape==(len(ts),len(H)) and np.isfinite(p).all()
    data[6] = np.full((len(t),len(H)),np.nan)
    data[6][ix] = p
    data[7] = np.full_like(data[6],np.nan)
    spread,roll = cost_arrays(t,json.loads((market/"closures.json").read_text()),prof)
    old = pd.read_csv(CONTROL).query("year==@year and arm=='original'").iloc[0]
    assert int(old.origins)==len(ts)
    records,books = [],[]
    for mask in range(FULL+1):
        stats,book = simulate(data,(None,None),policy,year,"bridge","sl_only",execution(mask,prof,spread,roll))
        df = pd.DataFrame(book)
        assert np.all(df.exit_index.to_numpy()[:-1]<df.entry_index.to_numpy()[1:])
        np.testing.assert_allclose(df.pnl,df.side*(df.exit_price-df.entry_price)*df.units-df.commission_usd+df.swap_usd,rtol=0,atol=1e-8)
        pnl = df.groupby("side").pnl.sum()
        np.testing.assert_allclose(pnl.sum()/100,stats["return_pct"],rtol=0,atol=1e-8)
        if mask==FULL:
            np.testing.assert_allclose([len(df),stats["buy"],stats["wins"],stats["reasons"].get("early_sl",0),
                stats["return_pct"],stats["dd_close_pct"]],old[["n","buy","wins","early","net_pct","dd_pct"]].astype(float),
                rtol=0,atol=1e-8)
        if mask==0:
            native,nbook = simulate(data,(None,None),policy,year,"bridge","sl_only",None)
            pd.testing.assert_frame_equal(df,pd.DataFrame(nbook),check_exact=True)
            assert native["return_pct"]==stats["return_pct"]
        if mask in (0,FULL):
            books.append(df.assign(year=year,mask=mask))
        records.append(dict(year=year,mask=mask,origins=len(ts),return_pct=stats["return_pct"],dd_pct=stats["dd_close_pct"],
            trades=len(df),buys=stats["buy"],sells=len(df)-stats["buy"],wins=stats["wins"],buy_wins=stats["wins_buy"],
            sell_wins=stats["wins"]-stats["wins_buy"],buy_usd=pnl.get(1,0),sell_usd=pnl.get(-1,0),
            reasons=json.dumps(stats["reasons"],sort_keys=True),**stats["costs_usd"]))
    frame = pd.DataFrame(records)
    return frame,attribute(frame).assign(year=year),pd.concat(books),dict(year=year,hashes=hashes,origins=len(ts))


def main(src,market,recipe,folds):
    expected = json.loads((ROOT/"549_eurusd_execution_bridge/receipt.json").read_text())["inputs"]
    hashes = {p.name:digest(p) for p in (market/"bars.parquet",market/"closures.json",recipe,REF/"cost-paid/policy.json")}
    assert all(expected[k]==v for k,v in hashes.items())
    with ProcessPoolExecutor(max_workers=4) as pool:
        runs = list(pool.map(annual,[(y,src,market,recipe,folds) for y in YEARS]))
    for i,name in enumerate(["accounts.csv","attribution.csv","endpoint_books.csv.gz"]):
        pd.concat([r[i] for r in runs]).to_csv(OUT/name,index=False,
            compression={"method":"gzip","mtime":0} if name.endswith(".gz") else None)
    (OUT/"receipt.json").write_text(json.dumps(dict(folds=[r[3] for r in runs],inputs=hashes,
        control=digest(CONTROL),capital_per_account_usd=10000,factors=FACTORS),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("src","market","recipe","folds"):
        p.add_argument(name,type=Path)
    main(**vars(p.parse_args()))
