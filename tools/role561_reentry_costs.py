"""Fixed-fill accounting diagnostic; not a new account or cost-free strategy."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role560_frozen_account import OUT as Y560, PRIOR, ROOT, cost_arrays, digest

OUT=ROOT/"561_reentry_costs"
PIP=.0001
TOL=1e-8


def decompose(row,bid_entry,bid_open_exit,sp_entry,sp_exit,rolls,prof):
    side,u,why=row.side,row.units,row.reason
    assert side in (-1,1) and u>0
    ask_add=sp_exit if side==-1 else 0.
    if why in ("early_value","calendar","sl_gap","tp_gap"):
        bid_exit=bid_open_exit
    elif why in ("sl","sl_dual","tp"):
        bid_exit=(row.tp if why=="tp" else row.sl)-ask_add
    else:
        raise ValueError(f"unknown exit type {why}")
    market=prof["slippage_market"]
    slip=(prof["slippage_stop"] if why.startswith("sl") else
          0. if why.startswith("tp") else market)
    entry=bid_entry+(sp_entry if side==1 else 0.)+side*market
    exit_price=bid_exit+ask_add-side*slip
    lots=u/prof["lot_units"]
    gross=side*u*(bid_exit-bid_entry)
    spread=u*(sp_entry if side==1 else sp_exit)
    slippage=u*(market+slip)
    commission=2*lots*prof["commission_per_lot_side"]
    swap=rolls*lots*prof["swap_long_per_lot" if side==1 else "swap_short_per_lot"]
    friction=spread+slippage+commission-swap
    return dict(bid_entry=bid_entry,bid_exit=bid_exit,entry_price=entry,exit_price=exit_price,
                gross=gross,spread_usd=spread,slippage_usd=slippage,commission_usd=commission,
                swap_usd=swap,friction=friction,pnl=gross-friction)


def summary(d):
    sums=d[["gross","spread_usd","slippage_usd","commission_usd","swap_usd","friction","pnl"]].sum()
    gross_win=d.gross>TOL
    net_win=d.pnl>TOL
    return dict(trades=len(d),gross_wins=gross_win.sum(),net_wins=net_win.sum(),
                lost_wins=(gross_win&~net_win).sum(),gained_wins=(~gross_win&net_win).sum(),
                gross_pips=sums.gross/(PIP*d.units.sum()),
                cost_pips=sums.friction/(PIP*d.units.sum()),**sums.to_dict())


def main(market,recipe):
    inputs=json.loads((PRIOR/"receipt.json").read_text())["inputs"]
    for path in [market/"bars.parquet",market/"closures.json",recipe]:
        assert digest(path)==inputs[path.name]
    prof=json.loads(recipe.read_text())["business"]["evaluation_and_policy"]["profile"]
    bars=pd.read_parquet(market/"bars.parquet")
    bars=bars[(bars.timestamp.dt.year>=2020)&(bars.available_at.dt.year<2025)]
    t=bars.timestamp.array.as_unit("ns").asi8
    op=bars.BidOpen.to_numpy()
    spread,roll=cost_arrays(t,json.loads((market/"closures.json").read_text()),prof)
    ref=pd.read_csv(Y560/"bridge.csv").set_index("year")
    book=pd.read_csv(Y560/"books.csv.gz",float_precision="round_trip")
    rows=[];groups=[]
    for year,b in book.groupby("year"):
        ix=lambda arm:b.loc[b.arm==arm,"entry_index"]
        np.testing.assert_array_equal(ix("B"),ix("H"))
        assert ix("F").is_unique and ix("B").is_unique
        fills=b[(b.arm=="F")&~b.entry_index.isin(ix("B"))]
        assert len(fills)==ref.loc[year,"new_fills"]
        for r in fills.itertuples():
            i,j=r.entry_index,r.exit_index
            assert t[i]==pd.Timestamp(r.entry_time).value and t[j]==pd.Timestamp(r.exit_time).value
            v=decompose(r,op[i],op[j],spread[i],spread[j],roll[j]-roll[i],prof)
            for k in ["entry_price","exit_price","spread_usd","slippage_usd","commission_usd","swap_usd","pnl"]:
                np.testing.assert_allclose(v[k],getattr(r,k),rtol=0,atol=1e-12 if k.endswith("price") else TOL)
            rows.append(dict(year=year,entry=i,exit=j,side=r.side,reason=r.reason,units=r.units,**v))
    d=pd.DataFrame(rows)
    np.testing.assert_allclose(d.groupby("year").pnl.sum(),ref.new_pnl_usd,rtol=0,atol=TOL)
    for keys in [[],["year"],["side"],["year","side"],["reason"],["year","reason"]]:
        for k,g in (d.groupby(keys) if keys else [((),d)]):
            if not isinstance(k,tuple): k=(k,)
            groups.append(dict(group="_".join(keys) or "all",**dict(zip(keys,k)),**summary(g)))
    pd.DataFrame(groups).to_csv(OUT/"summary.csv",index=False)
    d.to_csv(OUT/"fills.csv.gz",index=False,compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("market","recipe"):
        p.add_argument(k,type=Path)
    main(**vars(p.parse_args()))
