"""Exact five-factor attribution on two fixed EURUSD forecast tapes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role461_seasonal_account import H, NS, cost_arrays, load, simulate

ROOT = Path(__file__).resolve().parents[1]/"docs/work_plan"
REF = ROOT/"467_forward_gate"
OUT = ROOT/"549_eurusd_execution_bridge"
FACTORS = ("spread","slippage","commission","swap","tp_through")
KEYS = ((),("slippage_market","slippage_stop"),("commission_per_lot_side",),
        ("swap_long_per_lot","swap_short_per_lot"),("limit_through",))
FULL = (1<<len(FACTORS))-1


def execution(mask,profile,spread,roll):
    profile = profile.copy()
    for i,keys in enumerate(KEYS):
        if not mask & (1<<i):
            profile.update(dict.fromkeys(keys,0.))
    return profile,spread if mask&1 else np.zeros_like(spread),roll


def attribute(frame):
    v = frame.set_index("mask").sort_index()
    np.testing.assert_array_equal(v.index,np.arange(FULL+1))
    rows = []
    for i,name in enumerate(FACTORS):
        bit = 1<<i
        s = np.array([m for m in v.index if not m&bit])
        w = np.array([1/(len(FACTORS)*comb(len(FACTORS)-1,int(m).bit_count())) for m in s])
        row = dict(factor=name)
        for metric in ("return_pct","buy_usd","sell_usd"):
            delta = v.loc[s|bit,metric].to_numpy()-v.loc[s,metric].to_numpy()
            row[metric] = float(delta@w)
            if metric=="return_pct":
                row.update(min_pp=delta.min(),max_pp=delta.max(),
                           with_other_four_pp=v.loc[FULL,metric]-v.loc[FULL^bit,metric],
                           return_without_factor_pct=v.loc[FULL^bit,metric])
        np.testing.assert_allclose((row["buy_usd"]+row["sell_usd"])/100,row["return_pct"],atol=1e-8)
        rows.append(row)
    result = pd.DataFrame(rows)
    for k in ("return_pct","buy_usd","sell_usd"):
        np.testing.assert_allclose(result[k].sum(),v.loc[FULL,k]-v.loc[0,k],atol=1e-8)
    return result


def run(job):
    model,src,market,recipe,pred = job
    policy = json.loads((REF/"cost-paid/policy.json").read_text())["policy"]
    assert policy==json.loads((REF/"cost-free/policy.json").read_text())["policy"]
    profile = json.loads(recipe.read_text())["business"]["evaluation_and_policy"]["profile"]
    data = list(load(src,market,policy))
    t = data[0]
    spr,roll = cost_arrays(t,json.loads((market/"closures.json").read_text()),profile)
    with np.load(pred) as z:
        ts,values = z["ts"],z[model]
        ix = np.searchsorted(t+NS,ts)
        np.testing.assert_array_equal((t+NS)[ix],ts)
        assert len(np.unique(ts))==len(ts)==3627 and values.shape==(3627,len(H)) and np.isfinite(values).all()
        # Replace both offline label arrays before giving the book to the simulator.
        data[6] = np.full((len(t),len(H)),np.nan)
        data[6][ix] = values
        data[7] = np.full_like(data[6],np.nan)
    rows,checks = [],[]
    for mask in range(FULL+1):
        r,book = simulate(data,(None,None),policy,2024,"bridge","sl_only",execution(mask,profile,spr,roll))
        df = pd.DataFrame(book)
        net = df.groupby("side").pnl.sum()
        assert df.entry_index.is_unique and (df.entry_index.to_numpy()[1:]>df.exit_index.to_numpy()[:-1]).all()
        np.testing.assert_allclose(net.sum()/100,r["return_pct"],atol=1e-8)
        np.testing.assert_allclose(df.pnl,df.side*(df.exit_price-df.entry_price)*df.units-df.commission_usd+df.swap_usd,atol=1e-8)
        rows.append(dict(model=model,mask=mask,active="+".join(k for i,k in enumerate(FACTORS) if mask&(1<<i)) or "none",
            return_pct=r["return_pct"],dd_pct=r["dd_close_pct"],trades=len(df),wins=r["wins"],buys=r["buy"],
            sells=len(df)-r["buy"],buy_wins=r["wins_buy"],sell_wins=r["wins"]-r["wins_buy"],
            buy_usd=net.get(1,0),sell_usd=net.get(-1,0),reasons=json.dumps(r["reasons"],sort_keys=True),**r["costs_usd"]))
        if mask in (0,FULL):
            d = REF/("cost-paid" if mask else "cost-free")
            p = d/f"{model}-all_archived_origins.csv.gz"
            ref = pd.read_csv(p,float_precision="round_trip")
            pd.testing.assert_frame_equal(df[ref.columns],ref,check_dtype=False,rtol=0,atol=1e-8)
            old = next(a for a in json.loads((d/"accounts.json").read_text()) if a["model"]==model and a["support"]=="all_archived_origins")
            for k in ("return_pct","dd_close_pct","trades","buy","wins","wins_buy"):
                np.testing.assert_allclose(r[k],old[k],rtol=0,atol=1e-8)
            checks.append(dict(model=model,mask=mask,rows=len(ref),cols=len(ref.columns),sha256=digest(p)))
    frame = pd.DataFrame(rows)
    return frame,attribute(frame).assign(model=model),checks


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(src,market,recipe,pred):
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run,[(m,src,market,recipe,pred) for m in ("tuned","frozen")]))
    pd.concat([v[0] for v in results]).to_csv(OUT/"accounts.csv",index=False)
    pd.concat([v[1] for v in results]).to_csv(OUT/"attribution.csv",index=False)
    paths = [pred,market/"bars.parquet",market/"closures.json",recipe,REF/"cost-paid/policy.json"]
    receipt = dict(checks=[r for v in results for r in v[2]],inputs={p.name:digest(p) for p in paths},
                   factors=FACTORS,capital_usd=10000,origins=3627)
    (OUT/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("src","market","recipe","pred"):
        p.add_argument(name,type=Path)
    main(**vars(p.parse_args()))
