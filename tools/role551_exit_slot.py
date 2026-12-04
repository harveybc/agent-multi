"""Fixed-fill early exits and executable slot attribution on 550 forecast tapes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role461_seasonal_account import hit
from tools.role550_execution_years import FULL, H, NS, OUT as PRIOR, REF, ROOT
from tools.role550_execution_years import cost_arrays, digest, forecasts, load, simulate

OUT = ROOT / "551_eurusd_exit_slot"


def passive(row, data, costs, last):
    t, o, hi, lo, c = data[:5]
    profile, spread, roll = costs
    start, side = row.entry_index, row.side
    deadline = data[9][start]
    for j in range(start, last + 1):
        add = spread[j] if side == -1 else 0.
        if t[j] >= deadline:
            reason, px = "calendar", o[j] + add
            break
        barrier = hit(side, o[j]+add, hi[j]+add, lo[j]+add, row.sl, row.tp, profile["limit_through"])
        if barrier:
            reason, px = barrier
            break
    else:
        raise ValueError("open passive position at year end")
    slip = (profile["slippage_stop"] if reason.startswith("sl") else
            0. if reason.startswith("tp") else profile["slippage_market"])
    px -= side * slip
    lot = row.units / profile["lot_units"]
    swap = (roll[j]-roll[start])*lot*profile["swap_long_per_lot" if side==1 else "swap_short_per_lot"]
    net = side*(px-row.entry_price)*row.units + swap - 2*lot*profile["commission_per_lot_side"]
    return j, reason, net


def main(src, market, recipe, folds):
    receipt = json.loads((PRIOR/"receipt.json").read_text())
    policy_path = REF/"cost-paid/policy.json"
    for path in [policy_path, recipe, market/"bars.parquet", market/"closures.json"]:
        assert digest(path) == receipt["inputs"][path.name]
    policy = json.loads(policy_path.read_text())["policy"]
    prof = json.loads(recipe.read_text())["business"]["evaluation_and_policy"]["profile"]
    data = list(load(src, market, policy))
    t = data[0]
    costs = (prof, *cost_arrays(t, json.loads((market/"closures.json").read_text()), prof))
    archive = pd.read_csv(PRIOR/"endpoint_books.csv.gz", float_precision="round_trip")
    pairs, accounts = [], []
    for fold in receipt["folds"]:
        year = fold["year"]
        ts, pred, hashes = forecasts(folds, year)
        assert hashes == fold["hashes"]
        lo, end = (pd.Timestamp(str(y), tz="UTC").value for y in (year, year+1))
        keep = (ts>=max(lo,t[0]+NS)) & (ts<end)
        ix = np.searchsorted(t+NS, ts[keep])
        np.testing.assert_array_equal(t[ix]+NS, ts[keep])
        assert len(ix)==fold["origins"] and np.isfinite(pred[keep]).all()
        data[6] = np.full((len(t),len(H)), np.nan)
        data[6][ix] = pred[keep]
        data[7] = np.full_like(data[6], np.nan)

        def account(early, inputs):
            stats, rows = simulate(inputs,(None,None),policy,year,"bridge",early,costs)
            return stats["return_pct"], pd.DataFrame(rows)

        a, actual = account("sl_only", data)
        ref = archive.query("year==@year and mask==@FULL").drop(columns=["year","mask"])
        pd.testing.assert_frame_equal(actual,ref.reset_index(drop=True)[actual.columns],
                                      check_dtype=False,rtol=0,atol=1e-8)
        last = np.searchsorted(t,end)-1
        for row in actual.itertuples():
            j, why, hold = passive(row,data,costs,last)
            delta = row.pnl-hold
            early = row.reason=="early_sl"
            assert j>=row.exit_index and (early or (why==row.reason and j==row.exit_index))
            np.testing.assert_allclose(delta,row.early_minus_hold if early else 0.,rtol=0,atol=1e-8)
            pairs.append(dict(year=year,entry=row.entry_index,side=row.side,units=row.units,
                actual_exit=row.exit_index,actual_reason=row.reason,actual_usd=row.pnl,
                hold_exit=j,hold_reason=why,hold_usd=hold,delta_usd=delta))
        h, anchor = account(False, data)
        locked = list(data)
        locked[8] = np.zeros_like(data[8])
        locked[8][anchor.entry_index] = True
        b, blocked = account("sl_only", locked)
        cols = ["entry_index","entry_price","side","sl","tp","q","h"]
        pd.testing.assert_frame_equal(anchor[cols],blocked[cols],check_exact=True)
        assert (blocked.exit_index<=anchor.exit_index).all()
        accounts.append(dict(year=year,hold_pct=h,blocked_pct=b,actual_pct=a,exit_pp=b-h,
            reuse_pp=a-b,total_pp=a-h,hold_trades=len(anchor),actual_trades=len(actual),
            actual_only=len(set(actual.entry_index)-set(anchor.entry_index)),
            hold_only=len(set(anchor.entry_index)-set(actual.entry_index))))
    df = pd.DataFrame(pairs)
    df.to_csv(OUT/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(accounts).to_csv(OUT/"accounts.csv",index=False)
    early = df.query("actual_reason=='early_sl'").copy()
    early["beneficial"] = early.delta_usd>1e-8
    early["harmful"] = early.delta_usd< -1e-8
    for keys,name in [(["year"],"annual"),(["year","side","hold_reason"],"destinations")]:
        early.groupby(keys).agg(n=("entry","size"),beneficial=("beneficial","sum"),
            harmful=("harmful","sum"),net_usd=("delta_usd","sum"),
            median_usd=("delta_usd","median")).to_csv(OUT/(name+".csv"))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for k in ("src","market","recipe","folds"):
        parser.add_argument(k,type=Path)
    main(**vars(parser.parse_args()))
