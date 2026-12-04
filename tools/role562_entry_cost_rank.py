"""Replay the opener, not the account. Compare ex ante ranks with frozen outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from tools.role461_seasonal_account import entry
from tools.role551_exit_slot import NS, PRIOR, REF, ROOT, cost_arrays, digest, forecasts, load
from tools.role560_frozen_account import OUT as BOOK
from tools.role561_reentry_costs import OUT as COST, PIP

OUT = ROOT / "562_entry_cost_rank"


def budget(spread, profile, side, rolls):
    lot = profile["lot_units"]
    base = spread + 2 * (profile["commission_per_lot_side"] / lot + profile["slippage_market"])
    swap = profile["swap_long_per_lot" if side == 1 else "swap_short_per_lot"]
    assert base > 0 and rolls >= 0
    return base, base + rolls * max(0., -swap) / lot


def auc(x, y):
    wins = y > 0
    n = wins.sum()
    return (rankdata(x)[wins].sum() - n*(n+1)/2) / (n*(len(x)-n)) if 0 < n < len(x) else np.nan


def interval(d):
    blocks = [[g.index.to_numpy() for _, g in yr.groupby("week")] for _, yr in d.groupby("year")]
    rng = np.random.default_rng(562)
    values = []
    x, y = d.score.to_numpy(), d.net.to_numpy()
    for _ in range(2000):
        idx = np.concatenate([b[k] for b in blocks for k in rng.integers(len(b), size=len(b))])
        values.append(spearmanr(x[idx], y[idx]).statistic)
    return np.quantile(values, [.025, .975])


def main(src, market, recipe, folds):
    receipt = json.loads((PRIOR/"receipt.json").read_text())
    pol = REF/"cost-paid/policy.json"
    for path in (market/"bars.parquet", market/"closures.json", recipe, pol):
        assert digest(path) == receipt["inputs"][path.name]
    p = json.loads(pol.read_text())["policy"]
    prof = json.loads(recipe.read_text())["business"]["evaluation_and_policy"]["profile"]
    t, _, _, _, _, atr, _, _, gate, deadline = load(src, market, p)
    spread, roll = cost_arrays(t, json.loads((market/"closures.json").read_text()), prof)
    book = pd.read_csv(BOOK/"books.csv.gz", float_precision="round_trip")
    common = set(book.loc[book.arm == "H", "entry_index"])
    rows = []
    for fold in receipt["folds"]:
        year = fold["year"]
        if year not in (2021, 2022, 2023):
            continue
        ts, pred, hashes = forecasts(folds, year)
        assert hashes == fold["hashes"] and (np.diff(ts) > 0).all()
        for r in book.query("year == @year and arm == 'F'").itertuples():
            i = r.entry_index
            k = np.searchsorted(ts, t[i])
            assert gate[i] and ts[k] == t[i] == t[i-1]+NS == pd.Timestamp(r.entry_time).value
            side, tp, sl, q, h = entry(pred[k], pred[k], atr[i-1], None, p)
            assert (side, h) == (r.side, r.h)
            np.testing.assert_allclose([tp, sl, q], [side*(r.tp-r.entry_price),
                                       side*(r.entry_price-r.sl), r.q], rtol=0, atol=1e-12)
            end = min(t[i]+int(h)*NS, deadline[i])
            j = np.searchsorted(t, end, side="right")-1
            base, reserve = budget(spread[i], prof, side, roll[j]-roll[i])
            net = r.pnl/(r.units*PIP)
            cost = (r.spread_usd+r.commission_usd+r.slippage_usd-r.swap_usd)/(r.units*PIP)
            rows.append(dict(year=year, cohort="common" if i in common else "extra", entry=i,
                             utc=r.entry_time, side=side, hours=h, tp=tp/PIP, budget=base/PIP,
                             reserved=reserve/PIP, score=tp/base, score_reserved=tp/reserve,
                             net=net, cost=cost, gross=net+cost))
    d = pd.DataFrame(rows)
    prev = pd.read_csv(COST/"fills.csv.gz").sort_values("entry")
    extra = d.query("cohort=='extra'").sort_values("entry")
    np.testing.assert_array_equal(extra.entry, prev.entry)
    np.testing.assert_allclose(extra.net, prev.pnl/(PIP*prev.units), atol=1e-8)
    bridge = pd.read_csv(BOOK/"bridge.csv").set_index("year")
    for label, col in (("common", "common"), ("extra", "new_fills")):
        np.testing.assert_array_equal(d[d.cohort == label].groupby("year").size(), bridge[col])
    d["week"] = pd.to_datetime(d.utc, utc=True).dt.strftime("%G-W%V")
    d["quartile"] = d.groupby(["cohort", "year"]).score.transform(
        lambda x: 1+np.searchsorted(x.quantile([.25,.5,.75]), x, side="left"))
    d.to_csv(OUT/"fills.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    summary = []
    for label, c in d.groupby("cohort"):
        for year, g in [("all", c), *c.groupby("year")]:
            lo, hi = interval(g.reset_index(drop=True)) if year == "all" else (np.nan, np.nan)
            summary.append(dict(cohort=label, year=year, n=len(g), rho=spearmanr(g.score,g.net).statistic,
                low=lo, high=hi, auc=auc(g.score,g.net), rho_tp=spearmanr(g.tp,g.net).statistic,
                rho_reserved=spearmanr(g.score_reserved,g.net).statistic,
                q1_net=g.net[g.quartile==1].mean(), q4_net=g.net[g.quartile==4].mean(),
                gross=g.gross.mean(), net=g.net.mean(), estimate=g.budget.mean(), realized=g.cost.mean()))
    pd.DataFrame(summary).to_csv(OUT/"summary.csv",index=False)
    d.groupby(["cohort","year","quartile"]).agg(n=("net","size"), score=("score","mean"),
        gross=("gross","mean"), net=("net","mean"), budget=("budget","mean"),
        realized=("cost","mean"), win=("net",lambda s:(s>0).mean())).to_csv(OUT/"quartiles.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("src","market","recipe","folds"):
        parser.add_argument(arg,type=Path)
    main(**vars(parser.parse_args()))
