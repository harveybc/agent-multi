"""Independent permutation sums and archived endpoint checks."""
import itertools
import json

import numpy as np
import pandas as pd

from tools.role549_execution_bridge import FACTORS, FULL, OUT, REF, execution


def test_switches_do_not_mutate_other_mechanisms():
    prof = dict(slippage_market=.2,slippage_stop=.5,commission_per_lot_side=3.5,
                swap_long_per_lot=-7,swap_short_per_lot=2.5,limit_through=1)
    spread = np.array([.3,3.])
    roll = np.array([0,3])
    for m in range(32):
        p,s,r = execution(m,prof,spread,roll)
        np.testing.assert_array_equal(s,spread*int(bool(m&1)))
        np.testing.assert_array_equal(r,roll)
        for k,bit in zip(prof,[2,2,4,8,8,16],strict=True):
            assert p[k]==(prof[k] if m&bit else 0)
    assert prof["limit_through"]==1 and prof["swap_long_per_lot"]==-7


def test_shapley_by_all_permutations():
    f = pd.read_csv(OUT/"accounts.csv")
    a = pd.read_csv(OUT/"attribution.csv")
    for model,v in f.groupby("model"):
        cols = ["return_pct","buy_usd","sell_usd"]
        x = v.set_index("mask").sort_index()[cols].to_numpy()
        paths = []
        for order in itertools.permutations(range(5)):
            m = 0
            parts = np.zeros((5,3))
            for i in order:
                n = m|(1<<i)
                parts[i] = x[n]-x[m]
                m = n
            paths.append(parts)
        expected = a.loc[a.model==model].set_index("factor").loc[list(FACTORS),cols]
        np.testing.assert_allclose(np.mean(paths,axis=0),expected,atol=1e-8)
        np.testing.assert_allclose(expected.sum(0),x[-1]-x[0],atol=1e-8)


def test_endpoint_pnl_and_direction():
    f = pd.read_csv(OUT/"accounts.csv")
    receipt = json.loads((OUT/"receipt.json").read_text())
    assert len(f)==64 and len(receipt["checks"])==4
    for row in f[f["mask"].isin([0,FULL])].itertuples():
        directory = "cost-paid" if row.mask else "cost-free"
        book = pd.read_csv(REF/directory/f"{row.model}-all_archived_origins.csv.gz")
        assert len(book)==row.trades
        assert row.wins==(book.pnl>0).sum()
        np.testing.assert_allclose([row.buy_usd,row.sell_usd],book.groupby("side").pnl.sum().loc[[1,-1]])
        np.testing.assert_allclose(book.pnl.sum()/100,row.return_pct,atol=1e-8)
