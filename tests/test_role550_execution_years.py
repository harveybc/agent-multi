import itertools
import json

import numpy as np
import pandas as pd

from tools.role550_execution_years import CONTROL, FACTORS, FULL, OUT, YEARS


def test_four_years_match_archive_and_ledger():
    f = pd.read_csv(OUT/"accounts.csv")
    books = pd.read_csv(OUT/"endpoint_books.csv.gz")
    old = pd.read_csv(CONTROL).query("arm=='original'").set_index("year")
    assert set(f.year)==set(YEARS) and len(f)==128
    for y,v in f.groupby("year"):
        assert v["mask"].nunique()==32 and v.origins.eq(old.loc[y,"origins"]).all()
        for m in [0,FULL]:
            b = books[(books.year==y)&(books["mask"]==m)]
            row = v[v["mask"]==m].iloc[0]
            np.testing.assert_allclose(b.pnl.sum()/100,row.return_pct,atol=1e-8)
            assert b.entry_index.is_unique and (b.exit_index.to_numpy()[:-1]<b.entry_index.to_numpy()[1:]).all()
            assert row.trades==len(b) and row.wins==(b.pnl>0).sum()
        np.testing.assert_allclose(row.return_pct,old.loc[y,"net_pct"],atol=1e-8)
        np.testing.assert_allclose(row.dd_pct,old.loc[y,"dd_pct"],atol=1e-8)


def test_every_permutation_reconciles_with_factors_and_sides():
    a = pd.read_csv(OUT/"accounts.csv")
    sh = pd.read_csv(OUT/"attribution.csv")
    for year,g in a.groupby("year"):
        cols = ["return_pct","buy_usd","sell_usd"]
        v = g.sort_values("mask")[cols].to_numpy()
        shifts = []
        for order in itertools.permutations(range(len(FACTORS))):
            m = 0
            effects = np.zeros((5,3))
            for i in order:
                n = m|1<<i
                effects[i] = v[n]-v[m]
                m = n
            shifts.append(effects)
        report = sh[sh.year==year].set_index("factor").loc[list(FACTORS),cols]
        np.testing.assert_allclose(np.mean(shifts,axis=0),report,atol=1e-8)
        np.testing.assert_allclose(report.sum(),v[-1]-v[0],atol=1e-8)
