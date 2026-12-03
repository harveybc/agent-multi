import json

import numpy as np
import pandas as pd
import pytest

from tools.role536_sign_cross import OUT, SOURCE, SEEDS


@pytest.mark.parametrize("split,n", [("S1",1084),("S2",1146)])
def test_cross_receipt(split,n):
    folder = OUT/split
    origin = SOURCE if split=="S1" else folder
    f = pd.read_csv(origin/"predictions.csv.gz",float_precision="round_trip")
    assert len(f)==n and f.t_ns.is_unique
    y = f.actual.to_numpy()
    cells = pd.read_csv(folder/"cells.csv").set_index("cell")
    by_seed = pd.read_csv(folder/"seeds.csv").set_index(["cell","seed"])
    months = pd.to_datetime(f.t_ns,utc=True).dt.strftime("%Y-%m")
    by_month = pd.read_csv(folder/"months.csv").set_index(["cell","month"])
    assert len(cells)==4 and len(by_seed)==20 and len(by_month)==24
    for cell, row in cells.iterrows():
        sign, size = cell.split("_")
        errs = []
        for s in SEEDS:
            a,b = f[f"{sign}_{s}"], f[f"{size}_{s}"]
            p = np.where(a==0,0,np.copysign(np.abs(b),a))
            err = np.abs(y-p)
            errs.append(err)
            assert abs(by_seed.loc[(cell,s),"mae"]-err.mean())<1e-14
        pooled = np.mean(errs,axis=0)
        for mo in months.unique():
            assert abs(by_month.loc[(cell,mo),"mae"]-pooled[months==mo].mean())<1e-14
        assert abs(row.mae-pooled.mean())<1e-14
        assert abs(row.mae-row.excess-row.deficit-row.sign_penalty)<1e-14
        assert abs(row.gain_vs_persistence-(np.abs(y).mean()-row.mae))<1e-14


def test_confirmation_gate():
    read = lambda path: json.loads(path.read_text())
    selection = read(OUT/"S1/result.json")["lower_mean_than_both_and_naive"]
    confirmation = read(OUT/"S2/confirmation.json")
    assert selection==confirmation["candidates"]==["full_fixed"]
    assert len(confirmation["replay_max_abs"])==10
    assert max(confirmation["replay_max_abs"].values())<2e-6
    c = pd.read_csv(OUT/"S2/contrasts.csv")
    chosen = c[c.hybrid==selection[0]].set_index("baseline")
    assert chosen.loc["full_full","delta"]>0
    assert (chosen.lo<0).all() and (chosen.hi>0).all()
    assert confirmation["confirmed"]==[]
