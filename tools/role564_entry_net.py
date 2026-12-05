"""Direct net-pip regressions; evaluate archived fills without changing trades."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from tools.role563_entry_first_touch import (
    BASE, BOOK, FULL, NS, PIP, PRIOR, ROOT, SEASON, OUT as PREV, panel, read, train_before,
)

OUT = ROOT / "564_entry_net"


def actual_outcomes(d, books):
    cols = ["entry_index", "year", "entry_time", "exit_time", "pnl", "units"]
    b = books[cols].rename(columns={"entry_index":"entry"})
    merged = d.merge(b, on=["year","entry"], how="outer", indicator=True, validate="one_to_one")
    assert merged._merge.eq("both").all() and (merged.units>0).all()
    np.testing.assert_array_equal(merged.opened, pd.to_datetime(merged.entry_time,utc=True).array.as_unit("ns").asi8)
    net = merged.pnl/(merged.units*PIP)
    np.testing.assert_allclose(net, merged.net, atol=1e-8, rtol=0)
    result = merged[["year","entry","cohort","opened",*BASE,*SEASON]].copy()
    result["settled"] = pd.to_datetime(merged.exit_time,utc=True).array.as_unit("ns").asi8 + NS
    result["net"] = net
    assert (result.settled>result.opened).all()
    return result


def score(fit, test):
    assert len(fit) and fit.settled.max() < test.opened.min()
    out = test[["year","entry","opened","cohort","net"]].copy()
    out["prior"] = fit.net.mean()
    models = {}
    for arm, cols in [("state",BASE), ("season",BASE+SEASON)]:
        sc = StandardScaler().fit(fit[cols])
        reg = Ridge(alpha=1.,solver="svd").fit(sc.transform(fit[cols]),fit.net)
        out[arm] = reg.predict(sc.transform(test[cols]))
        models[arm] = dict(cols=cols,mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),
            weights=reg.coef_.tolist(),intercept=float(reg.intercept_))
    return out, models


def contrasts(g):
    errors = {a:(g[a]-g.net)**2 for a in ("state","season","prior")}
    z = g.assign(primary=errors["state"]-errors["prior"],increment=errors["season"]-errors["state"])
    groups = z.groupby(["year","week"]).agg(primary=("primary","sum"),increment=("increment","sum"),
                                             n=("net","size"))
    rng = np.random.default_rng(564)
    sums = np.zeros((5000,3))
    for _, v in groups.groupby(level="year"):
        a = v.to_numpy()
        sums += a[rng.integers(len(a),size=(len(sums),len(a)))].sum(axis=1)
    result = {}
    for i, key in enumerate(["primary","increment"]):
        lo,hi = np.quantile(sums[:,i]/sums[:,2],[.025,.975])
        result.update({key:z[key].mean(),key+"_lo":lo,key+"_hi":hi})
    return result


def metrics(g,arm):
    p = g[arm]
    e = g.net-p
    pos = p>0
    return dict(n=len(g), rmse=np.sqrt((e**2).mean()), mae=e.abs().mean(),
        rho=spearmanr(p,g.net).statistic if p.nunique()>1 else np.nan,
        win_auc=roc_auc_score(g.net>0,p), mean_pred=p.mean(), mean_net=g.net.mean(),
        positive=pos.sum(), positive_net=g.loc[pos,"net"].mean(), rest_net=g.loc[~pos,"net"].mean())


def main(src,market,recipe,folds):
    seed = read(PRIOR/"endpoint_books.csv.gz").query("mask==@FULL and year==2020")
    book = read(BOOK/"books.csv.gz").query("arm=='F'")
    d = actual_outcomes(panel(src,market,recipe,folds),pd.concat([seed,book]))
    old = read(PREV/"fills.csv.gz").sort_values("entry")
    f = d[d.year>2020].sort_values("entry")
    for col in ["year","cohort","entry","opened"]:
        np.testing.assert_array_equal(old[col],f[col])
    for col in [*BASE,*SEASON,"net"]:
        np.testing.assert_allclose(old[col],f[col],atol=1e-10,rtol=0)
    ledgers, models, stats, paired = [], [], [], []
    for mode, first in [("seeded",2021),("F_only",2022)]:
        yearly = []
        for year in range(first,2024):
            fit = train_before(d if mode=="seeded" else f,year)
            ev, params = score(fit,f[f.year==year])
            models.append(dict(mode=mode,year=year,n=len(fit),last_settled=int(fit.settled.max()),
                prior=fit.net.mean(),models=params))
            yearly.append(ev.assign(mode=mode,fit_n=len(fit)))
        scored = pd.concat(yearly)
        scored["week"] = pd.to_datetime(scored.opened,utc=True).dt.strftime("%G-W%V")
        ledgers.append(scored)
        for year,annual in [("all",scored),*scored.groupby("year")]:
            for cohort,g in [("all",annual),*annual.groupby("cohort")]:
                key = dict(mode=mode,year=year,cohort=cohort)
                paired.append(dict(**key,**contrasts(g)))
                for arm in ("prior","state","season"):
                    stats.append(dict(**key,arm=arm,**metrics(g,arm)))
    pd.DataFrame(stats).to_csv(OUT/"metrics.csv",index=False)
    pd.DataFrame(paired).to_csv(OUT/"paired.csv",index=False)
    pd.concat(ledgers).to_csv(OUT/"fills.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (OUT/"models.json").write_text(json.dumps(models,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("src","market","recipe","folds"):
        p.add_argument(name,type=Path)
    main(**vars(p.parse_args()))
