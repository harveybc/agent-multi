"""Walk-forward entry-time TP-first scores on fixed fills, not a new account."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tools.role551_exit_slot import FULL, H, NS, PRIOR, REF, ROOT, cost_arrays, digest, forecasts, load, passive
from tools.role560_frozen_account import OUT as BOOK
from tools.role562_entry_cost_rank import OUT as RANK, PIP

OUT = ROOT / "563_entry_first_touch"
BASE = ["sl_atr", "tp_atr", "hours_left"]
SEASON = [f"s{h}" for h in H]


def features(side, bid, spread, sl, tp, atr, hours, forecast):
    mark = bid + (spread if side == -1 else 0.)
    assert side in (-1, 1) and atr > 0 and hours > 0
    return dict(zip(BASE+SEASON, [side*(mark-sl)/atr, side*(tp-mark)/atr, hours,
                                 *(side*forecast/atr)], strict=True))


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def panel(src, market, recipe, folds):
    receipt = json.loads((PRIOR/"receipt.json").read_text())
    pol = REF/"cost-paid/policy.json"
    for path in (pol, recipe, market/"bars.parquet", market/"closures.json"):
        assert digest(path) == receipt["inputs"][path.name]
    profile = json.loads(recipe.read_text())["business"]["evaluation_and_policy"]["profile"]
    data = load(src, market, json.loads(pol.read_text())["policy"])
    t, bid, _, _, _, atr, _, _, gate, deadline = data
    costs = (profile, *cost_arrays(t, json.loads((market/"closures.json").read_text()), profile))
    seed = read(PRIOR/"endpoint_books.csv.gz").query("mask==@FULL and year==2020")
    books = read(BOOK/"books.csv.gz")
    hold = books.query("arm=='H'").set_index("entry_index", verify_integrity=True)
    inputs = pd.concat([seed, books.query("arm=='F'")], ignore_index=True)
    rows = []
    for fold in receipt["folds"]:
        year = fold["year"]
        ts, pred, hashes = forecasts(folds, year)
        assert hashes == fold["hashes"] and np.all(np.diff(ts)>0)
        last = np.searchsorted(t, pd.Timestamp(str(year+1),tz="UTC").value)-1
        for r in inputs[inputs.year==year].itertuples():
            i, side = r.entry_index, r.side
            k = np.searchsorted(ts,t[i])
            assert gate[i] and ts[k] == t[i] == t[i-1]+NS and np.isfinite(pred[k]).all()
            x = features(side,bid[i],costs[1][i],r.sl,r.tp,atr[i-1],(deadline[i]-t[i])/NS,pred[k])
            j, reason, pnl = passive(r,data,costs,last)
            if not r.reason.startswith("early"):
                assert (j,reason) == (r.exit_index,r.reason)
                np.testing.assert_allclose(pnl,r.pnl,atol=1e-8,rtol=0)
            if i in hold.index:
                ref = hold.loc[i]
                assert (j,reason,side) == (ref.exit_index,ref.reason,ref.side)
                np.testing.assert_allclose(pnl/r.units,ref.pnl/ref.units,atol=1e-12,rtol=0)
            rows.append(dict(year=year,entry=i,opened=t[i],settled=t[j]+NS,
                cohort="seed" if year==2020 else ("common" if i in hold.index else "extra"),
                label=reason, y=int(reason.startswith("tp")),net=r.pnl/(r.units*PIP), **x))
    d = pd.DataFrame(rows)
    check = d[d.year>2020].merge(read(RANK/"fills.csv.gz"),on=["year","entry","cohort"],
                                 how="outer",validate="one_to_one",indicator=True)
    assert check._merge.eq("both").all()
    np.testing.assert_allclose(check.net_x,check.net_y,atol=1e-8)
    return d


def train_before(d, year):
    cutoff = pd.Timestamp(str(year),tz="UTC").value
    return d[(d.year < year) & (d.settled < cutoff)]


def paired_interval(g):
    loss = (g.season-g.y)**2 - (g.state-g.y)**2
    weeks = g.assign(loss=loss).groupby(["year","week"]).loss.agg(["sum","size"])
    sums = np.zeros((5000,2))
    rng = np.random.default_rng(563)
    for _, v in weeks.groupby(level=0):
        a = v.to_numpy()
        sums += a[rng.integers(len(a),size=(len(sums),len(a)))].sum(axis=1)
    return (loss.mean(), *np.quantile(sums[:,0]/sums[:,1],[.025,.975]))


def main(src, market, recipe, folds):
    d = panel(src,market,recipe,folds)
    items, models = [], []
    for year in (2021,2022,2023):
        fit, ev = train_before(d,year), d[d.year==year].copy()
        assert fit.settled.max()<ev.opened.min()
        ev["fit_n"], ev["prior"] = len(fit), fit.y.mean()
        for name, cols in [("state",BASE),("season",BASE+SEASON)]:
            model = make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,tol=1e-9))
            model.fit(fit[cols], fit.y)
            sc, lr = model[0], model[1]
            assert lr.n_iter_[0]<lr.max_iter
            ev[name] = model.predict_proba(ev[cols])[:,1]
            models.append(dict(year=year,arm=name,features=cols,mean=sc.mean_.tolist(),
                scale=sc.scale_.tolist(),coeff=lr.coef_[0].tolist(),intercept=lr.intercept_[0],
                fit_n=len(fit),last_settled=int(fit.settled.max())))
        items.append(ev)
    scored = pd.concat(items)
    scored["week"] = pd.to_datetime(scored.opened,utc=True).dt.strftime("%G-W%V")
    stats, paired = [], []
    for year, annual in [("all",scored), *scored.groupby("year")]:
        for cohort,g in [("all",annual), *annual.groupby("cohort")]:
            delta,lo,hi = paired_interval(g)
            paired.append(dict(year=year,cohort=cohort,n=len(g),delta=delta,lo=lo,hi=hi))
            for arm in ("prior","state","season"):
                p = g[arm]
                stats.append(dict(year=year,cohort=cohort,arm=arm,n=len(g),tp=g.y.sum(),
                    mean_p=p.mean(),brier=((p-g.y)**2).mean(),auc=roc_auc_score(g.y,p),
                    win_auc=roc_auc_score(g.net>0,p),
                    rho=spearmanr(p,g.net).statistic if p.nunique()>1 else np.nan))
    scored.to_csv(OUT/"fills.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(stats).to_csv(OUT/"metrics.csv",index=False)
    pd.DataFrame(paired).to_csv(OUT/"paired.csv",index=False)
    (OUT/"models.json").write_text(json.dumps(models,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("src","market","recipe","folds"):
        p.add_argument(name,type=Path)
    main(**vars(p.parse_args()))
