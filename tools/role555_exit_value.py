"""NON_GOVERNING: regress the paired exit value on the fixed 554 decision panel."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tools.role554_causal_exit import BASE, SEASON, ROOT, OUT as PRIOR, panel, splits

OUT = ROOT/"555_exit_value"
KEY = ["year","entry"]


def targets(df, orders):
    risk = orders.set_index(KEY)
    dollars = risk.units*(risk.entry_price-risk.sl).abs()
    assert dollars.index.is_unique and np.isfinite(dollars).all() and (dollars>0).all()
    result = df.join(dollars.rename("risk_usd"),on=KEY,validate="many_to_one")
    result["value_r"] = result.delta/result.risk_usd
    assert np.isfinite(result.value_r).all()
    np.testing.assert_allclose(result.value_r*result.risk_usd,result.delta,atol=1e-9,rtol=0)
    return result


def first(df,score,threshold):
    return df.loc[score>threshold].drop_duplicates(KEY,keep="first")


def margin(train_scores,cal,cal_scores):
    thresholds=np.unique(np.r_[0.,np.maximum(0.,np.quantile(train_scores,np.arange(50,100,5)/100)),np.inf])
    return max(thresholds,key=lambda th:(first(cal,cal_scores,th).delta.sum(),th))


def frozen_control(test):
    p=pd.read_csv(PRIOR/"probabilities.csv.gz",float_precision="round_trip").query("arm=='state'")
    expected=test.set_index(KEY+["bar"]).sort_index()
    observed=p.set_index(KEY+["bar"]).sort_index()
    pd.testing.assert_index_equal(expected.index,observed.index)
    np.testing.assert_allclose(expected.delta,observed.delta,atol=1e-8,rtol=0)
    thresholds=pd.read_csv(PRIOR/"utility.csv").query("arm=='state' and rule=='calibrated'").set_index("year")
    chosen=p[p.prob>=p.year.map(thresholds.threshold)].drop_duplicates(KEY)
    archive=pd.read_csv(PRIOR/"exits.csv.gz",float_precision="round_trip").query("arm=='state' and rule=='calibrated'")
    pd.testing.assert_frame_equal(chosen[KEY+["bar","delta"]].reset_index(drop=True),
                                  archive[KEY+["bar","delta"]].reset_index(drop=True))
    return chosen


def bootstrap(ledger):
    cols=["state_zero","state_margin","season_zero","season_margin","control","hold"]
    roll=ledger.groupby(["year","week"])[cols].sum()
    rng=np.random.default_rng(554)
    sums=np.zeros((10000,len(cols)))
    for _,grp in roll.groupby(level="year"):
        x=grp.to_numpy()
        sums+=x[rng.integers(len(x),size=(len(sums),len(x)))].sum(axis=1)
    rows=[]
    for i in range(4):
        for j in (4,5):
            ci=np.quantile(sums[:,i]-sums[:,j],[.025,.975])
            rows.append(dict(arm=cols[i],against=cols[j],weeks=len(roll),
                        usd=roll.iloc[:,i].sum()-roll.iloc[:,j].sum(),lo=ci[0],hi=ci[1]))
    return pd.DataFrame(rows)


def main(src,market,recipe,folds):
    df,orders=panel(src,market,recipe,folds)
    df=targets(df,orders)
    ledger=orders.loc[orders.year>2020,KEY+["entry_time"]].copy().set_index(KEY)
    ledger["week"]=pd.to_datetime(ledger.entry_time,utc=True).dt.strftime("%G-%V")
    ledger["hold"]=0.
    control=frozen_control(df[df.year>2020])
    ledger["control"]=control.set_index(KEY).delta.reindex(ledger.index,fill_value=0.)
    metrics=[]; policies=[]; weights=[]; predictions=[]; exits=[]
    for year in (2021,2022,2023):
        fit,cal,test=splits(df,year)
        assert fit.settled.max()<cal.opened.min() and cal.settled.max()<test.opened.min()
        keys=ledger.loc[[year]].index
        for arm,features in [("mean",[]),("state",BASE),("season",BASE+SEASON)]:
            if features:
                model=make_pipeline(StandardScaler(),Ridge(alpha=1.,solver="svd"))
                model.fit(fit[features],fit.value_r)
                train,val,pred=[model.predict(part[features]) for part in (fit,cal,test)]
                sc,reg=[v for _,v in model.steps]
                weights.append(dict(year=year,arm=arm,features=features,mean=sc.mean_.tolist(),
                    scale=sc.scale_.tolist(),coeff=reg.coef_.tolist(),intercept=reg.intercept_))
            else:
                train,val,pred=[np.full(len(part),fit.value_r.mean()) for part in (fit,cal,test)]
            assert all(np.isfinite(a).all() for a in (train,val,pred))
            err=pred-test.value_r
            metrics.append(dict(year=year,arm=arm,fit=len(fit),cal=len(cal),test=len(test),
                rmse_r=np.sqrt((err**2).mean()),mae_r=err.abs().mean(),
                bias_r=err.mean(),mean_fit_r=fit.value_r.mean()))
            predictions.append(test[KEY+["bar","value_r","delta","risk_usd"]].assign(arm=arm,score_r=pred))
            for rule,th in [("zero",0.),("margin",margin(train,cal,val))]:
                chosen=first(test,pred,th)
                exits.append(chosen[KEY+["bar","delta"]].assign(arm=arm,rule=rule))
                pnl=chosen.delta.sum()
                ledger.loc[keys,arm+"_"+rule]=chosen.set_index(KEY).delta.reindex(keys,fill_value=0.).to_numpy()
                policies.append(dict(year=year,arm=arm,rule=rule,threshold_r=th,
                    cal_usd=first(cal,val,th).delta.sum(),positions=len(keys),closed=len(chosen),
                    helped=(chosen.delta>1e-8).sum(),harmed=(chosen.delta< -1e-8).sum(),
                    usd_vs_hold=pnl,usd_vs_control=pnl-ledger.loc[keys,"control"].sum(),
                    usd_per_order=pnl/len(keys)))
    assert ledger.notna().all().all()
    for name,data in [("regression",pd.DataFrame(metrics)),("utility",pd.DataFrame(policies)),
                      ("paired_weeks",bootstrap(ledger))]:
        data.to_csv(OUT/(name+".csv"),index=False)
    for name,data in [("scores",pd.concat(predictions)),("exits",pd.concat(exits)),("orders",ledger.reset_index())]:
        data.to_csv(OUT/(name+".csv.gz"),index=False,compression={"method":"gzip","mtime":0})
    (OUT/"models.json").write_text(json.dumps(weights,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("src","market","recipe","folds"):
        p.add_argument(k,type=Path)
    main(**vars(p.parse_args()))
