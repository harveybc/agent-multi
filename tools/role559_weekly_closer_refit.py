"""Offline paired replay of frozen vs expanding weekly Ridge, same margin."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from tools.role555_exit_value import KEY, first, panel, splits, targets
from tools.role556_margin_transfer import ROOT, SOURCE, OUT as Y556, scored
from tools.role558_weekly_forward import intervals

OUT=ROOT/"559_weekly_closer_refit"


def matrix(frame,model):
    return (frame[model["features"]].to_numpy()-model["mean"])/model["scale"]


def weekly_fit(fit,test,monday,model):
    new=test[test.settled<monday]
    assert fit.settled.max()<monday and (new.opened<monday).all()
    data=pd.concat([fit,new],ignore_index=True)
    reg=Ridge(alpha=1.,solver="svd").fit(matrix(data,model),data.value_r)
    if new.empty:
        np.testing.assert_allclose(reg.coef_,model["coeff"],atol=1e-12,rtol=0)
        np.testing.assert_allclose(reg.intercept_,model["intercept"],atol=1e-12,rtol=0)
    return reg,new


def main(src,market,recipe,folds):
    turns,orders=panel(src,market,recipe,folds)
    df=targets(turns,orders)
    dt=pd.to_datetime(orders.entry_time,utc=True)
    orders["monday"]=(dt.dt.floor("D")-pd.to_timedelta(dt.dt.weekday,unit="D")).array.as_unit("ns").asi8
    old=pd.read_csv(Y556/"ledger.csv.gz",float_precision="round_trip").query("period=='eval'")
    weights=[];weeks=[];books=[]
    for m in json.loads((SOURCE/"models.json").read_text()):
        y,arm=m["year"],m["arm"]
        fit,_,test=splits(df,y)
        test=scored(test,m)
        archive=old.query("fold==@y and arm==@arm").set_index(KEY).sort_index()
        th=archive.threshold.iloc[0]
        book=orders[orders.year==y]
        pd.testing.assert_index_equal(book.set_index(KEY).sort_index().index,archive.index)
        assert archive.threshold.nunique()==1 and fit.year.max()<y
        for monday,held in book.groupby("monday"):
            reg,new=weekly_fit(fit,test,monday,m)
            ts=test[test.entry.isin(held.entry)].copy()
            assert ts.empty or ts.opened.min()>=monday
            ts["adaptive"]=reg.predict(matrix(ts,m)) if len(ts) else np.array([])
            fixed=first(ts,ts.score,th).set_index(KEY)
            adapt=first(ts,ts.adaptive,th).set_index(KEY)
            x=held[KEY].set_index(KEY)
            for label,picks in [("fixed",fixed),("weekly",adapt)]:
                x[label+"_bar"]=picks.bar.reindex(x.index,fill_value=-1)
                x[label+"_usd"]=picks.delta.reindex(x.index,fill_value=0.)
            a=archive.loc[x.index]
            np.testing.assert_array_equal(x.fixed_bar,a.bar.fillna(-1))
            np.testing.assert_allclose(x.fixed_usd,a.delta,rtol=0,atol=1e-8)
            stamp=dict(fold=y,arm=arm,monday=str(pd.Timestamp(monday,tz="UTC").date()))
            weeks.append(dict(**stamp,period="eval",margin=th,added_turns=len(new),
                added_orders=new.entry.nunique(),orders=len(x),turns=len(ts),fixed_closed=len(fixed),
                weekly_closed=len(adapt),changed=(x.fixed_bar!=x.weekly_bar).sum(),fixed_usd=x.fixed_usd.sum(),
                weekly_usd=x.weekly_usd.sum(),fixed_sse=((ts.score-ts.value_r)**2).sum(),
                weekly_sse=((ts.adaptive-ts.value_r)**2).sum()))
            weights.append(dict(**stamp,fit_turns=len(fit)+len(new),intercept=reg.intercept_,
                coeff=reg.coef_.tolist(),last_added=str(pd.Timestamp(new.settled.max(),tz="UTC")) if len(new) else None))
            books.append(x.reset_index().assign(**stamp))
    d=pd.concat(books)
    assert not d.duplicated(["arm"]+KEY).any()
    w=pd.DataFrame(weeks)
    cols=["orders","turns","weekly_closed","fixed_closed","changed","weekly_usd","fixed_usd","weekly_sse","fixed_sse"]
    summary=w.groupby(["fold","arm"])[cols].sum()
    for k in ("weekly","fixed"):
        summary[k+"_rmse_r"]=np.sqrt(summary.pop(k+"_sse")/summary.turns)
    summary.assign(vs_fixed=summary.weekly_usd-summary.fixed_usd).to_csv(OUT/"summary.csv")
    intervals(w).to_csv(OUT/"intervals.csv",index=False)
    w.to_csv(OUT/"weeks.csv",index=False)
    d.to_csv(OUT/"orders.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (OUT/"weights.json").write_text(json.dumps(weights,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("src","market","recipe","folds"):
        p.add_argument(k,type=Path)
    main(**vars(p.parse_args()))
