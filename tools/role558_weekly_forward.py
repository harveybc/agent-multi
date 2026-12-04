"""NON_GOVERNING: freeze a margin for each week using only settled prior weeks."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role557_margin_week import KEY, ROOT, SOURCE, Y556, compare, margin, panel, scored, splits

OUT=ROOT/"558_weekly_forward"
WEEK=7*24*3600*10**9


def history(book, monday):
    prior=book[(book.monday>=monday-13*WEEK)&(book.monday<monday)]
    return prior[prior.groupby("monday").settled.transform("max")<monday]


def weekly_margin(train, turns, book, monday):
    prior=history(book,monday)
    known=turns[turns.entry.isin(prior.entry)]
    assert known.empty or known.settled.max()<monday
    return (np.inf if known.empty else margin(train,known,known.score)),prior,known


def intervals(weeks):
    rows=[]
    for arm,x in weeks.query("period=='eval'").groupby("arm"):
        rng=np.random.default_rng(554)
        sums=np.zeros((10000,2))
        for _,part in x.groupby("fold"):
            a=part[["weekly_usd","fixed_usd"]].to_numpy()
            sums+=a[rng.integers(len(a),size=(len(sums),len(a)))].sum(axis=1)
        for name,ref in [("hold",0.),("fixed",sums[:,1])]:
            lo,hi=np.quantile(sums[:,0]-ref,[.025,.975])
            rows.append(dict(arm=arm,against=name,weeks=len(x),lo=lo,hi=hi))
    return pd.DataFrame(rows)


def main(src,market,recipe,folds):
    turns,orders=panel(src,market,recipe,folds)
    bars=pd.read_parquet(market/"bars.parquet",columns=["timestamp","available_at"])
    bars=bars[(bars.timestamp.dt.year>=2020)&(bars.available_at.dt.year<2025)]
    orders["opened"]=bars.timestamp.array.as_unit("ns").asi8[orders.entry]
    orders["settled"]=bars.available_at.array.as_unit("ns").asi8[orders.hold_exit]
    day=pd.to_datetime(orders.opened,utc=True).dt.floor("D")
    orders["monday"]=day.array.as_unit("ns").asi8-day.dt.weekday*(WEEK//7)
    old=pd.read_csv(Y556/"ledger.csv.gz",float_precision="round_trip")
    weeks=[]; ledgers=[]
    for model in json.loads((SOURCE/"models.json").read_text()):
        y,arm=model["year"],model["arm"]
        start=pd.Timestamp(f"{y-1}-10-01",tz="UTC").value
        end=pd.Timestamp(str(y+1),tz="UTC").value
        fit,_,_=splits(turns,y)
        train=scored(fit,model).score
        book=orders[(orders.opened>=start)&(orders.opened<end)].copy()
        book["period"]=np.where(book.year==y,"eval","cal")
        tape=scored(turns[turns.entry.isin(book.entry)],model)
        archive=old.query("fold==@y and arm==@arm").set_index(KEY).sort_index()
        pd.testing.assert_index_equal(book.set_index(KEY).sort_index().index,archive.index)
        assert archive.threshold.nunique()==1 and fit.settled.max()<start
        fixed=archive.threshold.iloc[0]
        for monday,held in book.groupby("monday"):
            th,prior,known=weekly_margin(train,tape,book,monday)
            for period,h in held.groupby("period"):
                ts=tape[tape.entry.isin(h.entry)]
                x=compare(h,ts,fixed,th).rename(columns={"omitted_bar":"weekly_bar","omitted_usd":"weekly_usd",
                                                         "full_bar":"fixed_bar","full_usd":"fixed_usd"})
                a=archive.loc[x.set_index(KEY).index]
                np.testing.assert_array_equal(x.fixed_bar,a.bar.fillna(-1))
                np.testing.assert_allclose(x.fixed_usd,a.delta,rtol=0,atol=1e-8)
                iso=str(pd.Timestamp(monday,tz="UTC").date())
                stamp=dict(fold=y,arm=arm,period=period,monday=iso)
                weeks.append(dict(**stamp,prior_weeks=prior.monday.nunique(),prior_orders=len(prior),
                    prior_reports=len(known),last_settlement=str(pd.Timestamp(known.settled.max(),tz="UTC")) if len(known) else "",
                    threshold=th,fixed_threshold=fixed,orders=len(h),eligible=ts.entry.nunique(),
                    cold_orders=len(h) if known.empty else 0,abstention=int(np.isinf(th)),
                    weekly_closed=(x.weekly_bar>=0).sum(),fixed_closed=(x.fixed_bar>=0).sum(),
                    weekly_usd=x.weekly_usd.sum(),fixed_usd=x.fixed_usd.sum(),
                    changed=(x.weekly_bar!=x.fixed_bar).sum()))
                ledgers.append(x.assign(**stamp))
    w=pd.DataFrame(weeks)
    d=pd.concat(ledgers,ignore_index=True)
    assert not d.duplicated(["fold","arm"]+KEY).any()
    sums=w.groupby(["fold","arm","period"]).agg(weeks=("monday","size"),orders=("orders","sum"),
        eligible=("eligible","sum"),cold_orders=("cold_orders","sum"),abstain_weeks=("abstention","sum"),
        closed=("weekly_closed","sum"),fixed_closed=("fixed_closed","sum"),changed=("changed","sum"),
        weekly_usd=("weekly_usd","sum"),fixed_usd=("fixed_usd","sum"))
    sums.assign(vs_fixed=sums.weekly_usd-sums.fixed_usd).to_csv(OUT/"summary.csv")
    w.to_csv(OUT/"weeks.csv",index=False)
    intervals(w).to_csv(OUT/"intervals.csv",index=False)
    d.to_csv(OUT/"orders.csv.gz",index=False,compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("src","market","recipe","folds"):
        p.add_argument(k,type=Path)
    main(**vars(p.parse_args()))
