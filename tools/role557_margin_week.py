"""NON_GOVERNING: leave-one-calibration-week-out, with frozen 555 scores."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role555_exit_value import KEY, ROOT, first, margin, panel, splits
from tools.role556_margin_transfer import OUT as Y556, SOURCE, scored

OUT=ROOT/"557_margin_week"


def complement(cal, held, low, high):
    low=min(low,held.opened.min())
    high=max(high,held.settled.max())
    return cal[(cal.settled<=low)|(cal.opened>=high)]


def compare(held,turns,base,chosen):
    x=held[KEY].set_index(KEY).copy()
    for name,th in [("full",base),("omitted",chosen)]:
        picks=first(turns,turns.score,th).set_index(KEY)
        assert picks.index.is_unique and picks.index.isin(x.index).all()
        x[name+"_bar"]=picks.bar.reindex(x.index,fill_value=-1)
        x[name+"_usd"]=picks.delta.reindex(x.index,fill_value=0.)
    a,b=x.full_bar,x.omitted_bar
    x["new_close"]=(a<0)&(b>=0)
    x["new_hold"]=(a>=0)&(b<0)
    x["retimed"]=(a>=0)&(b>=0)&(a!=b)
    assert ((a!=b)==(x.new_close|x.new_hold|x.retimed)).all()
    return x.reset_index()


def main(src,market,recipe,folds):
    turns,orders=panel(src,market,recipe,folds)
    bars=pd.read_parquet(market/"bars.parquet",columns=["timestamp","available_at"])
    bars=bars[(bars.timestamp.dt.year>=2020)&(bars.available_at.dt.year<2025)]
    orders["opened"]=bars.timestamp.array.as_unit("ns").asi8[orders.entry]
    orders["settled"]=bars.available_at.array.as_unit("ns").asi8[orders.hold_exit]
    orders["week"]=pd.to_datetime(orders.opened,utc=True).dt.strftime("%G-%V")
    archive=pd.read_csv(Y556/"ledger.csv.gz",float_precision="round_trip").query("period=='cal'")
    summary=[];weeks=[];ledgers=[]
    for model in json.loads((SOURCE/"models.json").read_text()):
        y,arm=model["year"],model["arm"]
        fit,cal,_=splits(turns,y)
        _,book,_=splits(orders,y)
        train=scored(fit,model).score
        cal=scored(cal,model)
        frozen=margin(train,cal,cal.score)
        old=archive.query("fold==@y and arm==@arm").set_index(KEY).sort_index()
        np.testing.assert_allclose(frozen,old.threshold,atol=1e-12,rtol=0)
        base=compare(book,cal,frozen,frozen).set_index(KEY).sort_index()
        pd.testing.assert_index_equal(old.index,base.index)
        np.testing.assert_array_equal(base.full_bar,old.bar.fillna(-1))
        np.testing.assert_allclose(base.full_usd,old.delta,atol=1e-8,rtol=0)
        records=[]
        for week,held in book.groupby("week"):
            low=pd.to_datetime(week+"-1",format="%G-%V-%u",utc=True).value
            high=low+7*24*3600*10**9
            remain=complement(cal,held,low,high)
            test=cal[cal.entry.isin(held.entry)]
            assert not remain.entry.isin(held.entry).any() and len(remain)>0
            th=margin(train,remain,remain.score)
            x=compare(held,test,frozen,th)
            ledgers.append(x.assign(fold=y,arm=arm,week=week))
            records.append(dict(fold=y,arm=arm,week=week,orders=len(x),full_threshold=frozen,
                threshold=th,changed=th!=frozen,abstain=np.isinf(th),training_reports=len(remain),
                purged_extra_reports=len(cal)-len(remain)-len(test),closed=(x.omitted_bar>=0).sum(),
                full_closed=(x.full_bar>=0).sum(),new_close=x.new_close.sum(),new_hold=x.new_hold.sum(),
                retimed=x.retimed.sum(),omitted_usd=x.omitted_usd.sum(),full_usd=x.full_usd.sum()))
        w=pd.DataFrame(records)
        assert w.orders.sum()==len(book)
        np.testing.assert_allclose(w.full_usd.sum(),old.delta.sum(),atol=1e-8,rtol=0)
        weeks.append(w)
        summary.append(dict(fold=y,arm=arm,weeks=len(w),threshold=frozen,
            orders=w.orders.sum(),weeks_changed=w.changed.sum(),weeks_abstain=w.abstain.sum(),
            changed_orders=w[["new_close","new_hold","retimed"]].sum().sum(),full_closed=w.full_closed.sum(),
            closed=w.closed.sum(),full_usd=w.full_usd.sum(),omitted_usd=w.omitted_usd.sum(),
            difference_usd=(w.omitted_usd-w.full_usd).sum()))
    pd.DataFrame(summary).to_csv(OUT/"summary.csv",index=False)
    pd.concat(weeks).to_csv(OUT/"weeks.csv",index=False)
    pd.concat(ledgers).to_csv(OUT/"orders.csv.gz",index=False,compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("src","market","recipe","folds"):
        p.add_argument(k,type=Path)
    main(**vars(p.parse_args()))
