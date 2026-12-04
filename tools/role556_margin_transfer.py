"""Offline attribution of margin transfer; no fit or threshold selection."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role555_exit_value import BASE, KEY, SEASON, ROOT, OUT as SOURCE, first, panel, splits, targets

OUT = ROOT/"556_margin_transfer"


def scored(frame, model):
    expected = BASE if model["arm"]=="state" else BASE+SEASON
    assert model["features"]==expected
    x = (frame[expected].to_numpy()-model["mean"])/model["scale"]
    return frame.assign(score=x@model["coeff"]+model["intercept"])


def breakdown(cal, test, metric):
    rows=[]
    for band in sorted(set(cal.band)|set(test.band)):
        a,b=[x.loc[x.band==band,metric] for x in (cal,test)]
        p,q=len(a)/len(cal),len(b)/len(test)
        mix=within=unsupported=0.
        if len(a) and len(b):
            mix=(q-p)*(a.mean()+b.mean())/2
            within=(p+q)*(b.mean()-a.mean())/2
        else:
            unsupported=b.sum()/len(test)-a.sum()/len(cal)
        rows.append(dict(metric=metric,band=band,mix=mix,within=within,unsupported=unsupported))
    d=pd.DataFrame(rows)
    np.testing.assert_allclose(d[["mix","within","unsupported"]].sum().sum(),
                               test[metric].mean()-cal[metric].mean(),atol=1e-10,rtol=0)
    return d


def main(src,market,recipe,folds):
    turns,orders=panel(src,market,recipe,folds)
    turns=targets(turns,orders)
    bars=pd.read_parquet(market/"bars.parquet",columns=["timestamp","available_at"])
    bars=bars[(bars.timestamp.dt.year>=2020)&(bars.available_at.dt.year<2025)]
    orders["opened"]=bars.timestamp.array.as_unit("ns").asi8[orders.entry]
    orders["settled"]=bars.available_at.array.as_unit("ns").asi8[orders.hold_exit]
    assert np.array_equal(orders.opened,pd.to_datetime(orders.entry_time,utc=True).array.as_unit("ns").asi8)
    models=json.loads((SOURCE/"models.json").read_text())
    read=lambda name: pd.read_csv(SOURCE/name,float_precision="round_trip")
    ref=read("utility.csv").query("rule=='margin'").set_index(["year","arm"])
    preds=read("scores.csv.gz")
    exits=read("exits.csv.gz").query("rule=='margin'")
    ledgers=[]; summaries=[]; changes=[]
    for m in models:
        y,arm=m["year"],m["arm"]
        r=ref.loc[(y,arm)]
        _,a,b=splits(turns,y)
        _,a_orders,b_orders=splits(orders,y)
        packs=[]
        for label,ts,book,net in [("cal",a,a_orders,r.cal_usd),("eval",b,b_orders,r.usd_vs_hold)]:
            ts=scored(ts,m)
            hits=first(ts,ts.score,r.threshold_r)
            np.testing.assert_allclose(hits.delta.sum(),net,atol=1e-8,rtol=0)
            if label=="cal":
                assert len(hits)>0, "median of calibration first crossings is undefined"
                cut=hits.score.median()
            else:
                saved=preds.query("year==@y and arm==@arm")
                pd.testing.assert_frame_equal(ts[KEY+["bar"]].reset_index(drop=True),
                                              saved[KEY+["bar"]].reset_index(drop=True))
                np.testing.assert_allclose(ts.score,saved.score_r,rtol=0,atol=1e-12)
                saved=exits.query("year==@y and arm==@arm")
                pd.testing.assert_frame_equal(hits[KEY+["bar"]].reset_index(drop=True),
                                              saved[KEY+["bar"]].reset_index(drop=True))
            d=book[KEY+["entry_time","side"]].merge(hits[KEY+["bar","score","delta","value_r"]],
                                                     how="left",validate="one_to_one")
            assert d.bar.notna().sum()==len(hits)
            d["eligible"]=d.entry.isin(ts.entry)
            d["peak_score"]=d.entry.map(ts.groupby("entry").score.max())
            d["band"]=np.select([d.bar.isna(),d.score<=cut],["hold","low"],default="high")
            d[["delta","value_r"]]=d[["delta","value_r"]].fillna(0.)
            d=d.assign(fold=y,arm=arm,period=label,threshold=r.threshold_r,band_cut=cut,
                       week=pd.to_datetime(d.entry_time,utc=True).dt.strftime("%G-%V"))
            packs.append(d);ledgers.append(d)
            summaries.append(dict(fold=y,arm=arm,period=label,orders=len(d),eligible=d.eligible.sum(),
                closed=len(hits),share=len(hits)/len(d),usd=d.delta.sum(),usd_per_open=d.delta.mean(),
                r_per_open=d.value_r.mean(),mean_score=hits.score.mean(),median_cut=cut))
        for metric in ("delta","value_r"):
            changes.append(breakdown(*packs,metric).assign(fold=y,arm=arm))
    d=pd.concat(ledgers)
    bands=d.groupby(["fold","arm","period","band"]).agg(n=("entry","size"),
        score_min=("score","min"),score_median=("score","median"),score_max=("score","max"),
        peak_median=("peak_score","median"),usd_mean=("delta","mean"),r_mean=("value_r","mean"),
        positive=("delta",lambda x:(x>1e-8).sum()),negative=("delta",lambda x:(x< -1e-8).sum()))
    idx=["fold","arm","period","week"]
    d.groupby(idx).agg(orders=("entry","size"),closed=("bar","count"),usd=("delta","sum")).to_csv(OUT/"weeks.csv")
    bands.to_csv(OUT/"bands.csv")
    d.to_csv(OUT/"ledger.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(summaries).to_csv(OUT/"transfer.csv",index=False)
    pd.concat(changes).to_csv(OUT/"decomposition.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("src","market","recipe","folds"):
        parser.add_argument(k,type=Path)
    main(**vars(parser.parse_args()))
