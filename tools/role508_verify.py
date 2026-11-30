"""Verify persisted development arrays before accepting a training handoff."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role507_prefix import sha
from tools.role508_build import ASSETS, CUTS, H, STL, align, endpoint_series, session


def verify(lake,folder):
    info=json.loads((folder/"bundle.json").read_text())
    assert info["schema"]=="option3.h6.corrected_clock.v2"
    assert [x["asset"] for x in info["assets"]]==list(ASSETS)
    results=[]
    for item in info["assets"]:
        k=item["asset"];p=folder/(k+".npz")
        if sha(p)!=item["file_sha256"]:raise ValueError("bundle hash: "+k)
        with np.load(p) as ar:
            t=pd.to_datetime(ar["ts"],unit="ns",utc=True)
            nominal=pd.to_datetime(ar["source_bar_open_nominal_ns"],unit="ns",utc=True)
            np.testing.assert_array_equal(t,align(nominal)+H)
            assert session(t).all() and t.max()<CUTS[-1] and t.is_unique and t.is_monotonic_increasing
            assert not ((t>=pd.Timestamp("2023-07-03",tz="UTC"))&(t<pd.Timestamp("2023-07-10",tz="UTC"))).any()
            x,y,ok,valid=ar["windows"],ar["y"],ar["input_ok"],ar["valid"]
            assert x.shape==(len(t),13,114) and valid.sum()==item["valid"]
            np.testing.assert_array_equal(valid,ok&np.isfinite(y))
            assert np.isfinite(x[ok]).all()
            ids=np.flatnonzero(ok)
            np.testing.assert_array_equal(t.asi8[ids]-t.asi8[ids-24],np.full(len(ids),24*H.value))
            ids=np.flatnonzero(valid)
            np.testing.assert_array_equal(t.asi8[ids+6]-t.asi8[ids],np.full(len(ids),6*H.value))
            np.testing.assert_array_equal(CUTS.searchsorted(t[ids],side="right"),CUTS.searchsorted(t[ids+6],side="right"))
            close=pd.read_parquet(lake/f"market_data/forex/g10/{k}/1h.parquet",
                columns=["datetime","close"],filters=[("datetime","<",CUTS[-1])]).set_index("datetime").close.reindex(nominal)
            assert np.isfinite(close).all()
            for year in range(2016,2024):
                ix=ids[t[ids].year==year]
                if not len(ix):raise ValueError("no valid decisions "+str(year))
                anchors=ix[np.linspace(0,len(ix)-1,5,dtype=int)]
                for i in anchors:
                    s=endpoint_series(close.iloc[i-383:i+7].to_numpy(),STL)
                    np.testing.assert_array_equal(y[i],np.float32(s[-1]-s[-7]))
                results.append(dict(asset=k,year=year,valid=len(ix),recomputed_labels=len(anchors)))
    return pd.DataFrame(results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("lake","bundle","report"):p.add_argument(k,type=Path)
    a=p.parse_args()
    verify(a.lake,a.bundle).to_csv(a.report,index=False)
