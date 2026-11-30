"""Independent close-of-bar replay of Option 3's nine mature H1 spectral inputs."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role507_prefix import module


def last_stop(rows, window=256, stride=96):
    """Exclusive stop of latest complete scheduled window, INCLUDING today's close."""
    if rows < window:
        return None
    return window + ((rows-window)//stride)*stride


def endpoint(returns, stop, psd):
    freq, power=psd(returns[stop-256:stop])
    prob=power/power.sum()
    values={f"mt_psd_{target:.2f}":power[np.argmin(abs(freq-target))]
            for target in (.05,.1,.15,.2,.3,.4)}
    values.update(mt_spec_entropy=-(prob*np.log(prob+1e-12)).sum(),
                  mt_dominant_freq=freq[power.argmax()],mt_spectral_centroid=(freq*power).sum()/power.sum())
    return values


def replay(lake,forecasts,asset):
    worker=module(lake/"_scripts/workers/stage23_signal_decomposition_worker.py")
    pre=[("timestamp","<",pd.Timestamp("2024",tz="UTC"))]
    bars=pd.read_parquet(lake/f"features/trading_asset_data/{asset}/1h.parquet",filters=pre)
    stored=pd.read_parquet(lake/f"features/trading_asset_features/{asset}/1h/multitaper.parquet",filters=pre)
    np.testing.assert_array_equal(bars.timestamp,stored.timestamp)
    ts=pd.to_datetime(forecasts.loc[forecasts.asset==asset.upper(),"t"],unit="s",utc=True)
    origins=pd.Index(bars.timestamp+pd.Timedelta(hours=1)).get_indexer(ts)
    assert (origins>=24).all() and len(origins)
    grid=origins[:,None]+np.arange(-24,1,2)
    assert np.all(bars.timestamp.array.asi8[grid]+3600*10**9 ==
                  ts.array.as_unit("ns").asi8[:,None]+np.arange(-24,1,2)*3600*10**9)
    returns=np.log(bars.close/bars.close.shift(1)).to_numpy()
    # Only prefix data is used. Cache refreshes shared by neighbouring origins.
    calc=lru_cache(None)(lambda stop:endpoint(returns,stop,worker.multitaper_psd))
    ix=np.unique(grid)
    rows=pd.DataFrame([calc(last_stop(int(i+1))) for i in ix],index=ix).astype("float32")
    np.testing.assert_array_equal(rows,stored.loc[ix,rows.columns])
    return dict(asset=asset,origins=len(origins),unique_slot_rows=len(ix),spectral_values=rows.size,
                current_refresh=int(np.isin(origins,ix[(ix+1-256)%96==0]).sum()),
                windows_touching_refresh=int((((grid+1-256)%96==0).any(axis=1)).sum()),
                mismatches=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ["lake","forecasts","out"]:
        p.add_argument(key,type=Path)
    a=p.parse_args()
    forecasts=pd.read_csv(a.forecasts)
    pd.DataFrame([replay(a.lake,forecasts,k) for k in ("usdjpy","nzdusd")]).to_csv(a.out,index=False)
