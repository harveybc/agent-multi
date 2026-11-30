"""Rebuild Option 3 inputs without targets. No account, training or 2024 evaluation."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HOUR = pd.Timedelta(hours=1)
HASH = {
    "nzdusd": "88558cc5376c7835d8c40dfac94f6c4a4e74bce686ee4112b64105976a3458ac",
    "usdchf": "4c7b4c1f1afc0107fca8a74df8523cb8d9e00aa3ec53a2328333b959693c1d56",
    "usdjpy": "bd6eba0315d55904661d6b65662208c9ae94e9b8523340444bc0c7b8ac68a7bd",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def run(a, asset):
    workers = a.lake / "_scripts/workers"
    w22 = module(workers / "stage22_trading_features_worker.py")
    w23 = module(workers / "stage23_signal_decomposition_worker.py")
    builder = module(a.builder)
    recipe = a.recipes / asset / "recipe_selected.json"
    cols = json.loads(recipe.read_text())["list"]["columns"]
    fs = list(dict.fromkeys(name.split(".")[0] for name in cols))
    bars = pd.read_parquet(a.lake / f"features/trading_asset_data/{asset}/1h.parquet",
                           filters=[("timestamp", "<", pd.Timestamp("2024", tz="UTC"))])
    g10 = pd.read_parquet(a.lake / f"market_data/forex/g10/{asset}/1h.parquet",
                          filters=[("datetime", "<", pd.Timestamp("2024", tz="UTC"))])
    assert bars.timestamp.is_unique and bars.timestamp.is_monotonic_increasing
    np.testing.assert_array_equal(bars.timestamp, g10.datetime)
    np.testing.assert_array_equal(bars[["open","high","low","close"]],
                                  g10[["open","high","low","close"]])
    fns = dict(technical=w22.compute_technical, statistical=w22.compute_statistical,
               wavelet=lambda b: w23.compute_wavelet(b)[0], emd=lambda b: w23.compute_emd_proxy(b)[0],
               fracdiff=lambda b: w23.compute_fracdiff(b)[0], multitaper=lambda b: w23.compute_multitaper(b,"1h")[0])
    close = pd.DatetimeIndex(bars.timestamp) + HOUR
    slots = np.flatnonzero(builder.in_session(close.tz_localize(None).to_numpy()) &
                           (close >= pd.Timestamp("2016",tz="UTC")) & (close < pd.Timestamp("2024",tz="UTC")))
    forecast = pd.read_csv(a.forecasts)
    forecast = forecast[forecast.asset == asset.upper()]
    ft = pd.DatetimeIndex(pd.to_datetime(forecast.t,unit="s",utc=True))
    assert len(ft) and ft.is_unique
    idx = close.get_indexer(ft)
    assert (idx >= 0).all()
    # Stratify endpoint replays: first and last origin in each month, plus
    # every origin on the producer's 96-row spectral refresh boundary.
    endpoints = set(idx[idx % 96 == 255 % 96])
    for m in set(ft.month):
        points = idx[ft.month == m]
        endpoints.update([points[0],points[-1]])
    ends = np.array(sorted(endpoints))
    stored = {}
    family_rows = []
    for fam in fs:
        names = [x.split(".",1)[1] for x in cols if x.startswith(fam+".")]
        path = a.lake/f"features/trading_asset_features/{asset}/1h/{fam}.parquet"
        source = pd.read_parquet(path,columns=["timestamp",*names],
                                 filters=[("timestamp","<",pd.Timestamp("2024",tz="UTC"))])
        np.testing.assert_array_equal(source.timestamp,bars.timestamp)
        stored.update({fam+"."+k: source[k].to_numpy()[slots] for k in names})
        batch = fns[fam](bars)[names]
        np.testing.assert_allclose(batch.iloc[idx],source[names].iloc[idx],rtol=1e-6,atol=1e-8)
        failures = 0
        changed = set()
        for j in ends:
            prefix = fns[fam](bars.iloc[:j+1])[names].iloc[-1]
            same = np.isclose(prefix,source[names].iloc[j],rtol=1e-6,atol=1e-8,equal_nan=True)
            failures += int(not same.all())
            changed.update(np.asarray(names)[~same])
        family_rows.append(dict(asset=asset,family=fam,columns=len(names),origins=len(idx),
                                endpoint_checks=len(ends),endpoint_failures=failures,
                                changed_columns=";".join(sorted(changed)),sha256=sha(path)))
    raw=np.column_stack([stored[k] for k in cols]).astype(np.float64)
    z=builder.expanding_z(raw,2000)
    at=close[slots].get_indexer(ft)
    grid=at[:,None]+np.arange(-24,1,2)
    assert (grid>=0).all() and (close[slots].asi8[grid] == ft.as_unit("ns").asi8[:,None]+np.arange(-24,1,2)*HOUR.value).all()
    arpath=a.arrays/(asset+".npz")
    assert sha(arpath)==HASH[asset]
    with np.load(arpath,allow_pickle=False) as ar:
        positions=pd.Index(ar["ts"]).get_indexer(ft.as_unit("ns").asi8)
        assert (positions>=0).all()
        ref=ar["windows"][positions][:,:,[ar["names"].tolist().index(k) for k in cols]]
        np.testing.assert_array_equal(ref,z[grid])
    offsets=np.array([5-int(d.dst().total_seconds()/3600) for d in ft.tz_convert("Europe/London")])
    physical=ft+pd.to_timedelta(offsets,unit="h")
    business=builder.in_session(physical.tz_localize(None).to_numpy())
    return family_rows,dict(asset=asset,cols=len(cols),forecasts=len(ft),outside_corrected_session=int((~business).sum()),
                            matching_tensor_values=int(ref.size),recipe_sha256=sha(recipe),array_sha256=HASH[asset])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("lake","builder","recipes","arrays","forecasts","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    families=[]; assets=[]
    for asset in HASH:
        rows,summary=run(a,asset)
        families.extend(rows);assets.append(summary)
    a.out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(families).to_csv(a.out/"families.csv",index=False)
    pd.DataFrame(assets).to_csv(a.out/"windows.csv",index=False)
