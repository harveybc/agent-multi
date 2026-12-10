"""NON_GOVERNING: causal seasonal/regime component experiment; no account or optimizer."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

GRID = list(product((0, 1, 2), (0, 1), (24, 96), (.5, 1.5)))
WINDOW, STEP = 480, 120
FIELDS = ("trend", "season", "residual", "sigma", "forecast")


def runs(mask):
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return changes.reshape(-1, 2)


def transform(x, clock, config):
    harmonic, order, noise_window, band = config
    result = np.full((len(x), len(FIELDS)), np.nan)
    angle = 2 * np.pi * np.asarray(clock)[:, None] / np.array([24., 168.])
    basis = np.stack((np.sin(angle), np.cos(angle)), axis=2).reshape(len(x), 4)[:, :2*harmonic]
    for start, end in runs(np.isfinite(x)):
        for i in range(start+WINDOW, end, STEP):
            j = min(i+STEP, end)
            past = x[i-WINDOW:i]
            X = np.column_stack((np.ones(WINDOW), np.linspace(-1, 1, WINDOW), basis[i-WINDOW:i]))
            beta = np.linalg.lstsq(X, past, rcond=None)[0][2:]
            season = basis[i-WINDOW:j] @ beta
            z = x[i-WINDOW:j] - season
            d = np.diff(z)
            train = d[:WINDOW-1]
            mu = train.mean()
            u = train[:-1]-mu
            phi = np.clip(u @ (train[1:]-mu)/max(float(u @ u), 1e-30), -.98, .98) if order else 0.
            # d[k] ends at z[k+1]. sigma for z[k+2] uses only d up to k.
            scales = pd.Series(d).rolling(noise_window).std(ddof=1).to_numpy()
            level = z[WINDOW-1] if i == start+WINDOW else x[i-1]-result[i-1, 2]-season[WINDOW-1]
            for k in range(WINDOW, len(z)):
                prediction = level + mu + phi*(d[k-2]-mu)
                sigma = scales[k-2]
                innovation = z[k]-prediction
                # Bound the part assigned to noise; a large shock is not silently clipped.
                residual = .75 * max(-band*sigma, min(band*sigma, innovation))
                level = z[k]-residual
                result[i+k-WINDOW] = level, season[k], residual, sigma, prediction+season[k]
    return result


def pivot_metrics(x, y, hours, prominence):
    matched, detected, actual = [], 0, 0
    signs = set()
    valid = np.isfinite(x) & np.isfinite(y)
    for a, b in runs(valid):
        for idx in np.split(np.arange(a, b), np.flatnonzero(np.diff(hours[a:b]) != 1)+1):
            if len(idx) < 9:
                continue
            for sign in (1, -1):
                def peaks(s):
                    return find_peaks(sign*s[idx], distance=7, prominence=prominence)[0]
                p, q = peaks(x), peaks(y)
                actual += len(p)
                detected += len(q)
                if len(p):
                    signs.add(sign)
                if not len(q) or not len(p):
                    continue
                k = q.searchsorted(p)
                l, r = q[np.maximum(0,k-1)], q[np.minimum(k,len(q)-1)]
                lag = np.where(abs(l-p) <= abs(r-p), l, r)-p
                matched.extend(lag[abs(lag)<=3].tolist())
    return dict(actual=actual, detected=detected, matched=len(matched), signs=len(signs),
                recall=len(matched)/actual if actual else 0., precision=len(matched)/detected if detected else 0.,
                lag_p90=float(np.quantile(np.abs(matched), .9)) if matched else None,
                lag_signed_mean=float(np.mean(matched)) if matched else None)


def score(x, y, hours, mask, prom):
    q = np.isfinite(y[:,4]) & mask & np.isfinite(np.r_[np.nan, x[:-1]])
    base = np.abs((x-np.r_[np.nan,x[:-1]])[q]).sum()
    m = pivot_metrics(x, y[:,0]+y[:,1], hours, prom)
    m.update(n=int(q.sum()), mae_ratio=float(np.abs(x[q]-y[q,4]).sum()/base) if base>0 else None)
    return m


def allowed(m):
    return (m["mae_ratio"] is not None and m["signs"] == 2 and m["recall"] >= .90 and
            m["precision"] >= .90 and m["lag_p90"] is not None and m["lag_p90"] <= 1)


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, sort_keys=True)+"\n")
    tmp.replace(path)


def load_data(root):
    meta = json.loads((root/"manifest.json").read_text())
    for name, sha in meta["inputs"].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != sha:
            raise ValueError("input hash: "+name)
    df = pd.read_parquet(root/"panel.parquet")
    # The producer stamps open time; the strict decision clock stamps close time.
    df.index = df.index + pd.Timedelta(hours=1)
    df = df.loc["2020":"2024"]
    df = df.loc[df.index < pd.Timestamp("2024-12-30", tz="UTC")]
    if not df.index.is_monotonic_increasing or df.index.has_duplicates or list(df.columns)!=meta["columns"]:
        raise ValueError("panel identity")
    with np.load(root/"mask.npz") as m:
        strict = df.index.as_unit("ns").asi8
        admitted = m["time"][~m["affected"]]
        support = np.isin(strict, admitted)
        np.testing.assert_array_equal(strict[support],admitted[admitted>=pd.Timestamp("2020",tz="UTC").value])
    if (sum(support & (df.index.year<2024)),sum(support & (df.index.year==2024))) != (22004,5881):
        raise ValueError("strict clock")
    return df, support


def feature(job):
    root, index = job
    df, support = load_data(root)
    name = df.columns[index]
    x = df[name].to_numpy(dtype=float)
    hours = df.index.as_unit("ns").asi8//3600000000000
    years = np.asarray(df.index.year)
    prefix = years < 2024
    dx = np.diff(x[prefix])
    dx = dx[np.isfinite(dx)]
    prom = max(1e-15, .5 * 1.4826 * np.median(abs(dx-np.median(dx))))
    protected = name.startswith(("cal.","ev.","rg.gmm.","hb.r1.phase","px.hours_since_session"))
    sweep, best, best_score = [], None, 1.
    if not protected:
        for cfg in GRID:
            y = transform(x[prefix],hours[prefix],cfg)
            scores = []
            for yr in range(2020,2024):
                m = years[prefix]==yr
                scores.append(score(x[prefix][m], y[m], hours[prefix][m], support[prefix][m], prom))
            sweep.append(dict(config=cfg, fit=scores))
            if all(map(allowed,scores)):
                val = float(np.median([s["mae_ratio"] for s in scores]))
                if val < best_score:
                    best, best_score = cfg, val
    # Only now may the selected configuration emit a value on the monitor.
    if best:
        y = transform(x,hours,best)
        reconstructed = y[:,:3].sum(1)
        valid = np.isfinite(reconstructed)
        np.testing.assert_allclose(reconstructed[valid],x[valid],rtol=1e-11,atol=1e-12)
    else:
        y = np.full((len(x),5), np.nan)
        y[:,:3] = np.column_stack((x, np.zeros(len(x)), np.zeros(len(x))))
        y[:,4] = np.r_[np.nan,x[:-1]]
        y[~np.isfinite(x)] = np.nan
    m = years==2024
    monitor = score(x[m], y[m], hours[m], support[m], prom)
    tag = f"f{index:02d}"
    path = root/(tag+".npz")
    np.savez_compressed(path, hour_utc=hours, observed=x, strict=support, **dict(zip(FIELDS,y.T)))
    save_json(root/(tag+".json"), dict(feature=name,index=index,mode="protected_raw" if protected else
              "candidate" if best else "raw_control", selected=best, prominence=prom, sweep=sweep,
              monitor=monitor, packet_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))


def main():
    from concurrent.futures import ProcessPoolExecutor
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("shard",type=int)
    p.add_argument("workers",type=int)
    a = p.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(feature,[(a.root,i) for i in range(a.shard,61,3)]))


if __name__=="__main__":
    main()
