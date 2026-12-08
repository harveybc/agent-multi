"""Rebuild the five fitted channels of the selected61 panel. No training dispatch."""
import argparse
import hashlib
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from tools.audit_g3_producers import producers, rebuild


LEARNED = ["kf.lc.level_minus_close", "rg.gmm.p0", "rg.gmm.p1", "rg.gmm.p2", "rg.gmm.entropy"]
HOUR = pd.Timedelta(hours=1)
START = pd.Timestamp("2016-01-01", tz="UTC")


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"source hash mismatch: {path}")


def ordered(frame):
    index = frame.index
    if str(index.tz) != "UTC" or index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("non-unique, unordered or non-UTC clock")
    return frame


def fit_rows(frame):
    return ordered(frame).loc[(frame.index >= START - pd.DateOffset(years=1)) & (frame.index + HOUR < START)]


def replay56(job):
    frame, archived, cols, spec, state, closures = job
    loaded = producers(spec)
    calc = lambda f: rebuild(f.copy(), cols, state, closures, loaded)
    full = calc(frame)
    n = len(frame)-73
    short = calc(frame.iloc[:n])
    altered = frame.copy()
    altered.iloc[n:] *= 1.2
    altered = calc(altered)
    idx = full.index.intersection(archived.index)
    if len(idx) < 512:
        raise ValueError("too few archived rows for replay")
    def differences(a, b):
        if not a.index.equals(b.index) or list(a) != list(b):
            raise ValueError("misaligned replay")
        eq = np.isclose(a,b,atol=spec["parity_tolerance"],rtol=0,equal_nan=True)
        return {c:int(v) for c,v in zip(cols,(~eq).sum(axis=0)) if v}
    return dict(start=idx[0].isoformat(),end=idx[-1].isoformat(),rows=len(idx),
                mismatch_archive=differences(full.loc[idx],archived.loc[idx,cols]),
                mismatch_prefix=differences(full.iloc[:n],short),
                mismatch_future=differences(full.iloc[:n],altered.iloc[:n]))


def run(args, dest):
    read = lambda p: json.loads(Path(p).read_text())
    base, spec, recipe = read(args.history / "RESULT.json"), read(args.spec), read(args.recipe)
    for path, key in [(args.h1, "h1"), (args.spec, "spec"), (args.recipe, "recipe")]:
        checked(path, base["source_hashes"][key])
    for name in ("OHLC.parquet", "FEATURES.parquet"):
        checked(args.history / name, base["outputs"][name])
    checked(args.store, recipe["store"]["sha256"])
    for path, value in spec["pins"].items():
        if path == str(args.core) or Path(path).name in {"layer2_pool_h1.py", "kalman_llt.py"}:
            checked(path, value)
    checked(args.core, spec["pins"][str(args.core)])
    cols = recipe["list"]["columns"]
    if len(set(cols)) != 61 or not set(LEARNED).issubset(cols):
        raise ValueError("selected61 schema mismatch")
    l2 = producers(spec)[2]["layer2_pool_h1"]
    raw = pd.read_parquet(args.h1).set_index("Time")
    raw.index = pd.to_datetime(raw.index, utc=True)
    price = ["BidOpen", "BidHigh", "BidLow", "BidClose"]
    calibration = fit_rows(raw.rename(columns={x[3:]: x for x in price})[price])
    convert = lambda f: l2.parents(f.rename_axis("timestamp").reset_index())
    parents = convert(calibration)
    mask = np.ones(len(parents), dtype=bool)
    k_bars = calibration
    if args.kalman_fit == "all_pre2016":
        k_bars = ordered(raw.loc[raw.index+HOUR < START].rename(columns={x[3:]:x for x in price})[price])
    k = l2.fit_kalman(convert(k_bars),np.ones(len(k_bars),dtype=bool))
    g = l2.fit_gmm(parents, mask)
    if not (k["converged"] and g["converged"]):
        raise ValueError(f"producer fits failed: kalman={k['converged']}, gmm={g['converged']}")
    old = ordered(pd.read_parquet(args.history / "FEATURES.parquet")[cols])
    core = ordered(pd.read_parquet(args.store, columns=["timestamp", *cols]).set_index("timestamp"))
    source = ordered(pd.concat([old, core]))
    earlier = pd.read_parquet(args.history / "OHLC.parquet").rename(columns={x[3:].upper(): x for x in price})
    current = ordered(pd.read_parquet(args.core).set_index("timestamp"))
    if not (current["available_at"] == current.index + HOUR).all():
        raise ValueError("bar availability mismatch")
    bars = ordered(pd.concat([calibration, earlier[price], current.loc[:source.index[-1], price]]))
    if not source.index.isin(bars.index).all() or not (bars[price] > 0).all().all():
        raise ValueError("missing/nonpositive source quote")

    def apply(f):
        p = convert(f)
        return pd.concat([l2.apply_kalman(p, k)[0], l2.apply_gmm(p, g)[0]], axis=1)[LEARNED]

    repaired = apply(bars)
    checks = []
    for ts in [old.index[0], old.index[len(old)//2], core.index[0], core.index[len(core)//2]]:
        prefix = apply(bars.loc[:ts])
        np.testing.assert_array_equal(prefix.to_numpy(), repaired.loc[:ts].to_numpy())
        checks.append(ts.isoformat())
    out = source.copy()
    out[LEARNED] = repaired.loc[source.index, LEARNED]
    if not np.isfinite(out[LEARNED].to_numpy()).all():
        raise ValueError("nonfinite reconstructed fitted channel")
    keep = [c for c in cols if c not in LEARNED]
    pd.testing.assert_frame_equal(source[keep], out[keep], check_exact=True)
    panel = dest / "SELECTED61.parquet"
    out.to_parquet(panel)
    pd.testing.assert_frame_equal(out, pd.read_parquet(panel), check_exact=True)
    (dest / "PARAMS.json").write_text(json.dumps({"kalman": k, "gmm": g}, indent=2))
    result = dict(status="FIVE_CHANNEL_REPAIR_ONLY", training_launched=False,
                  source_hashes={**base["source_hashes"], "store": recipe["store"]["sha256"],
                                 "core": spec["pins"][str(args.core)], **base["outputs"]},
                  calibration_last_available=(calibration.index[-1]+HOUR).isoformat(),
                  calibration_first=calibration.index[0].isoformat(), kalman_rows=k["fit_rows"],
                  kalman_fit=args.kalman_fit,kalman_first=k_bars.index[0].isoformat(),
                  kalman_boundary=k["boundary_hits"], gmm_rows=g["fit_rows"], prefix_checks=checks,
                  unchanged_columns=len(keep), repaired_columns=LEARNED,
                  changed_rows={c:int((~np.isclose(source[c],out[c],rtol=0,atol=0,equal_nan=True)).sum()) for c in LEARNED},
                  rows=len(out), years={str(year):{"rows":len(f),"finite61":int(np.isfinite(f).all(axis=1).sum())}
                                         for year,f in out.groupby(out.index.year)},
                  panel_sha256=digest(panel), params_sha256=digest(dest/"PARAMS.json"))
    for name in ("CLOSURES.json","WARMUP_OHLC.parquet"):
        checked(args.history/name, base["outputs"][name])
    closures = read(args.history / "CLOSURES.json")
    prefix_quotes = pd.read_parquet(args.history/"OHLC.parquet")
    jobs = [(pd.concat([pd.read_parquet(args.history/"WARMUP_OHLC.parquet"),prefix_quotes]),old),
            (current.loc[:core.index[-1],price].rename(columns={x:x[3:].upper() for x in price}),core)]
    # Linux CPU workers inherit the verified producer namespace. Run BLAS single threaded.
    with ProcessPoolExecutor(max_workers=2,mp_context=get_context("fork")) as pool:
        result["replay56"] = list(pool.map(replay56,[(f,a,keep,spec,{"params":{"kalman":k,"gmm":g}},closures)
                                                     for f,a in jobs]))
    result["replay56_pass"] = all(not row[key] for row in result["replay56"]
                                  for key in ("mismatch_archive","mismatch_prefix","mismatch_future"))
    (dest / "RESULT.json").write_text(json.dumps(result, indent=2)+"\n")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name, default in {
        "spec":Path.home()/".local/share/agent-multi/g3-producers354-20261114-r6/SPEC.json",
        "h1":"/mnt/windows/experiment-logs/i6dmo/data-recovery-20261018/independent-hf-crosses/EURUSD_H1.parquet",
        "recipe":"/var/tmp/sac399-series/model/61/bundle/RECIPE.json", "history":"/var/tmp/history397-61-r2",
        "store":"/var/tmp/sac70-warm-v3-20261108/data/store.parquet", "core":"/var/tmp/fs-timing/admitted/eurusd.parquet"
    }.items():
        ap.add_argument("--"+name,type=Path,default=Path(default))
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--kalman-fit",choices=["2015","all_pre2016"],default="all_pre2016")
    args=ap.parse_args()
    args.out.parent.mkdir(exist_ok=True,parents=True)
    if args.out.exists():
        ap.error("destination already exists")
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        stage=Path(tmp)/"panel"
        stage.mkdir()
        result=run(args,stage)
        stage.rename(args.out)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
