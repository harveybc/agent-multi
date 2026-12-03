"""Archived USDJPY H6 forecasts: exact L1 attribution and TRAIN-only size controls."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "docs/work_plan"
PAIR = ROOT / "529_paired_refit"
HEADS = ["7", "31", "71", "123", "251"]


def constants(y, p):
    typical = np.median(abs(y))
    signed = np.sign(p) * y
    optimal = np.array([max(0., np.median(signed[p[:, i] != 0, i]))
                        if np.any(p[:, i] != 0) else 0. for i in range(p.shape[1])])
    return typical, optimal


def losses(y, p, typical, optimal):
    excess = np.maximum(0, abs(p) - abs(y))
    deficit = np.maximum(0, abs(y) - abs(p))
    penalty = 2 * np.minimum(abs(p), abs(y)) * (np.sign(p) * np.sign(y) < 0)
    actual = abs(y - p)
    np.testing.assert_allclose(excess + deficit + penalty, actual, atol=2e-15, rtol=2e-15)
    return dict(mae=actual, magnitude=excess+deficit, excess=excess, deficit=deficit,
                sign_penalty=penalty, naive=np.broadcast_to(abs(y), p.shape),
                typical=abs(y-np.sign(p)*typical), optimal=abs(y-np.sign(p)*optimal))


def run():
    out = ROOT / "531_sign_size"
    sources = {}

    def read(path):
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return pd.read_csv(path, float_precision="round_trip")

    def preds(df, prefix):
        a = df[[prefix + h for h in HEADS]].to_numpy()
        assert np.isfinite(a).all()
        return a

    train = read(PAIR / "paired_fit.csv.gz")
    ytrain = train[["actual"]].to_numpy()
    assert len(train) == 5504 and train.t_ns.is_unique and np.isfinite(ytrain).all()
    assert pd.to_datetime(train.t_ns.max(), utc=True) + pd.Timedelta(hours=6) < pd.Timestamp("2019", tz="UTC")
    sizes = {arm: constants(ytrain, preds(train, prefix))
             for arm, prefix in [(65, "small_"), (66, "full_")]}
    size_rows = [dict(inputs=k, head=h, typical=v[0], optimal=v[1][j])
                 for k, v in sizes.items() for j, h in enumerate(HEADS)]
    semesters, months, contrasts = [], [], []
    hist = read(PAIR / "summary.csv")
    for year, half, folder in [(2019, 1, PAIR), (2019, 2, PAIR),
                               (2020, 1, ROOT / "526_frozen_forward"),
                               (2020, 2, ROOT / "530_forward_h2")]:
        period = f"{year}-S{half}"
        split = "early_stop" if half == 1 else "family_selection"
        paired = year == 2019
        df = read(folder / (f"paired_{split}.csv.gz" if paired else "evaluated.csv.gz"))
        dates = pd.to_datetime(df.t_ns, utc=True)
        start = pd.Timestamp(year=year, month=6*half-5, day=1, tz="UTC")
        assert dates.is_unique and dates.is_monotonic_increasing and dates.min() >= start
        assert dates.max() + pd.Timedelta(hours=6) < start + pd.DateOffset(months=6)
        y = df[["actual"]].to_numpy()
        assert np.isfinite(y).all()
        cached = {}
        checks = {}
        for arm, prefix in ([(65, "small_"), (66, "full_")] if paired else [(66, "")]):
            p = preds(df, prefix)
            d = losses(y, p, *sizes[arm])
            baseline = (hist.loc[hist.split == split].set_index("order").loc[list(map(int, HEADS)),
                        "full" if arm == 66 else "small"] if paired else
                        read(folder / "summary.csv").set_index("model").loc[HEADS, "mae"])
            np.testing.assert_allclose(d["mae"].mean(axis=0), baseline, rtol=0, atol=2e-15)
            for month, rows in [("all", np.arange(len(df))), *dates.groupby(dates.dt.month).indices.items()]:
                valid = (y[rows] != 0) & (p[rows] != 0)
                hits = (np.sign(y[rows]) == np.sign(p[rows])) & valid
                rec = dict(period=period, inputs=arm, month=month, origins=len(rows),
                           sign_pairs=int(valid.sum()), sign_hits=int(hits.sum()),
                           hit_rate=hits.sum()/valid.sum() if valid.any() else np.nan,
                           **{k: v[rows].mean() for k,v in d.items()})
                (semesters if month == "all" else months).append(rec)
            cached[arm] = d
            for key in ("optimal", "typical"):
                checks[f"{arm}_{key}_minus_continuous"] = d[key]-d["mae"]
        if paired:
            for key in ("mae", "magnitude", "sign_penalty", "excess", "deficit"):
                checks["65_minus_66_"+key] = cached[65][key]-cached[66][key]
        week = dates.dt.normalize() - pd.to_timedelta(dates.dt.weekday, unit="D")
        for key, v in checks.items():
            g = pd.Series(v.mean(axis=1)).groupby(week).agg(["sum", "count"])
            idx = np.random.default_rng(531).integers(len(g), size=(10000, len(g)))
            draws = g["sum"].to_numpy()[idx].sum(1)/g["count"].to_numpy()[idx].sum(1)
            lo, hi = np.quantile(draws, [.025, .975])
            contrasts.append(dict(period=period, contrast=key, weeks=len(g), delta=v.mean(),
                                  positive_heads=int((v.mean(axis=0)>0).sum()), lo=lo, hi=hi))
    for name, records in [("sizes", size_rows), ("semesters", semesters), ("months", months),
                          ("contrasts", contrasts)]:
        pd.DataFrame(records).to_csv(out / (name+".csv"), index=False)
    (out/"sources.json").write_text(json.dumps(sources, indent=2)+"\n")


if __name__ == "__main__":
    run()
