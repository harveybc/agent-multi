"""Chronological, single-slot USDJPY SELL replay of the frozen 521 protocol."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role509_refit import sha
from tools.role519_costs import decompose


def session_day(times):
    return (times.tz_convert("America/New_York").tz_localize(None)
            - pd.Timedelta(hours=17)).normalize()


def quotes(report, cache, closures, scores, out, guarded):
    manifest = pd.read_csv(report / "511_paired/quote_manifest.csv")
    origins = pd.read_csv(report / "512_timing/forecasts.csv.gz", usecols=["t", "block"])
    origins = origins[origins.block <= "2023H1"].sort_values("t")
    assert origins.t.is_unique
    calendar = json.loads(closures.read_text())
    h = pd.Timedelta(hours=1)
    rows, audit, gaps = [], [], []
    for year, g in origins.groupby(origins.block.str[:4].astype(int)):
        parts = []
        for r in manifest.query("asset=='USDJPY' and status==200 and year==@year").itertuples():
            if year == 2023 and r.week > 26:
                continue
            path = cache/f"USDJPY-{year}-{r.week}.csv.gz"
            if sha(path) != r.sha256:
                raise ValueError(path)
            d = pd.read_csv(path, usecols=["DateTime", "BidOpen", "AskOpen"])
            parts.append(d)
        q = pd.concat(parts)
        q.index = pd.to_datetime(q.pop("DateTime"), format="%m/%d/%Y %H:%M:%S.%f", utc=True)
        q = q.loc[np.isfinite(q).all(axis=1) & (q.BidOpen>0) & (q.AskOpen>=q.BidOpen)].sort_index()
        assert q.index.is_unique
        t = pd.DatetimeIndex(pd.to_datetime(g.t, unit="s", utc=True))
        entry, target = t+pd.Timedelta(minutes=1), t+6*h
        hour = t.dayofweek*24+t.hour
        span = np.zeros(len(t), bool)
        guarded_span = span.copy()
        for (_, op), (cl, _) in zip(calendar, calendar[1:]):
            span |= (t>=pd.Timestamp(op)+12*h) & (target<=pd.Timestamp(cl)-12*h)
            guarded_span |= (t>=pd.Timestamp(op)+12*h) & (target+h<=pd.Timestamp(cl)-12*h)
        margin = guarded_span & (session_day(entry)==session_day(target+h))
        ok = span & (hour>=33) & (hour<=99) & (session_day(entry)==session_day(target)) & entry.isin(q.index)
        if guarded:
            ok &= margin
        expected = g.t.to_numpy()[ok]
        for arm, scored in scores[scores.block.str.startswith(str(year))].groupby("arm"):
            actual = scored.t[scored.t.isin(g.t[margin])] if guarded else scored.t
            missing = np.setdiff1d(expected, actual)
            extra = np.setdiff1d(actual, expected)
            audit.append(dict(year=year,arm=arm,expected=len(expected),archived=len(actual),
                              missing=len(missing),extra=len(extra)))
            for label, diff in [("missing",missing),("extra",extra)]:
                for stamp in diff:
                    due = pd.Timestamp(stamp,unit="s",tz="UTC")+6*h
                    ex = q.index[q.index.searchsorted(due)]
                    gaps.append(dict(year=year,arm=arm,status=label,t=stamp,due=due,first_quote=ex))
        a, z = q.loc[entry[ok]], q.iloc[q.index.searchsorted(target[ok])]
        if guarded:
            assert (session_day(a.index)==session_day(z.index)).all()
            assert ((z.index-target[ok])<=h).all()
        costs = decompose(*(v.to_numpy() for v in (a.BidOpen, a.AskOpen, z.BidOpen, z.AskOpen)))
        rows.append(costs.assign(t=expected, exit=z.index.as_unit("s").asi8))
    suffix = "guarded" if guarded else "original"
    pd.DataFrame(audit).to_csv(out/f"coverage_{suffix}.csv",index=False)
    if gaps:
        pd.DataFrame(gaps).to_csv(out/f"mismatch_{suffix}.csv",index=False)
        raise ValueError(f"{suffix}: score coverage failed; see coverage and mismatch files")
    return pd.concat(rows, ignore_index=True)


def trigger(s):
    history = s.groupby(["block", "hour"]).score
    past = pd.concat([history.shift(i) for i in (1, 2, 3)], axis=1)
    warm = past.notna().all(axis=1)
    return warm.to_numpy(), (warm & s.score.gt(past.max(axis=1))).to_numpy()


def fills(t, exits, signals):
    busy = -1
    selected = []
    for i in np.flatnonzero(signals):
        if t[i] > busy:
            selected.append(i)
            busy = exits[i]
    return np.asarray(selected, dtype=int)


def run(report, cache, closures, out, guarded=False):
    s = pd.read_csv(report/"518_upstream/scores.csv.gz").sort_values(["arm","t"])
    assert not s.duplicated(["arm","t"]).any() and np.isfinite(s.score).all()
    out.mkdir(parents=True,exist_ok=True)
    costs = quotes(report, cache, closures, s, out, guarded)
    ledgers, halves, summaries, controls = [], [], [], []
    for arm, v in s[s.arm.isin(["encoder","raw_full","pca208"])].groupby("arm"):
        g = v.rename(columns={"net":"ref_net"}).merge(costs,on="t",validate="one_to_one").sort_values("t")
        np.testing.assert_allclose(g.net, g.ref_net, atol=1e-9, rtol=0)
        time, ex = g.t.to_numpy(), g.exit.to_numpy()
        warm, signal = trigger(g)
        idx = fills(time, ex, signal)
        assert (time[idx[1:]]>ex[idx[:-1]]).all()
        core = g.before_fee.to_numpy()-0.8
        book = g.iloc[idx][["arm","block","cluster","hour","t","exit","score","before_fee"]].copy()
        book["net_core"] = core[idx]
        ledgers.append(book)
        empty = g[["block","cluster"]].drop_duplicates()
        sums = book.groupby(["block","cluster"]).net_core.agg(["sum","count"]).reset_index()
        bins = empty.merge(sums, how="left").fillna(0)
        rng = np.random.default_rng(521)
        draws = np.zeros((10000,2))
        for _, b in bins.groupby("block"):
            a = b[["sum","count"]].to_numpy()
            draws += a[rng.integers(len(a),size=(len(draws),len(a)))].sum(axis=1)
        lo, hi = np.quantile(draws[:,0]/draws[:,1], [.025,.975])
        clocks = []
        for seed in range(256):
            hits = fills(time, ex, warm & (np.random.default_rng(seed).random(len(time)) < .25))
            clocks.append(core[hits].sum())
            controls.append(dict(arm=arm,seed=seed,trades=len(hits),sum_core=clocks[-1]))
        by = book.groupby("block").net_core.agg(["sum","mean","count"]).reindex(sorted(g.block.unique()))
        halves.append(by.assign(arm=arm).reset_index())
        q95 = np.quantile(clocks, .95)
        positive = int((by["sum"]>0).sum())
        summaries.append(dict(arm=arm,origins=len(g),warm=int(warm.sum()),signals=int(signal.sum()),
            trades=len(idx),positive_halves=positive,gross=g.gross.to_numpy()[idx].mean(),
            zero_fee=core[idx].mean()+.8,net_core=core[idx].mean(),net_519=core[idx].mean()-3.2,
            win_rate=(core[idx]>0).mean(),lo=lo,hi=hi,sum_core=core[idx].sum(),
            clock_median=np.median(clocks),clock_p95=q95,gate=bool(lo>0 and positive>=5 and core[idx].sum()>q95)))
    out.mkdir(parents=True,exist_ok=True)
    pd.concat(ledgers).to_csv(out/"ledger.csv.gz",index=False)
    pd.concat(halves).to_csv(out/"semesters.csv",index=False)
    pd.DataFrame(controls).to_csv(out/"clocks.csv",index=False)
    pd.DataFrame(summaries).to_csv(out/"summary.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("report","cache","closures","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--guarded",action="store_true")
    a=p.parse_args()
    run(a.report,a.cache,a.closures,a.out,a.guarded)
