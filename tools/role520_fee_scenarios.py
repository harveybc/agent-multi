"""USDJPY H6: change costs, never scores, timestamps, or selected cells."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role509_refit import sha
from tools.role519_costs import decompose, extrema, summarize


def quote_pairs(report, cache, d):
    manifest = pd.read_csv(report / "511_paired/quote_manifest.csv")
    pairs = []
    for year, p in d.groupby(pd.to_datetime(d.t, unit="s", utc=True).dt.year):
        times = pd.DatetimeIndex(pd.to_datetime(p.t, unit="s", utc=True))
        entry = times + pd.Timedelta(minutes=1)
        exit_ = times + pd.Timedelta(hours=6) + pd.to_timedelta(p.delay_minutes, unit="min")
        needed = entry.union(exit_)
        parts = []
        for r in manifest.query("asset=='USDJPY' and status==200 and year==@year").itertuples():
            if year == 2023 and r.week > 26:
                continue
            f = cache / f"USDJPY-{year}-{r.week}.csv.gz"
            if sha(f) != r.sha256:
                raise ValueError(f"quote hash mismatch: {f.name}")
            q = pd.read_csv(f, usecols=["DateTime", "BidOpen", "AskOpen"])
            q.index = pd.to_datetime(q.pop("DateTime"), format="%m/%d/%Y %H:%M:%S.%f", utc=True)
            parts.append(q.loc[q.index.isin(needed)])
        q = pd.concat(parts, verify_integrity=True)
        pairs.append(pd.DataFrame(np.column_stack([q.loc[entry], q.loc[exit_]]),
                                  columns=["b0", "a0", "b1", "a1"], index=p.index))
    return pd.concat(pairs).loc[d.index]


def run(report, cache, out):
    d = pd.read_csv(report / "519_costs/reconciliation.csv.gz")
    scores = pd.read_csv(report / "518_upstream/scores.csv.gz")
    ref = pd.read_csv(report / "519_costs/summary.csv").set_index(["arm", "rank"])
    assert d.t.is_unique and not scores.duplicated(["arm", "t"]).any()
    q = quote_pairs(report, cache, d)
    obs = decompose(*(q[k].to_numpy() for k in q))
    np.testing.assert_allclose(obs.net, d.net, atol=1e-9, rtol=0)
    m0, m1 = (q.b0 + q.a0)/2, (q.b1 + q.a1)/2
    rows = []
    core_fee = 2 * 40 / 1_000_000 * 10_000
    for case, pips, fee in [("519", None, 4), ("fxcm_zero", None, 0),
                            ("fxcm_core", None, core_fee), ("from_standard", 1.1, 0),
                            ("from_core", 0.1, core_fee)]:
        half = 0 if pips is None else pips * 0.01 / 2
        cost = obs if pips is None else decompose(m0-half, m0+half, m1-half, m1+half)
        np.testing.assert_allclose(cost.gross, obs.gross, atol=1e-9, rtol=0)
        cost = cost.assign(t=d.t, fee=fee, net=cost.before_fee-fee, net_win=cost.before_fee>fee)
        for arm, s in scores.groupby("arm"):
            joined = s.drop(columns="net").merge(cost, on="t", validate="one_to_one")
            assert len(joined) == len(s) == len(d)
            for rank, g in extrema(joined).groupby("rank"):
                z = summarize(g)
                baseline = ref.loc[(arm, rank)]
                assert z["cells"] == baseline.cells and z["clusters"] == baseline.clusters
                if case == "519":
                    np.testing.assert_allclose([z[k] for k in z], baseline[list(z)], atol=1e-9, rtol=0)
                rows.append(dict(scenario=case, arm=arm, rank=rank, **z))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("report", "cache", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.report, args.cache, args.out)
