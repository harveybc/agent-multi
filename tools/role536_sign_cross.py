"""Reciprocal sign-size cross of paired 534 forecasts, without fitting."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role531_sign_size import losses

ROOT = Path(__file__).resolve().parents[1] / "docs/work_plan"
SOURCE = ROOT / "534_matched_encoder"
OUT = ROOT / "536_sign_magnitude_cross"
SEEDS = [7, 31, 71, 123, 251]
ARMS = ["fixed", "full"]


def analyze(df, out, reference=None):
    out.mkdir(exist_ok=True)
    t = pd.DatetimeIndex(pd.to_datetime(df.t_ns, unit="ns", utc=True))
    assert t.is_unique and t.is_monotonic_increasing
    week = t.normalize() - pd.to_timedelta(t.weekday, unit="D")
    month = t.strftime("%Y-%m")
    y = df.actual.to_numpy()[:, None]
    parents = {a: df[[f"{a}_{s}" for s in SEEDS]].to_numpy() for a in ARMS}
    assert all(np.isfinite(x).all() for x in [y, *parents.values()])
    errors, cells, seeds, months, contrasts = {}, [], [], [], []
    naive = float(abs(y).mean())
    for s in ARMS:
        for m in ARMS:
            key = f"{s}_{m}"
            p = np.sign(parents[s]) * abs(parents[m])
            if s == m:
                np.testing.assert_array_equal(p, parents[s])
            e = losses(y, p, 0, 0)
            errors[key] = e["mae"]
            valid = (p != 0) & (y != 0)
            cells.append(dict(cell=key, **{k:float(e[k].mean()) for k in
                              ["mae","excess","deficit","sign_penalty"]},
                              sign_accuracy=float(((p*y>0)&valid).sum()/valid.sum()),
                              sign_n=int(valid.sum()), gain_vs_persistence=naive-e["mae"].mean()))
            for i, seed in enumerate(SEEDS):
                mae = e["mae"][:,i].mean()
                if s == m and reference is not None:
                    row = reference.loc[(s,seed)]
                    np.testing.assert_allclose([mae,e["sign_penalty"][:,i].mean()],
                                               [row.mae,row.sign_penalty],rtol=0,atol=1e-14)
                seeds.append(dict(cell=key,seed=seed,mae=mae))
            for mo in sorted(set(month)):
                mask = month == mo
                months.append(dict(cell=key,month=mo,origins=int(mask.sum()),mae=e["mae"][mask].mean()))
    eligible = []
    for h in ["fixed_full","full_fixed"]:
        passes = errors[h].mean() < naive
        for diag in ["fixed_fixed","full_full"]:
            per_date = (errors[h]-errors[diag]).mean(axis=1)
            g = pd.Series(per_date).groupby(week).agg(["sum","count"])
            draw = np.random.default_rng(536).integers(len(g),size=(10000,len(g)))
            ci = np.quantile(g["sum"].to_numpy()[draw].sum(1)/g["count"].to_numpy()[draw].sum(1),
                             [.025,.975])
            contrasts.append(dict(hybrid=h,baseline=diag,delta=per_date.mean(),lo=ci[0],hi=ci[1]))
            passes = passes and per_date.mean()<0
        if passes:
            eligible.append(h)
    for name, rows in [("cells",cells),("seeds",seeds),("months",months),("contrasts",contrasts)]:
        pd.DataFrame(rows).to_csv(out/f"{name}.csv",index=False)
    result = dict(origins=len(t),weeks=week.nunique(),start=str(t[0]),end=str(t[-1]),
                  naive=naive,sign_disagreements=int((np.sign(parents["fixed"])!=np.sign(parents["full"])).sum()),
                  pairs=len(t)*len(SEEDS),lower_mean_than_both_and_naive=eligible)
    (out/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    return eligible


def screen():
    src = SOURCE/"predictions.csv.gz"
    assert hashlib.sha256(src.read_bytes()).hexdigest()=="b3dd5e905dba6492066eba1ea767a7eefdb4509917f7c0f6532359870b30768e"
    df = pd.read_csv(src,float_precision="round_trip")
    assert len(df)==1084
    ref = pd.read_csv(SOURCE/"runs.csv").set_index(["arm","seed"])
    assert ref.index.is_unique
    return analyze(df, OUT/"S1", ref)


def confirm(eligible):
    from types import SimpleNamespace
    import torch
    from tools.role532_paired_e2e import configure, network, predict, sha

    base = Path.home()/".local/share/agent-multi"
    a = configure(SimpleNamespace(runtime=Path("/var/tmp/sac399-series/runtime"),
        jobs=base/"experiments/509-refit-v2", models=base/"experiments/512-usdjpy",
        data=base/"datasets/option3-clock-v2-508/usdjpy.npz",out=OUT/"S2", device="cpu"))
    prior = pd.read_csv(SOURCE/"predictions.csv.gz",float_precision="round_trip")
    runs = pd.read_csv(SOURCE/"runs.csv").set_index(["arm","seed"])
    with np.load(a.data) as d:
        t = d["ts"]
        start, stop = (pd.Timestamp(s,tz="UTC").value for s in ["2021-07-01","2022-01-01"])
        ix = np.flatnonzero((t>=start)&(t<stop)&d["input_ok"])
        ref_ix = np.searchsorted(t,prior.t_ns)
        np.testing.assert_array_equal(t[ref_ix],prior.t_ns)
        raw = d["windows"]
        cols = [d["names"].tolist().index(c) for c in a.recipe["list"]["columns"]]
        def windows(idx):
            x = np.ascontiguousarray(raw[idx][:,:,cols])
            assert np.isfinite(x).all()
            return torch.from_numpy(x)
        x, control = windows(ix), windows(ref_ix)
        predictions = pd.DataFrame(dict(t_ns=t[ix]))
        parity = {}
        for arm in ARMS:
            for seed in SEEDS:
                ck = ((SOURCE/f"{seed}_fixed") if arm=="fixed" else
                      (ROOT/"532_paired_e2e"/f"{seed}_66"))/"champion.pt"
                assert sha(ck)==runs.loc[(arm,seed),"sha256"]
                net = network(a,66,seed)
                net.load_state_dict(torch.load(ck,weights_only=True,map_location="cpu")["net"],strict=True)
                col = f"{arm}_{seed}"
                p = predict(net,control,a).numpy()
                parity[col] = float(np.max(abs(p-prior[col])))
                np.testing.assert_allclose(p,prior[col],rtol=0,atol=2e-6)
                predictions[col] = predict(net,x,a).numpy()
        y = d["y"].reshape(-1)[ix].astype(float)
        keep = d["valid"][ix] & np.isfinite(y) & (t[ix]+pd.Timedelta(hours=6).value<stop)
    scored = predictions.loc[keep].assign(actual=y[keep])
    scored.to_csv(a.out/"predictions.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    beats = analyze(scored,a.out)
    c = pd.read_csv(a.out/"contrasts.csv")
    verdict = dict(candidates=eligible,confirmed=[h for h in eligible if h in beats and
                   (c.loc[c.hybrid==h,"hi"]<0).all()],forecast_origins=len(predictions),
                   scored=len(scored),replay_max_abs=parity)
    (a.out/"confirmation.json").write_text(json.dumps(verdict,indent=2)+"\n")
    return verdict


if __name__=="__main__":
    candidates = screen()
    print(confirm(candidates) if candidates else "No hybrid passed S1.")
