"""Prepare immutable CPU inputs, run known-signal controls, then collect all 61 packets."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from role641_components import FIELDS, GRID, load_data, pivot_metrics, save_json, transform


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root, clock, mask):
    reference = json.loads((Path(__file__).resolve().parents[1] /
                            "docs/work_plan/637_restore_availability/IMPACT.json").read_text())
    recipe = json.loads((clock/"recipe.json").read_text())
    key = hashlib.sha256(json.dumps(recipe,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    if key != reference["recipe"] or sha(clock/"SELECTED61.parquet") != reference["panel_sha256"]:
        raise ValueError("not corrected input")
    if sha(mask) != "27cbfee8682aa09b20ce9b6cbd1e763e8fe0e68a6963f21aeb532b22dd50735d":
        raise ValueError("mask version")
    shutil.copyfile(clock/"SELECTED61.parquet",root/"panel.parquet")
    shutil.copyfile(mask,root/"mask.npz")
    parent=Path("/var/tmp/two-pass-mask-selection-20261102/SPEC.private.json")
    if sha(parent)!="f33b3ee7d8beb3eea6fe30fffc59a4124acee6b48b932897f29e7f057d8cbf5b":
        raise ValueError("historical floating pool version")
    dataset=json.loads(parent.read_text())["dataset"]
    active=recipe["list"]["columns"]
    save_json(root/"selection_review.json",dict(scope="inventory only; not B0 or per-column causal clearance",
              parent_sha256=sha(parent), ordered_parent=dataset["features"], blocks=dataset["blocks"],
              candidate_reentries=[c for c in dataset["features"] if c not in active],
              only_current=[c for c in active if c not in dataset["features"]],active=active))
    save_json(root/"manifest.json", dict(columns=recipe["list"]["columns"], recipe=key,
              inputs={f:sha(root/f) for f in ("panel.parquet","mask.npz")}))
    load_data(root)


def controls():
    rng = np.random.default_rng(641)
    h = np.arange(3600)
    period = h % 240
    trend = np.minimum(period,240-period)/40.
    trend[1500:1750] = 2
    season = .6*np.sin(2*np.pi*h/24+.7)
    clean = trend+season
    clean[2255] += 4
    obs = clean + rng.normal(size=len(h))*np.where(h<1800,.03,.4)
    output = []
    for cfg in GRID:
        z = transform(obs,h,cfg)
        for k in (600,731):
            np.testing.assert_allclose(z[:k],transform(obs[:k],h[:k],cfg),rtol=1e-11,atol=1e-12)
        alt = obs.copy()
        alt[851:] += 1000
        np.testing.assert_allclose(z[:851],transform(alt,h,cfg)[:851],rtol=1e-11,atol=1e-12)
        np.testing.assert_allclose(z[480:,:3].sum(1),obs[480:],rtol=1e-11,atol=1e-12)
        scenarios = []
        for a,b in ((480,1500),(1500,1750),(1800,3600)):
            est = z[a:b,0]+z[a:b,1]
            scenarios.append(dict(start=a,end=b,clean_mae=float(abs(est-clean[a:b]).mean()),
                       trend_mae=float(abs(z[a:b,0]-trend[a:b]).mean()),
                       season_mae=float(abs(z[a:b,1]-season[a:b]).mean()),
                       raw_mae=float(abs(obs[a:b]-clean[a:b]).mean()),
                       pivots=pivot_metrics(clean[a:b],est,h[a:b],.4)))
        output.append(dict(config=cfg,scenarios=scenarios,
                    shock_amplitude_ratio=float((z[2255,:2].sum()-z[2254,:2].sum())/
                                                (clean[2255]-clean[2254]))))
    return output


def collect(root):
    df, mask = load_data(root)
    summary=[]
    for i,name in enumerate(df.columns):
        row=json.loads((root/f"f{i:02}.json").read_text())
        packet=root/f"f{i:02}.npz"
        if (row["feature"],row["index"],row["packet_sha256"])!=(name,i,sha(packet)):
            raise ValueError("incomplete feature")
        if len(row["sweep"])!=(0 if row["mode"]=="protected_raw" else len(GRID)):
            raise ValueError("partial grid")
        with np.load(packet) as z:
            np.testing.assert_array_equal(z["strict"],mask)
            np.testing.assert_array_equal(z["observed"], df[name].to_numpy())
            np.testing.assert_array_equal(z["hour_utc"],df.index.as_unit("ns").asi8//3600000000000)
            if any(z[field].shape!=(len(df),) for field in FIELDS):
                raise ValueError("incomplete series")
        summary.append({k:v for k,v in row.items() if k!="sweep"})
    save_json(root/"COMPLETE.json", dict(scope="non_governing_signal_diagnostics",features=summary,
              manifest=sha(root/"manifest.json"), controls=sha(root/"controls.json"),
              scripts={p:sha(root/p) for p in ("role641_components.py","role641_evidence.py")}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("prepare","controls","collect"))
    p.add_argument("root",type=Path)
    p.add_argument("extra",nargs="*",type=Path)
    a=p.parse_args()
    if a.mode=="controls": save_json(a.root/"controls.json",controls())
    elif a.mode=="prepare": prepare(a.root,*a.extra)
    else: collect(a.root)
