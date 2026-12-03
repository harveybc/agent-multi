"""Score 525 without training and contrast the two 66-input procedures by date."""
import argparse
from copy import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role509_refit import sha
from tools.role526_frozen_forward import HEADS, H6, run as forward


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def compare(a):
    start, stop = [pd.Timestamp(s, tz="UTC").value for s in ("2021-01", "2021-07")]
    frozen = copy(a)
    frozen.out = a.out/"forward"
    forward(frozen, start, stop)
    audit = json.loads((frozen.out/"audit.json").read_text())
    old = json.loads((a.e2e/"cold_replay.json").read_text())
    assert audit["dataset_sha256"] == old["inputs_sha256"]
    assert audit["coverage"]["input_ok"] == old["input_ok"]
    assert audit["coverage"]["rows_in_period"] == old["session_rows"]
    parent = json.loads((a.reference/"audit.json").read_text())
    for key in ("encoder_sha256","heads_sha256","dataset_sha256"):
        assert audit[key] == parent[key]

    f = read(frozen.out/"evaluated.csv.gz")
    e = read(a.e2e/"predictions.csv.gz")
    assert f.t_ns.is_unique and f.t_ns.is_monotonic_increasing and len(f)==old["scored"]==1084
    assert (f.t_ns>=start).all() and (f.t_ns+H6<stop).all()
    for col in ("t_ns","actual"):
        np.testing.assert_array_equal(f[col],e[col])
    y = f.actual.to_numpy()[:,None]
    t = pd.to_datetime(f.t_ns,utc=True)
    week = t.dt.normalize()-pd.to_timedelta(t.dt.weekday,unit="D")
    month = t.dt.strftime("%Y-%m")
    controls = read(a.e2e/"runs.csv").query("arm == 66").set_index("seed").mae
    l, m, s = {}, {}, {}
    rows = []
    for k,p in [("frozen",f[list(HEADS)].to_numpy()),
                ("e2e",e[["p66_"+h for h in HEADS]].to_numpy())]:
        assert np.isfinite(p).all() and np.isfinite(y).all()
        l[k] = abs(y-p)
        m[k] = abs(abs(y)-abs(p))
        s[k] = 2*np.minimum(abs(y),abs(p))*(np.sign(y)*np.sign(p)<0)
        np.testing.assert_allclose(m[k]+s[k],l[k],atol=2e-15,rtol=2e-15)
        for h,mae in zip(HEADS,l[k].mean(axis=0),strict=True):
            if k=="e2e":
                np.testing.assert_allclose(mae,controls[int(h)],rtol=0,atol=2e-14)
            rows.append(dict(procedure=k,run=h,mae=mae,skill_pct=100*(1-mae/abs(y).mean())))
    per_origin = pd.DataFrame(dict(t_ns=f.t_ns,month=month,naive=abs(y[:,0])))
    for k in l:
        per_origin[k] = l[k].mean(axis=1)
    primary = per_origin.e2e-per_origin.frozen
    contrasts = {"e2e_minus_frozen":primary,"magnitude":(m["e2e"]-m["frozen"]).mean(axis=1),
                 "sign_penalty":(s["e2e"]-s["frozen"]).mean(axis=1)}
    for k in l:
        contrasts["naive_minus_"+k] = per_origin.naive-per_origin[k]
    intervals = {}
    for label,diff in contrasts.items():
        g=pd.Series(diff).groupby(week).agg(["sum","size"])
        idx=np.random.default_rng(533).integers(len(g),size=(10000,len(g)))
        draws=g["sum"].to_numpy()[idx].sum(1)/g["size"].to_numpy()[idx].sum(1)
        intervals[label]=dict(mean=float(np.mean(diff)),ci=np.quantile(draws,[.025,.975]).tolist())
    per_origin["delta"]=primary
    for k in ("magnitude","sign_penalty"):
        per_origin[k]=contrasts[k]
    metrics=["naive","frozen","e2e","delta","magnitude","sign_penalty"]
    months=per_origin.groupby("month")[metrics].mean()
    months.insert(0,"origins",per_origin.groupby("month").size())
    months.to_csv(a.out/"months.csv")
    pd.DataFrame(rows).to_csv(a.out/"runs.csv",index=False)
    per_origin.to_csv(a.out/"origin_losses.csv.gz",index=False)
    result=dict(origins=len(f),weeks=week.nunique(),mae=per_origin[["naive","frozen","e2e"]].mean().to_dict(),
                intervals=intervals,e2e_prediction_sha256=sha(a.e2e/"predictions.csv.gz"))
    (a.out/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("src","data","jobs","models","export","prior","reference","e2e","out"):
        p.add_argument(key,type=lambda path:Path(path).resolve())
    compare(p.parse_args())
