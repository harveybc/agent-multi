import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[1]/"docs/work_plan"
OUT=BASE/"533_frozen_vs_e2e"


def test_origin_identity_and_frozen_weights():
    a=json.loads((OUT/"forward/audit.json").read_text())
    ref=json.loads((BASE/"530_forward_h2/audit.json").read_text())
    for k in ("heads_sha256","encoder_sha256","dataset_sha256"):
        assert a[k]==ref[k]
    assert all(v["max_abs"]<=2e-7 for v in a["parity"].values())
    f=pd.read_csv(OUT/"forward/evaluated.csv.gz",float_precision="round_trip")
    e=pd.read_csv(BASE/"532_paired_e2e/predictions.csv.gz",float_precision="round_trip")
    pd.testing.assert_frame_equal(f[["t_ns","actual"]],e[["t_ns","actual"]],check_exact=True)
    assert len(e)==1084 and e.t_ns.is_unique and e.t_ns.is_monotonic_increasing


def test_direct_mae_months_and_paired_intervals():
    f=pd.read_csv(OUT/"forward/evaluated.csv.gz",float_precision="round_trip")
    e=pd.read_csv(BASE/"532_paired_e2e/predictions.csv.gz",float_precision="round_trip")
    out=json.loads((OUT/"comparison.json").read_text())
    months=pd.read_csv(OUT/"months.csv").set_index("month")
    dates=pd.to_datetime(e.t_ns,utc=True)
    assert dates.min()>=pd.Timestamp("2021-01",tz="UTC")
    assert dates.max()+pd.Timedelta(hours=6)<pd.Timestamp("2021-07",tz="UTC")
    heads=["7","31","71","123","251"]
    p=f[heads].to_numpy()
    q=e[["p66_"+k for k in heads]].to_numpy()
    y=e.actual.to_numpy()[:,None]
    lf=abs(p-y).mean(1); le=abs(q-y).mean(1); naive=abs(y[:,0])
    mag=(abs(abs(q)-abs(y))-abs(abs(p)-abs(y))).mean(1)
    for k,v in {"e2e_minus_frozen":le-lf,"magnitude":mag,"sign_penalty":le-lf-mag,
                "naive_minus_frozen":naive-lf,"naive_minus_e2e":naive-le}.items():
        groups=pd.Series(v).groupby(dates.dt.strftime("%G-%V")).agg(["size","sum"])
        assert len(groups)==out["weeks"]
        i=np.random.default_rng(533).integers(len(groups),size=(10000,len(groups)))
        means=groups["sum"].to_numpy()[i].sum(1)/groups["size"].to_numpy()[i].sum(1)
        np.testing.assert_allclose(out["intervals"][k]["ci"],np.quantile(means,[.025,.975]),atol=1e-14)
        np.testing.assert_allclose(out["intervals"][k]["mean"],v.mean(),atol=1e-14)
    for k,v in [("frozen",lf),("e2e",le),("naive",naive)]:
        np.testing.assert_allclose(v.mean(),out["mae"][k],atol=1e-14)
        np.testing.assert_allclose(pd.Series(v).groupby(dates.dt.strftime("%Y-%m")).mean(),months[k],atol=1e-14)
