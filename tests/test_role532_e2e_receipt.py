import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[1]/"docs/work_plan/532_paired_e2e"


def test_training_receipts():
    curves=pd.read_csv(BASE/"epochs.csv.gz")
    scores=pd.read_csv(BASE/"scores.csv")
    gradients=pd.read_csv(BASE/"gradients.csv")
    assets=pd.read_csv(BASE/"runs.csv")
    assert len(scores)==len(assets)==10 and len(curves.groupby(["seed","inputs"]))==10
    assert gradients.groupby("seed").order.nunique().eq(1).all() and gradients.order.nunique()==5
    assert gradients.groupby(["seed","inputs"]).module.nunique().eq(8).all()
    assert (gradients[["norm","update"]]>0).all().all()
    for r in assets.itertuples():
        h=curves[(curves.seed==r.seed)&(curves.inputs==r.arm)]
        assert list(h.epoch)==list(range(1,r.epoch+1))
        assert h.champion.iloc[-1]==r.champ and h.monitor.min()>=r.best-1.01e-8
        assert (r.stop=="patience" and h.wait.iloc[-1]==80) or (r.stop=="cap" and r.epoch==2000)
        assert hashlib.sha256((BASE/f"{r.seed}_{r.arm}/champion.pt").read_bytes()).hexdigest()==r.sha256


def test_forward_decision_from_predictions():
    data=pd.read_csv(BASE/"predictions.csv.gz",float_precision="round_trip")
    result=json.loads((BASE/"decision.json").read_text())
    replay=json.loads((BASE/"cold_replay.json").read_text())
    assert len(data)==replay["scored"] and len(replay["pairs"])==10
    assert max(r["max_cpu_gpu"] for r in replay["pairs"].values())<=2e-6
    dates=pd.to_datetime(data.t_ns,utc=True)
    assert dates.is_monotonic_increasing and dates.is_unique
    assert dates.min()>=pd.Timestamp("2021-01",tz="UTC")
    assert dates.max()+pd.Timedelta(hours=6)<pd.Timestamp("2021-07",tz="UTC")
    y=data.actual.to_numpy()[:,None]
    assert np.isclose(abs(y).mean(),result["naive"])
    by_arm={}
    for arm in [65,66]:
        p=data.filter(regex=f"^p{arm}_").to_numpy()
        assert p.shape==(len(y),5)
        by_arm[arm]=[abs(p-y),2*np.minimum(abs(y),abs(p))*(np.sign(p)*np.sign(y)<0)]
    flag=all((v[0].mean(axis=0)<result["naive"]).all() for v in by_arm.values())
    for i,key in enumerate(["mae","sign_penalty"]):
        d=(by_arm[65][i]-by_arm[66][i]).mean(axis=1)
        np.testing.assert_allclose(d.mean(),result[key]["delta"],atol=1e-14)
        groups=pd.Series(d).groupby(dates.dt.strftime("%G-%V")).agg(["size","sum"])
        idx=np.random.default_rng(532).integers(len(groups),size=(10000,len(groups)))
        means=groups["sum"].to_numpy()[idx].sum(1)/groups["size"].to_numpy()[idx].sum(1)
        np.testing.assert_allclose(np.quantile(means,[.025,.975]),result[key]["ci"],atol=1e-14)
        flag=flag and result[key]["ci"][1]<.0001
    assert bool(flag)==result["eligible65"]
