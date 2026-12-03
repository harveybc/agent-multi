import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tools.role534_matched_encoder import digest

ROOT=Path(__file__).resolve().parents[1]/"docs/work_plan"
OUT=ROOT/"534_matched_encoder"
PRIOR=ROOT/"532_paired_e2e"
SEEDS=(7,31,71,123,251)


def csv(file):
    return pd.read_csv(file,float_precision="round_trip")


def test_paired_training_receipts():
    initial=csv(OUT/"starts.csv").set_index("seed")
    anchor=csv(PRIOR/"epochs.csv.gz").query("inputs==66 and epoch==1").set_index("seed")
    runs=csv(OUT/"runs.csv")
    curves=csv(OUT/"curves.csv.gz")
    assert len(runs)==10 and initial.initial.nunique()==5 and initial.exact.all()
    for s in SEEDS:
        for col in ("train","monitor"):
            assert initial.loc[s,"epoch1_"+col]==anchor.loc[s,col]
        gr=json.loads((OUT/f"{s}_fixed/gradient.json").read_text())
        assert list(gr["norm"])==["head"] and gr["update"]["head"]>0 and gr["order_sha256"]==initial.loc[s,"order"]
        for arm in ("fixed","full"):
            info=runs[(runs.seed==s)&(runs.arm==arm)].iloc[0]
            h=curves[(curves.seed==s)&(curves.arm==arm)]
            assert list(h.epoch)==list(range(1,info.epoch+1))
            assert h.champion.iloc[-1]==info.champ and h.monitor.iloc[info.champ-1]==info.monitor
            assert (info.stop=="patience" and h.wait.iloc[-1]==80) or (info.stop=="cap" and info.epoch==2000)
            file=(OUT/f"{s}_fixed" if arm=="fixed" else PRIOR/f"{s}_66")/"champion.pt"
            assert hashlib.sha256(file.read_bytes()).hexdigest()==info.sha256
            state=torch.load(file,map_location="cpu",weights_only=True)["net"]
            encoder={k.removeprefix("enc."):v for k,v in state.items() if k.startswith("enc.")}
            assert (digest(encoder)==initial.loc[s,"encoder"])==(arm=="fixed")


def test_comparison_from_individual_forecasts():
    f=csv(OUT/"predictions.csv.gz")
    ref=csv(PRIOR/"predictions.csv.gz")
    out=json.loads((OUT/"result.json").read_text())
    pd.testing.assert_frame_equal(f[["actual","t_ns"]],ref[["actual","t_ns"]],check_exact=True)
    assert f.t_ns.is_unique and f.t_ns.is_monotonic_increasing and len(f)==out["scored"]==1084
    y=f.actual.to_numpy()[:,None]
    p=f[[f"full_{s}" for s in SEEDS]].to_numpy()
    q=f[[f"fixed_{s}" for s in SEEDS]].to_numpy()
    np.testing.assert_array_equal(p,ref[[f"p66_{s}" for s in SEEDS]])
    full,fixed=abs(p-y),abs(q-y)
    delta=(full-fixed).mean(1)
    mag=(abs(abs(p)-abs(y))-abs(abs(q)-abs(y))).mean(1)
    dates=pd.to_datetime(f.t_ns,utc=True)
    for key,v in [("delta",delta),("sign",delta-mag),("magnitude",mag),
                  ("saving_full",abs(y[:,0])-full.mean(1)),("saving_fixed",abs(y[:,0])-fixed.mean(1))]:
        g=pd.Series(v).groupby(dates.dt.strftime("%G-%V")).agg(["size","sum"])
        assert len(g)==out["weeks"]
        i=np.random.default_rng(534).integers(len(g),size=(10000,len(g)))
        means=g["sum"].to_numpy()[i].sum(1)/g["size"].to_numpy()[i].sum(1)
        np.testing.assert_allclose(out["metrics"][key]["mean"],v.mean(),rtol=0,atol=1e-14)
        np.testing.assert_allclose(out["metrics"][key]["ci"],np.quantile(means,[.025,.975]),rtol=0,atol=1e-14)
