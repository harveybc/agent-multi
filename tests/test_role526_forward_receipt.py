import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

OUT=Path(__file__).resolve().parents[1]/"docs/work_plan/526_frozen_forward"
HEADS=["7","31","71","123","251"]
PERIODS=[(OUT,"2020-01","2020-07"),(OUT.parent/"530_forward_h2","2020-07","2021-01")]


@pytest.mark.parametrize("out,start,stop",PERIODS)
def test_scored_subset_and_temporal_boundary(out,start,stop):
    s=pd.read_csv(out/"signals.csv.gz")
    e=pd.read_csv(out/"evaluated.csv.gz")
    audit=json.loads((out/"audit.json").read_text())
    assert s.t_ns.is_unique and s.t_ns.is_monotonic_increasing and e.t_ns.is_unique
    pd.testing.assert_frame_equal(s.set_index("t_ns").loc[e.t_ns].reset_index(),e[s.columns])
    origins=pd.to_datetime(s.t_ns,utc=True)
    assert (origins>=pd.Timestamp(start,tz="UTC")).all() and (origins<pd.Timestamp(stop,tz="UTC")).all()
    assert (pd.to_datetime(e.t_ns,utc=True)+pd.Timedelta(hours=6)<pd.Timestamp(stop,tz="UTC")).all()
    assert not s.drop(columns="t_ns").isna().any().any() and (s.naive==0).all()
    assert len(s)==audit["coverage"]["input_ok"] and len(e)==audit["coverage"]["scored"]
    assert all(item["max_abs"]<=2e-7 for item in audit["parity"].values())
    original=json.loads((OUT/"audit.json").read_text())
    assert all(original[k]==audit[k] for k in ("heads_sha256","encoder_sha256","dataset_sha256"))
    c=audit["coverage"]
    assert c["input_ok"]==c["scored"]+c["past_maturity_cut"]+c["unavailable_within_cut"]


@pytest.mark.parametrize("out",[entry[0] for entry in PERIODS])
def test_paired_metrics_and_decisions_from_persisted_predictions(out):
    e=pd.read_csv(out/"evaluated.csv.gz",float_precision="round_trip")
    summary=pd.read_csv(out/"summary.csv").set_index("model")
    months=pd.read_csv(out/"months.csv").set_index(["month","model"])
    audit=json.loads((out/"audit.json").read_text())
    errors=e[["naive","old",*HEADS]].sub(e.actual,axis=0).abs()
    for k in errors:
        np.testing.assert_allclose(errors[k].mean(),summary.loc[k,"mae"],atol=1e-12,rtol=0)
        np.testing.assert_allclose(errors[k].groupby(e.month).mean(),months.xs(k,level="model").mae,
                                   atol=1e-12,rtol=0)
    for control,gate in [("naive","beat_naive"),("old","beat_old")]:
        savings=errors[control].mean()-errors[HEADS].mean()
        assert int((savings>0).sum())==audit[gate]
        np.testing.assert_allclose(savings.mean(),audit["block_bootstrap"]["vs_"+control]["saving"])
