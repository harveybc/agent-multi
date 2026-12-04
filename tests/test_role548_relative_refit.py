import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools.role548_relative_data import relative_frame
from tools.role548_relative_refit import ARMS, OUT, ROOT, sha
from tools.role548_replay import replay


def test_relative_uses_previous_close_and_filter_dc():
    names = pd.read_csv(OUT/"range.csv").feature
    close = pd.Series([100.,120.,200.])
    frame = pd.DataFrame({k:[10.,20.,30.] for k in names})
    result, offset = relative_frame(frame,close,lambda d:np.array([1.,-.7]))
    assert len(offset)==17 and result.iloc[0].isna().all()
    assert result.loc[1,"technical.sma_200"]==pytest.approx(20/100-1)
    assert result.loc[2,"fracdiff.fracdiff_d_0.4"]==pytest.approx(30/120-.3)
    short,_ = relative_frame(frame.iloc[:2],close.iloc[:2],lambda d:np.array([1.,-.7]))
    pd.testing.assert_frame_equal(result.iloc[:2],short)


def test_archived_losses_and_pairing():
    f = pd.read_csv(ROOT/"539_target_pair/labelled.csv.gz",float_precision="round_trip")
    y = f[["buy","sell"]].to_numpy()
    scores = pd.read_csv(OUT/"scores.csv").set_index(["arm","split"])
    receipts,curves = [],[]
    for a in ARMS:
        p = pd.read_csv(OUT/a/"pred.csv.gz",float_precision="round_trip")
        np.testing.assert_array_equal(p.t,f.t)
        loss = abs(p[["buy","sell"]].to_numpy()-y)/y[:5600].std(0)
        for k,part in [("monitor",loss[5600:]),("train",loss[:5600])]:
            np.testing.assert_allclose(scores.loc[(a,k),["buy","sell"]],part.mean(0),rtol=1e-12)
        r = json.loads((OUT/a/"receipt.json").read_text())
        receipts.append(r)
        assert r["weights"]==sha(OUT/a/"champion.pt")
        curves.append(pd.read_csv(OUT/a/"epochs.csv"))
        c = curves[-1]
        assert c.iloc[-1].wait==80 or c.iloc[-1].epoch==2000
        assert c.iloc[-1].champion==r["champion"]
        assert loss[5600:].mean()==pytest.approx(c.iloc[-1].best,abs=1e-6)
    assert receipts[0]["init"]==receipts[1]["init"] and receipts[0]["tensor"]!=receipts[1]["tensor"]
    n = min(map(len,curves))
    np.testing.assert_array_equal(curves[0].order_sha[:n],curves[1].order_sha[:n])


def test_saved_models_reproduce_monitor():
    path = os.getenv("ROLE548_ARRAYS")
    if not path:
        pytest.skip("Set ROLE548_ARRAYS to the rebuilt paired input archive")
    receipt = replay(Path(path))
    pd.testing.assert_frame_equal(receipt,pd.read_csv(OUT/"embedding.csv"))
