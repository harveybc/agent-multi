import copy
import numpy as np
import pandas as pd
import pytest
from tools.role636_epoch_log import bind,weekly
from tools.role636_worker import measures


def test_refuse_foreign_or_incomplete_quartet_member():
    r=dict(years=4,epoch=1,seed=7,role="OPEN_BUY",initial="i",contract="c",checkpoint="q",steps=5,visits=23)
    ref=dict(contract="c",checkpoint="q");arc=dict(init="i",epoch_batches=5,train_rows=23)
    bind(r,4,1,"OPEN_BUY",ref,arc)
    for k in ("years","epoch","seed","role","initial","contract","checkpoint","steps","visits"):
        bad=copy.copy(r);bad[k]=None
        with pytest.raises(ValueError):bind(bad,4,1,"OPEN_BUY",ref,arc)


def test_zero_step_is_not_trained_and_bins_account_for_all_rows():
    m=measures([0,0],[1,0])
    assert m["bce"]==pytest.approx(np.log(2)) and m["brier"]==.25
    assert sum(b["n"] for b in m["bins"])==2
    with pytest.raises(ValueError):measures([np.inf],[0])
    with pytest.raises(ValueError,match="trained E0"):
        bind(dict(years=4,epoch=0,seed=7,role="X",initial="",contract="",steps=1,visits=0,
                  gradient_samples=None),4,0,"X",dict(contract=""),dict(init=""))


def test_weekly_marks_carry_quiet_week_and_null_sharpe():
    times=pd.to_datetime(["2024-01-02","2024-01-05","2024-01-16"],utc=True).as_unit("ns").asi8
    interval=["2024-01-01","2024-01-22"]
    out=weekly(times,np.array([100.,110.,99.]),interval)
    np.testing.assert_allclose(out["weekly_returns"],[.1,0,-.1])
    assert weekly(times,np.full(3,100.),interval)["weekly_sharpe"] is None
