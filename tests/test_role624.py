from copy import deepcopy

import pytest
from tools.role624_fixture import injected_event
from tools.role624_repeat import compare
from tools.role622_restart import ROLES
from tools.role624_review import metrics


def test_annualized_not_cumulative_and_activity_not_counterfactual_rows():
    roi,entries=metrics(dict(interval=["2020-01-01","2024-01-01"],net_usd=-1000,entries=1461))
    assert roi==pytest.approx(100*(.9**.25-1))
    assert entries==7
    with pytest.raises(ValueError):
        metrics(dict(interval=["2020-01-01","2024-01-01"],net_usd=-10000,entries=0))


def test_fixture_requests_past_anchor_and_divided_lr():
    action=injected_event()
    assert action["snapshot_epoch"]==1 and action["lr"]==pytest.approx(6e-5)
    assert action["event"]=="restore_and_reduce"


def test_repeat_rejects_divergent_projection_or_book():
    w=dict(device="cpu",rows=10,score_hash="abc",inference_rows=3,executed_batches=1)
    epoch=dict(books=[{},{}],workers={r:w.copy() for r in ROLES})
    result=dict(epochs={k:deepcopy(epoch) for k in ("e1","e2","e3","rollback3")},real_curve=[],forced_scheduler_event="x")
    assert compare(result,deepcopy(result))["matched_books"]==8
    bad=deepcopy(result)
    bad["epochs"]["rollback3"]["workers"][ROLES[0]]["score_hash"]="bad"
    with pytest.raises(ValueError,match="changed worker"): compare(result,bad)
    bad=deepcopy(result)
    bad["epochs"]["e3"]["books"][0]["entries"]=0
    with pytest.raises(ValueError,match="native book"): compare(result,bad)
