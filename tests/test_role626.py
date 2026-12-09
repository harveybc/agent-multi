from copy import deepcopy
import pytest
from tools.role626_driver import Control, decide, match, ROLES


def test_recovered_plateau_reads_actual_book_and_selects_old_quartet(tmp_path):
    def state_at(n):
        c=Control()
        for e in range(1,n+1):
            b={"interval":["2024-01-01","2024-12-30"],"entries":200,"net_usd":-10 if e==2 else -30}
            state=c.observe(e,[None,b])
        return state
    state=state_at(40)
    assert state==state_at(40)
    assert state["event"]=="restore_and_reduce" and state["champion"]==2
    assert state["lr"]==pytest.approx(6e-5) and state["lr_wait"]==0
    history={e:{"workers":{r:{"snapshot_sha256":str(e)+r} for r in ROLES}} for e in (2,40)}
    decision=decide(tmp_path,40,state,history)
    assert decision["next"]==41
    assert decision["weights"][ROLES[0]]=="2"+ROLES[0]
    assert decision["timeline"][ROLES[0]]=="40"+ROLES[0]


@pytest.mark.parametrize("field",["order_hash","lr","weights_from_epoch","score_hash",
                                  "unique_rows_visited","executed_batches","same_reference_state","books"])
def test_recovery_rejects_mismatch(field):
    worker=dict(device="cpu",executed_batches=2,unique_rows_visited=3,order_hash="o",score_hash="s",
                lr=.00006,weights_from_epoch=2,same_reference_state=True)
    a=dict(epoch=41,books=[{"entries":2},{"entries":3}],workers={r:worker for r in ROLES})
    b=deepcopy(a)
    match(a,b)
    if field=="books": b["books"][0]["entries"]=4
    else: b["workers"][ROLES[0]][field]=False
    with pytest.raises(ValueError): match(a,b)
