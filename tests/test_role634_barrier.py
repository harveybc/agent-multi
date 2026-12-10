import copy
import pytest
from tools.role634_barrier import ROLES,Ref,Plateau,offer,key


def test_bad_expensive_offer_cannot_displace_champion_or_advance_counters():
    gate=Plateau()
    models,opts=([Ref() for _ in ROLES] for _ in range(2))
    q={r:r for r in ROLES}
    def book(e):
        return dict(epoch=e,quartet=q.copy(),splits={s:dict(net_usd=-100,entries=200,input_clock=s,
                    consulted_clock=s,interval=["2024-01-01","2024-12-30"]) for s in ("fit","monitor")})
    orig=book(1)
    expected={s:{k:b[k] for k in ("input_clock","consulted_clock","interval")} for s,b in orig["splits"].items()}
    assert offer(gate,models,opts,orig,expected,q,1,key(orig))=="champion"
    gate.waits=19;gate.es_waits=17
    before=copy.deepcopy(vars(gate))
    valid=book(2);seal=key(valid)
    for s in ("fit","monitor"):
        wrong=copy.deepcopy(valid);wrong["splits"][s]["consulted_clock"]="unrestricted"
        wrong["splits"]["monitor"]["net_usd"]=9000
        with pytest.raises(ValueError,match="account clock"):
            offer(gate,models,opts,wrong,expected,q,2,seal)
        assert vars(gate)==before and all(o.param_groups[0]["lr"]==.0003 for o in opts)
    with pytest.raises(ValueError,match="epoch"): offer(gate,models,opts,valid,expected,q,3,seal)
