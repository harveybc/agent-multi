import pytest
from tools.role622_restart import verify_binding
from tools.role633_strict import key


def test_bound_and_unbound_states_cannot_cross_in_either_direction():
    contract={"clock":"abc","years":4,"seed":7,"role":"OPEN_BUY"}
    verify_binding({},None)
    verify_binding({"input_contract":dict(contract)},contract)
    for state,want in (({},contract),({"input_contract":contract},None),
                       ({"input_contract":dict(contract,years=8)},contract)):
        with pytest.raises(ValueError,match="input contract"):
            verify_binding(state,want)


def test_contract_digest_is_order_independent_but_value_sensitive():
    assert key(dict(a=1,b=2))==key(dict(b=2,a=1))
    assert key(dict(a=1,b=2))!=key(dict(a=1,b="2"))
