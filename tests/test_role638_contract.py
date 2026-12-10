from copy import deepcopy
import pytest
from tools.role633_strict import key
from tools.role638_books import check_receipt


def example():
    c=dict(role="OPEN_BUY",years=4,seed=7,schema="strict-633-v1",recipe="old")
    recipe=dict(identity="new");impact=dict(panel_sha256="new-panel");arc=dict(contract=c,train_rows=15,epoch_batches=2,init="i")
    n=dict(c,schema="strict-638-dst-v1",recipe="new",correction=key(impact),parent_contract=key(c))
    r=dict(role="OPEN_BUY",years=4,epoch=1,seed=7,input_contract=n,contract=key(n),steps=2,visits=15,
           gradient_samples=dict(initial="i"),legacy_rejected_before_update=True)
    return r,arc,recipe,impact


def test_new_receipt_and_initial_state():
    r,a,rec,imp=example()
    assert check_receipt(r,a,rec,imp,1)==r["input_contract"]
    empty=dict(r,epoch=0,steps=0,visits=0,gradient_samples=None)
    assert check_receipt(empty,a,rec,imp,0)==r["input_contract"]
    with pytest.raises(ValueError):check_receipt(dict(empty,steps=1),a,rec,imp,0)


@pytest.mark.parametrize("defect",["foreign","altered_recipe","missing_steps","different_seed","no_refusal","different_init"])
def test_bad_receipt(defect):
    r,a,rec,imp=example()
    if defect=="foreign":r.update(input_contract=deepcopy(a["contract"]),contract=key(a["contract"]))
    elif defect=="altered_recipe":rec["identity"]="other"
    elif defect=="missing_steps":r["visits"]-=1
    elif defect=="different_seed":r["seed"]=19
    elif defect=="no_refusal":r["legacy_rejected_before_update"]=False
    else:r["gradient_samples"]["initial"]="other"
    with pytest.raises(ValueError):check_receipt(r,a,rec,imp,1)
