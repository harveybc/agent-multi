import pytest
import torch

from tools.role404_fit import Expert
from tools.role622_restart import ClassHead, same


@pytest.mark.parametrize("close",[False,True])
def test_standalone_worker_matches_original_logits_and_gradients(close):
    torch.manual_seed(622)
    original=Expert(13,close,"cls")
    portable=ClassHead(13,close)
    portable.load_state_dict(original.state_dict())
    x=torch.randn(16,13)
    g=torch.rand(16,3)
    h=torch.arange(16)%4
    outputs=[]
    for net in (original,portable):
        t=x.clone().requires_grad_()
        y=net(t,h,g)
        y.square().mean().backward()
        outputs.append((y,t.grad,[p.grad for p in net.parameters()]))
    assert same(*outputs)


def test_state_comparison_rejects_changed_optimizer_or_cursor():
    a={"cursor":144,"adam":[torch.tensor([.25])]}
    assert not same(a,{**a,"cursor":145})
    assert not same(a,{**a,"adam":[torch.tensor([.26])]})


def test_assignment_accounts_for_serial_work_on_each_card():
    from tools.role622_ledger import assign_roles, ROLES
    workload=dict(zip(ROLES,(100,100,1000,1000)))
    costs={k:{"results":{r:{"median_ms":v} for r in ("open","close")}} for k,v in
           (("fast",10),("second",11),("third",20))}
    plan=assign_roles(workload,costs)
    assert plan["critical_seconds"]==11 and plan["placements_checked"]==81
    assert plan["roles"]["CLOSE_BUY"]!=plan["roles"]["CLOSE_SELL"]
