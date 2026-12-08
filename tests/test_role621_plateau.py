import copy

import pytest
import torch
from tools.role621_epoch import same
from tools.role621_plateau import Plateau


def quartet():
    models=[torch.nn.Sequential(torch.nn.Linear(3,3),torch.nn.BatchNorm1d(3)) for _ in range(4)]
    opts=[torch.optim.AdamW(m.parameters(),lr=.0003) for m in models]
    def update():
        for m,opt in zip(models,opts):
            opt.zero_grad()
            m(torch.randn(8,3)).square().mean().backward()
            opt.step()
    return models,opts,update


def test_triggers_restore_anchor_weights_buffers_adam_not_rng_or_clock():
    torch.set_num_threads(1)
    models,opts,step=quartet()
    gate=Plateau()
    step()
    assert gate.observe(models,opts,1,-3.,3.)=="champion"
    weights=copy.deepcopy([m.state_dict() for m in models])
    adam=copy.deepcopy([o.state_dict()["state"] for o in opts])
    for epoch in range(2,121):
        step()
        rng=torch.get_rng_state().clone()
        # An inactive spike and a sub-threshold improvement cannot replace the champion.
        event=gate.observe(models,opts,epoch,18. if epoch==7 else -3.+1e-10,0. if epoch==7 else 4.)
        if epoch in (40,60,80,100):
            assert event=="restore_and_reduce"
            assert same(weights,[m.state_dict() for m in models])
            assert same(adam,[o.state_dict()["state"] for o in opts])
            assert torch.equal(rng,torch.get_rng_state())
            assert gate.anchor_epoch==1 and gate.epoch==epoch
        elif epoch<120:
            assert event=="continue"
    assert event=="lr_floor" and gate.es_waits==20
    assert all(o.param_groups[0]["lr"]==pytest.approx(4.8e-7) for o in opts)


def test_no_champion_and_invalid_clock():
    models,opts,_=quartet()
    gate=Plateau()
    for epoch in range(1,41):
        event=gate.observe(models,opts,epoch,0.,2.)
    assert event=="no_eligible_champion" and gate.anchor is None
    with pytest.raises(ValueError):
        gate.observe(models,opts,42,0.,3.)
