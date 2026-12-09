import numpy as np
import pytest
import torch
from torch import nn

from tools.role630_trainer import Witness, targets


def test_targets_align_by_decision_not_position_origin():
    t=np.array([10,12,13])
    ids=np.array([[13,10,15],[12,12,16]])
    v=np.array([[0,2,3,-.1,1],[0,2,3,.2,-1]])
    rows,_,adv=targets(t,ids,v,10,17)
    assert rows.tolist()==[2,1] and adv.tolist()==[-.1,.2]
    with pytest.raises(ValueError):
        targets(t,ids,v,10,16)
    with pytest.raises(ValueError):
        targets(t[1:],ids,v,10,17)


def test_disconnected_encoder_or_constant_cached_input_fails():
    net=nn.ModuleList([nn.Linear(61,2),nn.Linear(2,1)]).train()
    w=Witness();w.initialize(net,5)
    x=torch.ones(2,13,61,requires_grad=True)
    net[1](net[0](x).detach()).sum().backward()
    with pytest.raises(ValueError,match="detached"):
        w.before(net,x,0)


def test_zero_lr_cannot_pass_with_live_gradients():
    net=nn.ModuleList([nn.Linear(61,2),nn.Linear(2,1)]).train()
    w=Witness();w.initialize(net,1)
    x=torch.ones(2,13,61,requires_grad=True)
    net[1](net[0](x)).sum().backward()
    w.before(net,x,0)
    w.after(net,0)
    with pytest.raises(ValueError,match="weight change"):
        w.report()
