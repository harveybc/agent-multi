import numpy as np
import pytest
import torch
from tools.role404_account import lookup
from tools.role627_accounts import effects
from tools.role627_calibration import logits,measure


def test_audit_scores_only_requested_tick_horizon_and_position_geometry():
    s=torch.arange(3*4*8,dtype=torch.float64).reshape(3,4,8)
    ix=torch.tensor([1,0,1]);h=torch.tensor([3,0,3])
    g=torch.tensor([[0,0,0],[.2,9,8],[3,5,48]],dtype=torch.float64)
    expected=[lookup(s[i,j].numpy(),v/(v+[1,1,24])) for i,j,v in zip(ix,h,g.numpy())]
    np.testing.assert_allclose(logits(s,ix,h,g).numpy(),expected)
    np.testing.assert_array_equal(logits(s[:,:,:1],ix,h,g),s[ix,h,0])


def test_training_prior_is_fixed_on_monitor():
    s=np.zeros((4,4,1),dtype=np.float32)
    data=np.arange(4),np.arange(4),np.zeros((4,3),dtype=np.float32),np.ones(4)
    result=measure(s,data,np.full(4,.25),"cpu")
    assert result["fit_prior_bce"]==pytest.approx(-np.log(.25))
    assert result["bce"]==pytest.approx(np.log(2)) and result["brier"]==.25


def test_equal_tick_weight_not_equal_position_weight():
    s=np.zeros((2,4,1),dtype=np.float32);s[0,0]=3
    data=np.array([0,0,0,1]),np.zeros(4,dtype=int),np.zeros((4,3)),np.ones(4)
    r=measure(s,data,np.full(4,.5),"cpu")
    assert r["tick_horizons"]==2
    assert r["equal_tick_horizon_bce"]==pytest.approx((np.logaddexp(0,-3)+np.log(2))/2)
    assert r["equal_tick_horizon_bce"]>r["bce"]


def test_interaction_is_difference_of_paired_effects():
    cells={k:{"monitor":{"book":{"net_usd":v}}} for k,v in
           (("late_high",10),("late_low",9),("early_high",20),("early_low",24))}
    assert effects(cells,"monitor")==dict(lower_lr_from_late=-1,lower_lr_from_early=4,
                                         rollback_at_high_lr=10,rollback_at_low_lr=15,interaction=5)
