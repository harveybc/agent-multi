"""Matched initial readouts over an unchanged, trainable fusion backbone."""
from gymnasium import spaces
import numpy as np
import torch
from torch import nn
from agent_plugins.double_tcn_probe import DoubleTCNExtractor
from tools.role622_restart import ClassHead


class MinimalEncoder(DoubleTCNExtractor):
    def __init__(self,obs,rec,arm,**arch):
        super().__init__(obs,rec,**arch)
        if arm not in ("last","window"):raise ValueError(arm)
        self.arm=arm
        self.core=nn.Identity()
        self.post_fusion=nn.Identity()
        self.resolved_architecture.update(core={"kind":"identity"},attention_full_causal_prefix=False,readout=arm)
        self._features_dim=16 if arm=="last" else 208

    def forward(self,observations):
        x=self.sequence(observations)
        if x.shape[1:]!=(16,13):raise ValueError("unexpected fusion geometry")
        return x[:,:,-1] if self.arm=="last" else x.flatten(1)


class LinearHead(ClassHead):
    def __init__(self,arm,close):
        nn.Module.__init__(self)
        self.n=8 if close else 1
        linear=nn.Linear(16,4*self.n)
        if arm=="last":self.net=linear
        else:
            with torch.random.fork_rng(devices=[]):
                self.net=nn.Linear(208,4*self.n)
            with torch.no_grad():
                self.net.weight.zero_()
                self.net.weight[:,12::13].copy_(linear.weight)
                self.net.bias.copy_(linear.bias)


def build(rec,arch,role,arm):
    obs=spaces.Dict({"features":spaces.Box(-np.inf,np.inf,(13,61),np.float32)})
    enc=MinimalEncoder(obs,rec,arm,**arch)
    return enc,LinearHead(arm,role.startswith("CLOSE"))


def initial(rec,arch,role,arm,seed):
    from tools.role630_trainer import Witness
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed);net=nn.ModuleList(build(rec,arch,role,arm))
        witness=Witness();witness.initialize(net,1)
    return witness.initial
