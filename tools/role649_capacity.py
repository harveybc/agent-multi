"""One residual causal core; fixed 16-channel fusion, readout and temporal reach."""
import torch
from torch import nn
from agent_plugins.temporal_features import CausalConv1d
from tools.role646_model import build as bare

WIDTH={"w002":2,"w016":16,"w128":128}


class Core(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.block=nn.Sequential(nn.Conv1d(16,w,1),nn.SiLU(),CausalConv1d(w,w,3),
                                 nn.SiLU(),nn.Conv1d(w,16,1))
        nn.init.zeros_(self.block[-1].weight);nn.init.zeros_(self.block[-1].bias)
        if sum(p.numel() for p in self.parameters())!=3*w*w+34*w+16:raise ValueError("capacity")

    def forward(self,x):
        return x+self.block(x)


def build(rec,arch,role,arm):
    enc,head=bare(rec,arch,role,"last")
    with torch.random.fork_rng(devices=[]):enc.core=Core(WIDTH[arm])
    return enc,head


def initial(rec,arch,role,arm,seed):
    from tools.role630_trainer import Witness
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed);w=Witness();w.initialize(nn.ModuleList(build(rec,arch,role,arm)),1)
        return w.initial
