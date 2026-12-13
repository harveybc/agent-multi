"""Paired last-slot models, differing only in direct history for three pointwise branches."""
import torch
from torch import nn
from torch.nn import functional as F
from tools.role646_model import build as control

GROUPS={"inv.raw":4,"inv.momentum":3,"hilbert/log_close":1}


class LaggedProjection(nn.Module):
    def __init__(self, projection):
        super().__init__()
        self.conv=projection.conv
        if self.conv.kernel_size!=(1,) or projection.left_padding!=0:
            raise ValueError("not the pointwise input projection")
        with torch.random.fork_rng(devices=[]):
            self.history=nn.Conv1d(self.conv.in_channels,self.conv.out_channels,2,bias=False)
        nn.init.zeros_(self.history.weight)

    def forward(self,x):
        # At t the added taps see exactly t-2 and t-1, never the next slot.
        return self.conv(x)+self.history(F.pad(x,(2,0))[:,:,:-1])


def build(rec,arch,role,arm):
    if arm not in ("point","causal"):raise ValueError(arm)
    enc,head=control(rec,arch,role,"last")
    g=rec["representation"]["resolved"]
    groups={n:len(ix) for n,k,ix in zip(g["names"],g["kinds"],g["indices"],strict=True) if k=="pointwise"}
    if groups!=GROUPS:raise ValueError("pointwise inventory changed")
    if arm=="causal":
        for i,n in enumerate(g["names"]):
            if n in GROUPS:enc.branches[i][0]=LaggedProjection(enc.branches[i][0])
    return enc,head


def initial(rec,arch,role,arm,seed):
    from tools.role630_trainer import Witness
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed);net=nn.ModuleList(build(rec,arch,role,arm))
        w=Witness();w.initialize(net,1);return w.initial
