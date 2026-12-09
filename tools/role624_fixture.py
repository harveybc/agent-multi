"""Emit an explicitly synthetic scheduler event, never an economic observation."""
from tools.role621_plateau import Plateau


class Ref:
    """Reference to an immutable optimizer/model snapshot on a role worker."""
    def __init__(self):
        self.epoch=0
        self.param_groups=[{"lr":0.0003}]
    def state_dict(self):
        return dict(epoch=self.epoch,lr=self.param_groups[0]["lr"])
    def load_state_dict(self,d):
        self.epoch=d["epoch"]
        self.param_groups[0]["lr"]=d["lr"]


def injected_event():
    control=Plateau()
    models,opts=([Ref() for _ in range(4)] for _ in range(2))
    for e in range(1,41):
        for t in models+opts: t.epoch=1 if e==1 else 2
        event=control.observe(models,opts,e,1 if e==1 else 0,3)
    if event!="restore_and_reduce" or any(t.epoch!=control.anchor_epoch for t in models+opts):
        raise ValueError("inconsistent quartet rollback")
    return dict(event=event,snapshot_epoch=control.anchor_epoch,lr=opts[0].param_groups[0]["lr"])
