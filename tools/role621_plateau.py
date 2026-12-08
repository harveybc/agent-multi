"""NON_GOVERNING CPU acceptance witness for quartet rollback, not B0 or early stopping."""
from dataclasses import dataclass
import io
import math

import torch


@dataclass
class Plateau:
    best: float | None = None
    anchor: bytes | None = None
    anchor_epoch: int | None = None
    epoch: int = 0
    waits: int = 0
    es_waits: int = 0

    def observe(self, quartet, optimizers, epoch, monitor_pp, entries_week):
        if epoch != self.epoch+1 or not all(math.isfinite(v) for v in (monitor_pp,entries_week)) or entries_week < 0:
            raise ValueError("incomplete or out of order observation")
        if len(quartet)!=4 or len(optimizers)!=4:
            raise ValueError("requires the complete quartet")
        self.epoch=epoch
        if entries_week>2 and (self.best is None or monitor_pp-self.best>1e-8):
            out=io.BytesIO()
            torch.save([(m.state_dict(),o.state_dict()) for m,o in zip(quartet,optimizers)],out)
            self.best,self.anchor,self.anchor_epoch=monitor_pp,out.getvalue(),epoch
            self.waits=self.es_waits=0
            return "champion"
        self.waits+=int(epoch>20)
        self.es_waits+=int(epoch>100)
        if self.waits<20:
            return "continue"
        if self.anchor is None:
            return "no_eligible_champion"
        lrs=[g["lr"] for opt in optimizers for g in opt.param_groups]
        if len(set(lrs))!=1:
            raise ValueError("inconsistent quartet LR")
        old=lrs[0]
        lr=max(4.8e-7,old/5)
        if lr>=old:
            return "lr_floor"
        # Deliberately do not restore the RNG, data iterator, epoch or ES counter.
        states=torch.load(io.BytesIO(self.anchor),weights_only=True,map_location="cpu")
        for m,o,(weights,adam) in zip(quartet,optimizers,states,strict=True):
            m.load_state_dict(weights)
            o.load_state_dict(adam)
            for g in o.param_groups:
                g["lr"]=lr
        self.waits=0
        return "restore_and_reduce"
