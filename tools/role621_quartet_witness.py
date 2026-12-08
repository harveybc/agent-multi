"""Exercise the plateau event on real networks/batches, using a scripted monitor trace."""
import argparse
import copy
import json
from pathlib import Path

from gymnasium import spaces
import numpy as np
import torch
from torch import nn

from agent_plugins.double_tcn_probe import DoubleTCNExtractor
from tools.role404_fit import Expert
from tools.role620_h4_manifest import align, CACHE, ROOT, ROLES, checked, read, digest, FIT, MON
from tools.role621_epoch import BUNDLE, same
from tools.role621_plateau import Plateau


def run(root):
    torch.set_num_threads(2)
    torch.manual_seed(621)
    manifest=read(ROOT/"docs/work_plan/620_h4_inputs/MANIFEST.json")
    with np.load(root/"H4.npz") as z:
        ts=z["time"]
        keep=(ts>=FIT)&(ts<MON)
        ts,x=ts[keep],z["windows"][keep]
    if digest(ts)!=manifest["support"]["fit"]["times_sha256"] or digest(x)!=manifest["support"]["fit"]["tensor_sha256"]:
        raise ValueError("fit mismatch")
    with np.load(CACHE/"market.npz") as z:
        old=z["t"]
    rec=read(BUNDLE/"RECIPE.json")
    arch=read(BUNDLE/"MODEL_CONFIG.json")["architecture"]
    arch.pop("head_width")
    quartet,opts,batches=[],[],[]
    path=CACHE/"labels-2022-3/rows.npz"
    checked(path,manifest["labels"]["labels-2022-3"])
    with np.load(path) as z:
        for i,r in enumerate(ROLES):
            enc=DoubleTCNExtractor(spaces.Dict({"features":spaces.Box(-np.inf,np.inf,(13,61),np.float32)}),rec,**arch)
            quartet.append(nn.ModuleList([enc,Expert(enc.features_dim,i>=2,"cls")]))
            opts.append(torch.optim.AdamW(quartet[-1].parameters(),lr=.0003,weight_decay=.001))
            ids=z[r+"_id"][:512]
            idx=align(ts,old[ids[:,0]],np.ones(len(ts),bool))
            vals=z[r][:512]
            batches.append((torch.from_numpy(x[idx]),torch.zeros(len(idx),dtype=torch.long),
                            torch.from_numpy(vals[:,:3]),torch.from_numpy((vals[:,-2]>0).astype("float32"))))
    def logits():
        return [net[1](net[0]({"features":x}),h,g).flatten() for net,(x,h,g,y) in zip(quartet,batches)]
    def update():
        for logit,opt,batch in zip(logits(),opts,batches):
            opt.zero_grad(set_to_none=True)
            nn.functional.binary_cross_entropy_with_logits(logit,batch[-1]).backward()
            opt.step()
    gate=Plateau()
    update()
    assert gate.observe(quartet,opts,1,-3.,3.)=="champion"
    def state():
        return ([m.state_dict() for m in quartet],[o.state_dict()["state"] for o in opts])
    ref=copy.deepcopy(state())
    with torch.no_grad():
        anchor=[a.clone() for a in logits()]
    update()
    if same(state(),ref):
        raise ValueError("null drift")
    for epoch in range(2,41):
        rng=torch.get_rng_state().clone()
        event=gate.observe(quartet,opts,epoch,18. if epoch==7 else -4.,0. if epoch==7 else 3.)
    if event!="restore_and_reduce" or gate.anchor_epoch!=1 or gate.epoch!=40:
        raise ValueError("wrong anchor")
    if not same(ref,state()) or not torch.equal(rng,torch.get_rng_state()):
        raise ValueError("wrong state after rollback")
    with torch.no_grad():
        if not same(anchor,logits()):
            raise ValueError("restored network outputs differ")
    return dict(scope="SCRIPTED_MONITOR_REAL_BATCHES_NOT_FORTY_TRAINING_EPOCHS",
                anchor_epoch=gate.anchor_epoch,event_epoch=gate.epoch,model_adam_buffers_logits_equal=True,
                rng_preserved=True,learning_rates=[o.param_groups[0]["lr"] for o in opts])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    report=run(a.source)
    with a.output.open("x") as f:
        json.dump(report,f,indent=2)
    print(report)
