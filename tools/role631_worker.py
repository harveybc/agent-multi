"""Non-governing epoch-boundary replay with an explicitly forced anchor."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from gymnasium import spaces
from torch import nn
from tools.role630_trainer import loader
from tools.role622_restart import ClassHead,DoubleTCNExtractor,ROLES,run,same,checked,read


def work(root,base,role,y,gpu,mode):
    data=base/"data"
    anchor=base/"results"/role/str(y)
    checked(root/"FUTURE.json","71c561dca220e313a54cebd6c34c461dff16ab2b1eda0a0c278acf9c96dffe28")
    pin=next(r["checkpoint"] for r in read(root/"FUTURE.json")["results"] if r["years"]==y and r["role"]==role)
    checked(anchor/"reference.pt",pin)
    out=root/role/str(y)/mode
    out.mkdir(exist_ok=False,parents=True)
    epoch=2 if mode=="e2" else 3
    timeline=anchor if epoch==2 else out.parent/"e2"
    args=SimpleNamespace(source=data,out=out,role=role,fixture=False,real_cuda=True,expect_gpu=gpu,
         mode="reference",technical_epoch=epoch,timeline=timeline,anchor=anchor if epoch==3 else None,
         anchor_epoch=1,reduced_lr=.0003/5)
    run(args,load_arrays=loader(y))
    def state(p): return torch.load(p/"reference.pt",weights_only=True,map_location="cpu")
    st=state(out)
    prev=state(anchor)["state"]
    steps=read(out/"reference.json")["epoch_batches"]
    for k,v in st["state"]["adam"]["state"].items():
        if v["step"].item()!=prev["adam"]["state"][k]["step"].item()+steps:
            raise ValueError("Adam clock is not anchor plus one full epoch")
    if mode=="restore":
        ref=state(out.parent/"direct")
        if st["pid"]==ref["pid"] or not same(st["state"],ref["state"]):
            raise ValueError("different restored trajectory")
    # Materialize the common monitor after fit in eval mode, on the training device.
    rec=read(data/"RECIPE.json")
    arch=read(data/"MODEL_CONFIG.json")["architecture"].copy();arch.pop("head_width")
    space=spaces.Dict({"features":spaces.Box(-np.inf,np.inf,(13,61),np.float32)})
    enc=DoubleTCNExtractor(space,rec,**arch)
    head=ClassHead(enc.features_dim,role.startswith("CLOSE"))
    net=nn.ModuleList([enc,head]).cuda().eval()
    net.load_state_dict(st["state"]["net"])
    from tools.role620_h4_manifest import MON
    with np.load(data/"H8.npz") as z:
        monitor=torch.from_numpy(z["windows"][z["time"]>=MON]).cuda()
    with torch.no_grad():
        s=torch.cat([head.net(enc({"features":b})).reshape(len(b),4,head.n) for b in monitor.split(512)]).cpu().numpy()
    with np.load(out/"reference.npz") as z:
        scores=np.concatenate([z["scores"],s]); means=z["means"]
    if not np.isfinite(scores).all() or len(s)!=6162: raise ValueError("monitor projection")
    np.savez_compressed(out/"account.npz",scores=scores,means=means)
    if mode=="restore":
        with np.load(out.parent/"direct/account.npz") as z:
            np.testing.assert_array_equal(z["scores"],scores)
            np.testing.assert_array_equal(z["means"],means)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("base",type=Path)
    p.add_argument("role",choices=ROLES);p.add_argument("years",type=int,choices=(4,8))
    p.add_argument("gpu");p.add_argument("mode",choices=("e2","direct","restore"))
    a=p.parse_args(); work(a.root,a.base,a.role,a.years,a.gpu,a.mode)
