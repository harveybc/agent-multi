"""Load each arm from its own cut receipt and independently perform inference."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from gymnasium import spaces
from tools.role633_strict import contract,key,read,checked
from tools.role622_restart import DoubleTCNExtractor,ClassHead,verify_binding
from tools.role620_h4_manifest import digest,MON
from role635_folds import ARMS,WEEKS


def project(dest,base,old,role):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    with np.load(base/"data/H8.npz") as z,np.load(base/"data/mask.npz") as m:
        t=z["time"];sel=(t>=MON)&~m["affected"];t=t[sel];x=z["windows"][sel]
    for y in (4,8):
        folder=dest/f"h{y}";pkg=read(folder/"package.json")
        ident,arrays=contract(base/"data",y,role,7);rec,arch,*_,means=arrays
        del arrays,_
        pinned=pkg["roles"][role]
        if key(ident)!=pinned["contract"] or digest(means)!=pinned["means"] or ident["risk"]!=pkg["risk"]:
            raise ValueError("mixed package")
        path=base/"results"/role/str(y)/"reference.pt"
        zpath=old/f"{role}-{y}.npz";checked(zpath,pinned["projection"])
        with np.load(zpath) as z:
            ix=z["time"].searchsorted(t)
            np.testing.assert_array_equal(z["time"][ix],t);ref=z["scores"][ix]
        for idx in (0,1):
            grant=read(folder/f"cut-{idx+1}.json")
            lo,hi=[pd.Timestamp(d,tz="UTC").value for d in WEEKS[idx:idx+2]]
            use=(t>=lo)&(t<hi)
            if not use.any(): raise ValueError("empty parity panel")
            for arm in ARMS:
                if grant["active"][arm]!=key(pkg): raise ValueError("package mismatch")
                checked(path,pinned["checkpoint"])
                state=torch.load(path,weights_only=True,map_location="cpu")["state"]
                verify_binding(state,ident)
                enc=DoubleTCNExtractor(spaces.Dict({"features":spaces.Box(-np.inf,np.inf,(13,61),np.float32)}),rec,**arch)
                head=ClassHead(enc.features_dim,role.startswith("CLOSE"));net=nn.ModuleList([enc,head]).cuda().eval()
                net.load_state_dict(state["net"],strict=True)
                # Match the sealed reference batching. Keep only the witness week's outputs.
                with torch.inference_mode():
                    scores=torch.cat([head.net(enc({"features":b})).reshape(len(b),4,head.n)
                       for b in torch.from_numpy(x).cuda().split(512)]).cpu().numpy()
                np.testing.assert_array_equal(scores,ref)
                np.savez_compressed(dest/f"{role}-{y}-{arm}-{idx}.npz",time=t[use],scores=scores[use],means=means,
                                    package=key(pkg),gpu=torch.cuda.get_device_name())


if __name__=="__main__": project(*map(Path,sys.argv[1:4]),sys.argv[4])
