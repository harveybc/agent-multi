"""Re-evaluate the actual 633 weights on strict and restored opportunity clocks."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from gymnasium import spaces
from tools.role633_strict import contract, key
from tools.role622_restart import DoubleTCNExtractor,ClassHead,verify_binding
from tools.role620_h4_manifest import FIT,MON,digest,read,file_sha


def project(root,base,role):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    data=base/"data"
    with np.load(data/"H8.npz") as z: t,x=z["time"],z["windows"]
    with np.load(data/"mask.npz") as z: good=~z["affected"]
    for y in (4,8):
        binding,arrays=contract(data,y,role,7)
        rec,arch,fit_x,*_,means=arrays
        checkpoint=base/"results"/role/str(y)/"reference.pt"
        st=torch.load(checkpoint,weights_only=True,map_location="cpu")["state"]
        verify_binding(st,binding)
        if st["epoch"]!=1 or st["role"]!=role: raise ValueError("wrong reference")
        enc=DoubleTCNExtractor(spaces.Dict({"features":spaces.Box(-np.inf,np.inf,(13,61),np.float32)}),rec,**arch)
        head=ClassHead(enc.features_dim,role.startswith("CLOSE"))
        net=nn.ModuleList([enc,head]).cuda().eval();net.load_state_dict(st["net"])
        def emit(arr):
            with torch.inference_mode():
                return torch.cat([head.net(enc({"features":b})).reshape(len(b),4,head.n)
                           for b in torch.from_numpy(arr).cuda().split(512)]).cpu().numpy()
        fit=emit(fit_x)
        arc=next(d for d in read(root/"ACCEPT.json")["results"] if d["contract"]==binding)
        if digest(fit)!=arc["score_hash"]: raise ValueError("wrong 633 projection")
        take=t>=FIT if y==4 else np.ones(len(t),bool)
        strict=take&good
        # Preserve strict logits exactly; evaluate only the additional opportunities.
        scores=np.empty((take.sum(),4,head.n),np.float32)
        scores[good[take]]=np.concatenate([fit,emit(x[strict&(t>=MON)])])
        scores[~good[take]]=emit(x[take&~good])
        if not np.isfinite(scores).all(): raise ValueError("invalid score bank")
        path=root/f"{role}-{y}.npz"
        np.savez_compressed(path,scores=scores,time=t[take],means=means)
        path.with_suffix(".json").write_text(json.dumps(dict(contract=binding,epoch=1,checkpoint=file_sha(checkpoint),
             score_file=file_sha(path),strict_fit=digest(fit),means=digest(means),gpu=torch.cuda.get_device_name()))+"\n")


if __name__=="__main__": project(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
