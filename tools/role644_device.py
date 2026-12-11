"""Re-project committed E180 snapshots on their native device, without optimizer."""
import json
from pathlib import Path
import sys

from gymnasium import spaces
import numpy as np
import torch
from torch import nn
from role643_kernel import ClassHead,DoubleTCNExtractor,digest
from role638_worker import corrected
from tools.role620_h4_manifest import FIT,MON,ROLES,checked,read


def main(d,side):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    source=Path("/var/tmp/role633.strict-01/data");rec,t,x=corrected(Path("/var/tmp/role638.dst-01"),source)
    arch=read(source/"MODEL_CONFIG.json")["architecture"].copy();arch.pop("head_width")
    fit=torch.from_numpy(x[(t>=FIT)&(t<MON)]).cuda();mon=torch.from_numpy(x[t>=MON]).cuda()
    for s in (7,19,43):
        for role in ROLES[side::2]:
            q=read(d/f"{s}-{role}.json"); ck=d/f"{s}-{role}.pt";checked(ck,q["checkpoint"])
            if torch.cuda.get_device_name()!=q["gpu"]:raise ValueError("different device")
            enc=DoubleTCNExtractor(spaces.Dict({"features":spaces.Box(-np.inf,np.inf,(13,61),np.float32)}),rec,**arch)
            head=ClassHead(enc.features_dim,role.startswith("CLOSE"));net=nn.ModuleList([enc,head]).cuda().eval()
            net.load_state_dict(torch.load(ck,map_location="cpu",weights_only=True)["state"]["net"])
            with torch.inference_mode():
                def scores(v):
                    return torch.cat([head.net(enc({"features":b})).reshape(len(b),4,head.n)
                                      for b in v.split(512)]).cpu().numpy()
                a=scores(fit);b=scores(mon)
            if digest(a)!=q["fit_scores"]:raise ValueError(("different FIT bank",s,role))
            np.save(d/f"{s}-{role}-native.npy",np.concatenate((a,b)))


if __name__=="__main__":main(Path(sys.argv[1]),int(sys.argv[2]))
