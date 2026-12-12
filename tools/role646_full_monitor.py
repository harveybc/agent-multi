"""Confirm diagnostic swaps on every native monitor label, with a CPU reproduction check."""
from pathlib import Path
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from gymnasium import spaces
from tools.role620_h4_manifest import checked,read,MON
from tools.role622_restart import ClassHead,DoubleTCNExtractor
from tools.role646_geometry import samples
from tools.role636_worker import measures


@torch.inference_mode()
def inspect(job):
    root,seed,role=job;torch.set_num_threads(1)
    device="cuda" if os.environ.get("NATIVE_MONITOR")=="1" else "cpu"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    data=root/"A"/str(seed);late=read(data/"plot/curve_review.json")["representative_epoch"]
    panel=root/"panels";manifest=read(panel/"manifest.json")
    checked(panel/"A.npy",manifest["arms"]["A"]["file"]);checked(panel/"time.npy",manifest["clock"])
    _,_,(ix,h,g,v)=samples(role,panel)
    n=int(np.searchsorted(np.load(panel/"time.npy"),MON));ix=ix-n
    xx=torch.from_numpy(np.load(panel/"A.npy",mmap_mode="c")[n:])
    assert ix.min()>=0 and ix.max()<len(xx)
    rec=read(Path("/var/tmp/role638.dst-01/recipe.json"))
    arch=read(Path("/var/tmp/role633.strict-01/data/MODEL_CONFIG.json"))["architecture"].copy();arch.pop("head_width")
    enc=DoubleTCNExtractor(spaces.Dict({"features":spaces.Box(-np.inf,np.inf,(13,61),np.float32)}),rec,**arch)
    head=ClassHead(enc.features_dim,True);net=nn.ModuleList([enc,head]).to(device).eval()
    xx=xx.to(device)
    geom=torch.from_numpy(g).to(device);frac=geom/(geom+geom.new_tensor([1.,1.,24.]))
    weights=torch.ones_like(frac[:,:1])
    for c in frac.split(1,1):weights=torch.cat((weights*(1-c),weights*c),1)
    states=[];archived={}
    for e,name in ((1,"early"),(late,"late")):
        receipt=read(data/"journal"/f"{e:04d}.json")["roles"][role]
        if device=="cuda" and receipt["gpu"]!=torch.cuda.get_device_name():raise ValueError("different hardware")
        ck=data/"artifacts"/role/"4"/str(e)/"reference.pt";checked(ck,receipt["checkpoint"])
        states.append(torch.load(ck,map_location="cpu",weights_only=True)["state"])
        archived[name]=receipt["stats"]["monitor"]["bce"]
        assert len(v)==receipt["stats"]["monitor"]["rows"]
    assert states[0]["input_contract"]==states[1]["input_contract"]
    old,new=[st["net"] for st in states]
    cases={"early":dict(old),"late":dict(new)}
    for k,p in {"attention":("0.post_fusion.",),"core":("0.core.",),"head":("1.",),
                "front":("0.branches.","0.fusion.")}.items():
        cases["early_plus_late_"+k]={n:new[n] if n.startswith(p) else w for n,w in old.items()}
        cases["late_plus_early_"+k]={n:old[n] if n.startswith(p) else w for n,w in new.items()}
    results={}
    for name,state in cases.items():
        net.load_state_dict(state)
        z=torch.cat([head.net(enc({"features":b})).reshape(len(b),4,8) for b in xx.split(512)]).cpu().numpy()
        m=measures((torch.from_numpy(z[ix,h]).to(device)*weights).sum(1).cpu().numpy(),v>0)
        results[name]={k:m[k] for k in ("rows","bce","brier")}
    err={k:abs(results[k]["bce"]-archived[k]) for k in archived}
    return dict(seed=seed,role=role,device=device,late=late,parity_abs_bce=err,parity_pass=max(err.values())<=2e-5,results=results)


if __name__=="__main__":
    root,out=map(Path,sys.argv[1:3])
    if len(sys.argv)==4:
        rows=[inspect((root,s,sys.argv[3])) for s in (7,19,43)]
    else:
        with ProcessPoolExecutor(max_workers=3) as pool:
            rows=list(pool.map(inspect,[(root,s,r) for s in (7,19,43) for r in ("CLOSE_BUY","CLOSE_SELL")]))
    with out.open("x") as f:json.dump(rows,f,allow_nan=False)
