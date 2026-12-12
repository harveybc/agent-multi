"""Within-lineage component swaps in memory on a fixed stratified probe, never on disk weights."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from gymnasium import spaces
from torch import nn
from tools.role646_geometry import samples
from tools.role620_h4_manifest import checked,read
from tools.role622_restart import DoubleTCNExtractor,ClassHead
from tools.role646_model import build


@torch.inference_mode()
def run(root,arm,seed,role,early,late,panel,rec):
    arch,fit,mon=samples(role,panel)
    prev,after=[root/arm/str(seed)/"artifacts"/role/"4"/str(e)/"reference.pt" for e in (early,late)]
    states=[]
    for e,p in zip((early,late),(prev,after)):
        meta=read(root/arm/str(seed)/"journal"/f"{e:04d}.json")["roles"][role]
        checked(p,meta["checkpoint"]);states.append(torch.load(p,map_location="cpu",weights_only=True)["state"])
    if states[0]["input_contract"]!=states[1]["input_contract"]:raise ValueError("different lineage")
    if arm=="A":
        enc=DoubleTCNExtractor(spaces.Dict({"features":spaces.Box(-np.inf,np.inf,(13,61),np.float32)}),rec,**arch)
        head=ClassHead(enc.features_dim,True)
    else:enc,head=build(rec,arch,role,arm)
    net=nn.ModuleList([enc,head]).eval()
    x=np.load(panel/"A.npy",mmap_mode="r")
    probes={}
    for split,(j,h,g,v) in (("fit",fit),("monitor",mon)):
        rng=np.random.default_rng(646)
        i=np.concatenate([rng.choice(np.flatnonzero(h==k),1024,replace=False) for k in range(4)])
        probes[split]=tuple(torch.from_numpy(np.array(z)) for z in (x[j[i]],h[i],g[i],(v[i]>0).astype("float32")))
    states=[st["net"] for st in states];out={};old={};new={}
    blocks={"head":("1.",),"core":("0.core.",),"attention":("0.post_fusion.",),"front":("0.branches.","0.fusion.")}
    conditions=[("early",(),False),("late",("",),False)]
    conditions += [(tag+k,v,reverse) for tag,reverse in (("late_",False),("restore_early_",True)) for k,v in blocks.items()]
    for step,prefix,reverse in conditions:
        if prefix and not any(k.startswith(prefix) for k in states[1]):continue
        net.load_state_dict({k:states[1][k] if k.startswith(prefix)!=reverse else w for k,w in states[0].items()})
        out[step]={}
        for split,(xx,h,g,y) in probes.items():
            logits=torch.cat([head(enc({"features":xx[j:j+256]}),h[j:j+256],g[j:j+256]).flatten()
                              for j in range(0,len(y),256)])
            if step=="early":old[split]=logits
            if step=="late":new[split]=logits
            out[step][split]=dict(bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,y).item(),
                abs_logit_from_early=(logits-old[split]).abs().mean().item(),
                changed_sign_vs_early=(logits.sign()!=old[split].sign()).float().mean().item(),
                abs_logit_from_late=(logits-new[split]).abs().mean().item() if split in new else None)
    return out


if __name__=="__main__":
    root,arm,seed,role,early,late,panel,output=sys.argv[1:]
    torch.set_num_threads(2)
    q=run(Path(root),arm,int(seed),role,int(early),int(late),Path(panel),read(Path("/var/tmp/role638.dst-01/recipe.json")))
    with Path(output).open("x") as f:json.dump(q,f,allow_nan=False)
