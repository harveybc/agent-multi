"""NON_GOVERNING CPU wiring witness: four fresh role networks, one real batch each."""
import argparse
import json
from pathlib import Path

from gymnasium import spaces
import numpy as np
import torch
from torch import nn

from agent_plugins.double_tcn_probe import DoubleTCNExtractor
from tools.role404_fit import Expert
from tools.role620_h4_manifest import CACHE, END, FIT, MON, ROLES, align, checked, digest, eligible, read


def run(root):
    torch.set_num_threads(2)
    manifest=read(root/"MANIFEST.json")
    bundle=Path("/var/tmp/sac399-series/model/61/bundle")
    checked(bundle/"MODEL_CONFIG.json","ec4220fd36ccac2b5cc127ebb4b121dfa0043d7d019b5485c4b0cdc87f166e9c")
    checked(bundle/"RECIPE.json","96a5fb87d843d49f80274aff90e68de9de955101d99823e8f2b5b227f01d3021")
    recipe=read(bundle/"RECIPE.json")
    config=read(bundle/"MODEL_CONFIG.json")
    arch=dict(config["architecture"])
    if arch.pop("head_width")!=8 or not arch.get("temporal_attention"):
        raise ValueError("unexpected architecture")
    space=spaces.Dict({"features":spaces.Box(-np.inf,np.inf,(13,61),np.float32)})
    with np.load(root/"H4.npz") as bank:
        x,ts=bank["windows"],bank["time"]
        for split,lo,hi in [("fit",FIT,MON),("monitor",MON,END)]:
            keep=(ts>=lo)&(ts<hi)
            for key,a in [("slots",bank["slots"]),("times",ts),("tensor",x)]:
                if digest(a[keep])!=manifest["support"][split][key+"_sha256"]:
                    raise ValueError("changed H4 "+key)
    with np.load(CACHE/"market.npz") as bank:
        oldclock=bank["t"]  # Index mapping only. Never read frozen embeddings.
    results={}
    for ri,role in enumerate(ROLES):
        torch.manual_seed(620+ri)
        rng=np.random.default_rng(620+ri)
        encoder=DoubleTCNExtractor(space,recipe,**arch)
        head=Expert(encoder.features_dim,ri>=2,"cls")
        net=nn.ModuleDict({"encoder":encoder,"head":head}).train()
        opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.001)
        parts=[]
        for year in range(2020,2024):
            for hi,h in enumerate((3,6,12,24)):
                name=f"labels-{year}-{h}"
                path=CACHE/name/"rows.npz"
                checked(path,manifest["labels"][name])
                with np.load(path) as z:
                    old,origin,limit=z[role+"_id"].T
                    val=z[role]
                time=oldclock[old]
                choose=rng.choice(np.flatnonzero(eligible(origin,time,limit,FIT,MON)),32,replace=False)
                idx=align(ts,time[choose],np.ones(len(ts),bool))
                parts.append((idx,np.full(32,hi),val[choose,:3],val[choose,-2]>0))
        idx,h,g,y=map(np.concatenate,zip(*parts))
        logits=head(encoder({"features":torch.from_numpy(x[idx])}),torch.from_numpy(h),torch.from_numpy(g))
        loss=nn.functional.binary_cross_entropy_with_logits(logits.flatten(),torch.from_numpy(y).float())
        loss.backward()
        before={n:p.detach().clone() for n,p in net.named_parameters()}
        opt.step()
        stats={}
        for name,p in net.named_parameters():
            if p.grad is None or not torch.isfinite(p.grad).all() or not torch.isfinite(p).all():
                raise ValueError("detached or nonfinite: "+name)
            key=".".join(name.split(".")[:3 if ".branches." in name else 2])
            s=stats.setdefault(key,[0.,0.])
            s[0]+=float(p.grad.norm())**2
            s[1]+=float((p.detach()-before[name]).norm())**2
        if any(min(pair)<=0 for pair in stats.values()):
            raise ValueError("inactive module")
        results[role]=dict(batch=len(y),unique_ticks=len(set(idx)),positive=int(y.sum()),bce=float(loss.detach()),
                           norms_grad_delta={k:np.sqrt(v).tolist() for k,v in stats.items()})
    return dict(scope="CPU_GRADIENT_WIRING_ONLY",epochs=0,checkpoint_saved=False,roles=results,
                architecture=config["architecture"],device="cpu",optimizer="AdamW",lr=.0003,weight_decay=.001)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    args=ap.parse_args()
    report=run(args.root)
    with (args.root/"GRADIENTS.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
    print({r:len(s["norms_grad_delta"]) for r,s in report["roles"].items()})
