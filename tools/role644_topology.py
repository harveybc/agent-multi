"""Probe the actual first projections and fusion. No training or model promotion."""
import os
from pathlib import Path
import sys

from gymnasium import spaces
import numpy as np
import torch
from torch import nn

from tools.role622_restart import DoubleTCNExtractor, ClassHead
from tools.role638_worker import corrected
from tools.role644_analysis import DATA, CLOCK, FIT, MON, ROLES, read, checked, save_json, effective_rank


def retained(train,monitor,w):
    # Predict original branch activations from projected channels. Fit on FIT only.
    mean=train.mean(0)
    x,y=train-mean,monitor-mean
    _,_,vh=np.linalg.svd(x,full_matrices=False)
    def score(basis):
        decoder=np.linalg.lstsq(x@basis.T,x,rcond=1e-8)[0]
        values=[]
        for t in (x,y):
            values.append(float(1-np.square(t-t@basis.T@decoder).sum()/np.square(t).sum()))
        return values
    return dict(learned=score(w),pca=score(vh[:len(w)]),activations_effective_rank=effective_rank(x),
                projection_effective_rank=effective_rank(w),input_width=w.shape[1],output_width=len(w))


def main(src,out):
    os.umask(0o077);torch.set_num_threads(1)
    rec,t,x=corrected(CLOCK,DATA)
    arch=read(DATA/"MODEL_CONFIG.json")["architecture"].copy();arch.pop("head_width")
    sample=lambda ix:ix[np.linspace(0,len(ix)-1,128,dtype=int)]
    xx=torch.from_numpy(x[np.r_[sample(np.flatnonzero((t>=FIT)&(t<MON))),sample(np.flatnonzero(t>=MON))]])
    groups=rec["representation"]["resolved"];result={}
    for seed in (7,19,43):
        for role in ROLES:
            enc=DoubleTCNExtractor(spaces.Dict({"features":spaces.Box(-np.inf,np.inf,(13,61),np.float32)}),rec,**arch)
            net=nn.ModuleList([enc,ClassHead(enc.features_dim,role.startswith("CLOSE"))]).eval()
            d=src/str(seed)/"180";path=d/(role+".pt");checked(path,read(d/"journal.json")["roles"][role]["checkpoint"])
            net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["state"]["net"])
            ranks={};parts=[]
            with torch.inference_mode():
                for i,(name,br) in enumerate(zip(groups["names"],enc.branches,strict=True)):
                    z=xx[:,:,getattr(enc,f"indices_{i}")]
                    w=br[0].conv.weight[:,:,0].numpy().astype(float)
                    ranks[name]=dict(in_width=w.shape[1],rank=int(np.linalg.matrix_rank(w,tol=1e-6)),
                                     singular_values=np.linalg.svd(w,compute_uv=False).tolist())
                    parts.append(br(z.transpose(1,2)))
                concat=torch.cat(parts,dim=1).transpose(1,2).numpy().astype(float)
                w=enc.fusion.conv.weight[:,:,0].numpy().astype(float)
            measure=retained(concat[:128].reshape(-1,w.shape[1]),concat[128:].reshape(-1,w.shape[1]),w)
            result[f"{seed}-{role}"]=dict(first=ranks,fusion=measure)
    save_json(out,result)


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
