"""Per-feature intervention on actual inputs; choose mixed precision on FIT probes only."""
import os
from pathlib import Path
import sys

import numpy as np
import torch
from gymnasium import spaces
from torch import nn
from tools.role644_analysis import (DATA,CLOCK,ROLES,FIT,MON,read,checked,save_json,corrected,
                                   ClassHead,DoubleTCNExtractor,code,logits)


@torch.inference_mode()
def main(snap,out):
    os.umask(0o077);torch.set_num_threads(1)
    rec,t,x=corrected(CLOCK,DATA);names=rec["list"]["columns"]
    fit=(t>=FIT)&(t<MON)
    def sample(m):
        i=np.flatnonzero(m)
        return i[np.linspace(0,len(i)-1,128,dtype=int)]
    probe=torch.from_numpy(x[np.r_[sample(fit),sample(t>=MON)]])
    q4=probe.clone();q8=probe.clone()
    active=[]
    for i,n in enumerate(names):
        if n.startswith(("cal.","ev.","rg.gmm.","hb.r1.phase","px.hours_since_session")): continue
        f=x[fit,:,i].ravel()
        for b,q in [(4,q4),(8,q8)]:
            q[:,:,i]=torch.from_numpy(code(f,probe[:,:,i].numpy(),b))
        active.append(i)
    arch=read(DATA/"MODEL_CONFIG.json")["architecture"].copy();arch.pop("head_width")
    results={}
    for s in (7,19,43):
        for role in ROLES:
            d=snap/str(s)/"180";ck=d/(role+".pt");checked(ck,read(d/"journal.json")["roles"][role]["checkpoint"])
            enc=DoubleTCNExtractor(spaces.Dict({"features":spaces.Box(-np.inf,np.inf,(13,61),np.float32)}),rec,**arch)
            net=nn.ModuleList([enc,ClassHead(enc.features_dim,role.startswith("CLOSE"))]).eval()
            net.load_state_dict(torch.load(ck,weights_only=True,map_location="cpu")["state"]["net"])
            base=logits(net,probe);x1=probe.clone()
            def differences(q):
                y=(logits(net,q)-base).abs()
                return [float(y[:128].mean()),float(y[128:].mean())]
            single={}
            for i in active:
                x1[:,:,i]=q4[:,:,i]
                single[names[i]]=differences(x1)
                x1[:,:,i]=probe[:,:,i]
            ranked=sorted(active,key=lambda i:(-single[names[i]][0],i))
            kept=ranked[:(len(active)+3)//4]
            mixed=q4.clone();mixed[:,:,kept]=q8[:,:,kept]
            results[f"{s}-{role}"]=dict(single_4bit=single,high_precision=[names[i] for i in kept],
                                        four=differences(q4),eight=differences(q8),mixed=differences(mixed))
    save_json(out,results)


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
