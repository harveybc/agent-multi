"""Frozen E3 projection witness only; never updates any model."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from gymnasium import spaces
from tools.role622_restart import DoubleTCNExtractor,ClassHead,checked,read
from tools.role620_h4_manifest import FIT,MON,digest


def run(dest,base,old,role):
    data=base/"data"
    support=read(dest/"SUPPORT.json")
    checked(data/"H8.npz",support["original_h8_sha256"])
    checked(data/"MODEL_CONFIG.json","ec4220fd36ccac2b5cc127ebb4b121dfa0043d7d019b5485c4b0cdc87f166e9c")
    checked(data/"RECIPE.json","96a5fb87d843d49f80274aff90e68de9de955101d99823e8f2b5b227f01d3021")
    with np.load(data/"H8.npz") as z: x,t=z["windows"],z["time"]
    with np.load(dest/"mask.npz") as z:
        np.testing.assert_array_equal(z["time"],t); keep=~z["affected"]
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    for name,m in (("prefix",t<FIT),("common",(t>=FIT)&(t<MON)),("monitor",t>=MON)):
        if digest(x[m&keep])!=support["stats"][name]["retained_tensor_sha256"]: raise ValueError("mask binding")
    for y in (4,8):
        src=old/role/str(y)/"restore"
        arch=read(data/"MODEL_CONFIG.json")["architecture"].copy();arch.pop("head_width")
        enc=DoubleTCNExtractor(spaces.Dict({"features":spaces.Box(-np.inf,np.inf,(13,61),np.float32)}),read(data/"RECIPE.json"),**arch)
        head=ClassHead(enc.features_dim,role.startswith("CLOSE"));net=nn.ModuleList([enc,head]).cuda().eval()
        st=torch.load(src/"reference.pt",map_location="cpu",weights_only=True)["state"]
        if (st["epoch"],st["role"])!=(3,role): raise ValueError("wrong checkpoint")
        net.load_state_dict(st["net"],strict=True)
        take=t>=FIT if y==4 else np.ones(len(t),bool)
        with np.load(src/"account.npz") as z: old_scores=z["scores"]
        def infer(rows):
            with torch.inference_mode():
                xx=torch.from_numpy(x[rows]).cuda()
                return torch.cat([head.net(enc({"features":b})).reshape(len(b),4,head.n) for b in xx.split(512)]).cpu().numpy()
        on=[]
        for m in (take&(t<MON),take&(t>=MON)):
            full=infer(m);np.testing.assert_array_equal(full,old_scores[m[take]])
            on.append(infer(m&keep))
        compact=np.concatenate(on);expected=old_scores[keep[take]]
        np.testing.assert_allclose(compact,expected,rtol=1e-5,atol=1e-5)
        key=f"{role}-{y}"
        np.savez_compressed(dest/(key+".npz"),scores=compact,time=t[take&keep])
        (dest/(key+".json")).write_text(json.dumps(dict(role=role,years=y,device=torch.cuda.get_device_name(),
             full_scores_bit_exact=True,compact_max_abs=float(abs(compact-expected).max()),
             compact_changed_scalars=int((compact!=expected).sum()),score_sha256=digest(compact)))+"\n")


if __name__=="__main__": run(*map(Path,sys.argv[1:4]),sys.argv[4])
