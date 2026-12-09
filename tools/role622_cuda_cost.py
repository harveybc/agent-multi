"""Hardware-only kernel timing: matched generated inputs, no market data or PnL."""
import argparse
import json
from pathlib import Path
import time

from tools.role622_restart import BUNDLE, ClassHead, DoubleTCNExtractor, checked, nn, np, read, spaces, torch


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    checked(BUNDLE/"MODEL_CONFIG.json","ec4220fd36ccac2b5cc127ebb4b121dfa0043d7d019b5485c4b0cdc87f166e9c")
    checked(BUNDLE/"RECIPE.json","96a5fb87d843d49f80274aff90e68de9de955101d99823e8f2b5b227f01d3021")
    arch=read(BUNDLE/"MODEL_CONFIG.json")["architecture"].copy()
    arch.pop("head_width")
    rec=read(BUNDLE/"RECIPE.json")
    gen=torch.Generator().manual_seed(622)
    x=torch.randn((512,13,61),generator=gen).cuda()
    g=x[:,-1,:3].abs()
    h=torch.arange(512,device="cuda")%4
    y=(x[:,-1,0]>0).float()
    res={}
    for role in ("open","close"):
        torch.manual_seed(622)
        enc=DoubleTCNExtractor(spaces.Dict({"features":spaces.Box(-np.inf,np.inf,(13,61),np.float32)}),rec,**arch).cuda()
        head=ClassHead(enc.features_dim,role=="close").cuda()
        opt=torch.optim.AdamW([*enc.parameters(),*head.parameters()],lr=.0003,weight_decay=.001)
        def block(n):
            for _ in range(n):
                opt.zero_grad(set_to_none=True)
                logit=head(enc({"features":x}),h,g).flatten()
                loss=nn.functional.binary_cross_entropy_with_logits(logit,y)
                loss.backward()
                opt.step()
            if not torch.isfinite(loss): raise ValueError("nonfinite")
            torch.cuda.synchronize()
        block(8)
        torch.cuda.reset_peak_memory_stats()
        times=[]
        for _ in range(3):
            start=time.perf_counter()
            block(32)
            times.append(1000*(time.perf_counter()-start)/32)
        res[role]=dict(ms_per_batch=times,median_ms=float(np.median(times)),
                       peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
        del head,enc,opt
    return dict(scope="CUDA_SYNTHETIC_KERNEL_COST_ONLY",device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                batch=512,warmup_batches=8,blocks=3,batches_per_block=32,results=res)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    value=run()
    with a.out.open("x") as f: json.dump(value,f,indent=2)
    print(value)
