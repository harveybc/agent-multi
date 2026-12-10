"""NON_GOVERNING: same-device process restart witness, not optimizer selection."""
import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces
from torch import nn
from agent_plugins.double_tcn_probe import DoubleTCNExtractor
from tools.role620_h4_manifest import CACHE, END, FIT, MON, ROOT, ROLES, align, checked, digest, eligible, read

BUNDLE=Path("/var/tmp/sac399-series/model/61/bundle")


class ClassHead(nn.Module):
    """Classification-only 404 readout; no dependency on its archived SAC trainer."""
    def __init__(self,width,close):
        super().__init__()
        self.n=8 if close else 1
        self.net=nn.Sequential(nn.Linear(width,8),nn.SiLU(),nn.Linear(8,4*self.n))

    def forward(self,x,h,g):
        a=self.net(x).reshape(-1,4,self.n,1)[torch.arange(len(h),device=h.device),h]
        if self.n==8:
            v=g/(g+g.new_tensor([1.,1.,24.]))
            b=torch.ones_like(v[:,:1])
            for c in v.split(1,dim=1):
                b=torch.cat((b*(1-c),b*c),1)
            a=a*b[:,:,None]
        return a.sum(1)


def same(a,b):
    if isinstance(a,torch.Tensor): return torch.equal(a,b)
    if isinstance(a,dict): return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)): return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


def arrays(source,role,fixture):
    rec=read(BUNDLE/"RECIPE.json")
    checked(BUNDLE/"MODEL_CONFIG.json","ec4220fd36ccac2b5cc127ebb4b121dfa0043d7d019b5485c4b0cdc87f166e9c")
    checked(BUNDLE/"RECIPE.json","96a5fb87d843d49f80274aff90e68de9de955101d99823e8f2b5b227f01d3021")
    arch=read(BUNDLE/"MODEL_CONFIG.json")["architecture"].copy()
    if arch.pop("head_width")!=8: raise ValueError("head")
    if fixture:
        rng=np.random.default_rng(622)
        x=rng.normal(size=(1025,13,61)).astype("float32")
        ix=np.arange(len(x))
        h=ix%4
        g=np.abs(x[:,-1,:3]).copy()
        v=x[:,-1,0].copy()
    else:
        cache=source/"label_cache" if (source/"label_cache").is_dir() else CACHE
        man=read(ROOT/"docs/work_plan/620_h4_inputs/MANIFEST.json")
        with np.load(source/"H4.npz") as z:
            x,ts=z["windows"],z["time"]
            for split,lo,hi in [("fit",FIT,MON),("monitor",MON,END)]:
                m=(ts>=lo)&(ts<hi)
                for key,a in [("slots",z["slots"]),("times",ts),("tensor",x)]:
                    if digest(a[m])!=man["support"][split][key+"_sha256"]:
                        raise ValueError("source mismatch")
        checked(cache/"CACHE.json","81ebd747d1de96a8f9c45e5102999fa62fef855e767e03e6a31300a039b3993f")
        checked(cache/"market.npz",read(cache/"CACHE.json")["sha"])
        with np.load(cache/"market.npz") as z: old=z["t"]
        parts=[]
        valid=np.ones(len(ts),bool)
        for year in range(2020,2024):
            for hi,hr in enumerate((3,6,12,24)):
                key=f"labels-{year}-{hr}"
                p=cache/key/"rows.npz"
                checked(p,man["labels"][key])
                with np.load(p) as z:
                    ids=z[role+"_id"]
                    val=z[role]
                when=old[ids[:,0]]
                m=eligible(ids[:,1],when,ids[:,2],FIT,MON)
                parts.append((align(ts,when[m],valid),np.full(m.sum(),hi),val[m,:3],val[m,-2]))
        ix,h,g,v=map(np.concatenate,zip(*parts))
        if len(v)!=man["fit_rows"][role]: raise ValueError("partial epoch")
    means=np.array([[v[(h==j)&(v<=0)].mean(),v[(h==j)&(v>0)].mean()] for j in range(4)])
    return rec,arch,x,ix,h,g,v,means


def verify_binding(state, binding):
    if state.get("input_contract") != binding:
        raise ValueError("input contract mismatch")


def run(args, *, load_arrays=arrays, witness=None, binding=None):
    begin=time.monotonic()
    real_cuda=getattr(args,"real_cuda",False)
    device="cuda" if args.fixture or real_cuda else "cpu"
    if real_cuda and (args.fixture or args.expect_gpu not in torch.cuda.get_device_name()):
        raise ValueError("wrong CUDA assignment or synthetic input")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    i=ROLES.index(args.role)
    torch.manual_seed(621+i if binding is None else binding["initial_seed"])
    rec,arch,x,ix,h,g,v,means=load_arrays(args.source,args.role,args.fixture)
    loaded=time.monotonic()
    enc=DoubleTCNExtractor(spaces.Dict({"features":spaces.Box(-np.inf,np.inf,(13,61),np.float32)}),rec,**arch)
    head=ClassHead(enc.features_dim,i>=2)
    net=nn.ModuleList([enc,head]).to(device).train()
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.001)
    epoch=getattr(args,"technical_epoch",1)
    zero=getattr(args,"initial_eval",False)
    if zero and not (real_cuda and epoch==0 and args.mode=="reference"):
        raise ValueError("invalid initialization witness")
    if not zero and (epoch!=1 or getattr(args,"timeline",None) is not None):
        late=getattr(args,"late_witness",False)
        connected=getattr(args,"connected_h4",False)
        if connected and (not binding or binding.get("schema")!="strict-638-dst-v1" or
                          binding.get("years")!=4 or binding.get("seed") not in (7,19,43)):
            raise ValueError("unbound H4 continuation")
        if not real_cuda or args.mode!="reference" or not (1<=epoch<=(2000 if connected else 101 if late else 3)):
            raise ValueError("invalid continuation witness")
        def prior(folder,want):
            st=torch.load(folder/"reference.pt",weights_only=True,map_location="cpu")["state"]
            verify_binding(st,binding)
            if (st.get("epoch",1),st["role"],st["batch"],st["cursor"])!=(want,args.role,512,(len(v)+511)//512 if want else 0):
                raise ValueError("wrong parent state")
            return st
        timeline=prior(args.timeline,epoch-1)
        anchor_epoch=getattr(args,"anchor_epoch",1)
        weights=prior(args.anchor,anchor_epoch) if args.anchor else timeline
        if args.anchor and not (((late or connected) and 1<=anchor_epoch<epoch-1) or (not late and epoch==3 and anchor_epoch==1)):
            raise ValueError("wrong rollback boundary")
        net.load_state_dict(weights["net"])
        opt.load_state_dict(weights["adam"])
        probe_lr=getattr(args,"factorial_lr",None)
        if probe_lr is not None:
            if not late or epoch!=41 or probe_lr not in (.0003,.0003/5) or (args.anchor and anchor_epoch!=4):
                raise ValueError("invalid isolated factorial arm")
            for group in opt.param_groups: group["lr"]=probe_lr
        elif args.anchor:
            if args.reduced_lr!=max(4.8e-7,timeline["adam"]["param_groups"][0]["lr"]/5): raise ValueError("rollback LR")
            for group in opt.param_groups: group["lr"]=args.reduced_lr
        torch.set_rng_state(timeline["cpu"])
        torch.cuda.set_rng_state(timeline["rng"])
    features,idx,h,g,y=[torch.from_numpy(a).to(device) for a in (x,ix,h,g,(v>0).astype("float32"))]
    if real_cuda: torch.cuda.synchronize()
    staged=time.monotonic()
    file=args.out/"anchor.pt"
    shuffle=7621+i if binding is None else binding["shuffle_seed"]
    order=torch.randperm(len(y),generator=torch.Generator().manual_seed(shuffle+100*(epoch-1)))
    bs=128 if args.fixture else 512
    steps=(len(y)+bs-1)//bs
    cut=steps-min(5,steps//2)
    if witness is not None:
        witness.initialize(net,steps)
    start=0
    def rng():
        return torch.cuda.get_rng_state() if device=="cuda" else torch.get_rng_state()
    def snapshot(cursor):
        return dict(net=net.state_dict(),adam=opt.state_dict(),rng=rng(),cpu=torch.get_rng_state(),epoch=epoch,
                    cursor=cursor,order=order,role=args.role,device=device,batch=bs,order_hash=digest(order.numpy()),
                    **({"input_contract":binding} if binding is not None else {}))
    if args.mode=="resume":
        st=torch.load(file,weights_only=True,map_location="cpu")
        verify_binding(st,binding)
        if (st["role"],st["device"],st["batch"],st["cursor"],st["order_hash"])!=(args.role,device,bs,cut,digest(order.numpy())):
            raise ValueError("wrong checkpoint")
        order=st["order"]
        if digest(order.numpy())!=st["order_hash"]: raise ValueError("permutation")
        net.load_state_dict(st["net"])
        opt.load_state_dict(st["adam"])
        torch.set_rng_state(st["cpu"])
        if device=="cuda": torch.cuda.set_rng_state(st["rng"])
        start=st["cursor"]
    hashes=[]
    visits=np.zeros(len(v),np.uint8) if real_cuda else None
    for n in range(start,0 if zero else steps):
        if args.mode=="reference" and n==cut:
            temp=file.with_suffix(".tmp")
            torch.save(snapshot(n),temp)
            temp.replace(file)
        b=order[n*bs:(n+1)*bs]
        if real_cuda: np.add.at(visits,b.numpy(),1)
        if n>=cut: hashes.append(digest(b.numpy()))
        b=b.to(device)
        opt.zero_grad(set_to_none=True)
        raw=features[idx[b]]
        observe=witness is not None and witness.selected(n)
        if observe: raw.requires_grad_(True)
        pred=head(enc({"features":raw}),h[b],g[b]).flatten()
        loss=nn.functional.binary_cross_entropy_with_logits(pred,y[b])
        if not torch.isfinite(loss): raise ValueError("nonfinite loss")
        loss.backward()
        if observe: witness.before(net,raw,n)
        opt.step()
        if observe: witness.after(net,n)
    if real_cuda:
        torch.cuda.synchronize()
        if not np.all(visits==(0 if zero else 1)) and args.mode=="reference": raise ValueError("incomplete coverage")
    fitted=time.monotonic()
    net.eval()
    with torch.inference_mode():
        values=torch.cat([head.net(enc({"features":chunk})).reshape(len(chunk),4,head.n) for chunk in features.split(512)]).cpu().numpy()
    if not np.isfinite(values).all(): raise ValueError("nonfinite scores")
    inferred=time.monotonic()
    final=args.out/"reference.pt"
    state=snapshot(0 if zero else steps)
    if zero and state["adam"]["state"]: raise ValueError("initial weights already updated")
    if args.mode=="reference":
        torch.save(dict(state=state,batches=hashes,pid=os.getpid()),final)
    else:
        ref=torch.load(final,weights_only=True,map_location=device)
        # Serialize to CPU for comparisons of model, Adam, cursor and both RNG states.
        import io
        def portable(s):
            f=io.BytesIO();torch.save(s,f);f.seek(0)
            return torch.load(f,weights_only=True,map_location="cpu")
        if ref["pid"]==os.getpid() or ref["batches"]!=hashes or not same(portable(state),portable(ref["state"])):
            raise ValueError("process restart diverged")
        with np.load(args.out/"reference.npz") as z:
            np.testing.assert_array_equal(z["scores"],values)
            np.testing.assert_array_equal(z["means"],means)
    np.savez_compressed(args.out/(args.mode+".npz"),scores=values,means=means)
    data=dict(mode=args.mode,role=args.role,device=torch.cuda.get_device_name() if device=="cuda" else "CPU",
              fixture=args.fixture,rows=len(v),epoch_batches=steps,executed_batches=0 if zero else steps-start,
              cut=cut,score_hash=digest(values),elapsed_seconds=time.monotonic()-begin,
              torch=str(torch.__version__),host=platform.node(),pid=os.getpid())
    if real_cuda:
        data.update(real_cuda=True,unique_rows_visited=int(np.count_nonzero(visits)),
                    technical_epoch=epoch,lr=opt.param_groups[0]["lr"],order_hash=digest(order.numpy()),
                    weights_from_epoch=(getattr(args,"anchor_epoch",1) if getattr(args,"anchor",None) else epoch-1),
                    last_batch=len(order[(steps-1)*bs:]),inference_rows=len(values),
                    timings_s=dict(load_verify=loaded-begin,init_and_stage=staged-loaded,
                                   fit_including_anchor=fitted-staged,inference_and_copy=inferred-fitted,
                                   save_verify=data["elapsed_seconds"]-(inferred-begin)))
    (args.out/(args.mode+".json")).write_text(json.dumps(data,indent=2))
    print(data,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("out",type=Path)
    p.add_argument("role",choices=ROLES);p.add_argument("mode",choices=["reference","resume"])
    p.add_argument("--fixture",action="store_true")
    p.add_argument("--real-cuda",action="store_true")
    p.add_argument("--expect-gpu",default="UNSPECIFIED")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    run(a)
