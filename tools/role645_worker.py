"""645 arm-bound specialist epoch. Preserve the archived 643 gradient/evaluation path."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch
from gymnasium import spaces
from torch import nn

from tools.role622_restart import run, DoubleTCNExtractor, ClassHead
from role636_worker import measures
from tools.role620_h4_manifest import FIT, MON, END, read, checked, digest, file_sha
from tools.role630_trainer import targets, Witness
from tools.role633_strict import contract,key
import json


def group(name):
    p=name.split(".")
    if p[:2] in (["0","branches"],["0","core"]):return ".".join(p[:3])
    return ".".join(p[:2]) if p[0]=="0" else "head"


def worker(src,out,role):
    job=read(src/"job.json"); seed=job["seed"];epoch=job["epoch"]
    data=Path("/var/tmp/role633.strict-01/data"); clock=Path("/var/tmp/role638.dst-01")
    panel=Path(sys.argv[4])
    arm=job["arm"]
    if arm not in ("A","B","C"):raise ValueError("unknown arm")
    manifest=read(panel/"manifest.json")
    if key(manifest)!=job["panel_seal"]:raise ValueError("wrong encoding manifest")
    spec=manifest["arms"][arm]
    checked(panel/(arm+".npy"),spec["file"]);checked(panel/"time.npy",manifest["clock"])
    t=np.load(panel/"time.npy");x=np.load(panel/(arm+".npy"),mmap_mode="c")
    rec=read(clock/"recipe.json")
    if list(x.shape)!=[27885,13,61] or rec["list"]["columns"]!=manifest["config"]["columns"]:
        raise ValueError("wrong tensor axes")
    parent,(unused,arch,raw,ix,h,g,v,means)=contract(data,4,role,seed)
    del raw,unused
    ident=dict(parent,schema="strict-638-dst-v1",recipe=rec["identity"],correction=key(read(clock/"impact.json")),parent_contract=key(parent))
    expected=job["expected"][role]
    if key(ident)!=expected["base_contract"]:raise ValueError("different raw contract")
    if arm!="A":ident.update(encoding=arm,panel=spec["file"],panel_seal=job["panel_seal"])
    if key(ident)!=expected["contract"] or key([digest(a) for a in (ix,h,g,v,means)])!=expected["targets"]:
        raise ValueError("unpaired inputs or targets")
    ts=t; xf=x[:np.searchsorted(t,MON)]
    parts=[]
    for r in read(data/"strict-labels/LABELS.json")["rows"]:
        if r["year"]!=2024:continue
        with np.load(data/"strict-labels"/r["file"]) as z:
            j,gg,vv=targets(ts,z[role+"_id"],z[role],MON,END)
        parts.append((j,np.full(len(j),(3,6,12,24).index(r["horizon"])),gg,vv))
    timeline=anchor=None
    if epoch:
        timeline=src/role/"previous"
        checked(timeline/"reference.pt",job["previous"][role])
        if job["parent_epoch"]!=epoch-1:
            anchor=src/role/"anchor"
            checked(anchor/"reference.pt",job["anchor"][role])
    args=SimpleNamespace(source=data,role=role,fixture=False,real_cuda=True,expect_gpu=job["gpu"][role],
                         mode="reference",initial_eval=not epoch,timeline=timeline,anchor=anchor,
                         technical_epoch=epoch,anchor_epoch=job["parent_epoch"],connected_h4=True,reduced_lr=job["lr"])
    out.mkdir(parents=True,exist_ok=False)
    def train(path):
        path.mkdir()
        args.out=path
        w=Witness()
        run(args,load_arrays=lambda *_:(rec,arch,xf,ix,h,g,v,means),binding=ident,witness=w)
        r=read(path/"reference.json")
        if r["lr"]!=job["lr"] or (epoch<=1 and w.initial!=expected["init"]):raise ValueError("initialization or LR")
        return r,w.report() if epoch else None
    work=out/"fit"; r,w=train(work)
    state=lambda path:torch.load(path/"reference.pt",map_location="cpu",weights_only=True)["state"]
    st=state(work)
    enc=DoubleTCNExtractor(spaces.Dict({"features":spaces.Box(-np.inf,np.inf,(13,61),np.float32)}),rec,**arch)
    head=ClassHead(enc.features_dim,role.startswith("CLOSE"))
    net=nn.ModuleList([enc,head]).cuda().eval();net.load_state_dict(st["net"])
    with torch.inference_mode(),np.load(work/"reference.npz") as z:
        np.testing.assert_array_equal(z["means"],means)
        mon=torch.cat([head.net(enc({"features":b})).reshape(len(b),4,head.n)
                       for b in torch.from_numpy(x[ts>=MON]).cuda().split(512)]).cpu().numpy()
        scores=np.concatenate((z["scores"],mon))
        sets={"fit":(ix,h,g,v),"monitor":tuple(map(np.concatenate,zip(*parts)))}
        stats={}
        for name,(j,hh,gg,vv) in sets.items():
            a=torch.from_numpy(scores[j,hh]).cuda()
            if head.n==8:
                geom=torch.from_numpy(gg).cuda(); frac=geom/(geom+geom.new_tensor([1.,1.,24.]))
                weights=torch.ones_like(frac[:,:1])
                for c in frac.split(1,1):weights=torch.cat((weights*(1-c),weights*c),1)
                a=a*weights
            stats[name]=dict(**measures(a.sum(1).cpu().numpy(),vv>0),unique_ticks=len(np.unique(j)))
    parts={}
    for label,p in [("current",None)]+([("previous",timeline)] if epoch else [])+([("restored",anchor)] if anchor else []):
        old=state(p)["net"] if p else None
        groups={}
        for name,val in st["net"].items():
            if not val.is_floating_point():continue
            value=val.detach().double()
            srcval=old[name].double() if old else value
            z=groups.setdefault(group(name),[0.,0.,0])
            z[0]+=srcval.square().sum().item()
            z[1]+=(value-srcval).square().sum().item()
            z[2]+=value.numel()
        parts[label]={k:dict(reference_l2=a**.5,delta_l2=b**.5,count=count) for k,(a,b,count) in groups.items()}
    bank=out/"bank.npz";np.savez_compressed(bank,time=ts,scores=scores,means=means)
    ck=out/"reference.pt";(work/"reference.pt").rename(ck)
    row=dict(role=role,seed=seed,epoch=epoch,years=4,contract=key(ident),input_contract=ident,
             checkpoint=file_sha(ck),bank=file_sha(bank),visits=r["unique_rows_visited"],steps=r["executed_batches"],
             order=r["order_hash"],lr=r["lr"],gpu=r["device"],timings=r["timings_s"],gradient_samples=w,
             stats=stats,weight_space=parts,fit_scores=r["score_hash"])
    (out/"role.json").write_text(json.dumps(row,allow_nan=False))


if __name__=="__main__":worker(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
