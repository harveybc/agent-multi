"""Same seed, optimizer and order; no checkpoint from the old recipe may enter FIT."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from gymnasium import spaces
from torch import nn
from tools.role622_restart import run,verify_binding,DoubleTCNExtractor,ClassHead
from tools.role630_trainer import Witness,targets
from tools.role633_strict import contract,key
from tools.role620_h4_manifest import FIT,MON,END,checked,digest,file_sha,read
from role636_worker import measures


def corrected(out,data):
    imp=read(out/"impact.json");rec=read(out/"recipe.json")
    if key(rec)!=imp["recipe"] or key(rec["scaler"])!=imp["new_scaler"]:raise ValueError("wrong recipe")
    with np.load(data/"H8.npz") as z,np.load(data/"mask.npz") as m,np.load(out/"patch.npz") as p:
        k=~m["affected"];t=z["time"][k];x=z["windows"][k]
        np.testing.assert_array_equal(t,p["time"])
        idx=[rec["list"]["columns"].index(c) for c in imp["columns"]]
        x[:,:,idx]=p["channels"]
    for n,b in (("prefix",t<FIT),("common",(t>=FIT)&(t<MON)),("monitor",t>=MON)):
        if digest(x[b])!=imp["stats"][n]["candidate_sha256"]:raise ValueError("wrong corrected tensor")
    return rec,t,x


def worker(out,base,role):
    data=base/"data";rec,t,x=corrected(out,data);impact=read(out/"impact.json")
    labels=read(data/"strict-labels/LABELS.json")
    for y in (4,8):
        parent,arrays=contract(data,y,role,7);_,arch,_,ix,h,g,v,means=arrays
        del arrays
        ident=dict(parent,schema="strict-638-dst-v1",recipe=rec["identity"],correction=key(impact),parent_contract=key(parent))
        train=(t<MON)&((t>=FIT) if y==4 else True)
        args=SimpleNamespace(source=data,role=role,fixture=False,real_cuda=True,expect_gpu=torch.cuda.get_device_name(),
                             mode="reference",anchor=None)
        load=lambda *_:(rec,arch,x[train],ix,h,g,v,means)
        old=base/"results"/role/str(y)
        expected=read(out/"old_books.json")["books"][str(y)]["strict"]["quartet"][role]
        checked(old/"reference.pt",expected["checkpoint"])
        if key(parent)!=expected["contract"]:raise ValueError("wrong control")
        dest=out/"results"/role/str(y);dest.mkdir(parents=True)
        args.out=dest;args.timeline=old;args.technical_epoch=2
        with patch.object(torch.optim.AdamW,"step",side_effect=AssertionError("optimizer reached before refusal")):
            try:run(args,load_arrays=load,binding=ident)
            except ValueError as err:
                if str(err)!="input contract mismatch":raise
            else:raise AssertionError("foreign checkpoint accepted")
        arc=next(a for a in read(out/"accept.json")["results"] if a["contract"]==parent)
        take=(t>=FIT) if y==4 else np.ones(len(t),bool);ts=t[take]
        parts=[]
        for row in labels["rows"]:
            if row["year"]==2024:
                with np.load(data/"strict-labels"/row["file"]) as z:
                    j,gg,vv=targets(ts,z[role+"_id"],z[role],MON,END)
                parts.append((j,np.full(len(j),(3,6,12,24).index(row["horizon"])),gg,vv))
        sets=dict(fit=(ix,h,g,v),monitor=tuple(map(np.concatenate,zip(*parts))))
        for e in (0,1):
            args.out=dest/str(e);args.out.mkdir();args.timeline=dest/"0" if e else None
            args.technical_epoch=e;args.initial_eval=not e
            witness=Witness() if e else None
            run(args,load_arrays=load,binding=ident,witness=witness)
            r=read(args.out/"reference.json");w=witness.report() if e else None
            if e and (w["initial"]!=arc["init"] or r["order_hash"]!=read(old/"reference.json")["order_hash"] or
                     (r["executed_batches"],r["unique_rows_visited"])!=(arc["epoch_batches"],arc["train_rows"])):
                raise ValueError("initial weights, order or visits differ")
            st=torch.load(args.out/"reference.pt",map_location="cpu",weights_only=True)["state"];verify_binding(st,ident)
            enc=DoubleTCNExtractor(spaces.Dict({"features":spaces.Box(-np.inf,np.inf,(13,61),np.float32)}),rec,**arch)
            head=ClassHead(enc.features_dim,role.startswith("CLOSE"));net=nn.ModuleList([enc,head]).cuda().eval()
            net.load_state_dict(st["net"]);stats={}
            with torch.inference_mode(),np.load(args.out/"reference.npz") as z:
                np.testing.assert_array_equal(z["means"],means)
                val=torch.cat([head.net(enc({"features":b})).reshape(len(b),4,head.n)
                    for b in torch.from_numpy(x[t>=MON]).cuda().split(512)]).cpu().numpy()
                scores=np.concatenate([z["scores"],val])
                for name,(j,hh,gg,vv) in sets.items():
                    a=torch.from_numpy(scores[j,hh]).cuda()
                    if head.n==8:
                        geom=torch.from_numpy(gg).cuda();frac=geom/(geom+geom.new_tensor([1.,1.,24.]))
                        weights=torch.ones_like(frac[:,:1])
                        for c in frac.split(1,1):weights=torch.cat((weights*(1-c),weights*c),1)
                        a=a*weights
                    stats[name]=dict(**measures(a.sum(1).cpu().numpy(),vv>0),unique_ticks=len(np.unique(j)))
            bank=args.out/"bank.npz";np.savez_compressed(bank,time=ts,scores=scores,means=means)
            row=dict(role=role,years=y,epoch=e,seed=7,input_contract=ident,contract=key(ident),
                checkpoint=file_sha(args.out/"reference.pt"),bank=file_sha(bank),stats=stats,
                gradient_samples=w,steps=r["executed_batches"],visits=r["unique_rows_visited"],
                lr=r["lr"],order=r["order_hash"],fit_scores=r["score_hash"],gpu=r["device"],
                legacy_rejected_before_update=True)
            (args.out/"role.json").write_text(json.dumps(row,allow_nan=False)+"\n")

if __name__=="__main__":worker(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
