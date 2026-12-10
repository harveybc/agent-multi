"""D5 non-governing fixture: independently score E0 and E1, not a refit."""
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from gymnasium import spaces
from tools.role622_restart import ClassHead, DoubleTCNExtractor, verify_binding
from tools.role630_trainer import targets
from tools.role633_strict import contract, key
from tools.role620_h4_manifest import FIT, MON, END, checked, digest, file_sha, read


def measures(logits, labels):
    x=np.asarray(logits,np.float64); y=np.asarray(labels)
    if not len(x) or x.shape!=y.shape or not np.isfinite(x).all() or not np.isin(y,[0,1]).all():
        raise ValueError("invalid scored labels")
    p=np.exp(-np.logaddexp(0,-x))
    bucket=np.minimum(9,(p*10).astype(int))
    return dict(rows=len(y),positives=int(y.sum()),bce=float(np.mean(np.logaddexp(0,x)-y*x)),
                brier=float(np.mean((p-y)**2)),bins=[
                    dict(n=int(m.sum()),mean_probability=float(p[m].mean()),frequency=float(y[m].mean()))
                    if m.any() else dict(n=0) for m in (bucket==i for i in range(10))])


def worker(out, base, old, role):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    data=base/"data";labels=read(data/"strict-labels/LABELS.json")
    with np.load(data/"H8.npz") as z,np.load(data/"mask.npz") as m:
        t=z["time"][~m["affected"]];x=z["windows"][~m["affected"]]
    for y in (4,8):
        ident,arrays=contract(data,y,role,7)
        rec,arch,_,ix,h,g,v,means=arrays
        source=base/"results"/role/str(y);receipt=read(source/"reference.json")
        saved=source/"reference.pt"; prior=old/f"{role}-{y}.npz"
        meta=read(prior.with_suffix(".json"));checked(saved,meta["checkpoint"]);checked(prior,meta["score_file"])
        if meta["contract"]!=ident or meta["epoch"]!=1: raise ValueError("projection contract")
        take=(t>=FIT) if y==4 else np.ones(len(t),bool)
        ts=t[take];features=x[take];groups=[]
        for row in labels["rows"]:
            if row["year"]!=2024:continue
            with np.load(data/"strict-labels"/row["file"]) as z:
                ids,a=z[role+"_id"],z[role]
                j,gg,vv=targets(ts,ids,a,MON,END)
            groups.append((j,np.full(len(j),(3,6,12,24).index(row["horizon"])),gg,vv))
        sets={"fit":(ix,h,g,v),"monitor":tuple(map(np.concatenate,zip(*groups)))}
        torch.manual_seed(ident["initial_seed"])
        enc=DoubleTCNExtractor(spaces.Dict({"features":spaces.Box(-np.inf,np.inf,(13,61),np.float32)}),rec,**arch)
        head=ClassHead(enc.features_dim,role.startswith("CLOSE"))
        net=nn.ModuleList([enc,head]).cuda().eval()
        wiring=read(source/"wiring.json")
        init=hashlib.sha256("".join(digest(p.detach().cpu().numpy()) for p in net.parameters()).encode()).hexdigest()
        if init!=wiring["initial"]:raise ValueError("E0 initialization mismatch")
        for epoch in (0,1):
            prefix=out/f"{role}-{y}-{epoch}"
            if epoch:
                st=torch.load(saved,weights_only=True,map_location="cpu")["state"];verify_binding(st,ident)
                if (st["role"],st["epoch"],st["cursor"])!=(role,epoch,receipt["epoch_batches"]):raise ValueError("wrong epoch")
                if st["adam"]["param_groups"][0]["lr"]!=receipt["lr"] or st["order_hash"]!=receipt["order_hash"]:
                    raise ValueError("optimizer or example order mismatch")
                net.load_state_dict(st["net"]); weight=file_sha(saved)
            else:
                path=prefix.with_suffix(".pt")
                torch.save(dict(net=net.state_dict(),input_contract=ident,epoch=0),path);weight=file_sha(path)
            with torch.inference_mode():
                scores=np.concatenate([torch.cat([head.net(enc({"features":b})).reshape(len(b),4,head.n)
                    for b in torch.from_numpy(arr).cuda().split(512)]).cpu().numpy() for arr in (features[ts<MON],features[ts>=MON])])
                if epoch:
                    with np.load(prior) as z:
                        index=z["time"].searchsorted(ts);np.testing.assert_array_equal(z["time"][index],ts)
                        np.testing.assert_array_equal(scores,z["scores"][index])
                stats={}
                for name,(j,hh,gg,vv) in sets.items():
                    a=torch.from_numpy(scores[j,hh]).cuda()
                    if head.n==8:
                        geom=torch.from_numpy(gg).cuda();frac=geom/(geom+geom.new_tensor([1.,1.,24.]))
                        w=torch.ones_like(frac[:,:1])
                        for c in frac.split(1,1):w=torch.cat((w*(1-c),w*c),1)
                        a=a*w
                    stats[name]=dict(**measures(a.sum(1).cpu().numpy(),vv>0),unique_ticks=len(np.unique(j)))
            bank=prefix.with_suffix(".npz")
            np.savez_compressed(bank,time=ts,scores=scores,means=means)
            import json
            prefix.with_suffix(".json").write_text(json.dumps(dict(role=role,years=y,epoch=epoch,seed=7,
                checkpoint=weight,contract=key(ident),bank=file_sha(bank),stats=stats,initial=init,
                lr=receipt["lr"] if epoch else 0.0003,steps=receipt["executed_batches"] if epoch else 0,
                visits=receipt["unique_rows_visited"] if epoch else 0,gradient_samples=wiring if epoch else None,
                gpu=torch.cuda.get_device_name()),allow_nan=False))


if __name__=="__main__":worker(*map(Path,sys.argv[1:4]),sys.argv[4])
