"""Read-only proper-score audit on the original labeled decision and position rows."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from tools.role622_restart import ROOT,ROLES,arrays,checked,digest,read


def logits(s,idx,h,g):
    a=s[idx,h]
    if a.shape[1]==1: return a[:,0]
    if a.shape[1]!=8: raise ValueError("wrong close head")
    b=torch.ones_like(g[:,:1])
    for c in (g/(g+g.new_tensor([1,1,24]))).split(1,dim=1): b=torch.cat((b*(1-c),b*c),1)
    return (a*b).sum(1)


def measure(scores,data,prior,device):
    ix,h,g,v=[torch.as_tensor(a,device=device) for a in data]
    z=logits(torch.as_tensor(scores,device=device),ix,h,g).double()
    y=(v>0).double()
    base=torch.as_tensor(prior,device=device)[h]
    loss=torch.nn.functional.binary_cross_entropy_with_logits
    if not torch.isfinite(z).all(): raise ValueError("nonfinite logit")
    ranks={}
    for j,hr in enumerate((3,6,12,24)):
        m=h==j
        labels=y[m].cpu().numpy()
        ranks[hr]=float(roc_auc_score(labels,z[m].cpu().numpy())) if len(np.unique(labels))==2 else None
    p=z.sigmoid()
    extreme=(p<=.1)|(p>=.9)
    _,inv,count=torch.unique(ix*4+h,return_inverse=True,return_counts=True)
    weight=count[inv].double().reciprocal()
    per=loss(z,y,reduction="none")
    return dict(rows=len(y),positive_rate=y.mean().item(),bce=loss(z,y).item(),
                tick_horizons=len(count),equal_tick_horizon_bce=((weight*per).sum()/len(count)).item(),
                fit_prior_bce=loss(torch.logit(base),y).item(),brier=(z.sigmoid()-y).square().mean().item(),
                mean_p=p.mean().item(),auc_by_horizon=ranks,extreme_count=extreme.sum().item(),
                extreme_wrong=((p.ge(.5)!=y.bool())&extreme).sum().item())


def audit(src,out):
    dev=torch.cuda.get_device_name()
    if "4090" not in dev: raise ValueError(dev)
    with np.load(src/"H4.npz") as z: ts=z["time"]
    result={}
    for role in ROLES:
        _,_,_,ix,h,g,v,_=arrays(src,role,False)
        fit=(ix,h,g,v)
        prior=np.array([np.mean(v[h==i]>0) for i in range(4)])
        if not np.all((prior>0)&(prior<1)): raise ValueError("missing label sign")
        parts=[]
        for i,rec in enumerate(read(ROOT/"docs/work_plan/620_h4_inputs/REPLAY.json")["monitor"]):
            if rec["horizon"]!=(3,6,12,24)[i]: raise ValueError("horizon order")
            p=out/"replay"/f"monitor-h{rec['horizon']}.npz"
            checked(p,rec["sha256"])
            with np.load(p) as z: t=z[role+"_id"][:,0]; a=z[role]
            j=np.searchsorted(ts,t)
            if len(t)!=rec["n"][role] or not np.array_equal(ts[j],t): raise ValueError("monitor support")
            parts.append((j,np.full(len(t),i),a[:,:3],a[:,-2]))
        monitor=tuple(np.concatenate(x) for x in zip(*parts))
        result[role]={}
        for e in (4,40,41):
            with np.load(out/f"e{e}"/role/"reference.npz") as z: scores=z["scores"]
            if digest(scores)!=read(out/f"result-{e}.json")["workers"][role]["score_hash"]: raise ValueError("projection")
            result[role][e]={k:measure(scores,data,prior,"cuda") for k,data in [("fit",fit),("monitor",monitor)]}
    (out/"CALIBRATION.json").write_text(json.dumps(dict(device=dev,roles=result),indent=2,allow_nan=False))


if __name__=="__main__": audit(*map(Path,sys.argv[1:]))
