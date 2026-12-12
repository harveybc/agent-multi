"""Non-governing position-only classifier, fitted once on the complete strict H4 split."""
from pathlib import Path
import json
import sys
import numpy as np
from tools.role620_h4_manifest import MON, END, read
from tools.role630_trainer import targets
from tools.role633_strict import contract
from tools.role636_worker import measures

DATA=Path("/var/tmp/role633.strict-01/data")


def samples(role,panel):
    _,(_,arch,raw,j,h,g,v,_)=contract(DATA,4,role,7)
    del raw
    ts=np.load(panel/"time.npy"); parts=[]
    for row in read(DATA/"strict-labels/LABELS.json")["rows"]:
        if row["year"]==2024:
            with np.load(DATA/"strict-labels"/row["file"]) as z:
                ix,gg,vv=targets(ts,z[role+"_id"],z[role],MON,END)
            parts.append((ix,np.full(len(ix),(3,6,12,24).index(row["horizon"])),gg,vv))
    return arch,(j,h,g,v),tuple(map(np.concatenate,zip(*parts)))


def design(h,g,cuts):
    idx=h.copy()
    for col,edges in zip(g.T,cuts,strict=True):
        idx=idx*(len(edges)+1)+np.searchsorted(edges,col,side="right")
    return idx


def score(train,monitor):
    j,h,g,v=train
    # Fixed quartiles per coordinate; smooth sparse cells toward their horizon prior.
    cuts=[np.unique(np.quantile(col,[.25,.5,.75])) for col in g.T]
    size=4*int(np.prod([len(q)+1 for q in cuts]))
    ix=design(h,g,cuts); n=np.bincount(ix,minlength=size)
    y=v>0;pos=np.bincount(ix,weights=y,minlength=size)
    prior=(np.bincount(h,weights=y,minlength=4)+.5)/(np.bincount(h,minlength=4)+1)
    results={}
    for name,(jj,hh,gg,vv) in (("fit",train),("monitor",monitor)):
        i=design(hh,gg,cuts);p=(pos[i]+8*prior[hh])/(n[i]+8)
        ps={"constant":np.full(len(i),(y.sum()+.5)/(len(y)+1)),"horizon":prior[hh],"geometry":p}
        results[name]={k:measures(np.log(value)-np.log1p(-value),vv>0) for k,value in ps.items()}
        results[name].update(ticks=int(np.unique(jj).size),unseen_rows=int((n[i]==0).sum()))
    return dict(cuts=[a.tolist() for a in cuts],counts=n.tolist(),positives=pos.tolist(),results=results)


if __name__=="__main__":
    panel,out=map(Path,sys.argv[1:])
    result={r:score(*samples(r,panel)[1:]) for r in ("CLOSE_BUY","CLOSE_SELL")}
    with out.open("x") as f:json.dump(result,f,allow_nan=False)
