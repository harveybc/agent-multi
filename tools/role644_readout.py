"""Separate ranking, resolution and clock hypotheses from changes to the trading policy."""
import csv
import os
from pathlib import Path
import sys
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from tools.role644_analysis import DATA, FIT, MON, END, ROLES, checked, read, project, group, save_json
from tools.role630_trainer import targets


def main(src,native,out):
    os.umask(0o077)
    with np.load(DATA/"mask.npz") as m,np.load(DATA/"H8.npz") as z:
        keep=(~m["affected"])&(z["time"]>=FIT)
        t=z["time"][keep];slots=z["slots"][keep]
        np.testing.assert_array_equal(t,slots[:,-1])
        gap=np.any(np.diff(slots,axis=1)!=2*3600*10**9,axis=1)
    labels=read(DATA/"strict-labels/LABELS.json")
    rows=[];base={}
    for r in labels["rows"]:
        if r["year"]<2020:continue
        h=(3,6,12,24).index(r["horizon"]);yr=r["year"];p=DATA/"strict-labels"/r["file"]
        checked(p,r["sha256"])
        year=lambda y:int(np.datetime64(str(y),"ns").astype(int))
        with np.load(p) as z:
            for role in ROLES:
                ix,g,v=targets(t,z[role+"_id"],z[role],year(yr),min(year(yr+1),END))
                base.setdefault((role,h,yr==2024),[]).append((ix,g,v))
    for seed in (7,19,43):
        for role in ROLES:
            bank=np.load(native/f"{seed}-{role}-native.npy")
            for h in range(4):
                prior=None
                for mon in (False,True):
                    ix,g,v=map(np.concatenate,zip(*base[role,h,mon]))
                    y=v>0
                    if prior is None:prior=y.mean()
                    z=project(bank,ix,np.full(len(ix),h),g).astype(float)
                    loss=np.logaddexp(0.,z)-y*z
                    naive=-np.where(y,np.log(prior),np.log1p(-prior))
                    rows.append(dict(seed=seed,role=role,horizon=(3,6,12,24)[h],split="monitor" if mon else "fit",
                          rows=len(y),unique_times=len(np.unique(ix)),positive_fraction=y.mean(),
                          auc=roc_auc_score(y,z),bce=loss.mean(),prior_bce=naive.mean(),
                          gap_bce=loss[gap[ix]].mean(),contiguous_bce=loss[~gap[ix]].mean(),
                          gap_rows=int(gap[ix].sum())))
    with (out/"ranking_by_horizon.csv").open("x") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save_json(out/"clock_slices.json",{s:dict(rows=int(sel.sum()),nonuniform=int(gap[sel].sum()),
              longest_hours=int(np.max((slots[sel,-1]-slots[sel,0])//(3600*10**9)))) for s,sel in
              (("fit",t<MON),("monitor",t>=MON))})
    for seed,info in read(src/"plan.json").items():
        for e in sorted({0,*info["current"],*info["matched"]}):
            d=src/seed/str(e);entry=read(d/"journal.json")
            for role in ROLES:
                ck=d/(role+".pt");checked(ck,entry["roles"][role]["checkpoint"])
                state=torch.load(ck,weights_only=True,map_location="cpu")["state"]["net"]
                components={}
                for name,value in state.items():
                    # Buffers are retained for exact reassembly but excluded from weight-distance statistics.
                    components.setdefault(group(name),{})[name]=value
                torch.save(dict(components=components,parent=entry["roles"][role]["checkpoint"],
                           seed=int(seed),epoch=e,role=role),d/(role+"-modules.pt"))


if __name__=="__main__":main(*map(Path,sys.argv[1:]))
