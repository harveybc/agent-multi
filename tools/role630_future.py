"""CPU suffix perturbation after fitting: 61 published channels to role logits."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from gymnasium import spaces

from app.frozen_recipe_inputs import FrozenRecipeInputs,file_sha
from app.rl_subset import refit_train_scaler
from tools.role628_h8 import ROOT,STATE,MON,BUNDLE,ROLES,read,checked,align
from tools.role622_restart import ClassHead,DoubleTCNExtractor


def audit(root):
    torch.set_num_threads(2)
    ref=read(ROOT/"docs/work_plan/619_pit_inputs/RESULT.json")
    source=STATE/"619-point-in-time-replica/SELECTED61.parquet"
    checked(source,ref["panel_sha256"])
    f=pd.read_parquet(source)
    def frame(s): return s.rename_axis("timestamp").reset_index()
    rec=refit_train_scaler(read(BUNDLE/"RECIPE.json"),frame(f.loc["2020":"2024"]))
    if rec["identity"]!=read(ROOT/"docs/work_plan/628_h8_admission/AUDIT.json")["recipe"]:
        raise ValueError("wrong fixed scaler")
    cut=pd.Timestamp("2024-07-01",tz="UTC")
    future=f.index+pd.Timedelta(hours=1)>=cut
    alt=f.copy()
    # Rotate all published features together without moving any timestamp.
    alt.loc[future,:]=np.roll(f.loc[future].to_numpy(),37,axis=0)
    original,other=[FrozenRecipeInputs.from_frame(rec,frame(q)) for q in (f,alt)]
    with np.load(root/"data/H8.npz") as bank:
        mask=bank["time"]>=MON
        t=bank["time"][mask]
        x=bank["windows"][mask]
    idx=align(original.row_ts_ns,t,original.valid)
    np.testing.assert_array_equal(x,original.windows[idx])
    np.testing.assert_array_equal(original.row_ts_ns,other.row_ts_ns)
    before=t<cut.value
    prefix=other.windows[idx[before]]
    np.testing.assert_array_equal(prefix,x[before])
    # Keep changed windows finite; perturbation may move real missing values.
    pos=np.flatnonzero(~before & other.valid[idx])[:128]
    pre=np.flatnonzero(before)[-128:]
    if len(pos)!=128 or len(pre)!=128: raise ValueError("insufficient witnesses")
    ix=np.r_[pre,pos]
    a,b=(torch.from_numpy(v.copy()) for v in (x[ix],other.windows[idx[ix]]))
    if torch.equal(a[128:],b[128:]): raise ValueError("inert perturbation")
    arch=read(BUNDLE/"MODEL_CONFIG.json")["architecture"].copy()
    arch.pop("head_width")
    space=spaces.Dict({"features":spaces.Box(-np.inf,np.inf,(13,61),np.float32)})
    results=[]
    for r in ROLES:
        for y in (4,8):
            ck=root/"results"/r/str(y)/"reference.pt"
            enc=DoubleTCNExtractor(space,rec,**arch)
            head=ClassHead(enc.features_dim,r.startswith("CLOSE"))
            net=nn.ModuleList([enc,head]).eval()
            st=torch.load(ck,weights_only=True,map_location="cpu")["state"]
            if st["role"]!=r or st["epoch"]!=1: raise ValueError("wrong checkpoint")
            net.load_state_dict(st["net"],strict=True)
            with torch.inference_mode():
                def scores(w):
                    e=enc({"features":w})
                    g=torch.tensor([.5,1.5,12.]).expand(len(w),-1)
                    return torch.stack([head(e,torch.full((len(w),),h),g) for h in range(4)])
                d=(scores(a)-scores(b)).abs()
            if not d.isfinite().all() or torch.count_nonzero(d[:,:128]) or d[:,128:].max()==0:
                raise ValueError("future control failed")
            results.append(dict(role=r,years=y,checkpoint=file_sha(ck),
                                max_prior=float(d[:,:128].max()),max_after=float(d[:,128:].max())))
    return dict(scope="FIXED_WEIGHTS_PUBLISHED_PANEL_TO_LOGITS_NOT_SOURCE_RECEIPTS",cut=str(cut),
                windows_compared_before=int(before.sum()),score_ticks_before=len(pre),
                score_ticks_after=len(pos),position_geometry=[.5,1.5,12.],results=results)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path)
    a=p.parse_args()
    (a.root/"FUTURE.json").write_text(json.dumps(audit(a.root),indent=2,allow_nan=False)+"\n")
