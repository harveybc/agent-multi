"""Representation-only assay: learn causal three-tap linear filters, not a trading policy."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from tools.role641_components import save_json
from tools.role620_h4_manifest import checked, read


def encode(codes,bits,mode):
    levels=2**bits
    if mode=="ordinal": return codes[:,None]/(levels-1)
    if mode=="thermometer": return (codes[:,None]>np.arange(levels-1)).astype(float)
    if mode not in ("binary","gray"): raise ValueError(mode)
    words=codes^(codes>>1) if mode=="gray" else codes
    return ((words[:,None]>>np.arange(bits))&1).astype(float)


def measure(x,clock,strict,mon):
    # Proxies for what a first causal convolution can recover locally.
    # Never join windows across missing bars or the calibration/monitor boundary.
    valid=np.isfinite(x)
    mask=valid&strict&(clock<mon)
    if mask.sum()<3: return {"reason":"no calibration support"}
    center=np.median(x[mask])
    scale=np.std(x[mask])
    if scale==0: return {"reason":"constant in calibration"}
    z=np.where(valid,(x-center)/scale,0.)
    idx=np.flatnonzero(sliding_window_view(valid,3).all(1)&(clock[2:]-clock[:-2]==2)&strict[2:])+2
    tr=clock[idx]<mon
    va=clock[idx-2]>=mon
    if not tr.any() or not va.any(): return {"reason":"no common windows"}
    target=np.column_stack((z[idx],z[idx]-z[idx-1],z[idx]-2*z[idx-1]+z[idx-2]))
    def evaluate(v):
        a=np.column_stack((np.ones(len(idx)),v[idx-2],v[idx-1],v[idx]))
        weights,_,rank,_=np.linalg.lstsq(a[tr],target[tr],rcond=1e-10)
        return dict(rank=int(rank),columns=a.shape[1],**{s:np.abs(a[m]@weights-target[m]).mean(0).tolist()
                    for s,m in (("fit",tr),("monitor",va))})
    report={"windows":[int(tr.sum()),int(va.sum())],"continuous":evaluate(z[:,None])}
    for bits in (2,4):
        cut=np.quantile(z[mask],np.arange(1,2**bits)/(2**bits))
        codes=np.searchsorted(cut,z,side="right")
        report[str(bits)]={"cuts_scaled":cut.tolist(),"distinct_fit_codes":len(np.unique(codes[mask])),
                           "fit_center":float(center),"fit_scale":float(scale),
                           "arms":{m:evaluate(encode(codes,bits,m)) for m in ("ordinal","binary","gray","thermometer")}}
    return report


def worker(args):
    root,index,pins=args
    stem=f"f{index:02}"
    p=root/(stem+".npz"); meta=root/(stem+".json")
    checked(p,pins[p.name]); checked(meta,pins[meta.name]); r=read(meta)
    if r["packet_sha256"]!=pins[p.name]: raise ValueError("packet mismatch")
    mon=int(np.datetime64("2024-01-01T00","h").astype(int))
    with np.load(p) as z:
        t=z["hour_utc"]
        if not np.all(np.diff(t)>0): raise ValueError("time order")
        fields=["observed","trend","season","residual","sigma"] if r["mode"]=="candidate" else ["observed"]
        results={k:measure(z[k],t,z["strict"],mon) for k in fields} if r["mode"]!="protected_raw" else {}
    return r["feature"],dict(mode=r["mode"],fields=results)


def main(root,out):
    pins=read(root/"SHA256.json")
    with ProcessPoolExecutor(max_workers=4) as pool:
        results=dict(pool.map(worker,[(root,i,pins) for i in range(61)]))
    if len(results)!=61: raise ValueError("feature coverage")
    save_json(out,dict(scope="first linear causal convolution only; no policy score or selection",
                       target_order=["level","first_difference","second_difference"],features=results))


if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
