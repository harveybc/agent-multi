"""Trace empirical activation ranges through the unchanged 541 encoder."""
import hashlib
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from tools.role541_shared_encoder import BASE, ROOT, SOURCE, configure, network, sha

OUT = ROOT/"546_stage_shift"


def collect():
    a = configure(SimpleNamespace(runtime=Path("/var/tmp/sac399-series/runtime"),
        jobs=BASE/"experiments/509-refit-v2", models=BASE/"experiments/512-usdjpy",
        data=BASE/"datasets/option3-clock-v2-508/usdjpy.npz",out=OUT,device="cpu"))
    assert sha(SOURCE/"labelled.csv.gz")=="fec10b24e1cd545f8053707d103084664f0baa7d9068267ed6eba5310cace76e"
    f = pd.read_csv(SOURCE/"labelled.csv.gz",usecols=["ix","t","year"])
    names = a.recipe["list"]["columns"]
    g = a.recipe["representation"]["resolved"]
    with np.load(a.data) as d:
        ix = f.ix.to_numpy()
        np.testing.assert_array_equal(d["ts"][ix],f.t.to_numpy()*10**9)
        assert d["input_ok"][ix].all()
        x = torch.from_numpy(np.ascontiguousarray(d["windows"][ix][:,:,[d["names"].tolist().index(c) for c in names]]))
    ck = ROOT/"532_paired_e2e/7_66/champion.pt"
    expected = pd.read_csv(ROOT/"534_matched_encoder/runs.csv").query("arm=='full' and seed==7").iloc[0]
    assert sha(ck)==expected.sha256
    net = network(a,66,7)
    net.load_state_dict(torch.load(ck,weights_only=True,map_location="cpu")["net"])
    net.eval().requires_grad_(False)
    enc = net.enc
    assert enc.context is None
    buf = defaultdict(list)
    modules = {**{"extractor."+k:mod for k,mod in zip(g["names"],enc.branches,strict=True)},
               "fusion":enc.fusion_activation,"post_fusion":enc.post_fusion,
               **{f"core.{i+1}":mod for i,mod in enumerate(enc.core)}}
    def hook(k):
        def capture(module,args,out):
            buf[k].append(out.detach().numpy().copy())
        return capture
    handles = [module.register_forward_hook(hook(k)) for k,module in modules.items()]
    try:
        with torch.inference_mode():
            for b in x.split(256):
                buf["embedding"].append((enc({"features":b})/net.scale).numpy())
    finally:
        for h in handles:
            h.remove()
    layers = {k:np.concatenate(v) for k,v in buf.items()}
    h = hashlib.sha256(layers["embedding"].tobytes()).hexdigest()
    assert h=="c835aa053ddd0247b79720f7ac6aa75fd43ca40583554be12b56afdd5ea82615"
    features = {}
    for k,ix in zip(g["names"],g["indices"],strict=True):
        key = "input."+k
        layers[key] = x[:,:,ix].numpy().transpose(0,2,1)
        features[key] = [names[i] for i in ix]
    return f,layers,features


def scores(ref,val):
    r = ref.reshape(len(ref),-1).astype(float)
    v = val.reshape(len(val),-1).astype(float)
    lo,hi = r.min(0),r.max(0)
    sd = r.std(0)
    active = hi>lo
    gap = np.maximum(np.maximum(v-hi,lo-v),0)
    out = gap>0
    rms = (np.sqrt(np.square(gap[:,active]/sd[active]).mean(1))
           if active.any() else np.zeros(len(val)))
    assert np.isfinite(rms).all() and np.isfinite(v).all() and np.isfinite(r).all()
    return out,rms,out[:,~active].any(1),int((~active).sum())


def resampled(flag,t):
    week = pd.to_datetime(t,unit="s",utc=True).dt.tz_localize(None).dt.to_period("W-SUN")
    inv = np.unique(week,return_inverse=True)[1]
    n = np.bincount(inv)
    # Pair the draws across modules, not across different calendar years.
    ix = np.random.default_rng(546+int(week.iloc[0].year)).integers(len(n),size=(10000,len(n)))
    return np.bincount(inv,weights=flag)[ix].sum(1)/n[ix].sum(1)


def main():
    f,layers,features = collect()
    m545 = pd.read_csv(ROOT/"545_embedding_support/windows.csv.gz")
    np.testing.assert_array_equal(f.loc[f.year==2022,"t"],m545.t)
    summary,columns,first,changes,detail = [],[],[],[],[]
    for cutoff,year in [(2020,2021),(2020,2022),(2021,2022)]:
        ref = f.year<=cutoff
        val = f.year==year
        t = f.loc[val,"t"].reset_index(drop=True)
        rows = pd.DataFrame(dict(t=t,reference_end=cutoff,year=year))
        flags = {}
        for k,layer in layers.items():
            out,rms,consthit,nconst = scores(layer[ref],layer[val])
            hit = out.any(1)
            flags[k] = hit
            rows[k+".hit"] = hit
            rows[k+".rms"] = rms
            frac = out.mean(1)
            summary.append(dict(reference_end=cutoff,year=year,stage=k,n_ref=int(ref.sum()),
                n=len(t),dims=out.shape[1],constant_dims=nconst,rows_constant_hit=int(consthit.sum()),
                n_hit=int(hit.sum()),rate=hit.mean(),coordinate_fraction=frac.mean(),
                mean_rms=rms.mean(),p95_rms=np.quantile(rms,.95)))
            if k in features:
                ch = out.reshape(len(t),len(features[k]),-1).any(2).sum(0)
                columns.extend(dict(reference_end=cutoff,year=year,stage=k,feature=name,
                                    n_hit=int(count),rate=count/len(t))
                               for name,count in zip(features[k],ch,strict=True))
            if cutoff==2021 and k=="embedding":
                np.testing.assert_array_equal(out.sum(1),m545.raw_outside_axes)
        earliest = np.full(len(t),"none",dtype=object)
        for key in ["input","extractor","fusion","post_fusion",*[k for k in layers if k.startswith("core.")],"embedding"]:
            hit = np.logical_or.reduce([v for k,v in flags.items() if k==key or k.startswith(key+".")])
            earliest[(earliest=="none") & hit] = key
        rows["first_hit"] = earliest
        populations = {"all":np.ones(len(t),bool),"final_raw_out":flags["embedding"]}
        if cutoff==2021:
            populations["final_545_pc_out"] = m545.outside.to_numpy()
        for pop,mask in populations.items():
            for stage,count in pd.Series(earliest[mask]).value_counts().items():
                first.append(dict(reference_end=cutoff,year=year,population=pop,
                                  first_hit=stage,count=count,n=int(mask.sum())))
        detail.append(rows)
    old,new = detail[:2]
    for k in layers:
        a,b = old[k+".hit"],new[k+".hit"]
        ci = np.quantile(resampled(b,new.t)-resampled(a,old.t),[.025,.975])
        changes.append(dict(stage=k,rate_2021=a.mean(),rate_2022=b.mean(),
                            delta=b.mean()-a.mean(),lo=ci[0],hi=ci[1]))
    for name,table in [("stages",summary),("features",columns),("first",first),("changes",changes)]:
        pd.DataFrame(table).to_csv(OUT/(name+".csv"),index=False)
    pd.concat(detail).to_csv(OUT/"windows.csv.gz",index=False,compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    main()
