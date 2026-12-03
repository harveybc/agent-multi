"""Isolate economic readout variation conditional on the first encoder of 539."""
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from tools.role539_target_pair import BASE, OUT as SOURCE, ROOT, SEEDS, configure, fit_pair, network, sha
from tools.role540_vote_geometry import OUT as PREVIOUS, describe, geometry

OUT = ROOT/"541_shared_encoder"


def data():
    a=configure(SimpleNamespace(runtime=Path("/var/tmp/sac399-series/runtime"),jobs=BASE/"experiments/509-refit-v2",
        models=BASE/"experiments/512-usdjpy",data=BASE/"datasets/option3-clock-v2-508/usdjpy.npz",out=OUT,device="cpu"))
    assert sha(SOURCE/"labelled.csv.gz")=="fec10b24e1cd545f8053707d103084664f0baa7d9068267ed6eba5310cace76e"
    assert sha(SOURCE/"runs.csv")=="ffa4b8a4e0dffd0cbc5366cf33d9125b139b77c4c2eb63f4afb2af16ffb9f193"
    f=pd.read_csv(SOURCE/"labelled.csv.gz",float_precision="round_trip")
    assert f.groupby("year").size().to_dict()=={2018:1425,2019:1376,2020:1379,2021:1420,2022:1404}
    assert f.t.is_monotonic_increasing and f.t.is_unique and f[f.year<2022].exit.max()<f[f.year==2022].t.min()
    with np.load(a.data) as d:
        ix=f.ix.to_numpy()
        np.testing.assert_array_equal(d["ts"][ix],f.t.to_numpy()*10**9)
        assert d["input_ok"][ix].all()
        cols=[d["names"].tolist().index(c) for c in a.recipe["list"]["columns"]]
        x=torch.from_numpy(np.ascontiguousarray(d["windows"][ix][:,:,cols]))
    ck=ROOT/"532_paired_e2e/7_66/champion.pt"
    assert sha(ck)==pd.read_csv(ROOT/"534_matched_encoder/runs.csv").set_index(["arm","seed"]).loc[("full",7),"sha256"]
    net=network(a,66,7)
    net.load_state_dict(torch.load(ck,weights_only=True,map_location="cpu")["net"])
    net.eval().requires_grad_(False)
    with torch.no_grad():
        z=torch.cat([net.enc({"features":batch})/net.scale for batch in x.split(256)]).numpy()
    ref=pd.read_csv(SOURCE/"runs.csv").set_index(["seed","arm"]).loc[(7,"economic")]
    assert hashlib.sha256(z.tobytes()).hexdigest()==ref.embedding_sha
    return f,z


def contrast(t,p):
    new,v,_=geometry(p)
    old=pd.read_csv(PREVIOUS/"origins.csv.gz").query("arm=='economic'").reset_index(drop=True)
    np.testing.assert_array_equal(old.t,t)
    baseline=pd.read_csv(PREVIOUS/"votes.csv.gz").query("arm=='economic' and seed==7")
    np.testing.assert_array_equal(baseline.t,t)
    np.testing.assert_array_equal(baseline.action,v[:,0])
    delta=(new.category.eq("opposed").astype(int)-old.category.eq("opposed").astype(int)).to_numpy()
    dt=pd.to_datetime(t,unit="s",utc=True)
    week=dt.normalize()-pd.to_timedelta(dt.weekday,unit="D")
    rows=[]
    for sample,mask in [("monitor",np.ones(len(t),bool)),("clock09",dt.weekday.isin([1,2,3])&(dt.hour==9))]:
        g=pd.Series(delta[mask]).groupby(week[mask]).agg(["sum","count"])
        ids=np.random.default_rng(541).integers(len(g),size=(10000,len(g)))
        lo,hi=np.quantile(g["sum"].to_numpy()[ids].sum(1)/g["count"].to_numpy()[ids].sum(1),[.025,.975])
        rows.append(dict(sample=sample,n=int(mask.sum()),weeks=len(g),resolved=int((delta[mask]==-1).sum()),
            new_conflicts=int((delta[mask]==1).sum()),delta=delta[mask].mean(),lo=lo,hi=hi,
            all_buy=int((v[mask]==1).all(1).sum()),all_sell=int((v[mask]==-1).all(1).sum())))
    pd.DataFrame(rows).to_csv(OUT/"paired.csv",index=False)


def main():
    f,z=data()
    n,m=5600,1404
    y={"economic":f[["buy","sell"]].to_numpy()}
    jobs=[(s,z,y,n,m,z[n:]) for s in SEEDS]
    runs=[];curves=[];pred=[]
    with ProcessPoolExecutor(max_workers=5,mp_context=multiprocessing.get_context("forkserver")) as pool:
        for seed,rows,hist,forecast in pool.map(partial(fit_pair,arms=("economic",),out=OUT),jobs):
            runs.extend(rows);curves.extend(hist);pred.append(forecast["economic"])
    curves=pd.DataFrame(curves,columns=["seed","arm","epoch","train","monitor","champion","wait","used_lr","next_lr"])
    anchor=pd.read_csv(SOURCE/"curves.csv.gz",float_precision="round_trip").query("arm=='economic' and seed==7")
    pd.testing.assert_frame_equal(curves.query("seed==7").reset_index(drop=True),anchor.reset_index(drop=True),check_exact=True)
    assert sha(OUT/"head_7_economic.npz")==sha(SOURCE/"head_7_economic.npz")
    pd.DataFrame(runs).to_csv(OUT/"runs.csv",index=False)
    curves.to_csv(OUT/"curves.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    (OUT/"anchor.json").write_text(json.dumps(dict(encoder_seed=7,embedding_sha=runs[0]["embedding_sha"],
        head_7_sha=sha(OUT/"head_7_economic.npz"),epochs_checked=len(anchor)),indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,3))
    for ax,k in zip(axes,["train","monitor"]):
        for s,g in curves.groupby("seed"):
            ax.plot(g.epoch,g[k],label=str(s))
        ax.set(title=k,xlabel="Epoch",ylabel="Normalized MAE")
    axes[0].legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/"curves.png");plt.close(fig)
    t=f.t.to_numpy()[n:];p=np.stack(pred,axis=1)
    contrast(t,p)
    describe(t,{"economic":p},out=OUT)


if __name__=="__main__":
    main()
