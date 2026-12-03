"""Two matched readout contrasts; the only varying factor per arm is logged."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing

import numpy as np
import pandas as pd

from tools.role539_target_pair import SEEDS, fit_pair, sha
from tools.role540_vote_geometry import describe, geometry
from tools.role541_shared_encoder import OUT as REF, ROOT, data

OUT=ROOT/"542_init_order"
ARMS=("init","order")


def work(job):
    arm,seed,z,y,n,m=job
    i,o=(seed,7) if arm=="init" else (7,seed)
    _,rows,hist,p=fit_pair((seed,z,{"economic":y},n,m,z[n:]),arms=("economic",),
        out=OUT/arm,init_seed=i,order_seed=o,trace=True)
    return arm,rows[0]|dict(init_seed=i,order_seed=o),hist,p["economic"]


def contrasts(times,flags):
    dates=pd.to_datetime(times,unit="s",utc=True)
    weeks=dates.normalize()-pd.to_timedelta(dates.weekday,unit="D")
    out=[]
    for name,mask in [("monitor",np.ones(len(dates),bool)),("clock09",dates.weekday.isin([1,2,3])&(dates.hour==9))]:
        for a,b in [("init","order"),("init","541"),("order","541")]:
            diff=flags[a][mask].astype(int)-flags[b][mask].astype(int)
            groups=pd.Series(diff).groupby(weeks[mask]).agg(["sum","count"])
            draw=np.random.default_rng(542).integers(len(groups),size=(10000,len(groups)))
            ci=np.quantile(groups["sum"].to_numpy()[draw].sum(1)/groups["count"].to_numpy()[draw].sum(1),[.025,.975])
            out.append(dict(sample=name,a=a,b=b,n=len(diff),weeks=len(groups),a_only=(diff==1).sum(),
                b_only=(diff==-1).sum(),delta=diff.mean(),lo=ci[0],hi=ci[1]))
    return pd.DataFrame(out)


def main():
    f,z=data()
    n,m=5600,1404
    t=f.t.to_numpy()[n:]
    y=f[["buy","sell"]].to_numpy()
    for arm in ARMS: (OUT/arm).mkdir(exist_ok=True)
    jobs=[(arm,s,z,y,n,m) for arm in ARMS for s in SEEDS]
    rows=[]; curves={a:[] for a in ARMS};pred={a:[] for a in ARMS}
    with ProcessPoolExecutor(max_workers=5,mp_context=multiprocessing.get_context("forkserver")) as pool:
        for arm,row,h,p in pool.map(work,jobs):
            rows.append(row|dict(contrast=arm));curves[arm].extend(h);pred[arm].append(p)
    refhist=pd.read_csv(REF/"curves.csv.gz",float_precision="round_trip").query("seed==7").reset_index(drop=True)
    refvotes=pd.read_csv(REF/"votes.csv.gz",float_precision="round_trip").query("seed==7")
    old=pd.read_csv(REF/"origins.csv.gz").query("arm=='economic'")
    np.testing.assert_array_equal(t,old.t);np.testing.assert_array_equal(t,refvotes.t)
    flags={"541":old.category.eq("opposed").to_numpy()}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10,6))
    for arm,axs in zip(ARMS,axes):
        dest=OUT/arm
        g=pd.DataFrame(curves[arm],columns=refhist.columns)
        pd.testing.assert_frame_equal(g.query("seed==7").reset_index(drop=True),refhist,check_exact=True)
        assert sha(dest/"head_7_economic.npz")==sha(REF/"head_7_economic.npz")
        p=np.stack(pred[arm],axis=1)
        np.testing.assert_array_equal(p[:,0],refvotes[["buy","sell"]].to_numpy())
        traces=[json.loads((dest/f"trace_{s}_economic.json").read_text()) for s in SEEDS]
        assert len({x["initial_sha"] for x in traces})==(5 if arm=="init" else 1)
        for epoch in range(max(len(x["orders"]) for x in traces)):
            active=[x["orders"][epoch] for x in traces if epoch<len(x["orders"])]
            assert len(set(active))==(1 if arm=="init" else len(active))
        flags[arm]=geometry(p)[0].category.eq("opposed").to_numpy()
        describe(t,{"economic":p},out=dest)
        g.to_csv(dest/"curves.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
        for metric,ax in zip(("train","monitor"),axs):
            for seed,h in g.groupby("seed"):
                ax.plot(h.epoch,h[metric],label=str(seed))
            ax.set(title=f"{arm}: {metric}",xlabel="Epoch",ylabel="Normalized MAE")
    axes[0,0].legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/"curves.png");plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT/"runs.csv",index=False)
    contrasts(t,flags).to_csv(OUT/"paired.csv",index=False)


if __name__=="__main__":
    main()
