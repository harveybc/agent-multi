"""Compare initialization on paired batch schedules and measure epoch-zero drift."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing

import numpy as np
import pandas as pd

from tools.role539_target_pair import SEEDS, fit_pair, sha, side
from tools.role540_vote_geometry import describe
from tools.role541_shared_encoder import ROOT, OUT as REF, data

OUT=ROOT/"543_neutral_start"
ARMS=("random","neutral")


def work(job):
    arm,s,z,y,n,m=job
    sd=y[:n].std(0)
    path=[]
    start=None
    def measure(ep,p):
        nonlocal start
        if ep==0:
            start=p.copy()
        v=side(p)
        path.append(dict(seed=s,epoch=ep,buy=(v==1).sum(),sell=(v==-1).sum(),nop=(v==0).sum(),
            changed=(v!=side(start)).sum(),buy_move=np.abs(p[:,0]-start[:,0]).mean(),
            sell_move=np.abs(p[:,1]-start[:,1]).mean(),mae=(abs(p-y[n:])/sd).mean()))
    _,rows,hist,p=fit_pair((s,z,{"economic":y},n,m,z[n:]),arms=("economic",),out=OUT/arm,
                           zero_init=arm=="neutral",observe=measure,trace=True)
    return arm,s,rows[0],hist,path,start,p["economic"]


def intervals(t,loss):
    d=pd.to_datetime(t,unit="s",utc=True)
    weeks=d.normalize()-pd.to_timedelta(d.weekday,unit="D")
    rows=[]
    for a,b in [("neutral","random"),("neutral","constant_mean"),("neutral","constant_median"),
                ("random","constant_mean"),("random","constant_median")]:
        diff=loss[a]-loss[b]
        g=pd.Series(diff).groupby(weeks).agg(["sum","count"])
        ix=np.random.default_rng(543).integers(len(g),size=(10000,len(g)))
        ci=np.quantile(g["sum"].to_numpy()[ix].sum(1)/g["count"].to_numpy()[ix].sum(1),[.025,.975])
        rows.append(dict(a=a,b=b,n=len(d),weeks=len(g),mae_a=loss[a].mean(),mae_b=loss[b].mean(),
                         delta=diff.mean(),lo=ci[0],hi=ci[1]))
    return pd.DataFrame(rows)


def main():
    f,z=data()
    n,m=5600,1404
    y=f[["buy","sell"]].to_numpy();sd=y[:n].std(0);t=f.t.to_numpy()[n:]
    constant={"constant_mean":y[:n].mean(0),"constant_median":np.median(y[:n],axis=0)}
    loss={k:(abs(p-y[n:])/sd).mean(1) for k,p in constant.items()}
    for a in ARMS: (OUT/a).mkdir(exist_ok=True)
    jobs=[(a,s,z,y,n,m) for a in ARMS for s in SEEDS]
    curves=[]; trajectories=[]; runs=[]
    preds={a:[] for a in ARMS}; starts={a:[] for a in ARMS}
    with ProcessPoolExecutor(max_workers=5,mp_context=multiprocessing.get_context("forkserver")) as pool:
        for a,s,r,h,path,initial,p in pool.map(work,jobs):
            curves.extend([(a,*row) for row in h]);runs.append(r|dict(start=a))
            trajectories.extend([row|dict(start=a) for row in path]);preds[a].append(p);starts[a].append(initial)
    curvecols=["seed","arm","epoch","train","monitor","champion","wait","used_lr","next_lr"]
    curves=pd.DataFrame(curves,columns=["start",*curvecols])
    ref=pd.read_csv(REF/"curves.csv.gz",float_precision="round_trip")
    pd.testing.assert_frame_equal(curves[curves.start=="random"][curvecols].reset_index(drop=True),ref,check_exact=True)
    for s in SEEDS:
        assert sha(OUT/"random"/f"head_{s}_economic.npz")==sha(REF/f"head_{s}_economic.npz")
        logs=[json.loads((OUT/a/f"trace_{s}_economic.json").read_text()) for a in ARMS]
        steps=min(len(x["orders"]) for x in logs)
        assert logs[0]["orders"][:steps]==logs[1]["orders"][:steps]
    trajectories=pd.DataFrame(trajectories)
    reports=[]
    for a in ARMS:
        p=np.stack(preds[a],axis=1);init=np.stack(starts[a],axis=1)
        if a=="neutral":
            np.testing.assert_array_equal(init,np.broadcast_to(constant["constant_mean"],init.shape))
        for stage,scores in [("epoch0",init),("champion",p)]:
            dest=OUT/a/stage;dest.mkdir(exist_ok=True)
            describe(t,{"economic":scores},out=dest)
        loss[a]=(abs(p-y[n:,None,:])/sd).mean(axis=(1,2))
        for j,seed in enumerate(SEEDS):
            actions=side(p[:,j]);initial=side(init[:,j])
            r=next(r for r in runs if r["start"]==a and r["seed"]==seed)
            recorded=trajectories[
                (trajectories.start==a)&(trajectories.seed==seed)&(trajectories.epoch==r["champion"])].iloc[0]
            assert recorded.changed==(actions!=initial).sum()
            np.testing.assert_allclose(recorded.mae,r["normalized_val_mae"],atol=3e-7,rtol=0)
            reports.append(dict(start=a,seed=seed,champion=r["champion"],epoch=r["epoch"],
                changed=int((actions!=initial).sum()),buy=int((actions==1).sum()),sell=int((actions==-1).sum()),
                nop=int((actions==0).sum()),mae0=(abs(init[:,j]-y[n:])/sd).mean(),mae=recorded.mae,
                buy_move=recorded.buy_move,sell_move=recorded.sell_move))
    pd.DataFrame(reports).to_csv(OUT/"champions.csv",index=False)
    pd.DataFrame(runs).to_csv(OUT/"runs.csv",index=False)
    for name,df in [("trajectory",trajectories),("curves",curves)]:
        df.to_csv(OUT/f"{name}.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    intervals(t,loss).to_csv(OUT/"paired.csv",index=False)
    pd.DataFrame(dict(t=t,**loss)).to_csv(OUT/"loss.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    pd.DataFrame(constant,index=["buy_bp","sell_bp"]).to_csv(OUT/"constants.csv")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,3,figsize=(13,6))
    for a,ar in zip(ARMS,axs):
        for s in SEEDS:
            h=curves[(curves.start==a)&(curves.seed==s)]
            g=trajectories[(trajectories.start==a)&(trajectories.seed==s)]
            ar[0].plot(h.epoch,h.train,label=str(s));ar[1].plot(g.epoch,g.mae);ar[2].plot(g.epoch,g.changed/m)
        for ax,title in zip(ar,["TRAIN normalized MAE","Monitor normalized MAE","Fraction changed vs epoch 0"]):
            ax.set(title=f"{a}: {title}",xlabel="Epoch")
    axs[0,0].legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/"curves.png");plt.close(fig)


if __name__=="__main__":
    main()
