"""Paired readouts, frozen encoders; separate prospective decisions from settlement."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from tools.role537_consensus_open import BASE, CACHE, CAL, ROOT, SEEDS, agree, cash, configure, network, session_day, sha

OUT = ROOT/"539_target_pair"
ARMS = ("season","economic")
H = pd.Timedelta(hours=1)


def allowed(ts):
    ok = np.zeros(len(ts),bool)
    periods = json.loads(CAL.read_text())
    prefix = Path("/var/tmp/history397-61/CLOSURES.json")
    assert sha(prefix)=="86aa56a14ef19b47857e04a790b65884efa00c6f175c9ed1b48411018fee14ba"
    early = json.loads(prefix.read_text())
    suffix = [p for p in early if p[0]>=periods[0][0]]
    assert len(suffix)==len(periods) and all(x==y or (
        x[0].startswith("2019-12-31") and y[0].startswith("2020-01-01") and x[1]==y[1])
        for x,y in zip(suffix,periods,strict=True))
    periods = early
    for (_,op),(cl,_) in zip(periods,periods[1:]):
        ok |= (ts>=pd.Timestamp(op)+12*H)&(ts+7*H<=pd.Timestamp(cl)-12*H)
    wk = ts.weekday*24+ts.hour
    return ok&(wk>=33)&(wk<=99)&(session_day(ts+pd.Timedelta(minutes=1))==session_day(ts+7*H))


def prices(f,year):
    m = pd.read_csv(ROOT/"511_paired/quote_manifest.csv")
    parts = []
    for r in m.query("asset=='USDJPY' and year==@year and status==200").itertuples():
        p = CACHE/f"USDJPY-{year}-{r.week}.csv.gz"
        assert sha(p)==r.sha256
        piece = pd.read_csv(p,usecols=["DateTime","BidOpen","AskOpen"],dtype={"BidOpen":float,"AskOpen":float})
        if len(piece): parts.append(piece)
    q = pd.concat(parts)
    q.index = pd.to_datetime(q.pop("DateTime"),format="%m/%d/%Y %H:%M:%S.%f",utc=True)
    q = q[np.isfinite(q).all(axis=1)&(q.BidOpen>0)&(q.AskOpen>=q.BidOpen)].sort_index()
    assert q.index.is_unique
    ticks = q.index.as_unit("s").asi8
    v = f.copy()
    i,j = (np.searchsorted(ticks,v.t+dt) for dt in [60,21600])
    filled = (i<len(q))&(ticks[i.clip(max=len(q)-1)]==v.t+60)
    v["fill"] = filled
    v["usable"] = False
    close = filled&(j<len(q))
    e,z = q.iloc[i[close]],q.iloc[j[close]]
    v.loc[close,"exit"] = z.index.as_unit("s").asi8
    v.loc[close,"usable"] = ((z.index<=e.index+7*H-pd.Timedelta(minutes=1))&
                             (session_day(e.index)==session_day(z.index))&(z.index.year==year))
    for k,col in [("b0",e.BidOpen),("a0",e.AskOpen),("b1",z.BidOpen),("a1",z.AskOpen)]:
        v.loc[close,k] = col.to_numpy()
    gross,buy,sell,_ = cash("USDJPY",v.b0,v.a0,v.b1,v.a1)
    return v.assign(gross_buy=gross,buy=buy-.8,sell=sell-.8)


def side(p):
    a,b = p.T
    return np.select([(a>0)&(a>b),(b>0)&(b>a)],[1,-1],default=0)


def fit_pair(args, *, arms=ARMS, out=OUT, init_seed=None, order_seed=None, trace=False,
             zero_init=False, observe=None):
    seed,z,y,n,m,zpost = args
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    z = torch.from_numpy(z)
    torch.manual_seed(seed if init_seed is None else init_seed)
    init = torch.randn(1,208)*.05
    curves,records,forecasts = [],[],{}
    for k in arms:
        labels = y[k]
        mu,sd = labels[:n].mean(0),labels[:n].std(0)
        assert (sd>0).all()
        target = torch.tensor((labels-mu)/sd,dtype=torch.float32)
        head = torch.nn.Linear(208,2)
        with torch.no_grad():
            if zero_init:
                head.weight.zero_()
            else:
                head.weight.copy_(torch.cat([init,-init]))
            head.bias.zero_()
            if observe is not None:
                observe(0,head(z[n:]).numpy().astype(float)*sd+mu)
        opt = torch.optim.AdamW(head.parameters(),lr=3e-4,weight_decay=.004)
        rng = np.random.default_rng(seed if order_seed is None else order_seed)
        if trace:
            initial_sha=hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in head.parameters())).hexdigest()
            orders=[]
        best,lr,wait,lwait,reductions = np.inf,3e-4,0,0,0
        for ep in range(1,2001):
            order = rng.permutation(n)
            if trace:
                orders.append(hashlib.sha256(order.tobytes()).hexdigest())
            for i in range(0,n,256):
                ix = order[i:i+256]
                opt.zero_grad(set_to_none=True)
                (head(z[ix])-target[ix]).abs().mean().backward()
                opt.step()
            with torch.no_grad():
                e = (head(z)-target).abs()
                tr,val = float(e[:n].mean()),float(e[n:n+m].mean())
                if observe is not None:
                    observe(ep,head(z[n:]).numpy().astype(float)*sd+mu)
            used = lr
            if val<best-1e-8:
                best,champ,wait,lwait = val,ep,0,0
                state,adam = deepcopy(head.state_dict()),deepcopy(opt.state_dict())
            else:
                wait += ep>=100
                lwait += ep>=20
                if lwait>=20 and lr/5>=4.8e-7-1e-15:
                    head.load_state_dict(state);opt.load_state_dict(deepcopy(adam))
                    lr=max(4.8e-7,lr/5);opt.param_groups[0]["lr"]=lr
                    lwait=0;reductions+=1
            curves.append((seed,k,ep,tr,val,champ,wait,used,lr))
            if wait>=80: break
        head.load_state_dict(state)
        fname = out/f"head_{seed}_{k}.npz"
        if trace:
            (out/f"trace_{seed}_{k}.json").write_text(json.dumps(dict(initial_sha=initial_sha,orders=orders))+"\n")
        np.savez(fname,w=state["weight"].numpy(),b=state["bias"].numpy(),mu=mu,sd=sd)
        with torch.no_grad():
            assert float((head(z[n:])-target[n:]).abs().mean())==best
            forecasts[k] = head(torch.from_numpy(zpost)).numpy().astype(float)*sd+mu
        records.append(dict(seed=seed,arm=k,n=n,monitor=m,epoch=ep,champion=champ,wait=wait,
            stop="patience" if wait>=80 else "cap",lr=lr,reductions=reductions,normalized_val_mae=best,
            weights=sha(fname),embedding_sha=hashlib.sha256(z.numpy().tobytes()).hexdigest()))
    return seed,records,curves,forecasts


def summary(g,k):
    traded = g[k]!=0
    net = g[k+"_net"]
    eq = np.r_[10000,10000+net.cumsum().to_numpy()]
    peak = np.maximum.accumulate(eq)
    return dict(n=len(g),orders=int(traded.sum()),buys=int((g[k]==1).sum()),sells=int((g[k]==-1).sum()),
        wins=int((net>0).sum()),buy_wins=int(((net>0)&(g[k]==1)).sum()),
        sell_wins=int(((net>0)&(g[k]==-1)).sum()),net=net.sum(),net4=net.sum()-3.2*traded.sum(),
        dd_pct=float((100*(peak-eq)/peak).max()))


def score(s):
    b = prices(s,2023)
    assert not (b["fill"]&~b.usable).any(),"unsettled accepted slot"
    g = b[b.usable].copy()
    assert (g.t.to_numpy()[1:]>g.exit.to_numpy()[:-1]).all()
    dates = pd.to_datetime(g.t,unit="s",utc=True)
    g["day"],g["half"],g["week"] = dates.dt.weekday,1+(dates.dt.month>6).astype(int),dates.dt.isocalendar().week
    g["duration"] = g.exit-g.t-60
    stats = {}
    for k in ARMS:
        g[k+"_net"] = np.select([g[k]==1,g[k]==-1],[g.buy,g.sell])
        stats[k] = {p:summary(h,k) for p,h in [("year",g),("H1",g[g.half==1]),("H2",g[g.half==2])]}
        clock = np.zeros(4096); rng=np.random.default_rng(539)
        for _,u in g.groupby(["day","half","duration"]):
            perm = rng.permuted(np.tile(u[k].to_numpy(),(4096,1)),axis=1)
            clock += np.select([perm==1,perm==-1],[u.buy.to_numpy(),u.sell.to_numpy()]).sum(1)
        stats[k]["clock"] = dict(median=float(np.median(clock)),p95=float(np.quantile(clock,.95)),
                                 ge=int((clock>=g[k+"_net"].sum()-1e-10).sum()))
    g["delta"] = g.economic_net-g.season_net
    boot = np.zeros(10000); rng=np.random.default_rng(539)
    planned = pd.date_range("2023-01-03","2023-12-26",freq="7D")
    for half,u in g.groupby("half"):
        weeks = planned[(planned.month<=6)==(half==1)].isocalendar().week
        a = u.groupby("week").delta.sum().reindex(weeks,fill_value=0).to_numpy()
        assert np.isclose(a.sum(),u.delta.sum())
        boot += a[rng.integers(len(a),size=(len(boot),len(a)))].sum(1)
    ci = np.quantile(boot,[.025,.975])
    econ = stats["economic"]
    stats.update(delta=g.delta.sum(),ci=ci.tolist(),passes=bool(ci[0]>0 and econ["H1"]["net"]>0
        and econ["H2"]["net"]>0 and econ["year"]["net"]>econ["clock"]["p95"]),
        no_entry=int((~b["fill"]).sum()),missing_requests={k:int(((~b["fill"])&(b[k]!=0)).sum()) for k in ARMS})
    g.to_csv(OUT/"book.csv",index=False)
    (OUT/"result.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(json.dumps(stats),flush=True)


def main():
    a = configure(SimpleNamespace(runtime=Path("/var/tmp/sac399-series/runtime"),jobs=BASE/"experiments/509-refit-v2",
        models=BASE/"experiments/512-usdjpy",data=BASE/"datasets/option3-clock-v2-508/usdjpy.npz",out=OUT,device="cpu"))
    assert sha(CAL)=="71078e8f9a95c4438405a9fa3dafdffdc0f44183bbf27ba828168c18065e8350"
    with np.load(a.data) as d:
        times=pd.DatetimeIndex(pd.to_datetime(d["ts"],unit="ns",utc=True))
        f=pd.DataFrame(dict(t=times.as_unit("s").asi8,year=times.year,ix=np.arange(len(times))))
        f=f[allowed(times)&d["input_ok"]]
        past=f[f.year.between(2018,2022)].copy()
        past["season_y"]=d["y"].reshape(-1)[past.ix]
        past=past[np.isfinite(past.season_y)]
        settled=pd.concat([prices(u,int(yr)) for yr,u in past.groupby("year")],ignore_index=True)
        good=settled[settled.usable].copy()
        n=int((good.year<2022).sum());m=len(good)-n
        assert set(good.year)==set(range(2018,2023)) and good.t.is_monotonic_increasing and good.t.is_unique
        good.to_csv(OUT/"labelled.csv.gz",index=False)
        schedule=pd.date_range("2023-01-01 09:00","2023-12-31 09:00",freq="D",tz="UTC")
        schedule=schedule[schedule.weekday.isin([1,2,3])]
        sched=pd.DataFrame(dict(t=schedule.as_unit("s").asi8,calendar=allowed(schedule)))
        post=sched.merge(f[["t","ix"]],on="t",how="left",validate="one_to_one")
        post["available"]=post.ix.notna()
        post.to_csv(OUT/"schedule.csv",index=False)
        post=post[post.available].copy()
        raw=d["windows"];cols=[d["names"].tolist().index(c) for c in a.recipe["list"]["columns"]]
        def windows(ix):
            return torch.from_numpy(np.ascontiguousarray(raw[ix.astype(int)][:,:,cols]))
        x,xpost=windows(good.ix),windows(post.ix)
    y=dict(season=np.column_stack([good.season_y,-good.season_y]).astype(float),economic=good[["buy","sell"]].to_numpy())
    refs=pd.read_csv(ROOT/"534_matched_encoder/runs.csv").set_index(["arm","seed"])
    jobs=[]
    for seed in SEEDS:
        p=ROOT/f"532_paired_e2e/{seed}_66/champion.pt"
        assert sha(p)==refs.loc[("full",seed),"sha256"]
        net=network(a,66,seed)
        net.load_state_dict(torch.load(p,weights_only=True,map_location="cpu")["net"])
        net.eval().requires_grad_(False)
        def embed(v):
            with torch.no_grad():
                return torch.cat([net.enc({"features":b})/net.scale for b in v.split(256)]).numpy()
        jobs.append((seed,embed(x),y,n,m,embed(xpost)))
    print(f"Common TRAIN {n}, monitor {m}, forward {len(post)}; training 5 pairs.",flush=True)
    del raw,x
    records=[]; curves=[]
    with ProcessPoolExecutor(max_workers=5,mp_context=multiprocessing.get_context("forkserver")) as pool:
        for seed,rows,history,pred in pool.map(fit_pair,jobs):
            records.extend(rows);curves.extend(history)
            for k in ARMS:
                post[f"{k}_{seed}_buy"],post[f"{k}_{seed}_sell"]=pred[k].T
                post[f"{k}_{seed}"]=side(pred[k])
            print(f"Completed pair {seed}",flush=True)
    for k in ARMS:
        post[k]=agree(post[[f"{k}_{seed}" for seed in SEEDS]].to_numpy())
    pd.DataFrame(records).to_csv(OUT/"runs.csv",index=False)
    hist=pd.DataFrame(curves,columns=["seed","arm","epoch","train","monitor","champion","wait","used_lr","next_lr"])
    hist.to_csv(OUT/"curves.csv.gz",index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(9,6))
    for (k,metric),ax in zip([(k,s) for k in ARMS for s in ("train","monitor")],axes.flat):
        for seed,g in hist[hist.arm==k].groupby("seed"):
            ax.plot(g.epoch,g[metric],label=str(seed),lw=1)
        ax.set(xlabel="Epoch",ylabel="Normalized MAE",title=f"{k}: {metric}")
    axes[0,0].legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/"curves.png");plt.close(fig)
    post.to_csv(OUT/"signals.csv",index=False)
    score(post)


if __name__=="__main__":
    main()
