"""NON_GOVERNING. Time one complete CPU epoch; no model promotion or weekly run."""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import io
import json
from multiprocessing import get_context
from pathlib import Path
import time

from gymnasium import spaces
import numpy as np
import pandas as pd
import torch
from torch import nn

from agent_plugins.double_tcn_probe import DoubleTCNExtractor
from tools.role404_fit import Expert, arbitration
from tools.role404_account import lookup
from tools.role620_h4_manifest import CACHE, END, FIT, MON, PARENT, ROOT, ROLES, align, checked, digest, eligible, read
from tools.role621_future import BUNDLE


def checkpoint(net,opt):
    buf=io.BytesIO()
    torch.save(dict(net=net.state_dict(),adam=opt.state_dict(),rng=torch.get_rng_state()),buf)
    return buf.getvalue()


def restore(snapshot,net,opt,lr):
    if snapshot is None:
        raise ValueError("no champion")
    state=torch.load(io.BytesIO(snapshot),map_location="cpu",weights_only=True)
    net.load_state_dict(state["net"],strict=True)
    opt.load_state_dict(state["adam"])
    torch.set_rng_state(state["rng"])
    for group in opt.param_groups:
        group["lr"]=lr


def same(a,b):
    if isinstance(a,torch.Tensor):
        return torch.equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(same(i,j) for i,j in zip(a,b))
    return a==b


def check_restore(net,opt,step):
    # Interruption/resume witness; plateau rollback (role621_plateau) must NOT rewind RNG.
    # The caller supplies the same known next batch; no iterator is advanced here.
    snap=checkpoint(net,opt)
    lr=opt.param_groups[0]["lr"]/5
    opt.param_groups[0]["lr"]=lr
    loss=step()
    ref=copy.deepcopy((net.state_dict(),opt.state_dict(),torch.get_rng_state()))
    step()
    restore(snap,net,opt,lr)
    if step()!=loss or not same(ref,(net.state_dict(),opt.state_dict(),torch.get_rng_state())):
        raise ValueError("restored Adam continuation diverged")
    restore(snap,net,opt,lr*5)


def train_role(i):
    begin=time.monotonic()
    role=ROLES[i]
    torch.set_num_threads(2)
    torch.manual_seed(621+i)
    arch=dict(CONFIG["architecture"])
    if arch.pop("head_width")!=8:
        raise ValueError("head width")
    enc=DoubleTCNExtractor(spaces.Dict({"features": spaces.Box(-np.inf,np.inf,(13,61),np.float32)}),RECIPE,**arch)
    head=Expert(enc.features_dim,i>=2,"cls")
    net=nn.ModuleList([enc,head]).train()
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.001)
    parts=[]
    for year in range(2020,2024):
        for j,h in enumerate((3,6,12,24)):
            key=f"labels-{year}-{h}"
            path=CACHE/key/"rows.npz"
            checked(path,MAN["labels"][key])
            with np.load(path) as z:
                old,origin,maturity=z[role+"_id"].T
                v=z[role]
            when=OLD[old]
            keep=eligible(origin,when,maturity,FIT,MON)
            idx=align(TS,when[keep],np.ones(len(TS),bool))
            parts.append((idx,np.full(len(idx),j),v[keep,:3],v[keep,-2]))
    idx,h,g,v=map(np.concatenate,zip(*parts))
    if len(v)!=MAN["fit_rows"][role]:
        raise ValueError("partial epoch")
    means=np.array([[v[(h==j)&(v<=0)].mean(),v[(h==j)&(v>0)].mean()] for j in range(4)])
    if not np.isfinite(means).all():
        raise ValueError("missing payout sign")
    idx,h,g,y=map(torch.from_numpy,(idx,h,g,(v>0).astype("float32")))
    features=torch.from_numpy(X)
    def step(batch):
        opt.zero_grad(set_to_none=True)
        pred=head(enc({"features":features[idx[batch]]}),h[batch],g[batch]).flatten()
        loss=nn.functional.binary_cross_entropy_with_logits(pred,y[batch])
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        loss.backward()
        opt.step()
        return float(loss.detach())
    order=torch.randperm(len(y),generator=torch.Generator().manual_seed(7621+i))
    t=time.monotonic()
    step(order[:512])
    check_restore(net,opt,lambda:step(order[512:1024]))
    restore_time=time.monotonic()-t
    # Fresh start for the cost measurement, no probe examples counted twice.
    torch.manual_seed(621+i)
    enc=DoubleTCNExtractor(spaces.Dict({"features": spaces.Box(-np.inf,np.inf,(13,61),np.float32)}),RECIPE,**arch)
    head=Expert(enc.features_dim,i>=2,"cls")
    net=nn.ModuleList([enc,head]).train()
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.001)
    start=time.monotonic()
    batches=order.split(512)
    for n,b in enumerate(batches,1):
        step(b)
        if n%100==0:
            print(f"{role}: {n}/{len(batches)}",flush=True)
    end=time.monotonic()
    net.eval()
    with torch.inference_mode():
        values=torch.cat([head.net(enc({"features":x})).reshape(len(x),4,head.n)
                          for x in features.split(512)]).numpy()
    if not np.isfinite(values).all():
        raise ValueError("nonfinite scores")
    return values,means,dict(role=role,rows=len(y),batches=len(batches),last_batch=len(batches[-1]),
                             fit_s=end-start,inference_s=time.monotonic()-end,restore_test_s=restore_time,
                             total_worker_s=time.monotonic()-begin)


def account(market,risk,interval,values,means,trade_summary=None,ledger=None,observed=None,equity_trace=None):
    from tools.specialist_exposure403 import environment,HOUR
    envs=[environment(market,risk,h,interval,.99) for h in (3,6,12,24)]
    e=envs[0].engine
    e.reset()
    for env in envs:
        env.engine=e
    active=None
    eq=[float(e.cfg.capital)]
    routes=[]
    def payoff(logit,r,h):
        p=1/(1+np.exp(-np.clip(logit,-50,50)))
        lo,hi=means[r][h]
        return lo+p*(hi-lo)
    for b in range(e.first,e.last):
        cmd=0
        plan=None
        if envs[0].valid[b]:
            now=int(e.v[b])+HOUR
            if observed is not None:
                observed.append(now)
            i=TS.searchsorted(now)
            if i==len(TS) or TS[i]!=now:
                raise ValueError("unaligned decision")
            if e.pos is None and e.entry_gate(b)[0]:
                vals=[[payoff(values[r][i,h,0],r,h) for h in range(4)] for r in (0,1)]
                cmd=arbitration(*np.max(vals,axis=1))
                if cmd:
                    active=int(np.argmax(vals[cmd-1]))
                    env=envs[active]
                    env.bar=b
                    plan=env.entry_plan(1 if cmd==1 else -1)
            elif e.pos is not None:
                p=e.pos
                px=e.quote_price(b,e.c[b],-p.direction,now)
                scale=abs(p.entry_price-p.sl)
                g=np.maximum(0.,[p.direction*(px-p.sl)/scale,p.direction*(p.tp-px)/scale,
                                 (e.ff[e.seg_of[b]]-now)/HOUR])
                r=2 if p.direction==1 else 3
                if payoff(lookup(values[r][i,active],g/(g+[1,1,24])),r,active)>0:
                    cmd=3
        e.step(b,cmd,entry_plan=plan)
        routes.append(cmd)
        eq.append(float(e.equity_at(b+1)))
    if e.pos is not None or abs(sum(t["net_usd"] for t in e.trades)-(e.balance-e.cfg.capital))>1e-6:
        raise ValueError("settlement")
    if ledger is not None:
        ledger.extend(e.trades)
    if equity_trace is not None:
        equity_trace(np.asarray(e.v[e.first:e.last+1],dtype=np.int64),np.asarray(eq))
    if trade_summary is not None:
        for name,side in (("buy",1),("sell",-1)):
            trades=[t for t in e.trades if t["direction"]==side]
            trade_summary[name]=dict(entries=len(trades),wins=sum(int(t["net_usd"]>0) for t in trades),
                                     net_usd=float(sum(t["net_usd"] for t in trades)))
    return dict(interval=interval,bars=len(routes),entries=len(e.trades),net_usd=e.balance-e.cfg.capital,
                dd_pct=float(np.max(1-np.array(eq)/np.maximum.accumulate(eq))*100),
                equity_sha256=digest(eq),actions_sha256=digest(routes))


def run(source):
    global X,TS,MAN,OLD,RECIPE,CONFIG
    start=time.monotonic()
    MAN=read(ROOT/"docs/work_plan/620_h4_inputs/MANIFEST.json")
    checked(BUNDLE/"MODEL_CONFIG.json","ec4220fd36ccac2b5cc127ebb4b121dfa0043d7d019b5485c4b0cdc87f166e9c")
    checked(BUNDLE/"RECIPE.json","96a5fb87d843d49f80274aff90e68de9de955101d99823e8f2b5b227f01d3021")
    RECIPE,CONFIG=read(BUNDLE/"RECIPE.json"),read(BUNDLE/"MODEL_CONFIG.json")
    checked(PARENT/"RISK.json",MAN["risk"]["sha256"])
    risk=read(PARENT/"RISK.json")
    checked(CACHE/"market.npz",read(CACHE/"CACHE.json")["sha"])
    with np.load(CACHE/"market.npz") as z:
        OLD=z["t"]
    with np.load(source/"H4.npz") as z:
        X,TS=z["windows"],z["time"]
        for name,lo,hi in [("fit",FIT,MON),("monitor",MON,END)]:
            m=(TS>=lo)&(TS<hi)
            for key,a in [("tensor",X),("times",TS),("slots",z["slots"])]:
                if digest(a[m])!=MAN["support"][name][key+"_sha256"]:
                    raise ValueError("changed tensor or clock")
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("fork")) as pool:
        values,means,workers=zip(*pool.map(train_role,range(4)))
    t=time.monotonic()
    from app.selected_input_market import market_for
    market=market_for(PARENT,read(PARENT/"SPEC.json"),RECIPE)
    accounts=[account(market,risk,iv,values,means) for iv in
              (["2020-01-01","2024-01-01"],["2024-01-01","2024-12-30"])]
    return dict(scope="NON_GOVERNING_CPU_COST_ONLY",epochs=1,workers=workers,accounts=accounts,
                accounts_and_engine_load_s=time.monotonic()-t,elapsed_s=time.monotonic()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    result=run(a.source)
    with a.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(result)
