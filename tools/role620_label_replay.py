"""NON_GOVERNING replay on native bid quotes. Store UTC decisions, not cache indices."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import argparse
import json
import tempfile

import numpy as np
import pandas as pd

from app.selected_input_market import market_for
from tools.specialist_exposure403 import HOUR, clone, environment
from tools.role620_h4_manifest import CACHE, PARENT, ROLES, checked, digest, eligible, file_sha, read


def simulate(job):
    horizon, start, stop = job
    env = environment(MARKET, RISK, horizon, [start,stop], .99)
    e = env.engine
    e.reset()
    base=e.cfg.capital
    anchors={}
    for b in range(e.first+3,e.last):
        seg=e.seg_of[b]
        if seg not in anchors and env.valid[b] and e.v[b]+HOUR>=e.op[seg]+36*HOUR and e.entry_gate(b)[0]:
            anchors[seg]=b

    @lru_cache(maxsize=8192)
    def extra(anchor,cash):
        other=clone(e)
        other.next_decision=anchor
        other.balance=cash
        other.trades.clear()
        other.decisions.clear()
        other.entries_day.clear()
        direction=int(np.sign(e.c[anchor]-e.c[anchor-3]))
        if not direction:
            return 0.
        env.bar=anchor
        other.step(anchor,1 if direction==1 else 2,entry_plan=env.entry_plan(direction))
        j=anchor+1
        while other.pos is not None:
            other.step(j,0)
            j+=1
        return other.balance-cash

    def terminal(cash,when,anchor):
        return cash+(extra(anchor,cash) if anchor>=when else 0.)

    groups={r:([],[]) for r in ROLES}
    def append(r,b,origin,limit,g,adv,raw):
        groups[r][0].append((int(e.v[b])+HOUR,origin,limit))
        groups[r][1].append((*g,adv/base*1e4,raw/base*1e4))

    for b in range(e.first,e.last):
        if env.valid[b] and e.entry_gate(b)[0]:
            anchor=anchors.get(e.seg_of[b],-1)
            flat=terminal(base,b+1,anchor)
            for i,d in enumerate((1,-1)):
                env.bar=b
                trade=clone(e)
                if not trade.step(b,i+1,entry_plan=env.entry_plan(d))["entry"]:
                    continue
                exits=[]
                j=b+1
                while trade.pos is not None:
                    if env.valid[j]:
                        pos=trade.pos
                        px=e.quote_price(j,e.c[j],-d,int(e.v[j])+HOUR)
                        scale=abs(pos.entry_price-pos.sl)
                        g=(max(0.,d*(px-pos.sl)/scale),max(0.,d*(pos.tp-px)/scale),
                           max(0.,(e.ff[e.seg_of[j]]-int(e.v[j])-HOUR)/HOUR))
                        close=clone(trade)
                        if close.step(j,3)["close"]=="AGENT_CLOSE":
                            exits.append((j,g,close.balance))
                    trade.step(j,0)
                    j+=1
                if j==e.last or (anchor>=b and e.seg_of[anchor]==e.seg_of[e.last]):
                    continue
                end=terminal(trade.balance,j,anchor)
                origin,limit=int(e.v[b])+HOUR,int(e.ff[e.seg_of[b]])
                append(ROLES[i],b,origin,limit,(0,0,0),end-flat,trade.balance-base)
                for tick,g,cash in exits:
                    append(ROLES[i+2],tick,origin,limit,g,terminal(cash,tick+1,anchor)-end,cash-trade.balance)
        e.step(b,0)
        e.decisions.clear()

    lower,upper=[pd.Timestamp(t,tz="UTC").value for t in (start,stop)]
    out={}
    for r,(ids,vals) in groups.items():
        ids=np.asarray(ids,dtype="int64")
        vals=np.asarray(vals,dtype="float32")
        take=eligible(ids[:,1],ids[:,0],ids[:,2],lower,upper)
        if not np.isfinite(vals).all() or len(np.unique(ids[:,:2],axis=0))!=len(ids):
            raise ValueError("invalid replay label")
        out[r+"_id"],out[r]=ids[take],vals[take]
    return out


def monitor(h):
    out=simulate((h,"2024-01-01","2024-12-30"))
    path=DEST/f"monitor-h{h}.npz"
    np.savez_compressed(path,**out)
    return dict(horizon=h,sha256=file_sha(path),n={r:len(out[r]) for r in ROLES})


def main(root,dest):
    global MARKET,RISK,DEST
    DEST=dest
    receipt=read(root/"MANIFEST.json")
    checked(PARENT/"RISK.json",receipt["risk"]["sha256"])
    RISK=read(PARENT/"RISK.json")
    checked(PARENT/"SPEC.json","6f2eac163a338d5f3e24ad96f1571688e196e30900e5d007075054cb1b1008c1")
    MARKET=market_for(PARENT,read(PARENT/"SPEC.json"),read(Path("/var/tmp/sac399-series/model/61/bundle/RECIPE.json")))
    if MARKET.config.max_entries_per_day is not None:
        raise ValueError("unexpected daily cap")
    # Replay uses only the real clock, valid mask, native quotes and risk rules.
    # Check the same decision support as the exported repaired tensors.
    for name,a,b in [("fit","2020-01-01","2024-01-01"),("monitor","2024-01-01","2024-12-30")]:
        ts=MARKET.inputs.row_ts_ns
        take=MARKET.inputs.valid & (ts>=pd.Timestamp(a,tz="UTC").value)&(ts<pd.Timestamp(b,tz="UTC").value)
        if digest(ts[take])!=receipt["support"][name]["times_sha256"]:
            raise ValueError("different decision support")
    replay=simulate((3,"2023-01-01","2024-01-01"))
    path=CACHE/"labels-2023-3/rows.npz"
    checked(path,receipt["labels"]["labels-2023-3"])
    with np.load(CACHE/"market.npz") as z:
        ts=z["t"]
    with np.load(path) as z:
        for r in ROLES:
            ids=z[r+"_id"].copy()
            ids[:,0]=ts[ids[:,0]]
            take=eligible(ids[:,1],ids[:,0],ids[:,2],pd.Timestamp("2023",tz="UTC").value,pd.Timestamp("2024",tz="UTC").value)
            np.testing.assert_array_equal(ids[take],replay[r+"_id"])
            np.testing.assert_array_equal(z[r][take],replay[r])
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("fork")) as pool:
        results=list(pool.map(monitor,(3,6,12,24)))
    report=dict(scope="MONITOR_LABELS_ONLY_NO_TRAINING_OR_SELECTION",risk=receipt["risk"],
                parity_2023_h3={r:len(replay[r]) for r in ROLES},monitor=results)
    (dest/"REPLAY.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    a=ap.parse_args()
    target=a.root/"replay"
    if target.exists():
        ap.error("replay output exists")
    with tempfile.TemporaryDirectory(dir=a.root) as tmp:
        stage=Path(tmp)/"result"
        stage.mkdir()
        main(a.root,stage)
        stage.rename(target)
