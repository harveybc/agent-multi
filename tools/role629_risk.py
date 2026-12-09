"""NON_GOVERNING historical risk calibration. No neural weights or validation scores."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np
import pandas as pd

from app.zigzag_opportunities import HOUR, OpportunityEvaluator, Tape, engine, sha
from app.zigzag_risk_profiles import profile, verify_paths
from tools.zigzag_opportunity_deap import authenticated, receipt, search, write
from tools.verify_horizon_risk_rules import make_config

ROOT=Path(__file__).resolve().parents[1]
DATA=Path("/mnt/windows/experiment-logs/i6dmo/data-recovery-20261018/independent-hf-crosses")
ENG=Path("/var/tmp/hs-expert-guided-rl-20261019")
RECIPE=Path("/var/tmp/sac399-series/model/61/bundle/RECIPE.json")
LO,HI=(pd.Timestamp(s,tz="UTC") for s in ("2012","2016"))
COLS=["Open","High","Low","Close"]
HORIZONS=(3,6,12,24)
SEEDS=(7,19,43)


def eligible_offsets(n):
    return (np.arange(n)>=12)&(np.arange(n)<n-12)


def admissible(h,m):
    for f in (h,m):
        if f.index.tz is None or not f.index.is_unique or not f.index.is_monotonic_increasing:
            raise ValueError("source clock")
    used=[]; weeks=[]; reasons={}
    for sunday in pd.date_range("2012-01-01 17:00","2015-12-31",freq="W-SUN"):
        start=sunday.tz_localize("America/New_York").tz_convert("UTC")
        idx=pd.date_range(start,periods=120,freq="h")
        if idx[-1]+pd.Timedelta(hours=1)>=HI or start<LO:
            reason="crosses_cut"
        elif any((d.month,d.day) in ((12,24),(12,25),(12,31),(1,1)) for d in idx.tz_convert("America/New_York")):
            reason="research_holiday_exclusion"
        elif not idx.isin(h.index).all():
            reason="incomplete_h1"
        else:
            half=idx.union(idx+pd.Timedelta(minutes=30))
            x=m.reindex(half)[COLS].to_numpy().reshape(120,2,4)
            v=h.loc[idx,COLS].to_numpy()
            bar=np.column_stack((x[:,0,0],x[:,:,1].max(1),x[:,:,2].min(1),x[:,1,3]))
            if not np.isfinite(x).all() or not (x>0).all() or not (x[:,:,1]>=x.max(2)).all() or not (x[:,:,2]<=x.min(2)).all():
                reason="missing_or_invalid_m30"
            elif not np.array_equal(v,bar):
                reason="h1_m30_mismatch"
            else:
                weeks.append(start); used.append(h.loc[idx,COLS]); reason="included"
        reasons[start.isoformat()]=reason
    return pd.concat(used) if used else h.iloc[:0],weeks,reasons


def load(dest):
    pins=json.loads((ROOT/"docs/work_plan/619_pit_inputs/RESULT.json").read_text())["source_hashes"]
    frames=[]
    for key,dt in (("h1","1h"),("m30","30min")):
        path=DATA/f"EURUSD_{key.upper()}.parquet"
        if sha(path)!=pins[key]: raise ValueError(key)
        step=pd.Timedelta(dt)
        f=pd.read_parquet(path,columns=["Time",*COLS],
                          filters=[("Time",">=",LO),("Time","<",HI-step)]).set_index("Time")
        frames.append(f)
    if sha(RECIPE)!=pins["recipe"]: raise ValueError("cost recipe changed")
    raw,weeks,reasons=admissible(*frames)
    if set(raw.index.year)!={2012,2013,2014,2015} or len(raw)!=120*len(weeks):
        raise ValueError("missing years or incomplete support")
    _,cal,execution=engine(ENG)
    for mod in (cal,execution,ZIG):
        if not Path(mod.__file__).resolve().is_relative_to(ENG.resolve()):
            raise ValueError("unintended engine import")
    costs=json.loads(RECIPE.read_text())["business"]["evaluation_and_policy"]["profile"]
    p=execution.RealisticProfile(**costs)
    segments=[dict(segment_id=str(i),market_open=str(w),market_close=str(w+pd.Timedelta(hours=120))) for i,w in enumerate(weeks)]
    calendar=cal.load_calendar(dict(calendar_id="ordinary_research_weeks",version="1",segments=segments,
        entry_delay_after_open_hours=12,force_flat_before_close_hours=12,entry_cutoff_before_flat_hours=0))
    ts=raw.index.as_unit("ns").asi8
    session=calendar.assign(raw.index)
    chunks=[]; fill=np.zeros(len(ts)); financing=np.zeros((2,len(ts)))
    for i,seg in enumerate(calendar.segments):
        a,b=i*120,(i+1)*120; chunks.append((a,b))
        if not (session[a:b]==i).all(): raise ValueError("calendar assignment")
        t=ts[a:b]
        fill[a:b]=[p.spread_at(int(v),seg.market_open.value)/2+p.slippage_market+p.commission_per_lot_side/p.lot_units for v in t]
        for k,roll in enumerate(seg.rollovers(),start=1):
            for side,rate in enumerate((p.swap_long_per_lot,p.swap_short_per_lot)):
                financing[side,a:b]+=(t>=roll.value)*(-rate/p.lot_units)*(3 if k==p.triple_swap_rollover_index else 1)
    allowed=np.tile(eligible_offsets(120),len(weeks))
    meta=dict(scope="RESEARCH_COMPLETE_ORDINARY_WEEKS_NOT_VENUE_CERTIFICATE",from_close=str(raw.index[0]+pd.Timedelta(hours=1)),
        last_close=str(raw.index[-1]+pd.Timedelta(hours=1)), input_source_sha256={k:pins[k] for k in ("h1","m30","recipe")},
        hours_by_year={str(k):int(v) for k,v in raw.groupby(raw.index.year).size().items()},
        weeks=dict(Counter(reasons.values())),origins=int(allowed.sum()),input_hours=len(frames[0]),
        budget=dict(population=20,generations=300,seeds=SEEDS,horizons=HORIZONS,pivots=3),
        software={k:version(k) for k in ("numpy","pandas","deap","pyarrow")},
        code_sha256={s:sha(ROOT/s) for s in ("tools/role629_risk.py","app/zigzag_opportunities.py",
             "tools/zigzag_opportunity_deap.py","tools/verify_horizon_risk_rules.py","app/zigzag_risk_profiles.py")},
        engine_sha256={Path(m.__file__).name:sha(m.__file__) for m in (ZIG,cal,execution)},
        weeks_sha256=hashlib.sha256(json.dumps(reasons,sort_keys=True).encode()).hexdigest())
    write(dest/"WEEKS.json",reasons)
    return Tape(ts,*[raw[col].to_numpy() for col in COLS[:3]],session,allowed,
                np.repeat(np.arange(len(weeks))*120+108,120),fill,financing,chunks,meta)


def fit(h):
    ev=OpportunityEvaluator(TAPE,ZIG,h,future_pivots=3)
    ledger=DEST/f"h{h}-evaluations.jsonl"
    with ledger.open("w") as f:
        @lru_cache(maxsize=None)
        def score(genes):
            r=ev.evaluate(genes)
            f.write(json.dumps(r,allow_nan=False)+"\n")
            return r
        chains=[]
        for seed in SEEDS:
            tick=time.monotonic()
            def progress(r):
                if r["generation"]==1 or r["generation"]%10==0:
                    write(DEST/f"h{h}-progress.json",dict(h=h,seed=seed,elapsed_seed_s=time.monotonic()-tick,
                        distinct=score.cache_info().misses,**r))
            ch=search(score,seed,20,300,progress)
            receipt(DEST/f"h{h}-s{seed}.json",IDENT,ch)
            chains.append(authenticated(DEST/f"h{h}-s{seed}.json",IDENT)["best"])
    winners=[r for r in chains if r["eligible"]]
    if not winners: raise ValueError(f"no eligible winner H{h}")
    best=min(winners,key=lambda r:(-r["fitness"],r["params"]["depth"],r["params"]["backstep"],r["params"]["deviation_pips"]))
    p=best["params"]; detail=ev.evaluate((p["depth"],p["deviation_pips"],p["backstep"]),details=True)
    records=detail.pop("records")
    if detail!=best: raise ValueError("champion replay")
    audit=verify_paths(TAPE,records)
    np.savez_compressed(DEST/f"h{h}-records.npz",**records)
    result=dict(horizon=h,params=p,fitness=best["fitness"],records_sha256=sha(DEST/f"h{h}-records.npz"),
                distinct_candidates=score.cache_info().misses,audit=audit,**profile(TAPE,records))
    receipt(DEST/f"h{h}-profile.json",IDENT,result)
    return h


def main(dest):
    global TAPE,ZIG,DEST,IDENT
    DEST=dest; dest.mkdir(exist_ok=False)
    ZIG=engine(ENG)[0]
    TAPE=load(dest)
    write(dest/"DATA_CHECK.json",TAPE.metadata)
    IDENT=sha(dest/"DATA_CHECK.json")
    print(json.dumps(TAPE.metadata["weeks"]),flush=True)
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("fork")) as pool:
        hs=list(pool.map(fit,HORIZONS))
    profiles=dict(source_identity=IDENT,train=["2012-01-01","2016-01-01"],rows=[
        authenticated(dest/f"h{h}-profile.json",IDENT) for h in hs])
    write(dest/"PROFILES.json",profiles)
    risk=make_config(profiles,sha(dest/"PROFILES.json"))
    if len(risk["rows"])!=8 or not all(r["n"]>0 and all(np.isfinite(v) and v>0 for q in r["reference"].values() for v in q.values()) for r in risk["rows"]):
        raise ValueError("insufficient risk support")
    write(dest/"RISK.json",risk)
    print("profile complete "+sha(dest/"RISK.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    main(p.parse_args().output)
