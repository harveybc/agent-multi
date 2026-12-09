"""Paired 4/8-real-year input and counterfactual-label audit, not B0 training."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
import tempfile
import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.frozen_recipe_inputs import FrozenRecipeInputs, file_sha
from app.rl_subset import refit_train_scaler
from tools import role620_label_replay as replay
from tools.role620_h4_manifest import CACHE, END, FIT, MON, PARENT, ROLES, ROOT, align, checked, digest, eligible, read
from tools.role621_clock_source import available

STATE = Path.home()/".local/state/agent-multi"
HISTORY = Path("/var/tmp/history397-61-r2")
BUNDLE = Path("/var/tmp/sac399-series/model/61/bundle")
START = pd.Timestamp("2016", tz="UTC").value
HOUR = 3600 * 10**9


def slot_mask(grid, good, slots):
    if len(grid) != len(good) or np.any(np.diff(grid) <= 0):
        raise ValueError("invalid source clock")
    loc = np.searchsorted(grid, slots)
    safe = loc.clip(0, len(grid)-1)
    return ((loc < len(grid)) & (grid[safe] == slots) & good[safe]).all(axis=1)


def common(x, h4, manifest):
    t = h4["time"]
    if np.any(np.diff(t) <= 0) or not ((t >= FIT) & (t < END)).all():
        raise ValueError("unexpected H4 support")
    loc = align(x.row_ts_ns, t, x.valid)
    for name, array, attr, pin in (("time", x.row_ts_ns, "times_sha256", t),
                                   ("slots", x.slot_ts_ns, "slots_sha256", h4["slots"]),
                                   ("windows", x.windows, "tensor_sha256", h4["windows"])):
        if array.dtype != pin.dtype or not np.array_equal(array[loc], pin):
            raise ValueError(f"H4 {name} differs")
        for split, mask in (("fit", t < MON), ("monitor", t >= MON)):
            if digest(pin[mask]) != manifest["support"][split][attr]:
                raise ValueError(f"unsealed H4 {name}")
    return loc


def inputs(dest, ref, m):
    def load_frame(path, sha):
        checked(path, sha)
        return pd.read_parquet(path)
    f = load_frame(STATE/"619-point-in-time-replica/SELECTED61.parquet", ref["panel_sha256"])
    pins = ref["source_hashes"]
    early = f.loc["2016":"2019"]
    warm = load_frame(HISTORY/"WARMUP_OHLC.parquet", pins["WARMUP_OHLC.parquet"])
    bars = load_frame(HISTORY/"OHLC.parquet", pins["OHLC.parquet"])
    if not early.index.equals(bars.index) or len(warm) != 512 or f.shape[1] != 61:
        raise ValueError("history identity")
    checked(BUNDLE/"RECIPE.json", pins["recipe"])
    rec = refit_train_scaler(read(BUNDLE/"RECIPE.json"), f.loc["2020":"2024"].rename_axis("timestamp").reset_index())
    if rec["identity"] != m["recipe"] or rec["scaler"] != m["scaler"]:
        raise ValueError("scaler changed")
    x = FrozenRecipeInputs.from_frame(rec, f.rename_axis("timestamp").reset_index())
    with np.load(STATE/"620-h4-replica/H4.npz") as h4:
        tail = common(x, h4, m)
    specpath = Path.home()/".local/share/agent-multi/g3-producers354-20261114-r6/SPEC.json"
    checked(specpath, pins["spec"])
    spec = read(specpath)
    idx = warm.index.append(early.index)
    quotes = {}
    for key in ("audusd", "gbpusd", "usdchf", "usdjpy"):
        path = spec["external"]["paths"]["fx"][key]
        checked(Path(path), spec["pins"][path])
        s = pd.read_parquet(path, columns=["timestamp","close"]).set_index("timestamp").close
        if s.index.has_duplicates or not s.index.is_monotonic_increasing:
            raise ValueError(key)
        quotes[key] = s.reindex(idx)
    q = pd.DataFrame(quotes)
    grid = idx.as_unit("ns").asi8 + HOUR
    candidates = np.flatnonzero(x.valid & (x.row_ts_ns >= START) & (x.row_ts_ns < FIT))
    def mask(prices):
        return slot_mask(grid, available(prices).to_numpy(), x.slot_ts_ns[candidates])
    good = mask(q)
    cut = pd.Timestamp("2018-07-01", tz="UTC").value
    alt = q.copy()
    alt.iloc[np.flatnonzero(grid >= cut)[::197], 0] = np.nan
    pert = mask(alt)
    flips = int((good != pert).sum())
    if not flips or np.any((good != pert) & (x.row_ts_ns[candidates] < cut)):
        raise ValueError("future perturbation failed")
    head = candidates[good]
    use = np.r_[head, tail]
    t = x.row_ts_ns[use]
    np.savez(dest/"H8.npz", time=t, slots=x.slot_ts_ns[use], windows=x.windows[use])
    years = pd.to_datetime(x.row_ts_ns[candidates], utc=True).year
    return t, dict(panel=ref["panel_sha256"], recipe=rec["identity"],
                   prefix={str(y):dict(raw=len(early.loc[str(y)]), valid61=int(sum(years==y)),
                          eligible=int(sum((years==y)&good))) for y in range(2016,2020)},
                   changed_after_perturbation=flips, common=m["support"],
                   fit_windows=int(sum(t<MON)), monitor_windows=int(sum(t>=MON)),
                   h8_sha256=file_sha(dest/"H8.npz"))


def compare(old_ids, old, new_ids, new):
    def keys(ids):
        return np.rec.fromarrays(ids[:,:2].T, names="decision,origin")
    a, b = keys(old_ids), keys(new_ids)
    if len(np.unique(a)) != len(a) or len(np.unique(b)) != len(b):
        raise ValueError("duplicate counterfactual")
    _, i, j = np.intersect1d(a, b, assume_unique=True, return_indices=True)
    return dict(old=len(a), new=len(b), removed=len(a)-len(i), added=len(b)-len(j),
                any_value_changed=int(np.count_nonzero((old[i]!=new[j]).any(axis=1))),
                target_changed=int(np.count_nonzero(old[i,-2]!=new[j,-2])),
                sign_changed=int(np.count_nonzero((old[i,-2]>0)!=(new[j,-2]>0))),
                maturity_changed=int(np.count_nonzero(old_ids[i,2]!=new_ids[j,2])),
                positive=int(sum(new[:,-2]>0)), unique_decisions=len(np.unique(new_ids[:,0])))


def job(task):
    year,h=task
    lo,hi=f"{year}-01-01",f"{year+1}-01-01"
    d=CACHE/f"labels-{year}-{h}"
    meta=read(d/"DONE.json")
    if (meta["year"],meta["horizon"],meta["code"],meta["source"]["risk"]) != (year,h,CODE,RISK_SHA):
        raise ValueError("label source mismatch")
    checked(d/"rows.npz",meta["sha"])
    new=replay.simulate((h,lo,hi))
    stats={}
    with np.load(d/"rows.npz") as old:
        for r in ROLES:
            ids=old[r+"_id"].copy()
            k=ids[:,0]
            if (k<0).any() or (k>=len(OLD_TIME)).any() or not OLD_VALID[k].all():
                raise ValueError("invalid old decision")
            ids[:,0]=OLD_TIME[k]
            use=eligible(ids[:,1],ids[:,0],ids[:,2],pd.Timestamp(lo,tz="UTC").value,pd.Timestamp(hi,tz="UTC").value)
            ni=new[r+"_id"]
            if not np.isin(ni[:,:2],ALLOWED).all():
                raise ValueError("new labels off support")
            stats[r]=compare(ids[use],old[r][use],ni,new[r])
    path=DEST/f"labels-{year}-{h}.npz"
    np.savez_compressed(path,**new)
    print(f"verified {year} H{h}",flush=True)
    return dict(year=year,horizon=h,old_sha256=meta["sha"],new_sha256=file_sha(path),roles=stats)


def audit(dest, workers):
    from tools.account397 import assemble
    global ALLOWED, CODE, DEST, OLD_TIME, OLD_VALID, RISK_SHA
    ref=read(ROOT/"docs/work_plan/619_pit_inputs/RESULT.json")
    m=read(ROOT/"docs/work_plan/620_h4_inputs/MANIFEST.json")
    t, report=inputs(dest,ref,m)
    print("paired input hashes verified",flush=True)
    ALLOWED=t[t<MON]
    CODE=file_sha(ROOT/"tools/role404_data.py")
    RISK_SHA=m["risk"]["sha256"]
    checked(PARENT/"RISK.json",RISK_SHA)
    checked(PARENT/"SPEC.json","6f2eac163a338d5f3e24ad96f1571688e196e30900e5d007075054cb1b1008c1")
    checked(CACHE/"CACHE.json","81ebd747d1de96a8f9c45e5102999fa62fef855e767e03e6a31300a039b3993f")
    checked(CACHE/"market.npz",read(CACHE/"CACHE.json")["sha"])
    with np.load(CACHE/"market.npz") as z:
        OLD_TIME,OLD_VALID=z["t"],z["valid"]
    market,_=assemble(PARENT,BUNDLE,HISTORY)
    mask=np.isin(market.inputs.row_ts_ns,ALLOWED)
    np.testing.assert_array_equal(market.inputs.row_ts_ns[mask],ALLOWED)
    market.inputs=replace(market.inputs,valid=mask)
    replay.MARKET,replay.RISK,DEST=market,read(PARENT/"RISK.json"),dest
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("fork")) as pool:
        cases=list(pool.map(job,[(y,h) for y in range(2016,2020) for h in (3,6,12,24)]+[(2023,3)]))
    if any(v for r in cases[-1]["roles"].values() for k,v in r.items()
           if k in ("removed","added","any_value_changed","maturity_changed")):
        raise ValueError("2023 H3 positive control differs")
    unique={r:set() for r in ROLES}
    for case in cases[:-1]:
        with np.load(dest/f"labels-{case['year']}-{case['horizon']}.npz") as data:
            for r in ROLES:
                unique[r].update(np.unique(data[r+"_id"][:,0]).tolist())
    report.update(scope="RETROSPECTIVE_FIXED_RISK_NOT_HISTORICAL_2016_POLICY", risk=m["risk"],
                  prefix_distinct_ticks={r:len(v) for r,v in unique.items()},
                  replay=cases,training=False, b0=False)
    (dest/"AUDIT.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=4,choices=range(1,9))
    a=p.parse_args()
    if a.output.exists():
        p.error("output already exists")
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        dest=Path(tmp)/"build"
        dest.mkdir()
        audit(dest,a.workers)
        dest.rename(a.output)
