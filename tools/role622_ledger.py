"""Aggregate split role jobs only after all seven restart witnesses have finished."""
import argparse
import json
from itertools import product
from pathlib import Path
import numpy as np
from app.selected_input_market import market_for
from tools import role621_epoch as previous
from tools.role620_h4_manifest import ROLES, FIT, MON, END, PARENT, ROOT, checked, digest, read


def assign_roles(batches,costs):
    """Minimize the estimated compute bottleneck for four indivisible jobs."""
    names=sorted(costs)
    if not names or any(batches.get(r,0)<=0 for r in ROLES):
        raise ValueError("no devices or empty workload")
    estimated={r:{d:batches[r]*costs[d]["results"]["open" if r.startswith("OPEN") else "close"]["median_ms"]/1000
                  for d in names} for r in ROLES}
    if any(not np.isfinite(t) or t<=0 for row in estimated.values() for t in row.values()):
        raise ValueError("invalid timing")
    best=float("inf")
    for placement in product(names,repeat=len(ROLES)):
        loads={d:0. for d in names}
        for r,d in zip(ROLES,placement): loads[d]+=estimated[r][d]
        bottleneck=max(loads.values())
        if bottleneck<best:
            best=bottleneck
            jobs={r:d for r,d in zip(ROLES,placement)}
            seconds=loads
    return dict(scope="resident_batch_kernel_estimate_not_campaign_eta",roles=jobs,seconds=seconds,
                critical_seconds=best,placements_checked=len(names)**len(ROLES))


def run(out):
    man=read(ROOT/"docs/work_plan/620_h4_inputs/MANIFEST.json")
    checked(PARENT/"RISK.json",man["risk"]["sha256"])
    risk=read(PARENT/"RISK.json")
    market=market_for(PARENT,read(PARENT/"SPEC.json"),read(previous.BUNDLE/"RECIPE.json"))
    with np.load(out/"H4.npz") as z:
        ts=z["time"]
    previous.TS=ts
    for name,lo,hi in [("fit",FIT,MON),("monitor",MON,END)]:
        if digest(ts[(ts>=lo)&(ts<hi)])!=man["support"][name]["times_sha256"]:
            raise ValueError("clock changed")
    workers={}
    seen=set()
    for role in (*ROLES,"cuda_main","cuda_dual0","cuda_dual1"):
        initial=read(out/role/"reference.json")
        resume=read(out/role/"resume.json")
        if (initial["score_hash"]!=resume["score_hash"] or initial["pid"]==resume["pid"]
                or initial["host"]!=resume["host"] or resume["executed_batches"]!=resume["epoch_batches"]-resume["cut"]):
            raise ValueError("unpaired receipt "+role)
        if role in ROLES:
            if initial["fixture"] or initial["rows"]!=man["fit_rows"][role] or initial["role"]!=role:
                raise ValueError("wrong real role")
            seen.add(initial["host"])
        elif not initial["fixture"] or initial["device"]=="CPU":
            raise ValueError("not a CUDA runtime check")
        workers[role]=dict(host=initial["host"],device=initial["device"],rows=initial["rows"],
                           batches=initial["epoch_batches"],restored_batches=resume["executed_batches"],
                           full_worker_s=initial["elapsed_seconds"],resume_worker_s=resume["elapsed_seconds"],
                           score_hash=initial["score_hash"],fixture=initial["fixture"])
    if len(seen)!=3: raise ValueError("expected three CPU hosts")
    # Keep transport addresses and OS hostnames out of the public receipt.
    for entry in workers.values():
        del entry["host"]
    books={}
    for mode in ("reference","resume"):
        values,means=[],[]
        for role in ROLES:
            with np.load(out/role/(mode+".npz")) as z:
                scores=z["scores"]
                if digest(scores)!=workers[role]["score_hash"] or len(scores)!=len(ts):
                    raise ValueError("score artifact mismatch")
                values.append(scores)
                means.append(z["means"])
        books[mode]=[previous.account(market,risk,iv,values,means) for iv in
                     (["2020-01-01","2024-01-01"],["2024-01-01","2024-12-30"])]
    if books["reference"]!=books["resume"]:
        raise ValueError("account differs after restart")
    costs={}
    for name in ("cuda_main","cuda_dual0","cuda_dual1"):
        cost=read(out/name/"COST.json")
        if cost["device"]!=workers[name]["device"] or cost["batch"]!=512:
            raise ValueError("timing device/batch mismatch")
        costs[name]=cost
    prior=read(ROOT/"docs/work_plan/621_h4_timing/EPOCH.json")["accounts"]
    prior_comparison=[dict(interval=b["interval"],same_actions=b["actions_sha256"]==p["actions_sha256"],
                           same_equity=b["equity_sha256"]==p["equity_sha256"],
                           entries_delta=b["entries"]-p["entries"],net_usd_delta=b["net_usd"]-p["net_usd"])
                      for b,p in zip(books["reference"],prior,strict=True)]
    return dict(scope="NON_GOVERNING_PROCESS_RESTART",workers=workers,books=books,
                process_restart_equal=True,prior_single_host_account_comparison=prior_comparison,
                cuda_timing=costs,proposed_placement=assign_roles({r:workers[r]["batches"] for r in ROLES},costs),
                B0_dispatched=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    result=run(a.out)
    with (a.out/"RESULT.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print("All restart witnesses matched; both native accounts reproduced.")
