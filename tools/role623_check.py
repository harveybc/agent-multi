"""Independent CPU census and economic replay for the real CUDA timing witness."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from tools.role622_restart import BUNDLE, ROLES, arrays, digest, read


def run(mode, src, out, start=0, initial_eval=False):
    if mode == "audit":
        result = {}
        for role in ROLES:
            _, _, x, ix, h, _, v, _ = arrays(src, role, False)
            result[role] = dict(rows=len(v), ticks=int(np.unique(ix).size),
                                horizons=np.bincount(h).tolist(), inference_rows=len(x))
        return result
    from app.selected_input_market import market_for
    from tools import role621_epoch as base
    from tools.role620_h4_manifest import PARENT, ROOT, checked

    audit = read(out/"AUDIT.json")
    man = read(ROOT/"docs/work_plan/620_h4_inputs/MANIFEST.json")
    checked(PARENT/"RISK.json", man["risk"]["sha256"])
    market = market_for(PARENT, read(PARENT/"SPEC.json"), read(BUNDLE/"RECIPE.json"))
    with np.load(src/"H4.npz") as z:
        base.TS = z["time"]
    workers, scores, means = {}, [], []
    for role in ROLES:
        r = read(out/role/(mode+".json"))
        n = audit[role]["rows"]
        if not (r["role"] == role and r["real_cuda"] and not r["fixture"] and
                r["inference_rows"] == audit[role]["inference_rows"] == len(base.TS) and
                r["rows"] == n and r["epoch_batches"] == (n+511)//512 and
                r["last_batch"] == (n-1)%512+1 and
                (not initial_eval or (mode=="reference" and r["technical_epoch"]==0)) and
                r["executed_batches"] == (0 if initial_eval else r["epoch_batches"] if mode=="reference" else 5) and
                r["unique_rows_visited"] == (0 if initial_eval else n if mode=="reference" else 4*512+r["last_batch"])):
            raise ValueError("coverage/dispatch failure: "+role)
        with np.load(out/role/(mode+".npz")) as z:
            s = z["scores"]
            if digest(s) != r["score_hash"] or not np.isfinite(z["means"]).all():
                raise ValueError("corrupt projection")
            scores.append(s)
            means.append(z["means"])
        workers[role] = {k:v for k,v in r.items() if k not in ("host","pid")}
    t = time.monotonic()
    books = [base.account(market, read(PARENT/"RISK.json"), span, scores, means)
             for span in (["2020-01-01","2024-01-01"],["2024-01-01","2024-12-30"])]
    if mode == "resume" and books != read(out/"REFERENCE.json")["books"]:
        raise ValueError("non-reproducible native ledger")
    return dict(scope="NON_GOVERNING_REAL_CUDA_TIMING", workers=workers, books=books,
                native_book_seconds=time.monotonic()-t, wall_from_dispatch_s=time.time()-start,
                dataset_transport="prepositioned_hash_verified",B0_dispatched=False)


if __name__ == "__main__":
    mode, src, out, *args = sys.argv[1:]
    path = Path(out)/(mode.upper()+".json")
    result = run(mode, Path(src), Path(out), *(int(i) for i in args))
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(path, flush=True)
