"""NON_GOVERNING: actual H4 window, label custody and maturity audit for fold zero."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from app.frozen_recipe_inputs import FrozenRecipeInputs, file_sha
from app.rl_subset import refit_train_scaler
from tools.role619_pit_inputs import checked


ROOT = Path(__file__).resolve().parents[1]
PARENT = Path("/var/tmp/sac70-warm-v3-20261108")
CACHE = Path("/var/tmp/role404")
ROLES = ("OPEN_BUY", "OPEN_SELL", "CLOSE_BUY", "CLOSE_SELL")
FIT, MON, END = [pd.Timestamp(t, tz="UTC").value for t in ("2020-01-01","2024-01-01","2024-12-30")]


def read(path):
    return json.loads(path.read_text())


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def align(ts, times, valid):
    idx = np.searchsorted(ts, times)
    if np.any(idx >= len(ts)) or not np.array_equal(ts[idx], times) or not np.asarray(valid)[idx].all():
        raise ValueError("unmatched decision or invalid historical window")
    return idx


def eligible(origin, decision, maturity, lo, hi):
    if np.any(origin > decision) or np.any(decision > maturity):
        raise ValueError("invalid label chronology")
    return (origin >= lo) & (maturity < hi)


def audit(panel, dest):
    receipt = read(panel/"RESULT.json")
    ref = read(ROOT/"docs/work_plan/619_pit_inputs/RESULT.json")
    if receipt != ref:
        raise ValueError("not the accepted 619 audit artifact")
    checked(panel/"SELECTED61.parquet", ref["panel_sha256"])
    recipe_path = Path("/var/tmp/sac399-series/model/61/bundle/RECIPE.json")
    checked(recipe_path, ref["source_hashes"]["recipe"])
    parent_path = PARENT/"SUPPORT_RECIPE.json"
    checked(parent_path, read(ROOT/"docs/work_plan/619_pit_inputs/WINDOWS.json")["parent_recipe_sha256"])
    parent = FrozenRecipeInputs.load(read(parent_path), PARENT/"data/store.parquet", PARENT/"data/manifest.json")
    f = pd.read_parquet(panel/"SELECTED61.parquet").loc["2020":"2024"].rename_axis("timestamp").reset_index()
    rec = refit_train_scaler(read(recipe_path), f)
    selected = FrozenRecipeInputs.from_frame(rec,f)
    idx = np.searchsorted(selected.row_ts_ns,parent.row_ts_ns)
    if not np.array_equal(selected.row_ts_ns[idx],parent.row_ts_ns):
        raise ValueError("parent clock projection")
    valid = parent.valid.copy()
    if not selected.valid[idx[valid]].all() or not np.array_equal(parent.slot_ts_ns[valid],selected.slot_ts_ns[idx[valid]]):
        raise ValueError("slot timestamps differ")
    ts = parent.row_ts_ns
    support = {}
    for name,lo,hi in [("fit",FIT,MON),("monitor",MON,END)]:
        mask = valid & (ts >= lo) & (ts < hi)
        support[name] = dict(windows=int(mask.sum()),slots_sha256=digest(parent.slot_ts_ns[mask]),
                             tensor_sha256=digest(selected.windows[idx[mask]]),times_sha256=digest(ts[mask]))
    riskpath=PARENT/"RISK.json"
    risk=read(riskpath)
    profile=ROOT/"docs/audits/evidence/zigzag_risk_profiles_20261028/PROFILES.json"
    checked(profile,risk["source_profile_sha256"])
    p=read(profile)
    if p["train"]!=["2020-01-01","2024-01-01"] or p["source_identity"]!=risk["source_run_identity"]:
        raise ValueError("risk source interval or identity")
    cache=CACHE/"market.npz"
    checked(CACHE/"CACHE.json","81ebd747d1de96a8f9c45e5102999fa62fef855e767e03e6a31300a039b3993f")
    checked(cache,read(CACHE/"CACHE.json")["sha"])
    with np.load(cache) as bank:
        clock,oldvalid=bank["t"],bank["valid"]
    saved = {}
    rows = {r:0 for r in ROLES}
    ticks = {r:set() for r in ROLES}
    excluded = {r:0 for r in ROLES}
    signs={}
    for year in range(2020,2024):
        for h in (3,6,12,24):
            d=CACHE/f"labels-{year}-{h}"
            meta=read(d/"DONE.json")
            if (meta["year"],meta["horizon"],meta["code"],meta["source"]["risk"]) != (
                    year,h,file_sha(ROOT/"tools/role404_data.py"),file_sha(riskpath)):
                raise ValueError("label provenance")
            checked(d/"rows.npz",meta["sha"])
            saved[d.name]=meta["sha"]
            with np.load(d/"rows.npz") as z:
                for r in ROLES:
                    ids, values=z[r+"_id"],z[r]
                    old,origin,maturity=ids.T
                    if (old<0).any() or (old>=len(clock)).any() or not oldvalid[old].all() or not np.isfinite(values).all():
                        raise ValueError("invalid archived label")
                    decision=clock[old]
                    align(ts,decision,valid)
                    if r.startswith("OPEN") and not np.array_equal(decision,origin):
                        raise ValueError("open origin mismatch")
                    use=eligible(origin,decision,maturity,FIT,MON)
                    target=values[use,-2]
                    rows[r]+=len(target)
                    ticks[r].update(np.unique(decision[use]).tolist())
                    excluded[r]+=int((~use).sum())
                    s=signs.setdefault(f"{r}:{h}",[0,0])
                    s[0]+=int((target<=0).sum())
                    s[1]+=int((target>0).sum())
    if min(min(s) for s in signs.values())==0:
        raise ValueError("missing sign")
    report=dict(scope="NON_GOVERNING_FIRST_H4_CALIBRATION",support=support,
                panel=ref["panel_sha256"],scaler=rec["scaler"],recipe=rec["identity"],
                labels=saved,fit_rows=rows,unique_decision_ticks={r:len(s) for r,s in ticks.items()},
                excluded_at_split=excluded,nonpositive_positive_by_role_horizon=signs,
                risk=dict(sha256=file_sha(riskpath),profile_sha256=file_sha(profile),fit=p["train"],
                          rows=len(risk["rows"]),status=risk["status"]),
                training=False,weekly_dispatch=False)
    (dest/"MANIFEST.json").write_text(json.dumps(report,indent=2)+"\n")
    pick=valid & (ts>=FIT) & (ts<END)
    np.savez(dest/"H4.npz",time=ts[pick],windows=selected.windows[idx[pick]],slots=parent.slot_ts_ns[pick])
    print(json.dumps({k:report[k] for k in ("support","fit_rows","risk")},indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("panel",type=Path)
    ap.add_argument("output",type=Path)
    a=ap.parse_args()
    if a.output.exists():
        ap.error("output already exists")
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        stage=Path(tmp)/"output"
        stage.mkdir()
        audit(a.panel,stage)
        stage.rename(a.output)
