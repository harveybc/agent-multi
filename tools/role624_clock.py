"""Check event-time support on the exact decision clock; never fabricate receipt times."""
import json
import hashlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from tools.role620_h4_manifest import ROOT, FIT, MON, END, checked, digest, read


def run(src):
    specfile=Path.home()/".local/share/agent-multi/g3-producers354-20261114-r6/SPEC.json"
    checked(specfile,read(ROOT/"docs/work_plan/619_pit_inputs/RESULT.json")["source_hashes"]["spec"])
    spec=read(specfile)
    with np.load(src/"H4.npz") as z: ts=z["time"]
    man=read(ROOT/"docs/work_plan/620_h4_inputs/MANIFEST.json")
    splits={k:ts[(ts>=a)&(ts<b)] for k,a,b in (("fit",FIT,MON),("monitor",MON,END))}
    for k,ids in splits.items():
        if digest(ids)!=man["support"][k]["times_sha256"]: raise ValueError("wrong decision clock")
    result={}
    for key in ("gbpusd","audusd","usdchf","usdjpy"):
        path=Path(spec["external"]["paths"]["fx"][key])
        checked(path,spec["pins"][str(path)])
        observed=pd.read_parquet(path).set_index("timestamp")
        mpath=path.with_name(key.upper()+"_M30.parquet")
        raw=pd.read_parquet(mpath).set_index("Time")
        if not (observed.index.is_unique and raw.index.is_unique): raise ValueError("ambiguous source bar")
        if not np.array_equal(raw.index.as_unit("ms").asi8,raw.timestamp_ms): raise ValueError("ambiguous event time")
        by_role={}
        for k,ids in splits.items():
            close=pd.to_datetime(ids,unit="ns",utc=True)
            h1=observed.reindex(close-pd.Timedelta(hours=1))
            a=raw.reindex(close-pd.Timedelta(hours=1))
            b=raw.reindex(close-pd.Timedelta(minutes=30))
            reconstructed=np.column_stack([a.Open,np.maximum(a.High.to_numpy(),b.High.to_numpy()),
                                           np.minimum(a.Low.to_numpy(),b.Low.to_numpy()),b.Close])
            good=np.isclose(reconstructed,h1[["open","high","low","close"]],rtol=0,atol=1e-12).all(axis=1)
            both=np.isfinite(reconstructed).all(axis=1)
            by_role[k]=dict(decisions=len(ids),quotes_present=int(h1.close.notna().sum()),
                            exact_from_two_m30=int(good.sum()),missing_or_mismatch=int((~good).sum()),
                            incomplete_m30=int((~both).sum()),complete_but_different=int((both&~good).sum()),
                            exceptions_utc=close[~good].astype(str).tolist())
        result[key]=dict(h1_columns=list(observed.reset_index()),m30_columns=list(raw.reset_index()),
                         m30_sha256=hashlib.sha256(mpath.read_bytes()).hexdigest(),splits=by_role)
    recipe=Path("/var/tmp/sac399-series/model/61/bundle/RECIPE.json")
    receipt=read(ROOT/"docs/work_plan/619_pit_inputs/RESULT.json")
    checked(recipe,receipt["source_hashes"]["recipe"])
    columns=read(recipe)["list"]["columns"]
    if len(set(columns))!=61 or not receipt["replay56_pass"]: raise ValueError("selected panel changed")
    dependencies={}
    for c in columns:
        if c.startswith(("kf.","rg.gmm.")): kind="EURUSD_plus_prefit_parameter_vintage"
        elif c.startswith(("ev.","cal.")) or c=="px.hours_since_session_open": kind="calendar_or_session_clock"
        else: kind="EURUSD_market_transform"
        dependencies[c]=kind
    return dict(scope="H4_FEATURE_FAMILIES_AND_FOUR_PARENT_CLOCK_LEGS",legs=result,
                neural_input_dependencies=dependencies,
                calibration_evidence="../619_pit_inputs/RESULT.json",
                exchange_event_times_only=True,receipt_at_original_decision="NOT_ESTABLISHED",
                authorizes_B0=False)


if __name__=="__main__":
    result=run(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("x") as f: json.dump(result,f,indent=2,allow_nan=False)
