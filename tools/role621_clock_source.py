"""Can the realized H4 observation mask be explained by closed FX bars alone?"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tools.role619_clock import windows
from tools.role620_h4_manifest import FIT, MON, END, PARENT, ROOT, checked, digest, read


def available(prices):
    # db4/A4 needs 256 consecutive finite composite grid returns: 257 closes per leg.
    good=np.isfinite(prices).all(axis=1)&(prices>0).all(axis=1)
    return good.rolling(257,min_periods=257).sum().eq(257)


def run(panel):
    specfile=Path.home()/".local/share/agent-multi/g3-producers354-20261114-r6/SPEC.json"
    receipt=read(ROOT/"docs/work_plan/619_pit_inputs/RESULT.json")
    checked(specfile,receipt["source_hashes"]["spec"])
    checked(panel/"SELECTED61.parquet",receipt["panel_sha256"])
    spec=read(specfile)
    selected=pd.read_parquet(panel/"SELECTED61.parquet").loc["2020":"2024"]
    legs={}
    for key in ("gbpusd","audusd","usdchf","usdjpy"):
        path=spec["external"]["paths"]["fx"][key]
        checked(path,spec["pins"][path])
        s=pd.read_parquet(path,columns=["timestamp","close"]).set_index("timestamp").close
        if s.index.has_duplicates or not s.index.is_monotonic_increasing:
            raise ValueError("source clock")
        legs[key]=s.reindex(selected.index)
    quotes=pd.DataFrame(legs)
    archive=PARENT/"data/store.parquet"
    checked(archive,receipt["source_hashes"]["store"])
    ref=pd.read_parquet(archive,columns=["timestamp","wv.usd.A4"]).set_index("timestamp")
    if not selected.index.equals(ref.index):
        raise ValueError("archive grid differs")
    a=available(quotes)
    missing=int((a!=np.isfinite(ref.iloc[:,0])).sum())
    time=(selected.index+pd.Timedelta(hours=1)).as_unit("ns").asi8
    known=read(ROOT/"docs/work_plan/620_h4_inputs/MANIFEST.json")["support"]
    def mask(good):
        return windows(selected.assign(wavelet_availability=np.where(good,1.,np.nan)),list(range(-24,1,2)))
    actual=mask(a)
    cut=pd.Timestamp("2024-07-01",tz="UTC").value
    alt=quotes.copy()
    alt.iloc[np.flatnonzero(time>=cut)[::157],0]=np.nan
    perturbed=mask(available(alt))
    np.testing.assert_array_equal(actual[time<cut],perturbed[time<cut])
    flips=int((perturbed!=actual).sum())
    if flips==0:
        raise ValueError("null upstream perturbation")
    stats={}
    for name,lo,hi in [("fit",FIT,MON),("monitor",MON,END)]:
        used=time[actual & (time>=lo) & (time<hi)]
        stats[name]=dict(n=len(used),clock_sha256=digest(used),matches_runtime=digest(used)==known[name]["times_sha256"])
    return dict(scope="EXPLANATION_OF_HISTORICAL_MASK_NOT_A_NEW_PRODUCTION_CLOCK",
                wavelet_mask_mismatches=missing,future_perturbation_flips=flips,splits=stats)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("panel",type=Path)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    result=run(args.panel)
    with args.output.open("x") as f:
        json.dump(result,f,indent=2)
    print(result)
