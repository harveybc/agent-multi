"""CPU-only sensitivity check; never selects a feature, fit or trading model."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role619_pit_inputs import HOUR, START, checked, digest, ordered, producers


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("panel","spec","h1","core","out"):
        ap.add_argument("--"+name,required=True,type=Path)
    a=ap.parse_args()
    receipt=json.loads((a.panel/"RESULT.json").read_text())
    for p,key in [(a.h1,"h1"),(a.spec,"spec"),(a.core,"core")]:
        checked(p,receipt["source_hashes"][key])
    checked(a.panel/"PARAMS.json",receipt["params_sha256"])
    spec=json.loads(a.spec.read_text())
    l2=producers(spec)[2]["layer2_pool_h1"]
    raw=pd.read_parquet(a.h1).rename(columns={"Time":"timestamp",**{p:"Bid"+p for p in ("High","Low","Open","Close")}})
    raw["timestamp"]=pd.to_datetime(raw["timestamp"],utc=True)
    history=ordered(raw.set_index("timestamp"))
    history=history[history.index+HOUR<START]
    p=l2.parents(history.reset_index())
    panel_fit=json.loads((a.panel/"PARAMS.json").read_text())["kalman"]
    if receipt.get("kalman_fit") == "all_pre2016":
        all_fit=panel_fit
        single=l2.fit_kalman(p,p.index >= START-pd.DateOffset(years=1))
    else:
        all_fit=l2.fit_kalman(p,np.ones(len(p),dtype=bool))
        single=panel_fit
    original=json.loads(Path(spec["producer_settings"]["scope"]).read_text())["params"]["kalman"]
    core=ordered(pd.read_parquet(a.core).set_index("timestamp")).loc["2020":"2023"]
    eval_parents=l2.parents(core.reset_index())
    runs={}
    for label,params in [("original_in_sample_reference_only",original),("2015",single),("all_pre2016",all_fit)]:
        values=l2.apply_kalman(eval_parents,params)[0].iloc[512:,0]
        runs[label]=dict(fit_rows=params["fit_rows"],converged=params["converged"],
                         boundary=params["boundary_hits"],q_slope=params["q_slope"],r=params["r"],
                         q_level=params["q_level"],std=float(values.std()),finite=int(np.isfinite(values).sum()),
                         abs_q99=float(values.abs().quantile(.99)))
    report=dict(scope="DIAGNOSTIC_ONLY",common_burn_in=512,core_sha256=digest(a.core),
                all_fit_first=history.index[0].isoformat(),all_fit_last_available=(history.index[-1]+HOUR).isoformat(),
                runs=runs)
    with a.out.open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
