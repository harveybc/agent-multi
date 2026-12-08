"""NON_GOVERNING: perturb the stored parent feed and bid market after a fixed cutoff."""
import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from app.frozen_recipe_inputs import FrozenRecipeInputs
from app.selected_input_market import market_for
from tools import role620_label_replay as replay
from tools.role620_h4_manifest import PARENT, ROLES, ROOT, checked, read

CUT = pd.Timestamp("2024-07-01", tz="UTC")
H = pd.Timedelta(hours=1)
BUNDLE = Path("/var/tmp/sac399-series/model/61/bundle")


def examine(h):
    replay.MARKET = ALTERED
    changed = replay.simulate((h, "2024-01-01", "2024-12-30"))
    path = SOURCE/"replay"/f"monitor-h{h}.npz"
    baseline = next(row for row in META["monitor"] if row["horizon"] == h)
    checked(path, baseline["sha256"])
    with np.load(path) as old:
        result = {}
        for role in ROLES:
            key = role+"_id"
            keep, other = old[key][:,2] < CUT.value, changed[key][:,2] < CUT.value
            if not keep.any():
                raise ValueError("empty mature prefix")
            np.testing.assert_array_equal(old[key][keep], changed[key][other])
            np.testing.assert_array_equal(old[role][keep], changed[role][other])
            if np.array_equal(old[key][~keep], changed[key][~other]) and np.array_equal(old[role][~keep],changed[role][~other]):
                raise ValueError("future perturbation has no observable effect")
            result[role] = int(keep.sum())
    return h,result


def main(source):
    global ALTERED, SOURCE, META
    SOURCE=source
    META=read(ROOT/"docs/work_plan/620_h4_inputs/REPLAY.json")
    checked(PARENT/"RISK.json", META["risk"]["sha256"])
    replay.RISK=read(PARENT/"RISK.json")
    rec=read(PARENT/"SUPPORT_RECIPE.json")
    frame=pd.read_parquet(PARENT/"data/store.parquet", columns=["timestamp",*rec["list"]["columns"]])
    market=market_for(PARENT,read(PARENT/"SPEC.json"),read(BUNDLE/"RECIPE.json"))
    late=frame.timestamp+H>=CUT
    frame.loc[frame.index[late][::79],"wv.usd.A4"]=np.nan
    changed=FrozenRecipeInputs.from_frame(rec,frame)
    prefix=changed.row_ts_ns<CUT.value
    np.testing.assert_array_equal(changed.row_ts_ns,market.inputs.row_ts_ns)
    np.testing.assert_array_equal(changed.valid[prefix],market.inputs.valid[prefix])
    np.testing.assert_array_equal(changed.slot_ts_ns[prefix],market.inputs.slot_ts_ns[prefix])
    flips=int(np.sum(changed.valid[~prefix]!=market.inputs.valid[~prefix]))
    if not flips:
        raise ValueError("null mask perturbation")
    from dataclasses import replace
    ALTERED=copy.copy(market)
    ALTERED.inputs=replace(market.inputs,valid=changed.valid)
    bars=market.bars.copy()
    late=bars.index+H>=CUT
    bars.loc[late]=bars.loc[late].mul(1+.01*np.sin(np.arange(late.sum())*.45),axis=0)
    ALTERED.bars=bars
    from app.short_horizon.zigzag import causal_sigma,causal_range_sigma
    ALTERED.sigma,ALTERED.sigma_rule=causal_sigma(bars),causal_range_sigma(bars)
    for a,b in [(ALTERED.sigma,market.sigma),(ALTERED.sigma_rule,market.sigma_rule)]:
        np.testing.assert_array_equal(a[~late],b[~late])
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("fork")) as pool:
        counts=dict(pool.map(examine,(3,6,12,24)))
    return dict(cutoff=CUT.isoformat(),future_clock_changes=flips,
                clock_rows_compared=int(prefix.sum()),labels_compared=counts,
                scope="stored parent features and market; not a publication vintage audit")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    result=main(a.source)
    with a.output.open("x") as f:
        json.dump(result,f,indent=2)
    print(result)
