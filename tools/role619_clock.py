"""Compare finite-window support, before business and label eligibility."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role619_pit_inputs import HOUR, checked, digest, ordered


def windows(f, offsets):
    ok = np.isfinite(f).all(axis=1)
    return pd.concat([ok.shift(-i, fill_value=False) for i in offsets],axis=1).all(axis=1)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("panel", type=Path)
    ap.add_argument("--recipe",type=Path,default=Path("/var/tmp/sac399-series/model/61/bundle/RECIPE.json"))
    ap.add_argument("--parent",type=Path,default=Path("/var/tmp/sac70-warm-v3-20261108/SUPPORT_RECIPE.json"))
    ap.add_argument("--store",type=Path,default=Path("/var/tmp/sac70-warm-v3-20261108/data/store.parquet"))
    a=ap.parse_args()
    receipt=json.loads((a.panel/"RESULT.json").read_text())
    panel=a.panel/"SELECTED61.parquet"
    checked(panel,receipt["panel_sha256"])
    checked(a.recipe,receipt["source_hashes"]["recipe"])
    checked(a.store,receipt["source_hashes"]["store"])
    checked(a.parent,"1f9d5ad1c37d5ecea4e84bf10740edfb25258d26c62d4e49bde744fe934548bf")
    recipe=json.loads(a.recipe.read_text())
    offsets=recipe["tensor"]["window"]["slot_offsets_rows"]
    if offsets != list(range(-24,1,2)):
        raise ValueError("changed window")
    cols=json.loads(a.parent.read_text())["list"]["columns"]
    if len(set(cols))!=120 or not set(recipe["list"]["columns"]).issubset(cols):
        raise ValueError("changed support recipe")
    parent=ordered(pd.read_parquet(a.store,columns=["timestamp",*cols]).set_index("timestamp"))
    selected=ordered(pd.read_parquet(panel).loc[parent.index])
    a61, a120=windows(selected,offsets),windows(parent,offsets)
    stats={}
    for name,lo,hi in [("H4_FIT","2020-01-01","2024-01-01"),("monitor","2024-01-01","2024-12-30")]:
        take=((parent.index+HOUR>=pd.Timestamp(lo,tz="UTC"))&(parent.index+HOUR<pd.Timestamp(hi,tz="UTC")))
        x,y=a61[take],a120[take]
        extra=x.index[x & ~y]
        missing={}
        if len(extra):
            for col in cols:
                count=int((~windows(parent[[col]],offsets).loc[extra]).sum())
                if count:
                    missing[col]=count
        stats[name]=dict(bars=len(x), selected_windows=int(x.sum()),parent_windows=int(y.sum()),
                         selected_only=int((x&~y).sum()),parent_only=int((y&~x).sum()),
                         missing_parent_channel_windows_not_additive=missing)
    report=dict(scope="FINITE_SLOTS_ONLY_BEFORE_BUSINESS_RULES_AND_LABELS",
                parent_recipe_sha256=digest(a.parent),panel_sha256=digest(panel),stats=stats)
    with (a.panel/"WINDOWS.json").open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
