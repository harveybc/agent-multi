"""Preadmission coverage only: old pool vs strict decision clock, not a PIT certificate."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from role641_components import load_data, save_json


def report(root):
    panel,strict=load_data(root)
    s=json.loads((root/"selection_review.json").read_text())
    parent=s["ordered_parent"]
    if len(parent)!=120 or len(set(parent))!=120 or len(s["blocks"])!=111:
        raise ValueError("historical pool mismatch")
    store=Path("/var/tmp/sac70-warm-v3-20261108/data/store.parquet")
    h=hashlib.sha256(store.read_bytes()).hexdigest()
    if h!="cd0eb8d20c0d0888f7814cda410557a79a927e5cc125e9de5c15dbe073d2f543":
        raise ValueError("parent raw store")
    old=pd.read_parquet(store,columns=["timestamp",*parent],filters=[
        ("timestamp",">=",pd.Timestamp("2020",tz="UTC")-pd.Timedelta(hours=1)),
        ("timestamp","<",pd.Timestamp("2024-12-30",tz="UTC")-pd.Timedelta(hours=1))]).set_index("timestamp")
    old.index+=pd.Timedelta(hours=1)
    if old.index.has_duplicates:
        raise ValueError("duplicated source hour")
    aligned=old.reindex(panel.index)
    # Preserve the repaired released columns; only resurrect the missing parents.
    current=set(panel.columns)
    origins=np.flatnonzero(strict)
    slots=origins[:,None]+np.arange(-24,1,2)
    if slots.min()<0:
        raise ValueError("strict warmup")
    with np.load("/var/tmp/role633.strict-01/data/H8.npz") as z:
        t=panel.index.as_unit("ns").asi8
        src=z["time"].searchsorted(t[origins])
        np.testing.assert_array_equal(z["time"][src],t[origins])
        np.testing.assert_array_equal(z["slots"][src],t[slots])
    periods={"fit":panel.index.year[origins]<2024,"monitor":panel.index.year[origins]==2024}
    common=np.ones(len(origins),bool)
    rows=[]
    for c in parent:
        x=(panel if c in current else aligned)[c].to_numpy(dtype=float)
        ok=np.isfinite(x[slots]).all(axis=1)
        if c in current and not ok.all():
            raise ValueError("new missing released window: "+c)
        common &= ok
        rows.append(dict(column=c,source="repaired61" if c in current else "historical_parent_only",
            **{k:int((ok&m).sum()) for k,m in periods.items()}))
    pd.DataFrame(rows).to_csv(root/"parent120_coverage.csv",index=False)
    save_json(root/"parent120_support.json",dict(store_sha256=h,scope="coverage only; new sources not certified PIT",
             raw_store_rows=len(old),periods={k:dict(expected=int(m.sum()),joint_finite=int((m&common).sum()),
                   joint_clock_sha256=hashlib.sha256(t[origins[m&common]].tobytes()).hexdigest()) for k,m in periods.items()}))


if __name__=="__main__":
    report(Path(sys.argv[1]))
