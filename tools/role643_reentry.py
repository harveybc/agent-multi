"""Separate retrospective candidate panel. Never changes the registered baseline."""
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from tools.role620_h4_manifest import checked, read, file_sha, digest
from tools.role641_components import load_data, save_json


def export(source,previous,dest):
    os.umask(0o077)
    p=previous/"pit/PIT.json"; civil=previous/"pit/event_clock_candidate.parquet"
    checked(p,"4cfcf49fd4182f4588548eff02761981abc6159affe5dd48b41a90c05293a18b")
    checked(civil,"3b650fde84c3f32c31aaf88f135fc08e457193465f353f6ad1477a1b4c191f8b")
    status=read(p)["features"];base,strict=load_data(source)
    order=read(source/"selection_review.json")["ordered_parent"]
    if set(status)!=(set(order)-set(base)):raise ValueError("pool mismatch")
    allowed={};excluded={}
    for c,r in status.items():
        kind=r["disposition"]
        if kind in ("closed_bar_replay_only","historical_wall_clock_correction_required"):
            if any(r[k] for k in ("archive_mismatch","prefix_mismatch","perturb_mismatch")):raise ValueError(c)
            allowed[c]=kind
        else:excluded[c]=kind
    cols=[k for k,v in allowed.items() if v=="closed_bar_replay_only"]
    store=Path("/var/tmp/sac70-warm-v3-20261108/data/store.parquet")
    checked(store,"cd0eb8d20c0d0888f7814cda410557a79a927e5cc125e9de5c15dbe073d2f543")
    archived=pd.read_parquet(store,columns=["timestamp",*cols],filters=[
        ("timestamp","<",base.index.max())]).set_index("timestamp")
    clocks=pd.read_parquet(civil)[[k for k in allowed if k not in cols]]
    for f in (archived,clocks):
        f.index+=pd.Timedelta(hours=1)
        if f.index.has_duplicates or not base.index.isin(f.index).all():raise ValueError("source clock")
    panel=pd.concat([base,archived.loc[base.index],clocks.loc[base.index]],axis=1)
    panel=panel[[k for k in order if k not in excluded]]
    pd.testing.assert_frame_equal(base,panel[list(base)],check_freq=False)
    i=np.flatnonzero(strict); slots=i[:,None]+np.arange(-24,1,2)
    if slots.min()<0:raise ValueError("warmup")
    clock=base.index.as_unit("ns").asi8
    with np.load("/var/tmp/role633.strict-01/data/H8.npz") as z:
        j=z["time"].searchsorted(clock[i])
        np.testing.assert_array_equal(z["slots"][j],clock[slots])
    ok=np.isfinite(panel.to_numpy()[slots]).all(axis=(1,2))
    dest.mkdir(parents=True,exist_ok=False)
    file=dest/"candidates.parquet";panel.to_parquet(file)
    save_json(dest/"manifest.json",dict(scope="retrospective closed-bar candidate, not released",
              sources=allowed,excluded=excluded,columns=list(panel),panel=file_sha(file),
              base_clock=digest(clock[i]),common_clock=digest(clock[i[ok]]),
              complete_windows=int(ok.sum()),all_windows=len(i),base61_unchanged=True,
              activity_candidate_included=False))


if __name__=="__main__":export(*map(Path,sys.argv[1:]))
