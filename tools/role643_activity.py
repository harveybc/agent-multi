"""Offline candidate, NOT a replacement for act.p_hit in an existing recipe."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def rebuild(dest):
    os.umask(0o077)
    from sklearn.ensemble import HistGradientBoostingClassifier
    root=Path.home()/".local/share/agent-multi/stl-recovery-20261111/activity"
    specfile=root/"CONSUMER_SPEC.json"
    receipt=json.loads((root/"consumer_recovered/RESULT.json").read_text())
    def sha(p):
        with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
    if sha(specfile)!=receipt["spec_sha256"]: raise ValueError("unbound source")
    spec=json.loads(specfile.read_text()); f={k:Path(v["path"]) for k,v in spec["files"].items()}
    for k,p in f.items():
        if sha(p)!=receipt["source_sha256"][k]: raise ValueError(k)
    sys.path.insert(0,spec["predictor_root"])
    from tools import activity_producer as ap
    if Path(ap.__file__).resolve()!=f["producer"].resolve(): raise ValueError("producer")
    bars,x,y,res,_=ap.load_inputs(f["snapshot"].parent,f["bars"].parent,f["zigzag"].parent,f["pool"],f["decision"])
    # No daily market vintages are certified. New calendar-only feature, explicitly different.
    cols=[c for c in x if not c.startswith("dly.")]
    if any(not c.startswith(("cal.","dow_","ev.tokyo_fix.","px.hours_since_session_open")) for c in cols):
        raise ValueError("unexpected input family")
    v=x[cols].to_numpy(float)
    complete=np.isfinite(v).all(1)
    idx=bars.index
    dates=pd.date_range("2020-01-01","2024-01-01",freq="QS",tz="UTC").append(pd.DatetimeIndex([pd.Timestamp("2024-12-30",tz="UTC")]))
    p=np.full(len(x),np.nan); rows=np.arange(len(x));audit=[]
    for start,end in zip(dates[:-1],dates[1:]):
        limit=idx.searchsorted(start)-ap.EMBARGO
        train=np.flatnonzero((rows<limit)&(res>=rows)&(res<limit)&np.isfinite(y)&complete&(idx>=dates[0]))
        target=np.flatnonzero((idx>=start)&(idx<end)&complete)
        if not len(target):continue
        if len(np.unique(y[train]))<2: continue
        model=HistGradientBoostingClassifier(**ap.HGB,early_stopping=False).fit(v[train],y[train])
        p[target]=model.predict_proba(v[target])[:,1]
        audit.append(dict(start=str(start),end=str(end),train_rows=len(train),last_label=str(idx[res[train].max()]),
                          first_prediction=str(idx[target[0]]),rows=len(target)))
    dest.mkdir(parents=True,exist_ok=False)
    take=(idx>=dates[0])&(idx<dates[-1])
    if not audit or not np.isfinite(p[(idx>=dates[-2])&take]).any(): raise ValueError("no monitor")
    pd.DataFrame({"act.calendar_forward.v1":p[take]},index=idx[take]).to_parquet(dest/"candidate.parquet")
    (dest/"receipt.json").write_text(json.dumps(dict(source=sha(specfile),features=cols,blocks=audit,
        unavailable=int(np.isnan(p[take]).sum()),promoted=False,file=sha(dest/"candidate.parquet")),indent=2))


if __name__=="__main__":rebuild(Path(sys.argv[1]))
