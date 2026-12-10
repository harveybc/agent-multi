"""Construct an isolated candidate panel and measure the strict-window impact before any training."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from tools.role632_support import STATE,ROOT,MON,FIT,FrozenRecipeInputs,refit_train_scaler,checked,read,digest
from tools.role637_availability import wall,CLOCK
from tools.role635_folds import PINS,publish,key
from tools.role620_h4_manifest import file_sha


def run(out,data):
    out.mkdir(exist_ok=False,parents=True)
    parent=STATE/"619-point-in-time-replica/SELECTED61.parquet"
    audit=read(ROOT/"docs/work_plan/619_pit_inputs/RESULT.json")
    checked(parent,audit["panel_sha256"])
    for name,h in PINS.items():checked(data/name,h)
    frame=pd.read_parquet(parent);new=frame.copy();expected=wall(frame.index)
    changed=["ev.london_fix.hours_to","ev.ny_cut.hours_to"]
    new[changed]=expected[changed]
    for col in CLOCK:np.testing.assert_allclose(new[col],expected[col],atol=1e-9,rtol=0)
    pd.testing.assert_frame_equal(new.drop(columns=changed),frame.drop(columns=changed),check_exact=True)
    panel=out/"SELECTED61.parquet";new.to_parquet(panel);pd.testing.assert_frame_equal(pd.read_parquet(panel),new,check_exact=True)
    spec=read(data/"RECIPE.json")
    def tensor(df):
        f=df.rename_axis("timestamp").reset_index()
        rec=refit_train_scaler(spec,df.loc["2020":"2024"].rename_axis("timestamp").reset_index())
        return rec,FrozenRecipeInputs.from_frame(rec,f)
    old,ox=tensor(frame);rec,nx=tensor(new)
    if old["scaler"]!=read(data/"scaler-manifest.json")["scaler"]:raise ValueError("wrong parent scaler")
    checked(data/"H8.npz",read(data/"SUPPORT.json")["original_h8_sha256"])
    with np.load(data/"H8.npz") as z,np.load(data/"mask.npz") as m:
        good=~m["affected"];np.testing.assert_array_equal(z["time"],m["time"])
        t=z["time"][good];slots=z["slots"][good];x=z["windows"][good]
    parts={}
    for name,xx in (("parent",ox),("candidate",nx)):
        i=xx.row_ts_ns.searchsorted(t);np.testing.assert_array_equal(xx.row_ts_ns[i],t)
        np.testing.assert_array_equal(xx.slot_ts_ns[i],slots)
        parts[name]=xx.windows[i]
    np.testing.assert_array_equal(parts["parent"],x)
    xx=parts["candidate"]
    other=[i for i,n in enumerate(spec["list"]["columns"]) if n not in changed]
    np.testing.assert_array_equal(x[:,:,other],xx[:,:,other])
    bad=np.any(~np.isclose(frame[changed],expected[changed],atol=1e-9,rtol=0),axis=1)
    exposed=np.isin(slots,frame.index.as_unit("ns").asi8[bad]+3600000000000).any(1)
    stats={}
    for name,m in (("prefix",t<FIT),("common",(t>=FIT)&(t<MON)),("monitor",t>=MON)):
        stats[name]=dict(windows=int(m.sum()),raw_clock_affected=int(exposed[m].sum()),
            scaled_tensor_changed=int(np.any(x[m]!=xx[m],axis=(1,2)).sum()),candidate_sha256=digest(xx[m]))
    publish(out/"recipe.json",rec)
    publish(out/"IMPACT.json",dict(scope="isolated corrected research candidate; not admitted or trained",
        columns=changed,other_columns_exact=len(other),source_panel=audit["panel_sha256"],panel_sha256=file_sha(panel),
        recipe=key(rec),original_scaler=key(old["scaler"]),new_scaler=key(rec["scaler"]),stats=stats))


if __name__=="__main__":run(*map(Path,sys.argv[1:]))
