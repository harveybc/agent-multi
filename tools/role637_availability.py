"""Public per-column retrospective vs contemporaneous evidence; no training or imputation."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from tools.role619_pit_inputs import LEARNED
from tools.role633_strict import PINS
from tools.role620_h4_manifest import ROOT,checked,read,digest
from tools.role635_folds import publish

DOC=ROOT/"docs/work_plan"
CLOCK=["cal.utc_session_europe","cal.london_hod_sin","cal.london_hod_cos",
       "ev.tokyo_fix.hours_since","ev.tokyo_fix.hours_to","ev.london_fix.hours_to","ev.ny_cut.hours_to"]
SESSION="px.hours_since_session_open"


def wall(index):
    """Calendar arithmetic on local dates, not 24 elapsed hours over a DST transition."""
    h=np.asarray(index.tz_convert("Europe/London").hour)
    out={CLOCK[0]:((index.hour>=7)&(index.hour<13)).astype(float),
         CLOCK[1]:np.sin(2*np.pi*h/24),CLOCK[2]:np.cos(2*np.pi*h/24)}
    decision=index+pd.Timedelta(hours=1)
    for name,tz,offset in (("tokyo_fix","Asia/Tokyo","9h55m"),("london_fix","Europe/London","16h"),("ny_cut","America/New_York","10h")):
        local=decision.tz_convert(tz).tz_localize(None)
        today=local.normalize()+pd.Timedelta(offset)
        prev=today-pd.to_timedelta((local<today).astype(int),unit="D")
        nxt=prev+pd.Timedelta(days=1)
        out[f"ev.{name}.hours_to"]=(nxt.tz_localize(tz)-decision)/pd.Timedelta(hours=1)
        if name=="tokyo_fix":out["ev.tokyo_fix.hours_since"]=(decision-prev.tz_localize(tz))/pd.Timedelta(hours=1)
    return pd.DataFrame(out,index=index)[CLOCK]


def audit(data,prefix,store):
    a=read(DOC/"619_pit_inputs/RESULT.json");receipts=read(DOC/"625_epoch_barrier/RECEIPTS.json")
    for f,h in PINS.items():checked(data/f,h)
    names=read(data/"RECIPE.json")["list"]["columns"]
    if len(set(names))!=61 or not a["replay56_pass"] or set(LEARNED)!=set(a["repaired_columns"]):
        raise ValueError("unverified panel")
    checked(prefix,a["source_hashes"]["FEATURES.parquet"]);checked(store,a["source_hashes"]["store"])
    f=pd.concat([pd.read_parquet(prefix,columns=CLOCK),pd.read_parquet(store,columns=["timestamp",*CLOCK]).set_index("timestamp")])
    if not f.index.is_unique or not f.index.is_monotonic_increasing or len(f)!=a["rows"]:raise ValueError("wrong index")
    support=read(data/"SUPPORT.json");checked(data/"H8.npz",support["original_h8_sha256"])
    with np.load(data/"H8.npz") as z,np.load(data/"mask.npz") as m:
        np.testing.assert_array_equal(z["time"],m["time"])
        good=~m["affected"];slots=np.unique(z["slots"][good])
        if digest(z["time"][good])!=read(data/"strict-labels/LABELS.json")["clock_sha256"]:raise ValueError("strict clock mismatch")
    expected=wall(f.index);rows=[];uses=f.index.as_unit("ns").asi8
    # slots are bar-availability timestamps, not integer row numbers.
    slotmask=np.isin(uses+3600000000000,slots)
    if int(slotmask.sum())!=len(slots):raise ValueError("unmapped strict slot")
    for name in names:
        if name in CLOCK:
            bad=~np.isclose(expected[name],f[name],atol=1e-9,rtol=0)
            rows.append(dict(feature=name,dependency="deterministic_clock",economic_value_receipt="not_required",
                             wall_time_mismatches=int(bad.sum()),mismatches_in_strict_slots=int((bad&slotmask).sum())))
        elif name==SESSION:rows.append(dict(feature=name,dependency="closure_calendar",economic_value_receipt="publication_vintage_not_proven"))
        elif name in LEARNED:rows.append(dict(feature=name,dependency="causal_price_plus_pre2016_fit",economic_value_receipt="bar_close_proxy_only"))
        else:rows.append(dict(feature=name,dependency="eurusd_bid_history",economic_value_receipt="bar_close_proxy_only"))
    return dict(scope="strict retrospective closed-bar clock; not contemporaneous feed certification",
                features=rows,original_receipt_proven=receipts["original_receipt_proven"],
                receipt_inventory_files=sum(receipts["scanned_files"].values()),strict_slot_bar_count=len(slots),
                archived_rows_checked=len(f),strict_windows={k:v["strict_kept"] for k,v in support["stats"].items()},
                opportunity_gate="four FX crosses plus calendar; not additional neural inputs",
                live_availability_certified=False)


if __name__=="__main__":
    dest,data,prefix,store=map(Path,sys.argv[1:])
    publish(dest,audit(data,prefix,store))
