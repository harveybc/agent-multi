"""Non-governing D1 audit of the pre-pruning features, through the 2024 monitor only."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from tools.audit_g3_producers import TECHNICAL, load_external, producers, rebuild, perturb_external_after
from tools.role620_h4_manifest import checked, read, ROOT
from tools.role641_components import save_json

STATE = Path.home()/".local/state/agent-multi"
ARCHIVE = STATE/"641-components/latest"
DATA = Path("/var/tmp/sac70-warm-v3-20261108/data")
SPEC = Path.home()/".local/share/agent-multi/g3-producers354-20261114-r6/SPEC.json"
END = pd.Timestamp("2024-12-30", tz="UTC")
HOUR = pd.Timedelta(hours=1)
URL = "https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalSpecialAnnouncements/index.htm"


def since(index, zone, hour):
    close=(index+HOUR).tz_convert(zone)
    naive=close.tz_localize(None)
    today=naive.normalize()+pd.Timedelta(hours=hour)
    previous=today-pd.to_timedelta((naive<today).astype(int),unit="D")
    return np.asarray((close-previous.tz_localize(zone))/HOUR)


def differences(a,b):
    if not a.index.equals(b.index) or not a.columns.equals(b.columns):
        raise ValueError("different axes")
    return dict(zip(a.columns,(~np.isclose(a,b,atol=1e-9,rtol=0,equal_nan=True)).sum(axis=0).tolist()))


def activity_lookahead(bundle, count):
    """Use the actual row-to-estimator dispatch, including fallback to the full fit."""
    clock=np.asarray(bundle["times_ns"])
    if len(clock)<count or not np.all(np.diff(clock)>0):
        raise ValueError("activity time grid")
    def indices(values):
        ix=np.asarray(values)
        if (ix.ndim!=1 or ix.dtype.kind not in "iu" or not ix.size or
                ix.min()<0 or ix.max()>=len(clock)):
            raise ValueError("invalid activity row")
        return ix
    if count<0 or len(bundle["fit_rows"])!=1+len(bundle["prediction_rows"]):
        raise ValueError("activity estimator count")
    last_fit=np.array([clock[np.max(indices(ix))] for ix in bundle["fit_rows"]])
    owner=np.zeros(len(clock),int)
    for i,rows in enumerate(bundle["prediction_rows"],1):
        rows=indices(rows)
        if len(set(rows))!=len(rows) or (owner[rows]!=0).any():
            raise ValueError("overlapping OOF assignment")
        owner[rows]=i
    return last_fit[owner[:count]]>clock[:count]


def job(kind):
    x=FRAME
    ex=EX
    cut=pd.Timestamp("2023-01-01",tz="UTC")
    if kind=="prefix":
        x=x.loc[x.index<cut]
    if kind=="perturbed":
        x=x.copy()
        x.loc[x.index>=cut] *= 1.2
        ex=perturb_external_after(ex,cut)
    return rebuild(x, NAMES, SCOPE, CLOSURES, LD, external=ex,
        technical_columns=(*TECHNICAL,"RSI","Stochastic_K","WilliamsR","ROC","price_minus_ema","hod_sin","hod_cos"))


def audit(dest):
    global FRAME, EX, NAMES, SCOPE, CLOSURES, LD
    dest.mkdir(parents=True,exist_ok=False)
    src=read(ROOT/"docs/work_plan/619_pit_inputs/RESULT.json")["source_hashes"]
    checked(SPEC,src["spec"])
    spec=read(SPEC);w=spec["producer_settings"]
    old=w["factor_state"];w["factor_state"]="/var/tmp/lts-mt5-startup-20261112/app/forward_pool/FX_F1_STATE.json"
    for filename,expected in spec["pins"].items():
        checked(w["factor_state"] if filename==old else filename,expected)
    parent=Path("/var/tmp/two-pass-mask-selection-20261102/SPEC.private.json")
    checked(parent,"f33b3ee7d8beb3eea6fe30fffc59a4124acee6b48b932897f29e7f057d8cbf5b")
    rec=read(Path("/var/tmp/role638.dst-01/recipe.json"))
    from tools.role633_strict import key
    if key(rec)!=read(ROOT/"docs/work_plan/637_restore_availability/IMPACT.json")["recipe"]:
        raise ValueError("different current recipe")
    NAMES=[c for c in read(parent)["dataset"]["features"] if c not in rec["list"]["columns"]]
    if NAMES!=read(ARCHIVE/"selection_review.json")["candidate_reentries"] or len(NAMES)!=59:
        raise ValueError("different parent-minus-current pool")
    LD=producers(spec)
    spec["train_end"]=END.isoformat()
    EX=load_external(spec);SCOPE=read(Path(w["scope"]));CLOSURES=read(Path(spec["closures"]))
    raw=pd.read_parquet(w["bars"],filters=[("available_at","<",END)]).set_index("timestamp")
    if not (raw.available_at==raw.index+HOUR).all():raise ValueError("bar availability")
    FRAME=raw[["BidOpen","BidHigh","BidLow","BidClose"]].set_axis(["OPEN","HIGH","LOW","CLOSE"],axis=1)
    f=EX["factor"]
    r=pd.concat({k:EX["cross"].one_hour_returns(EX["fx"][k]) for k in f["columns"]},axis=1,join="inner")
    r=r[(r.index>=pd.Timestamp(f["fit_start"],tz="UTC")) & (r.index<FRAME.index[0])]
    ext_manifest=Path("/var/tmp/features-candidates/eurusd_h1_cross_asset_r4/MANIFEST.json")
    checked(ext_manifest,"afc8f98bd02751e2f263de396a5dec1ae3025f313df77d696e7e40bda42c315d")
    EX["factor_slope"]=(float(np.nanstd(EX["cross"].pca_apply(r,f).f1)),read(ext_manifest)["factor_info"]["fx_f1_q"])
    checked(DATA/"store.parquet",src["store"])
    old=pd.read_parquet(DATA/"store.parquet",columns=["timestamp",*NAMES],
                        filters=[("timestamp","<",END-HOUR)]).set_index("timestamp")
    with ProcessPoolExecutor(max_workers=3,mp_context=get_context("fork")) as pool:
        full,short,future=pool.map(job,("full","prefix","perturbed"))
    if not (future.loc["2023":,"CLOSE@diff"]!=full.loc["2023":,"CLOSE@diff"]).any():
        raise ValueError("missing positive perturbation")
    archive= differences(old,full)
    prefix=differences(short,full.loc[short.index]); perturb=differences(short,future.loc[short.index])
    corrected=full.copy()
    for c,zone,hour in [("ev.london_fix.hours_since","Europe/London",16),("ev.ny_cut.hours_since","America/New_York",10)]:
        corrected[c]=since(full.index,zone,hour)
    clock= differences(full,corrected)
    reportweek=pd.Timestamp("2023-01-31"); cot=EX["cross"].cot_features(EX["cot"])
    value=cot.loc[reportweek,"cot.eur.net_long"]
    assumed=EX["cross"].cot_available([reportweek],spec["external"]["config"]["params"]["release_offset_hours"]["cot"])[0]
    # Conservative lower bound, not a guessed intraday release time. Stop at the next scheduled report.
    close=old.index+HOUR
    eligible=(close>=assumed)&(close<min(assumed+pd.Timedelta(days=7),pd.Timestamp("2023-02-24",tz="UTC")))
    contradict=int(np.sum(old.loc[eligible,"cot.eur.net_long"].to_numpy()==value))
    if not contradict or value==cot.loc["2023-01-24","cot.eur.net_long"]:raise ValueError("no COT witness")
    bundle=EX["activity"]
    np.testing.assert_array_equal(bundle["times_ns"][:len(old)],old.index.as_unit("ns").asi8)
    late=activity_lookahead(bundle,len(old))
    activity_future=int((late & np.isfinite(old["act.p_hit"])).sum())
    statuses={}
    for c in NAMES:
        if c.startswith("cot."): reason="release_clock_contradicted"
        elif c=="act.p_hit": reason="future_fit_rows_verified" if activity_future else "label_maturity_not_verified"
        elif c.startswith("dly."): reason="release_and_vintage_not_verified"
        elif c.startswith(("fac.","wv.usd.","hb.eur.")):reason="cross_source_timing_not_verified"
        elif archive[c] or prefix[c] or perturb[c]:reason="numerical_replay_discrepancy"
        elif clock[c]:reason="historical_wall_clock_correction_required"
        else:reason="closed_bar_replay_only"
        statuses[c]=dict(disposition=reason,archive_mismatch=archive[c],prefix_mismatch=prefix[c],
                         perturb_mismatch=perturb[c],wall_clock_changes=clock[c])
    corrected[[c for c in NAMES if c.startswith("ev.")]].to_parquet(dest/"event_clock_candidate.parquet")
    save_json(dest/"PIT.json",dict(scope="retrospective research only",features=statuses,
            archive_start=str(full.index[0]),archive_end=str(full.index[-1]),cut="2023-01-01",
            cot=dict(source=URL,asof=str(reportweek.date()),scheduled=str(assumed),published_date="2023-02-24",
                     early_rows=contradict),activity_future_fit_rows=activity_future,
            release_120=False,base61_changed=False))


if __name__=="__main__":audit(Path(sys.argv[1]))
