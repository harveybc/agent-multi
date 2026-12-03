"""Replay 546 inputs from the original OHLC, independently check clock and scaler."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role507_prefix import module, sha
from tools.role508_clock import H, align, session

ROOT = Path(__file__).resolve().parents[1]/"docs/work_plan"
OUT = ROOT/"547_price_clock_scale"
E = ROOT/"508_corrected_clock"
BASE = Path.home()/".local/share/agent-multi"


def independent_z(frame, minimum):
    prior = frame.astype(float).shift(1).expanding(min_periods=minimum)
    sd = prior.std(ddof=0)
    return ((frame-prior.mean())/sd.mask(sd<1e-12,1)).to_numpy(dtype=np.float32)


def indicators(raw,w22,w23,cols):
    parts = {"technical":w22.compute_technical(raw), "emd":w23.compute_emd_proxy(raw)[0],
             "fracdiff":w23.compute_fracdiff(raw)[0],"hilbert":w23.compute_hilbert_features(raw,"1h")[0]}
    for v in parts.values():
        np.testing.assert_array_equal(raw.timestamp,v.timestamp)
    return pd.concat([v.drop(columns="timestamp").add_prefix(k+".") for k,v in parts.items()],axis=1)[cols]


def external(cache,opens,raw,rawix,years):
    refs = pd.read_csv(E/"references.csv").query("asset=='usdjpy' and 2021<=year<=2022")
    parts = []
    for v in refs.itertuples():
        p = cache/f"usdjpy-{v.year}-{v.week}.csv.gz"
        assert sha(p)==v.sha256
        parts.append(pd.read_csv(p,usecols=["DateTime","BidOpen","BidClose"]))
    q = pd.concat(parts)
    q.index = pd.to_datetime(q.DateTime,format="%m/%d/%Y %H:%M:%S.%f",utc=True)
    assert q.index.is_unique
    body = q.BidClose-q.BidOpen
    results = []
    for year in (2021,2022):
        at = opens[years==year]
        src = raw.iloc[rawix[years==year]]
        tbl = pd.DataFrame({str(i):body.reindex(at+i*H).to_numpy() for i in (-1,0,1)})
        tbl["source"] = (src.close-src.open).to_numpy()
        tbl["close_delta"] = src.close.to_numpy()-q.BidClose.reindex(at).to_numpy()
        ok = tbl.dropna()
        corr = ok.corr()["source"]
        results.append(dict(year=year,n=len(at),common=len(ok),coverage=len(ok)/len(at),
            r=corr["0"],early=corr["-1"],late=corr["1"],median_abs_close_diff=ok.close_delta.abs().median(),
            passed=bool(len(ok)>=.95*len(at) and corr["0"]>.97 and corr["0"]-max(corr["-1"],corr["1"])>.2)))
    return results


def main(lake,builder,cache,out):
    out.mkdir(exist_ok=True,parents=True)
    src = lake/"market_data/forex/g10/usdjpy/1h.parquet"
    dataset = BASE/"datasets/option3-clock-v2-508/usdjpy.npz"
    recipe = BASE/"experiments/512-usdjpy/recipe.json"
    hashes = dict(line.strip().split()[::-1] for line in (ROOT/"507_prefix/source_hashes.txt").read_text().splitlines())
    paths = [builder,*[lake/"_scripts/workers"/name for name in hashes if name.startswith("stage")]]
    for p in paths:
        assert sha(p)==hashes[p.name]
    assert {sha(src)}==set(pd.read_csv(E/"months.csv").query("asset=='usdjpy'").source_sha256)
    assert sha(dataset)==next(v["file_sha256"] for v in json.loads((E/"bundle.json").read_text())["assets"] if v["asset"]=="usdjpy")
    assert sha(recipe)==json.loads((ROOT/"523_encoder_export/result.json").read_text())["recipe_sha256"]
    b,w22,w23 = map(module,paths)
    w23.sampled_positions=lambda n,window,step:range(window,n+1,step)
    rec = json.loads(recipe.read_text())
    cols = rec["list"]["columns"]
    assert cols==rec["scaler"]["features"] and not any(rec["scaler"]["mean"]) and set(rec["scaler"]["std"])=={1}
    raw = pd.read_parquet(src,filters=[("datetime","<",pd.Timestamp("2023",tz="UTC"))]).rename(columns={"datetime":"timestamp"})
    nominal = pd.DatetimeIndex(raw.timestamp)
    assert nominal.is_unique and nominal.is_monotonic_increasing and np.isfinite(raw.close).all()
    physical = align(nominal)+H
    use = session(physical)&(physical.year>=2016)&(physical.year<=2022)
    ts = physical[use].as_unit("ns")
    feat = indicators(raw,w22,w23,cols)
    rawf = feat[use].astype(float)
    z = b.expanding_z(rawf.to_numpy(),2000)
    indep = independent_z(rawf,2000)
    f = pd.read_csv(ROOT/"539_target_pair/labelled.csv.gz",usecols=["t","ix","year"])
    assert len(f)==7004 and f.year.max()==2022
    ix = f.ix.to_numpy()
    np.testing.assert_array_equal(ts.asi8[ix],f.t.to_numpy()*10**9)
    slots = ix[:,None]+np.arange(-24,1,2)
    np.testing.assert_array_equal(ts.asi8[slots],ts.asi8[ix,None]+H.value*np.arange(-24,1,2))
    with np.load(dataset) as d:
        np.testing.assert_array_equal(d["source_bar_open_nominal_ns"][:len(ts)],nominal[use].as_unit("ns").asi8)
        np.testing.assert_array_equal(d["ts"][:len(ts)],ts.asi8)
        assert d["input_ok"][ix].all()
        actual = d["windows"][ix][:,:,[d["names"].tolist().index(k) for k in cols]]
    rebuilt = z[slots]
    independent_diff = abs(indep[slots].astype(float)-actual)
    cutoff = np.flatnonzero(physical.year==2021)[-1]+1
    subset = indicators(raw.iloc[:cutoff],w22,w23,cols)
    used21 = np.unique(np.flatnonzero(use)[slots[f.year==2021]])
    np.testing.assert_array_equal(subset.iloc[used21],feat.iloc[used21])
    np.testing.assert_array_equal(b.expanding_z(subset[use[:cutoff]].to_numpy(dtype=float),2000)[slots[f.year==2021]],rebuilt[f.year==2021])
    final = np.flatnonzero(use)[ix]
    clock = external(cache,ts[ix]-H,raw,final,f.year.to_numpy())
    prices = raw.close.to_numpy()[use][slots]
    metrics = []
    for j,col in enumerate(["price.close",*cols]):
        v = prices if j==0 else rawf.iloc[:,j-1].to_numpy()[slots]
        train,val = v[f.year<2022],v[f.year==2022]
        count = lambda a,b: int(((b<a.min(0))|(b>a.max(0))).any(1).sum())
        row = dict(feature=col,train_min=train.min(),train_max=train.max(),monitor_min=val.min(),
                   monitor_max=val.max(),raw_out=count(train,val))
        if j:
            zi = actual[:,:,j-1]
            zr = rebuilt[:,:,j-1]
            series = rawf.iloc[:,j-1].to_numpy().astype("<f4")
            series[np.isnan(series)] = np.float32(np.nan)
            row["before_z_sha256"] = hashlib.sha256(series.tobytes()).hexdigest()
            row.update(z_out=count(zi[f.year<2022],zi[f.year==2022]),replay_z_out=count(zr[f.year<2022],zr[f.year==2022]),
                       replay_mismatch=int((zi!=zr).sum()),max_replay_diff=abs(zi-zr).max(),
                       max_independent_diff=independent_diff[:,:,j-1].max())
        metrics.append(row)
    m = pd.DataFrame(metrics)
    old = pd.read_csv(ROOT/"546_stage_shift/features.csv").query("reference_end==2021").set_index("feature")
    np.testing.assert_array_equal(m.set_index("feature").loc[cols,"z_out"],old.loc[cols,"n_hit"])
    m.to_csv(out/"feature_replay.csv",index=False)
    pd.DataFrame(clock).to_csv(out/"clock.csv",index=False)
    evidence = dict(rows=len(ix),slots_per_row=13,columns=len(cols),values=int(actual.size),
        exact_mismatches=int((actual!=rebuilt).sum()),max_independent_diff=independent_diff.max(),
        above_tolerance=int((independent_diff>1e-5).sum()),prefix_rows=int((f.year==2021).sum()),
        prefix_values=int(actual[f.year==2021].size),clock_pass=all(v["passed"] for v in clock),
        raw_sha=sha(src),recipe_sha=sha(recipe),npz_sha=sha(dataset),producer_hashes=hashes,
        pandas=pd.__version__,numpy=np.__version__,max_replay_diff=float(abs(actual-rebuilt).max()),
        fracdiff_d04_taps=len(w23.fracdiff_weights(.4)),fracdiff_d04_dc=float(w23.fracdiff_weights(.4).sum()))
    (out/"result.json").write_text(json.dumps(evidence,indent=2)+"\n")
    if not (evidence["clock_pass"] and np.isfinite(independent_diff).all()
            and not evidence["above_tolerance"] and not evidence["exact_mismatches"]):
        raise ValueError(f"Replay gate failed; see {out/'result.json'}")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("lake","builder","cache"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--out",type=Path,default=OUT)
    main(**vars(p.parse_args()))
