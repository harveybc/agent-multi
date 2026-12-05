"""Inventory the historical prefix under the original USDJPY 539 contract."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role539_target_pair import BASE, CAL, ROOT, allowed, prices, sha

OUT = ROOT/"567_real_prefix"


def disjoint(origins, exits):
    count, last = 0, -np.inf
    for t, end in zip(origins, exits, strict=True):
        assert end > t+60
        if t+60 > last:
            count, last = count+1, end
    return count


def continuous(times, idx):
    offsets = np.arange(-24,1,2)
    if (idx<24).any():
        raise ValueError("window missing its start")
    return (times[idx[:,None]+offsets] == times[idx,None]+3600*offsets).all(axis=1)


def main(arrays):
    prev = json.loads((ROOT/"547_price_clock_scale/result.json").read_text())
    packet = BASE/"datasets/option3-clock-v2-508/usdjpy.npz"
    recipe = BASE/"experiments/512-usdjpy/recipe.json"
    assert sha(packet)==prev["npz_sha"] and sha(recipe)==prev["recipe_sha"]
    assert sha(CAL)=="71078e8f9a95c4438405a9fa3dafdffdc0f44183bbf27ba828168c18065e8350"
    tag = ROOT/"539_target_pair/labelled.csv.gz"
    assert sha(tag)=="fec10b24e1cd545f8053707d103084664f0baa7d9068267ed6eba5310cace76e"
    ref = pd.read_csv(tag,float_precision="round_trip").query("year<2022").reset_index(drop=True)
    names = json.loads(recipe.read_text())["list"]["columns"]
    assert len(set(names))==len(names)==66
    with np.load(packet) as a:
        times = pd.to_datetime(a["ts"],unit="ns",utc=True)
        assert times.min().year==2016 and times.is_unique and times.is_monotonic_increasing
        t = times.as_unit("s").asi8
        pos = [a["names"].tolist().index(n) for n in names]
        x = a["windows"][:,:,pos]
        ok, target = a["input_ok"].astype(bool),a["y"].reshape(-1)
    clock = allowed(times)
    summaries, books = [], []
    for yr in range(2014,2022):
        slots = times.year==yr
        ids = np.flatnonzero(slots & clock & ok)
        row = dict(year=yr,packet=int(slots.sum()),calendar=int((slots&clock).sum()),input_ok=len(ids))
        if not slots.any():
            summaries.append(dict(**row,status="outside_verified_packet",usable=0))
            continue
        mask = continuous(t,ids) & np.isfinite(x[ids]).all(axis=(1,2))
        assert mask.all(), "input_ok mismatch with causal window"
        ids = ids[np.isfinite(target[ids])]
        tab = pd.DataFrame(dict(t=t[ids],year=yr,ix=ids,season_y=target[ids]))
        qs = prices(tab,yr)
        good = qs.loc[qs.usable].copy()
        assert np.isfinite(good[["buy","sell","b0","a0","b1","a1","exit"]]).all().all()
        dt = pd.to_datetime(good.t,unit="s",utc=True)
        summaries.append(dict(**row,status="verified",continuous_finite=int(mask.sum()),
            seasonal=len(tab),entry_quote=int(qs.fill.sum()),usable=len(good),
            first=dt.min().isoformat(),last=dt.max().isoformat(),weeks=dt.dt.strftime("%G-W%V").nunique(),
            disjoint=disjoint(good.t,good.exit)))
        books.append(good)
    joined = pd.concat(books,ignore_index=True)
    old = joined.query("year>=2018").reset_index(drop=True)
    assert len(old)==len(ref)==5600 and joined.t.is_unique
    np.testing.assert_array_equal(old.season_y,ref.season_y.astype(target.dtype))
    for col in ("ix","t","exit","buy","sell","b0","a0","b1","a1"):
        np.testing.assert_array_equal(old[col],ref[col])
    with np.load(arrays) as a:
        original = a["original"]
        assert hashlib.sha256(original.tobytes()).hexdigest()==json.loads(
            (ROOT/"548_relative_refit/original/receipt.json").read_text())["tensor"]
        np.testing.assert_array_equal(x[old.ix],original[:len(old)])
    prefix = joined.query("year<2018")
    assert prefix.exit.max()<old.t.min()
    prefix.to_csv(OUT/"real_prefix.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(summaries).to_csv(OUT/"coverage.csv",index=False)
    (OUT/"receipt.json").write_text(json.dumps(dict(packet=sha(packet),recipe=sha(recipe),
        columns=names,label_reference=sha(tag),quote_manifest=sha(ROOT/"511_paired/quote_manifest.csv"),
        prefix_rows=len(prefix),prefix_tensor_sha256=hashlib.sha256(x[prefix.ix].tobytes()).hexdigest(),
        original_rows=len(old),reconciled_input_values=int(x[old.ix].size),
        prefix_ledger=sha(OUT/"real_prefix.csv.gz")),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arrays",type=Path)
    main(p.parse_args().arrays)
