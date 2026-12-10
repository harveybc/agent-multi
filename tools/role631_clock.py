"""Independently witness exceptional archived bar times, without filling inputs."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

import pandas as pd
import requests
from tools.role628_h8 import ROOT,read,checked


def witness(job):
    key,stamp,native,halves,survivor,cache=job
    t=pd.Timestamp(stamp);y=t.year;w=(t+pd.Timedelta(days=1)).isocalendar().week
    row=dict(asset=key,utc=stamp,local_ohlc=native,m30_present=halves,
             local_h1_equals_only_present_half=native==survivor,references={})
    for interval in ("H1","m1"):
        attempts=[]
        for week in dict.fromkeys([w,t.isocalendar().week,w+1,w-1]):
            url=f"https://candledata.fxcorporate.com/{interval}/{key.upper()}/{y}/{week}.csv.gz"
            fn=cache/f"{key}-{y}-{week}-{interval}.gz"
            sources=[fn]
            if interval=="H1":
                sources.extend([Path(f"/var/tmp/role508-h1/{key}-{y}-{week}.csv.gz"),
                    Path(f"/mnt/windows/experiment-logs/i6dmo/data-recovery-20261018/fxcm-native-hourly-bid/{y}/{key}/{y}-{week:02}.H1.csv.gz")])
            else: sources.append(Path(f"/var/tmp/role511-quotes/{key.upper()}-{y}-{week}.csv.gz"))
            found=next((p for p in sources if p.is_file()),None)
            if found: raw=found.read_bytes()
            else:
                try:
                    resp=requests.get(url,timeout=(5,10));resp.raise_for_status()
                    raw=resp.content
                    if raw[:2]!=b"\x1f\x8b": raise ValueError("not gzip")
                    fn.write_bytes(raw)
                except (requests.RequestException,ValueError) as e:
                    attempts.append(dict(url=url,error=str(e)));continue
            frame=pd.read_csv(BytesIO(gzip.decompress(raw)))
            ix=pd.to_datetime(frame.DateTime,format="%m/%d/%Y %H:%M:%S.%f",utc=True)
            sel=frame[(ix>=t)&(ix<t+pd.Timedelta(hours=1))].copy()
            if sel.empty:
                attempts.append(dict(url=url,error="no rows for hour"));continue
            seen=pd.DatetimeIndex(ix[sel.index])
            if not seen.is_unique or not seen.is_monotonic_increasing: raise ValueError("bad archive timestamps")
            prices=[sel.BidOpen.iloc[0],sel.BidHigh.max(),sel.BidLow.min(),sel.BidClose.iloc[-1]]
            row["references"][interval]=dict(url=url,sha256=hashlib.sha256(raw).hexdigest(),
                rows=len(sel),first=str(seen[0]),last=str(seen[-1]),half_counts=[int(sum(seen.minute<30)),int(sum(seen.minute>=30))],
                bid=prices,max_delta_pips=round(max(abs(a-b) for a,b in zip(prices,native))/(.01 if key=="usdjpy" else .0001),5))
            break
        else: row["references"][interval]=dict(attempts=attempts)
    return row


def audit(out):
    cache=out/"quotes";cache.mkdir(exist_ok=True)
    specpath=Path.home()/".local/share/agent-multi/g3-producers354-20261114-r6/SPEC.json"
    checked(specpath,read(ROOT/"docs/work_plan/619_pit_inputs/RESULT.json")["source_hashes"]["spec"])
    spec=read(specpath); old=read(ROOT/"docs/work_plan/630_paired_wiring/CLOCK.json")
    jobs=[]
    for k,views in old["legs"].items():
        path=Path(spec["external"]["paths"]["fx"][k]);checked(path,spec["pins"][str(path)])
        m30=path.with_name(k.upper()+"_M30.parquet")
        checked(m30,read(ROOT/"docs/work_plan/624_continuation/INPUTS.json")["legs"][k]["m30_sha256"])
        h=pd.read_parquet(path).set_index("timestamp")
        m=pd.read_parquet(m30).set_index("Time")
        for t in sorted({s for v in views.values() for s in v["exceptional_bar_starts"]}):
            ts=pd.Timestamp(t)
            halves=[bool(m.reindex([ts+pd.Timedelta(minutes=n)])[["Open","High","Low","Close"]].notna().all(axis=None)) for n in (0,30)]
            if sum(halves)!=1: raise ValueError("expected exactly one local M30")
            survivor=m.loc[ts+pd.Timedelta(minutes=30*halves.index(True)),["Open","High","Low","Close"]].tolist()
            jobs.append((k,t,h.loc[ts,["open","high","low","close"]].tolist(),halves,survivor,cache))
    with ThreadPoolExecutor(8) as pool: rows=list(pool.map(witness,jobs))
    (out/"CLOCK.json").write_text(json.dumps(dict(scope="independent event-time only",receipt_time_certified=False,
        original_archive_unmodified=True,rows=rows),indent=2,allow_nan=False)+"\n")


if __name__=="__main__": audit(Path(sys.argv[1]))
