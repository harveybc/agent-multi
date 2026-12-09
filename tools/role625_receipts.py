"""Bounded, read-only discovery of receipt/vintage metadata, not an availability certificate."""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow.parquet as pq


def keys(obj):
    if isinstance(obj,dict):
        for k,v in obj.items():
            yield k
            yield from keys(v)
    elif isinstance(obj,list):
        for item in obj: yield from keys(item)


def scan(root):
    counts,fields=Counter(),{}
    for p in sorted(root.rglob("*")):
        typ=p.suffix.lower()
        if not p.is_file() or typ not in (".json",".parquet",".duckdb",".csv"): continue
        if typ==".parquet": cols=pq.read_schema(p).names
        elif typ==".json": cols=keys(json.loads(p.read_bytes()))
        elif typ==".csv":
            with p.open(encoding="utf-8-sig") as f: cols=next(csv.reader(f),[])
        else:
            with duckdb.connect(str(p),read_only=True) as db:
                cols=[r[0] for r in db.execute("SELECT DISTINCT column_name FROM information_schema.columns").fetchall()]
        matches=sorted({k for k in cols if re.search(
            r"receiv|receipt|arriv|ingest|retriev|download|vintage|available.at|as.of|publish|release|first.seen|observed.at|collect.*(utc|time)",k,re.I)})
        counts[typ]+=1
        if matches: fields[str(p.relative_to(root))]=matches
    fxcm={}
    for symbol in ("eurusd","gbpusd","audusd","usdchf","usdjpy"):
        rows=at_close=files=0
        for year in range(2020,2025):
            p=root/"fxcm-native-hourly-bid"/str(year)/symbol/f"{year}-1h.parquet"
            if p.is_file():
                data=pd.read_parquet(p,columns=["timestamp","available_at"])
                rows+=len(data); files+=1
                at_close+=int((data.available_at-data.timestamp==pd.Timedelta(hours=1)).sum())
        fxcm[symbol]=dict(year_files=files,rows=rows,available_at_exactly_bar_close=at_close)
    return dict(scanned_files=dict(counts),field_names=fields,fxcm_h1_2020_2024=fxcm,
                scope="archive metadata names only; not payloads of compressed source packages",
                original_receipt_proven=False)


if __name__=="__main__":
    with Path(sys.argv[2]).open("x") as f:
        json.dump(scan(Path(sys.argv[1])),f,indent=2)
