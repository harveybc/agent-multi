"""Collect FXCM indicative bid/ask minutes for the 509 development dates only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
from pathlib import Path
import time

import numpy as np
import pandas as pd
import requests


def fetch(job):
    root, asset, year, week = job
    file = root / f"{asset}-{year}-{week}.csv.gz"
    url = f"https://candledata.fxcorporate.com/m1/{asset}/{year}/{week}.csv.gz"
    for attempt in range(4):
        try:
            if file.exists():
                data = file.read_bytes()
            else:
                response = requests.get(url, timeout=30)
                if response.status_code in (404, 403):
                    return dict(asset=asset, year=year, week=week, status=response.status_code)
                response.raise_for_status()
                data = response.content
            if b"BidOpen" not in gzip.decompress(data)[:110]:
                raise ValueError(url)
            if not file.exists():
                tmp = file.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(file)
            return dict(asset=asset, year=year, week=week, status=200,
                        sha256=hashlib.sha256(data).hexdigest())
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("cache", type=Path)
    a = p.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    jobs = []
    for asset in ("NZDUSD", "USDCHF", "USDJPY"):
        with np.load(a.bundle / (asset.lower()+".npz")) as z:
            first = pd.Timestamp(z["ts"][z["input_ok"]].min(), tz="UTC")
            assert pd.Timestamp(z["ts"].max(), tz="UTC").year == 2023
        for year in range(first.year, 2024):
            for week in range(max(1,first.isocalendar().week-1) if year == first.year else 1,54):
                jobs.append((a.cache,asset,year,week))
    with ThreadPoolExecutor(10) as pool:
        manifest = pd.DataFrame(pool.map(fetch,jobs))
    manifest.to_csv(a.cache/"manifest.csv",index=False)
    print(manifest.groupby(["asset","status"]).size())


if __name__ == "__main__":
    main()
