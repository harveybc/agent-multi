"""Cache and fingerprint indicative FXCM bid/ask minute bars; never redistribute quotes."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import gzip
import hashlib
from pathlib import Path
import time
import pandas as pd
import requests


def get(job):
    cache,asset,week=job
    path=cache/f'{asset}-{week}.csv.gz'
    url=f'https://candledata.fxcorporate.com/m1/{asset}/2023/{week}.csv.gz'
    if not path.exists():
        for attempt in range(3):
            try:
                r=requests.get(url,timeout=20);r.raise_for_status()
                if b'BidOpen' not in gzip.decompress(r.content).splitlines()[0]:raise ValueError(url)
                path.write_bytes(r.content);break
            except requests.RequestException:
                if attempt==2:raise
                time.sleep(1+attempt)
    return dict(asset=asset,week=week,url=url,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path);p.add_argument('manifest',type=Path);a=p.parse_args()
    a.cache.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(4) as ex:
        out=list(ex.map(get,[(a.cache,k,w) for k in ['EURUSD','USDCHF','USDJPY','NZDUSD'] for w in range(26,53)]))
    pd.DataFrame(out).to_csv(a.manifest,index=False)
