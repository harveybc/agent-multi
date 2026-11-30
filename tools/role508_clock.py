"""Verify Option 3 H1 opening times independently, before applying a session."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time

import numpy as np
import pandas as pd
import requests

ASSETS=("usdchf","usdjpy","nzdusd")
YEARS=range(2016,2024)
H=pd.Timedelta(hours=1)


def align(t):
    eu,us=alternatives(t)
    return eu.where(pd.DatetimeIndex(t).year>=2019,us)


def alternatives(t):
    t=pd.DatetimeIndex(t).tz_convert("UTC")
    offset=5-(t.tz_convert("Europe/London").tz_localize(None)-t.tz_localize(None))/H
    return (t+pd.to_timedelta(offset,unit="h"),
            t-(t.tz_convert("America/New_York").tz_localize(None)-t.tz_localize(None)))


def session(t):
    hour=t.dayofweek*24+t.hour
    return (hour>=33)&(hour<=105)


def fetch(job):
    cache,asset,y,w=job
    fn=cache/f"{asset}-{y}-{w}.csv.gz"
    url=f"https://candledata.fxcorporate.com/H1/{asset.upper()}/{y}/{w}.csv.gz"
    if not fn.exists():
        for i in range(3):
            try:
                r=requests.get(url,timeout=12)
                if r.status_code in (403,404):
                    return None
                r.raise_for_status()
                if not r.content.startswith(b"\x1f\x8b"):
                    raise ValueError(url)
                fn.write_bytes(r.content)
                break
            except requests.RequestException:
                if i==2: raise
                time.sleep(1+i)
    return dict(asset=asset,year=y,week=w,url=url,sha256=hashlib.sha256(fn.read_bytes()).hexdigest())


def clock_check(local, quotes, original=False):
    t=local.index
    actual=alternatives(t)[0] if original else align(t)
    # Only physically consecutive hourly returns; never bridge an archive gap.
    def returns(x,at):
        return x.reindex(at+H).to_numpy()-x.reindex(at).to_numpy()
    v=returns(local,t)
    df=pd.DataFrame({"local":v,"corrected":returns(quotes,actual),
                     "nominal":returns(quotes,t)},index=actual)
    df=df[session(df.index)]
    rows=[]
    for month,g in df.groupby(df.index.strftime("%Y-%m")):
        p=g.dropna(subset=["local","corrected"])
        daily=[d.local.corr(d.corrected) for _,d in p.groupby(p.index.date) if len(d)>=8]
        r=p.local.corr(p.corrected)
        rows.append(dict(month=month,n=len(p),days_tested=len(daily),r=r,
                         nominal=g.local.corr(g.nominal),worst_day=min(daily,default=np.nan),
                         passed=bool(len(p)>=80 and len(daily)>=5 and r>.97 and all(x>.85 for x in daily))))
    return rows


def audit(lake,cache,out):
    cache.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    jobs=[(cache,k,y,w) for k in ASSETS for y in YEARS for w in range(1,54)]
    with ThreadPoolExecutor(8) as ex:
        records=[x for x in ex.map(fetch,jobs) if x]
    manifest=pd.DataFrame(records)
    manifest.to_csv(out/"references.csv",index=False)
    rows=[]; era=[]; weekly=[];monthly=[]
    for k in ASSETS:
        frames=[]
        for v in manifest.loc[manifest.asset==k].itertuples():
            frame=pd.read_csv(cache/f"{k}-{v.year}-{v.week}.csv.gz",usecols=["DateTime","BidOpen","BidClose"])
            if len(frame): frames.append(frame)
        quotes=pd.concat(frames)
        quotes.index=pd.to_datetime(quotes.DateTime,format="%m/%d/%Y %H:%M:%S.%f",utc=True)
        quotes=quotes.sort_index()
        if not quotes.index.is_unique: raise ValueError("duplicate reference")
        p=lake/f"market_data/forex/g10/{k}/1h.parquet"
        local=pd.read_parquet(p,columns=["datetime","open","close"]).set_index("datetime").loc["2016":"2023"]
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        rows.extend(dict(asset=k,source_sha256=digest,**r)
                    for r in clock_check(local.open,quotes.BidOpen,True) if int(r["month"][:4]) in YEARS)
        # Independent from open-to-next-open: compare each candle body with
        # its reference, including wrong-hour controls on identical origins.
        t=local.index;u=align(t);eu,us=alternatives(t)
        b=quotes.BidClose-quotes.BidOpen
        g=pd.DataFrame(dict(body=(local.close-local.open).values,
            right=b.reindex(u).values,early=b.reindex(u-H).values,late=b.reindex(u+H).values,
            eu=b.reindex(eu).values,us=b.reindex(us).values,distinct=eu!=us),index=u)
        g=g[(g.index.dayofweek<5)&(g.index.hour>=9)&(g.index.hour<17)].dropna()
        for y,grp in g[g.distinct].groupby(lambda s:s.year):
            re=grp.body.corr(grp.eu);ru=grp.body.corr(grp.us)
            era.append(dict(asset=k,year=y,n=len(grp),uk=re,us=ru,
                passed=len(grp)>=35 and (ru-re if y<2019 else re-ru)>.50))
        for freq,dest in [("W-SUN",weekly),("MS",monthly)]:
            for s,grp in g.groupby(pd.Grouper(freq=freq)):
                if not len(grp):continue
                r=grp.body.corr(grp.right); alt=max(grp.body.corr(grp.early),grp.body.corr(grp.late))
                dest.append(dict(asset=k,period=str(s.date()),n=len(grp),r=r,runner_up=alt,
                    passed=len(grp)>=(12 if freq=="W-SUN" else 60) and r>(.85 if freq=="W-SUN" else .97) and r-alt>.20,
                    source_sha256=digest))
    evidence=pd.DataFrame(rows)
    evidence.to_csv(out/"clock.csv",index=False)
    for name,records in [("eras",era),("weeks",weekly),("months",monthly)]:
        pd.DataFrame(records).to_csv(out/(name+".csv"),index=False)
    if (len(era)!=24 or len(monthly)!=288 or
        not all(x["passed"] for x in era+monthly)):
        raise SystemExit("Monthly or era clock gate failed; see evidence.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("lake","cache","out"): p.add_argument(key,type=Path)
    a=p.parse_args();audit(a.lake,a.cache,a.out)
