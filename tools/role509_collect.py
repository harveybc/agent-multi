"""Collect completed v2 refits; evaluate the frozen 506 rule without retuning."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import pandas as pd

from tools.role506_price_edge import outcomes, read_quotes, score
from tools.role509_refit import sha


def evaluate(k,job,base,quotes,closures,manifest,out):
    result=json.loads((job/"result.json").read_text())
    expected=next(v for v in manifest["assets"] if v["asset"]==k)["file_sha256"]
    if result["npz"]!=expected or result["checkpoint"]!=sha(job/"refit/champion.pt"):
        raise ValueError("collected artifact identity")
    asset=k.upper()
    new=pd.read_csv(job/"forecasts.csv")
    if set(new.asset)!={asset} or len(new)!=result["forecasts"]:raise ValueError("forecast identity")
    old=pd.read_csv(base/"forecasts.csv.gz").query("asset==@asset").copy()
    # v1 CSV is nominal time; v2 CSV is already the physical UTC decision.
    t=pd.to_datetime(old.t,unit="s",utc=True)
    old.t+=3600*(5-t.map(lambda s:int(s.tz_convert("Europe/London").dst().total_seconds()/3600)))
    q,invalid=read_quotes(asset,quotes,pd.read_csv(base/"quotes.csv"))
    rows=[];coverage=[]
    sets={}
    for version,g in [("v1",old),("v2",new)]:
        cov,x=outcomes(asset,g,q,closures)
        coverage.append(dict(version=version,invalid_quote_minutes=invalid,**cov))
        sets[version]=x.set_index("t").sort_index()
    shared=sets["v1"].index.intersection(sets["v2"].index)
    if shared.empty:raise ValueError("no paired clock")
    for version,data in sets.items():
        for scope,grp in [("own",data),("common",data.loc[shared])]:
            for arm in ["all","strong"]:
                rows.append(dict(asset=asset,version=version,scope=scope,**score(grp,arm)))
    pd.DataFrame(rows).to_csv(out/f"{k}_economic.csv",index=False)
    pd.DataFrame(coverage).to_csv(out/f"{k}_coverage.csv",index=False)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("jobs","report","quotes","closures","destination"):p.add_argument(name,type=Path)
    p.add_argument("--remote",required=True)
    a=p.parse_args()
    a.destination.mkdir(parents=True,exist_ok=True)
    base=a.report/"506_h6_price"
    manifest=json.loads((a.report/"508_corrected_clock/bundle.json").read_text())
    closures=json.loads(a.closures.read_text())
    todo={"usdchf","usdjpy","nzdusd"};summary=[]
    deadline=time.monotonic()+48*3600
    while todo and time.monotonic()<deadline:
        for k in sorted(todo):
            src=str(a.jobs/k)
            if k!="nzdusd":
                r=subprocess.run(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=8",a.remote,"test","-f",src+"/result.json"])
                if r.returncode:continue
                src=a.remote+":"+src
            elif not (a.jobs/k/"result.json").exists():continue
            dest=a.destination/k
            dest.mkdir(exist_ok=True)
            subprocess.run(["rsync","-a",src+"/",str(dest)+"/"],check=True)
            summary.append(evaluate(k,dest,base,a.quotes,closures,manifest,a.destination))
            pd.DataFrame(summary).to_csv(a.destination/"summary.csv",index=False)
            todo.remove(k)
        if todo:time.sleep(20)
    if todo:raise SystemExit("jobs without results: "+",".join(sorted(todo)))
