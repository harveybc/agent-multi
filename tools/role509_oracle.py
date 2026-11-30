"""H6 direction diagnostic on identical labeled origins. No portfolio or trade optimization."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role506_price_edge import outcomes, read_quotes, score
from tools.role509_refit import sha


def run(k,root,bundle,manifest,quotes,closures):
    p=bundle/(k+".npz")
    result=json.loads((root/k/"result.json").read_text())
    if sha(p)!=result["npz"]:raise ValueError("lineage")
    with np.load(p) as z:
        sec=z["ts"]//10**9
        valid=z["valid"]&(sec>=pd.Timestamp("2023-07-01",tz="UTC").timestamp())
        y=pd.Series(z["y"][valid],index=sec[valid])
    df=pd.read_csv(root/k/"forecasts.csv")
    # Keep forecast generation separate from joining outcomes/labels.
    asset=k.upper();q,_=read_quotes(asset,quotes,manifest)
    _,x=outcomes(asset,df,q,closures)
    x=x.set_index("t")
    x=x.join(y.rename("seasonal"),how="inner")
    if len(x)!=x.index.nunique() or not len(x):raise ValueError("empty/duplicate evaluation")
    out=[]
    for name,signal in [("model",x.pred),("ideal_seasonal",x.seasonal),("ideal_mid_price",x.gross_buy)]:
        metrics=score(x.assign(pred=signal),"all")
        out.append(dict(asset=asset,signal=name,
                        seasonal_sign_agreement_pct=100*np.mean(np.sign(signal)==np.sign(x.seasonal)),**metrics))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","bundle","manifest","quotes","closures","out"):p.add_argument(k,type=Path)
    a=p.parse_args();rows=[]
    for k in ("usdchf","usdjpy","nzdusd"):
        rows+=run(k,a.root,a.bundle,pd.read_csv(a.manifest),a.quotes,json.loads(a.closures.read_text()))
    pd.DataFrame(rows).to_csv(a.out,index=False)
