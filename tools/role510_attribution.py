"""Attribute frozen 509 outcomes; realized bands and labels never select a trade."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role506_price_edge import outcomes, read_quotes
from tools.role509_refit import sha


def attribute(df,allow_missing_target=False):
    d=df.copy()
    side=np.sign(d.pred)
    if (not np.isfinite(d[["pred","gross_buy","buy","sell","fee"]]).all().all() or (side==0).any()
            or np.isinf(d.seasonal).any() or (not allow_missing_target and d.seasonal.isna().any())):
        raise ValueError("expected finite executed opportunities")
    d["gross"]=side*d.gross_buy
    d["gain"]=d.gross.clip(lower=0)
    d["loss"]=-d.gross.clip(upper=0)
    executable=np.where(side>0,d.buy,d.sell)
    d["spread_fx"]=d.gross-executable
    d["net"]=executable-d.fee
    d["price"]=np.select([d.gross>0,d.gross<0],["correct","wrong"],default="flat")
    seasonal_sign=np.sign(d.seasonal)
    d["target"]=np.select([seasonal_sign==side,seasonal_sign==-side],["correct","wrong"],default="flat")
    d.loc[d.seasonal.isna(),"target"]="unknown"
    d["band"]=pd.cut(d.gross.abs(),[0,5,15,30,np.inf],right=False,labels=["0-5","5-15","15-30","30+"])
    return d


def summarize(d,keys):
    rows=[]
    for key,g in d.groupby(keys,observed=True,sort=True):
        row=dict(zip(keys,key if isinstance(key,tuple) else (key,),strict=True))
        row.update(n=len(g),price_correct=int((g.price=="correct").sum()),
                   avg_abs_move=g.gross.abs().mean(),net_per_trade=g.net.mean())
        for col in ("gain","loss","spread_fx","fee","net"):
            row[col+"_per_all"]=g[col].sum()/len(d)
        rows.append(row)
    np.testing.assert_allclose(sum(i["net_per_all"] for i in rows),d.net.mean(),atol=1e-10)
    return rows


def run(report,bundle,quotes,closures,out):
    d509=report/"509_refit"
    manifest=pd.read_csv(report/"506_h6_price/quotes.csv")
    lines=json.loads((d509/"lineage.json").read_text())
    econ=pd.read_csv(d509/"economic.csv").query("version=='v2' and scope=='own'")
    slots=pd.read_csv(d509/"slot.csv")
    ledger=pd.read_csv(d509/"slot_ledger.csv")
    forecasts=pd.read_csv(d509/"forecasts.csv.gz")
    parts=[];bands=[];causes=[];summary=[]
    for asset,fc in forecasts.groupby("asset"):
        path=bundle/(asset.lower()+".npz")
        if sha(path)!=lines[asset.lower()]["result"]["npz"]:raise ValueError("wrong labels")
        with np.load(path) as z:
            ix=z["valid"]&(z["ts"]>=pd.Timestamp("2023-07-01",tz="UTC").value)
            y=pd.Series(z["y"][ix],index=z["ts"][ix]//10**9,name="seasonal")
        q,_=read_quotes(asset,quotes,manifest)
        _,x=outcomes(asset,fc,q,closures)
        x=attribute(x.set_index("t").join(y,validate="one_to_one"))
        for arm in ("all","strong"):
            own=x if arm=="all" else x.loc[x.strong]
            log=ledger.query("asset==@asset and arm==@arm").set_index("t")
            one=own.loc[log.index]
            np.testing.assert_array_equal(np.sign(one.pred),log.side)
            np.testing.assert_allclose(one.net,log.net,atol=1e-9,rtol=0)
            for scope,g in [("opportunity",own),("one_position",one)]:
                ref=(econ if scope=="opportunity" else slots).query("asset==@asset and arm==@arm").iloc[0]
                assert len(g)==int(ref["n" if scope=="opportunity" else "trades"])
                np.testing.assert_allclose(g.net.mean(),ref["net" if scope=="opportunity" else "net_bp_per_trade"],atol=1e-9,rtol=0)
                tags=dict(asset=asset,arm=arm,scope=scope)
                for output,keys in [(parts,["price"]),(bands,["band","price"]),(causes,["target","price"])]:
                    output.extend(tags|r for r in summarize(g,keys))
                large=g[g.band=="30+"]
                summary.append(tags|dict(n=len(g),hits=int((g.gross>0).sum()),misses=int((g.gross<0).sum()),
                    correct_mean=g.loc[g.gross>0,"gross"].mean(),wrong_mean_abs=-g.loc[g.gross<0,"gross"].mean(),
                    gain=g.gain.mean(),loss=g.loss.mean(),gross=g.gross.mean(),spread_fx=g.spread_fx.mean(),
                    fee=g.fee.mean(),net=g.net.mean(),large_n=len(large),large_gross=large.gross.sum()/len(g),
                    target_correct_price_wrong=int(((g.target=="correct")&(g.price=="wrong")).sum()),
                    target_correct_price_wrong_loss=g.loss.where(g.target=="correct",0.).mean()))
    out.mkdir(exist_ok=True,parents=True)
    for name,rows in [("summary",summary),("sign",parts),("magnitude",bands),("target_price",causes)]:
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("report","bundle","quotes","closures","out"):p.add_argument(k,type=Path)
    a=p.parse_args()
    run(a.report,a.bundle,a.quotes,json.loads(a.closures.read_text()),a.out)
