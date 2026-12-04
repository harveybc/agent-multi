"""Frozen annual state closer on a one-slot account; no fitting."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.role551_exit_slot import H, NS, PRIOR, REF, ROOT, OUT as Y551
from tools.role551_exit_slot import cost_arrays,digest,forecasts,load,simulate
from tools.role555_exit_value import BASE, OUT as Y555
from tools.role556_margin_transfer import OUT as Y556

OUT=ROOT/"560_frozen_account"


def closer(model,threshold):
    assert model["features"]==BASE==["sl_atr","tp_atr","side","hours_left"]
    mean,scale,coeff=(np.asarray(model[k]) for k in ("mean","scale","coeff"))
    def decide(side,ex,sl,tp,atr,hours):
        assert atr>0 and hours>0
        x=np.array([side*(ex-sl)/atr,side*(tp-ex)/atr,side,hours])
        return ((x-mean)/scale)@coeff+model["intercept"]>threshold
    return decide


def audit_book(df,stats):
    assert (df.entry_index.to_numpy()[1:]>df.exit_index.to_numpy()[:-1]).all()
    prior=10000+df.pnl.cumsum().shift(1,fill_value=0.)
    np.testing.assert_allclose(df.units,prior*.1*df.q*50/df.entry_price,rtol=1e-12,atol=1e-8)
    np.testing.assert_allclose(df.pnl,df.side*(df.exit_price-df.entry_price)*df.units
                               -df.commission_usd+df.swap_usd,rtol=0,atol=1e-8)
    np.testing.assert_allclose(df.pnl.sum()/100,stats["return_pct"],rtol=0,atol=1e-8)


def main(src,market,recipe,folds):
    receipt=json.loads((PRIOR/"receipt.json").read_text())
    pol=REF/"cost-paid/policy.json"
    for path in [pol,market/"bars.parquet",market/"closures.json",recipe]:
        assert digest(path)==receipt["inputs"][path.name]
    p=json.loads(pol.read_text())["policy"]
    profile=json.loads(recipe.read_text())["business"]["evaluation_and_policy"]["profile"]
    data=list(load(src,market,p))
    t=data[0]
    costs=(profile,*cost_arrays(t,json.loads((market/"closures.json").read_text()),profile))
    reference=pd.read_csv(Y551/"accounts.csv").set_index("year")
    models={m["year"]:m for m in json.loads((Y555/"models.json").read_text()) if m["arm"]=="state"}
    archive=pd.read_csv(Y556/"ledger.csv.gz",float_precision="round_trip").query("arm=='state' and period=='eval'")
    pairs=pd.read_csv(Y551/"pairs.csv.gz",float_precision="round_trip")
    archive=archive.merge(pairs[["year","entry","units","hold_exit"]],validate="one_to_one")
    accounts=[];books=[];bridges=[]
    for fold in receipt["folds"]:
        y=fold["year"]
        if y not in (2021,2022,2023):continue
        old=archive.query("year==@y").set_index("entry")
        assert old.threshold.nunique()==1
        rule=closer(models[y],old.threshold.iloc[0])
        ts,pred,hashes=forecasts(folds,y)
        assert hashes==fold["hashes"]
        lo,hi=[pd.Timestamp(str(k),tz="UTC").value for k in (y,y+1)]
        keep=(ts>=max(lo,t[0]+NS))&(ts<hi)
        ix=np.searchsorted(t+NS,ts[keep])
        np.testing.assert_array_equal(t[ix]+NS,ts[keep])
        assert len(ix)==len(np.unique(ix))==fold["origins"] and np.isfinite(pred[keep]).all()
        data[6]=np.full((len(t),len(H)),np.nan);data[6][ix]=pred[keep]
        data[7]=np.full_like(data[6],np.nan)
        runs={}
        for arm in ("H","B","F"):
            inputs=list(data)
            if arm=="B":
                inputs[8]=np.zeros_like(data[8])
                inputs[8][runs["H"].entry_index]=True
            s,rows=simulate(inputs,(None,None),p,y,"bridge",False,costs,
                            position_exit=None if arm=="H" else rule)
            df=pd.DataFrame(rows)
            audit_book(df,s)
            runs[arm]=df
            if arm=="H":
                np.testing.assert_allclose([len(df),s["return_pct"]],reference.loc[y,["hold_trades","hold_pct"]],
                                           rtol=0,atol=1e-8)
            common=df[df.entry_index.isin(old.index)].set_index("entry_index")
            ref=old.loc[common.index]
            np.testing.assert_array_equal(common.side,ref.side)
            if arm=="H":
                np.testing.assert_array_equal(common.exit_index,ref.hold_exit)
            else:
                np.testing.assert_array_equal(common.exit_index,ref.bar.fillna(ref.hold_exit))
                np.testing.assert_array_equal(common.reason=="early_value",ref.bar.notna())
                benefit=common.get("early_minus_hold",pd.Series(0.,index=common.index)).fillna(0.)
                np.testing.assert_allclose(benefit/common.units*ref.units,ref.delta,rtol=0,atol=1e-8)
            accounts.append(dict(year=y,arm=arm,equity_usd=10000+df.pnl.sum(),return_pct=s["return_pct"],
                dd_pct=s["dd_close_pct"],trades=len(df),buy=s["buy"],sell=len(df)-s["buy"],wins=s["wins"],
                wins_buy=s["wins_buy"],wins_sell=s["wins"]-s["wins_buy"],early=int((df.reason=="early_value").sum()),
                reconciled=len(common)))
            books.append(df.assign(year=y,arm=arm))
        h,b,f=(runs[k] for k in ("H","B","F"))
        cols=["entry_index","entry_price","side","sl","tp","q","h"]
        pd.testing.assert_frame_equal(b[cols],h[cols],check_exact=True)
        assert (b.exit_index<=h.exit_index).all()
        common=set(h.entry_index)&set(f.entry_index)
        diff=f.pnl.sum()-h.pnl.sum()
        exit_diff=b.pnl.sum()-h.pnl.sum()
        reuse=f.pnl.sum()-b.pnl.sum()
        bf=b.set_index("entry_index")
        ff=f.set_index("entry_index")
        shared=sorted(common)
        np.testing.assert_array_equal(ff.loc[shared,"exit_index"],bf.loc[shared,"exit_index"])
        np.testing.assert_allclose(ff.loc[shared,"pnl"]/ff.loc[shared,"units"],
                                   bf.loc[shared,"pnl"]/bf.loc[shared,"units"],atol=1e-12,rtol=0)
        new=ff.loc[~ff.index.isin(common),"pnl"].sum()
        missed=bf.loc[~bf.index.isin(common),"pnl"].sum()
        sizing=(ff.loc[shared,"pnl"]-bf.loc[shared,"pnl"]).sum()
        np.testing.assert_allclose(new-missed+sizing,reuse,rtol=0,atol=1e-8)
        np.testing.assert_allclose(diff,exit_diff+reuse,rtol=0,atol=1e-8)
        bridges.append(dict(year=y,closed_only_usd=exit_diff,reuse_usd=reuse,vs_hold_usd=diff,
            new_fills=len(f)-len(common),displaced=len(h)-len(common),common=len(common),
            new_pnl_usd=new,displaced_pnl_usd=missed,shared_sizing_usd=sizing))
    pd.DataFrame(accounts).to_csv(OUT/"accounts.csv",index=False)
    pd.DataFrame(bridges).to_csv(OUT/"bridge.csv",index=False)
    pd.concat(books).to_csv(OUT/"books.csv.gz",index=False,compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("src","market","recipe","folds"):
        parser.add_argument(k,type=Path)
    main(**vars(parser.parse_args()))
