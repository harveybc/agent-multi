"""NON_GOVERNING: chronological first-touch probability and fixed-fill exit value."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tools.role553_exit_target_bridge import FULL,H,NS,REF,ROOT,Y550,Y551,Y552
from tools.role553_exit_target_bridge import cost_arrays,digest,endpoint,forecasts,load

OUT=ROOT/"554_causal_exit"
BASE=["sl_atr","tp_atr","side","hours_left"]
SEASON=[f"s{h}" for h in H]
GRID=[i/100 for i in range(50,100,5)]+[1.01]


def panel(src,market,recipe,folds):
    receipt=json.loads((Y550/"receipt.json").read_text())
    pol=REF/"cost-paid/policy.json"
    for p in [market/"bars.parquet",market/"closures.json",recipe,pol]:
        assert digest(p)==receipt["inputs"][p.name]
    policy=json.loads(pol.read_text())["policy"]
    assert policy["early_margin_atr"]==0
    prof=json.loads(recipe.read_text())["business"]["evaluation_and_policy"]["profile"]
    data=load(src,market,policy)
    t,op,_,_,close,atr=data[:6]
    spread,roll=cost_arrays(t,json.loads((market/"closures.json").read_text()),prof)
    book=pd.read_csv(Y550/"endpoint_books.csv.gz",float_precision="round_trip").query("mask==@FULL")
    pairs=pd.read_csv(Y551/"pairs.csv.gz",float_precision="round_trip")
    clock=pd.read_csv(Y552/"positions.csv.gz")
    orders=book.rename(columns={"entry_index":"entry"}).merge(pairs,on=["entry","year","side","units"],
        validate="one_to_one").merge(clock[["year","entry","reports"]],on=["year","entry"],validate="one_to_one")
    assert len(orders)==len(book)==len(pairs)==len(clock)
    rows=[]
    for fold in receipt["folds"]:
        year=fold["year"]
        ts,pred,hashes=forecasts(folds,year)
        assert hashes==fold["hashes"]
        lo,hi=[pd.Timestamp(str(y),tz="UTC").value for y in (year,year+1)]
        keep=(ts>=max(lo,t[0]+NS))&(ts<hi)
        ix=np.searchsorted(t+NS,ts[keep])
        np.testing.assert_array_equal(t[ix]+NS,ts[keep])
        assert len(np.unique(ix))==len(ix)==fold["origins"] and np.isfinite(pred[keep]).all()
        tape=dict(zip(ix,pred[keep]))
        for r in orders.query("year==@year").itertuples():
            s=r.side
            seen=0
            fired=False
            for i in range(r.entry+1,r.hold_exit+1):
                k=i-1
                ex=op[i]+(spread[i] if s<0 else 0.)
                deadline=data[9][r.entry]
                if t[i]>=deadline or s*(ex-r.sl)<=0 or s*(r.tp-ex)<=0 or t[i]-t[k]!=NS or k not in tape:
                    continue
                v=atr[k]
                assert np.isfinite(v) and v>0
                lot=r.units/prof["lot_units"]
                swap=lot*(roll[i]-roll[r.entry])*prof["swap_long_per_lot" if s>0 else "swap_short_per_lot"]
                pnl=s*r.units*(ex-s*prof["slippage_market"]-r.entry_price)-r.commission_usd+swap
                delta=pnl-r.hold_usd
                if i<=r.actual_exit:
                    seen+=1
                    old=endpoint(s,close[k]+(spread[k] if s<0 else 0.),r.sl,r.tp,tape[k])>0
                    assert old==(i==r.actual_exit and r.actual_reason=="early_sl")
                    if old:
                        fired=True
                        np.testing.assert_allclose(delta,r.delta_usd,rtol=0,atol=1e-8)
                rows.append(dict(year=year,entry=r.entry,bar=i,opened=t[r.entry],settled=t[r.hold_exit]+NS,
                    sl_atr=s*(ex-r.sl)/v,tp_atr=s*(r.tp-ex)/v,side=s,hours_left=(deadline-t[i])/NS,
                    y=int(r.hold_reason.startswith("sl")),delta=delta,**dict(zip(SEASON,s*tape[k]/v))))
            assert seen==r.reports and fired==(r.actual_reason=="early_sl")
    return pd.DataFrame(rows).sort_values(["year","entry","bar"]),orders


def selected(df,probs,threshold):
    return df.loc[probs>=threshold].drop_duplicates(["year","entry"],keep="first")


def choose(cal,probs):
    return max(GRID,key=lambda th:(selected(cal,probs,th).delta.sum(),th))


def splits(df,year):
    cutoff=pd.Timestamp(f"{year-1}-10-01",tz="UTC").value
    end=pd.Timestamp(str(year),tz="UTC").value
    return df[df.settled<cutoff],df[(df.opened>=cutoff)&(df.settled<end)],df[df.year==year]


def paired_weeks(orders,exits):
    """Descriptive paired bootstrap, resampling active entry weeks within year."""
    units=orders.loc[orders.year>2020,["year","entry","entry_time","delta_usd"]].copy()
    units["week"]=pd.to_datetime(units.entry_time,utc=True).dt.strftime("%G-%V")
    x=exits.query("rule=='calibrated'").pivot(index=["year","entry"],columns="arm",values="delta")
    units=units.join(x,on=["year","entry"]).fillna({"state":0.,"season":0.,"prior":0.})
    units["hold"]=0.
    cols=["state","season","delta_usd","hold"]
    weeks=units.groupby(["year","week"])[cols].sum()
    rng=np.random.default_rng(554)
    sums=np.zeros((10000,len(cols)))
    for _,group in weeks.groupby(level="year"):
        a=group.to_numpy()
        sums+=a[rng.integers(len(a),size=(len(sums),len(a)))].sum(axis=1)
    out=[]
    for j in [1,2,3]:
        lo,hi=np.quantile(sums[:,0]-sums[:,j],[.025,.975])
        out.append(dict(contrast="state_minus_"+cols[j],weeks=len(weeks),
            usd=weeks.state.sum()-weeks[cols[j]].sum(),lo=lo,hi=hi))
    return pd.DataFrame(out)


def main(src,market,recipe,folds):
    df,orders=panel(src,market,recipe,folds)
    scores=[]; results=[]; bins=[]; models=[]; predictions=[]; exits=[]
    for year in (2021,2022,2023):
        fit,cal,test=splits(df,year)
        assert fit.settled.max()<cal.opened.min() and cal.settled.max()<test.opened.min()
        ledger=orders.query("year==@year")
        for arm,features in [("prior",[]),("state",BASE),("season",BASE+SEASON)]:
            if features:
                model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,tol=1e-9))
                model.fit(fit[features],fit.y)
                scaler,lr=model.steps[0][1],model.steps[1][1]
                assert lr.n_iter_[0]<lr.max_iter
                models.append(dict(year=year,arm=arm,features=features,mean=scaler.mean_.tolist(),
                    scale=scaler.scale_.tolist(),weights=lr.coef_[0].tolist(),bias=lr.intercept_[0]))
                v,p=[model.predict_proba(x[features])[:,1] for x in (cal,test)]
            else:
                v,p=[np.full(len(x),fit.y.mean()) for x in (cal,test)]
            th=choose(cal,v)
            predictions.append(test[["year","entry","bar","y","delta"]].assign(arm=arm,prob=p))
            stats=dict(year=year,arm=arm,fit=len(fit),cal=len(cal),n=len(test),orders=len(ledger),
                eligible=test.entry.nunique(),base_rate=test.y.mean(),brier=brier_score_loss(test.y,p),
                auc=roc_auc_score(test.y,p),logloss=log_loss(test.y,p))
            parts=pd.DataFrame(dict(bin=np.minimum(9,(10*p).astype(int)),prob=p,y=test.y.to_numpy()))
            cb=parts.groupby("bin").agg(n=("y","size"),mean_prob=("prob","mean"),frequency=("y","mean"))
            bins.append(cb.reset_index().assign(year=year,arm=arm))
            scores.append(dict(stats,ece=(cb.n*(cb.frequency-cb.mean_prob).abs()).sum()/len(test)))
            for name,threshold in [("fixed",.50),("calibrated",th)]:
                chosen=selected(test,p,threshold)
                exits.append(chosen[["year","entry","bar","delta"]].assign(arm=arm,rule=name))
                results.append(dict(year=year,arm=arm,rule=name,threshold=threshold,
                    calibration_delta_usd=selected(cal,v,threshold).delta.sum(),closed=len(chosen),
                    helpful=int((chosen.delta>1e-8).sum()),harmful=int((chosen.delta< -1e-8).sum()),
                    delta_hold_usd=chosen.delta.sum(),original_delta_usd=ledger.delta_usd.sum(),
                    per_open_usd=chosen.delta.sum()/len(ledger)))
    for name,frame in [("scores",pd.DataFrame(scores)),("utility",pd.DataFrame(results)),
                       ("calibration",pd.concat(bins))]:
        frame.to_csv(OUT/(name+".csv"),index=False)
    for name,items in [("probabilities",predictions),("exits",exits)]:
        pd.concat(items).to_csv(OUT/(name+".csv.gz"),index=False,compression={"method":"gzip","mtime":0})
    paired_weeks(orders,pd.concat(exits)).to_csv(OUT/"paired_weeks.csv",index=False)
    (OUT/"models.json").write_text(json.dumps(models,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("src","market","recipe","folds"):
        p.add_argument(k,type=Path)
    main(**vars(p.parse_args()))
