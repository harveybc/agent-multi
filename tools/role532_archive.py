"""Verify the sealed 532 decision from individual predictions; archive compact evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]/"docs/work_plan"
SEEDS = [7, 31, 71, 123, 251]
ARMS = [66, 65]


def verify(src):
    def read(p):
        return json.loads(p.read_text())

    result = read(src/"decision.json")
    df = pd.read_csv(src/"predictions.csv.gz", float_precision="round_trip")
    runs = pd.read_csv(src/"runs.csv", float_precision="round_trip")
    dates = pd.to_datetime(df.t_ns,utc=True)
    assert dates.is_monotonic_increasing and dates.is_unique
    assert dates.min()>=pd.Timestamp("2021-01-01",tz="UTC")
    assert dates.max()+pd.Timedelta(hours=6)<pd.Timestamp("2021-07-01",tz="UTC")
    assert set(zip(runs.seed,runs.arm))=={(s,a) for s in SEEDS for a in ARMS} and len(runs)==10
    assert np.isfinite(df.to_numpy()).all()
    naive = df.actual.abs().mean()
    np.testing.assert_allclose(naive,result["naive"],rtol=0,atol=1e-14)
    losses, sign, history, gradients, scores = {}, {}, [], [], []
    for s in SEEDS:
        pair = {}
        for arm in ARMS:
            folder = src/f"{s}_{arm}"
            row = runs[(runs.seed==s)&(runs.arm==arm)].iloc[0]
            p = df[f"p{arm}_{s}"]
            losses[arm,s] = (p-df.actual).abs()
            sign[arm,s] = losses[arm,s] - (p.abs()-df.actual.abs()).abs()
            mae = losses[arm,s].mean()
            np.testing.assert_allclose(mae,row.mae,rtol=0,atol=1e-14)
            assert hashlib.sha256((folder/"champion.pt").read_bytes()).hexdigest()==row.sha256
            ep = pd.read_csv(folder/"epochs.csv",float_precision="round_trip")
            assert list(ep.epoch)==list(range(1,int(row.epoch)+1))
            assert ep.champion.iloc[-1]==row.champ and ep.monitor.iloc[int(row.champ)-1]==row.best
            assert ep.monitor.min() >= row.best-1e-8
            assert (ep.wait.iloc[-1]==80 and row.stop=="patience") or (row.epoch==2000 and row.stop=="cap")
            history.append(ep.assign(seed=s,inputs=arm))
            gr = read(folder/"gradient.json"); pair[arm]=gr["order_sha256"]
            assert len(gr["norm"])==8 and set(gr["norm"])==set(gr["update"])
            assert min(gr["norm"].values())>0 and min(gr["update"].values())>0
            gradients.extend(dict(seed=s,inputs=arm,module=k,norm=v,update=gr["update"][k],
                                  order=pair[arm]) for k,v in gr["norm"].items())
            scores.append(dict(seed=s,inputs=arm,epochs=row.epoch,champion=row.champ,
                               reductions=(ep.next_lr<ep.lr).sum(),monitor=row.best,mae=mae,
                               skill_pct=100*(1-mae/naive),sign_penalty=sign[arm,s].mean(),
                               train_at_champ=ep.train.iloc[int(row.champ)-1],
                               last_train=ep.train.iloc[-1],last_monitor=ep.monitor.iloc[-1],
                               epoch_seconds=ep.seconds.median()))
        assert pair[65]==pair[66]
    gates=[]
    for name,table in [("mae",losses),("sign_penalty",sign)]:
        diff = pd.concat([table[65,s]-table[66,s] for s in SEEDS],axis=1).mean(axis=1)
        groups = diff.groupby(dates.dt.strftime("%G-%V")).agg(["sum","size"])
        idx = np.random.default_rng(532).integers(len(groups),size=(10000,len(groups)))
        draws=groups["sum"].to_numpy()[idx].sum(axis=1)/groups["size"].to_numpy()[idx].sum(axis=1)
        ci=np.quantile(draws,[.025,.975])
        np.testing.assert_allclose(result[name]["ci"],ci,atol=1e-14,rtol=0)
        np.testing.assert_allclose(result[name]["delta"],diff.mean(),atol=1e-14,rtol=0)
        gates.append(ci[1]<.0001)
    assert result["eligible65"]==bool(all(gates) and (runs.mae<naive).all())
    return pd.concat(history),pd.DataFrame(gradients),pd.DataFrame(scores)


def archive(src, out):
    history, gradients, scores = verify(src)
    out.mkdir(parents=True,exist_ok=True)
    history.to_csv(out/"epochs.csv.gz",index=False)
    gradients.to_csv(out/"gradients.csv",index=False)
    scores.to_csv(out/"scores.csv",index=False)
    for file in ("predictions.csv.gz","runs.csv","decision.json","cold_replay.json"):
        shutil.copyfile(src/file,out/file)
    for s in SEEDS:
        for a in ARMS:
            folder=out/f"{s}_{a}"
            folder.mkdir(exist_ok=True)
            for file in ("epochs.png","champion.pt"):
                shutil.copyfile(src/folder.name/file,folder/file)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--out",type=Path,default=ROOT/"532_paired_e2e")
    a=p.parse_args()
    archive(a.source,a.out)
