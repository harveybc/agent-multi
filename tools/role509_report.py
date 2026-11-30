"""Save compact reproducible evidence from a completed v2 development panel."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from tools.role509_confirm import check
from tools.role509_oracle import run
from tools.role506_price_edge import read_quotes
from tools.role509_slot import replay


def report(root,bundle,quotes,closures,manifest,out):
    out.mkdir(parents=True,exist_ok=True)
    stats=[];oracle=[];economics=[];coverage=[];forecasts=[];lineage={};slots=[];trades=[]
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout="constrained")
    for k,ax in zip(("usdchf","usdjpy","nzdusd"),axes):
        stats.append(check(k,root,bundle))
        oracle.extend(run(k,root,bundle,manifest,quotes,closures))
        economics.append(pd.read_csv(root/(k+"_economic.csv")))
        coverage.append(pd.read_csv(root/(k+"_coverage.csv")))
        forecasts.append(pd.read_csv(root/k/"forecasts.csv"))
        q,_=read_quotes(k.upper(),quotes,manifest)
        for arm in ("all","strong"):
            s,d=replay(k.upper(),forecasts[-1],q,closures,arm)
            slots.append(s);trades.append(d)
        r=json.loads((root/k/"result.json").read_text())
        config=json.loads((root/k/"run.json").read_text())
        mask=json.loads((root/k/"mask.json").read_text())
        lineage[k]=dict(result=r,inputs=config["inputs_sha"],gpu=config["gpu"],rows=config["rows"],
                        selected=mask["selected"],evaluations=mask["evaluations"],effective=config["effective"])
        hist=pd.read_json(root/k/"refit/epochs.jsonl",lines=True)
        ax.plot(hist.epoch,hist.train_mae,label="TRAIN",lw=1)
        ax.plot(hist.epoch,hist.val_mae,label="Monitor",lw=1)
        ax.axhline(r["naive"],color="black",ls=":",label="Persistencia")
        ax.axvline(r["best_epoch"],color="gray",ls="--",label="Checkpoint")
        ax.set(title=k.upper(),xlabel="Época",ylabel="MAE del incremento H6")
    axes[0].legend(fontsize=7)
    fig.savefig(out/"refit.png",dpi=140);plt.close(fig)
    pd.DataFrame(stats).to_csv(out/"predictive.csv",index=False)
    pd.DataFrame(oracle).to_csv(out/"oracle.csv",index=False)
    pd.DataFrame(slots).to_csv(out/"slot.csv",index=False)
    pd.concat(trades).to_csv(out/"slot_ledger.csv",index=False)
    pd.concat(economics).to_csv(out/"economic.csv",index=False)
    pd.concat(coverage).to_csv(out/"coverage.csv",index=False)
    pd.concat(forecasts).to_csv(out/"forecasts.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    (out/"lineage.json").write_text(json.dumps(lineage,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","bundle","manifest","quotes","closures","out"):p.add_argument(name,type=Path)
    a=p.parse_args()
    report(a.root,a.bundle,a.quotes,json.loads(a.closures.read_text()),pd.read_csv(a.manifest),a.out)
