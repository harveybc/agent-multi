"""Render committed epochs only; verification branches never enter the learning curve."""
import csv
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tools.role622_restart import read
from tools.role624_review import metrics
from tools.role618_curve_review import review
import json


def report(base,out):
    rows=[]
    for e in range(102):
        record=(base if e<=3 else out)/f"result-{e}.json"
        if not record.exists(): break
        data=read(record)
        row=dict(epoch=e,lr=next(iter(data["workers"].values()))["lr"])
        for name,b in zip(("train","monitor"),data["books"],strict=True):
            row[name+"_pp"],row[name+"_entries_week"]=metrics(b)
            row[name+"_net_usd"]=b["net_usd"]
        rows.append(row)
    p=out/"CURVE.csv"
    with p.with_suffix(".csv.tmp").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader();writer.writerows(rows)
    p.with_suffix(".csv.tmp").replace(p)
    fig,ax=plt.subplots()
    for split in ("train","monitor"):
        ax.plot([r["epoch"] for r in rows],[r[split+"_pp"] for r in rows],label=split)
    ax.set(xlabel="Committed training epoch",ylabel="Annualized net return (%)")
    ax.legend();fig.tight_layout();fig.savefig(out/"CURVE.png");plt.close(fig)
    (out/"REVIEW.json").write_text(json.dumps(review(rows,"interrupted"),indent=2))


if __name__=="__main__": report(*map(Path,sys.argv[1:]))
