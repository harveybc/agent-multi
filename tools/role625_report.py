import csv
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tools.role624_review import metrics
from tools.role625_barrier import put, read
from tools.role618_curve_review import review


def report(out):
    rows=[]
    for e in range(4):
        result=read(out/f"result-{e}.json")
        gate=read(out/(f"decision-{e+1}.json" if e<3 else "END.json"))
        row=dict(epoch=e,event=gate["event"],champion=gate["champion"],lr=gate["lr"],
                 es_wait=gate["es_wait"],lr_wait=gate["lr_wait"])
        for name,book in zip(("train","monitor"),result["books"],strict=True):
            row[name+"_pp"],row[name+"_entries_week"]=metrics(book)
            row[name+"_net_usd"],row[name+"_entries"]=book["net_usd"],book["entries"]
        rows.append(row)
    with (out/"CURVE.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n");w.writeheader();w.writerows(rows)
    fig,ax=plt.subplots()
    for name in ("train","monitor"):
        ax.plot(range(4),[r[name+"_pp"] for r in rows],marker="o",label=name)
    ax.set(xlabel="Full epoch (0 = no updates)",ylabel="Annualized net return (%)",xticks=range(4))
    ax.legend();fig.tight_layout();fig.savefig(out/"CURVE.png");plt.close(fig)
    put(out/"REVIEW.json",dict(qualification=False,reason="planned_three_epoch_integration_witness",
                              curve_review=review(rows,"interrupted")))


if __name__=="__main__":
    report(Path(sys.argv[1]))
