"""Reconcile full-epoch native books, real scheduler observations and forced branch."""
import csv
import json
import sys
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tools.role621_plateau import Plateau
from tools.role623_check import run as replay
from tools.role622_restart import ROLES, read
from tools.role618_curve_review import review
from tools.role624_fixture import Ref, injected_event


def metrics(book):
    a,b=map(date.fromisoformat,book["interval"])
    days=(b-a).days
    factor=1+book["net_usd"]/10000
    if factor<=0: raise ValueError("account not viable")
    return 100*(factor**(365.25/days)-1),book["entries"]*7/days


def run(src,first,out):
    import shutil
    real=Plateau()
    models=[Ref() for _ in ROLES]
    opts=[Ref() for _ in ROLES]
    rows=[]
    results={}
    for name,epoch in [("e1",1),("e2",2),("e3",3),("rollback3",3)]:
        if epoch==1:
            res=read(first/"REFERENCE.json")
        else:
            path=out/name
            shutil.copyfile(out/"AUDIT.json",path/"AUDIT.json")
            res=replay("reference",src,path)
        books=res["books"]
        train,ta=metrics(books[0])
        mon,ma=metrics(books[1])
        if name!="rollback3":
            for ref in models+opts: ref.epoch=epoch
            event=real.observe(models,opts,epoch,mon,ma)
            rows.append(dict(epoch=epoch,train_pp=train,monitor_pp=mon,train_entries_week=ta,
                             monitor_entries_week=ma,event=event,lr=.0003,
                             lr_wait=real.waits,es_wait=real.es_waits,champion=real.anchor_epoch))
        else:
            # Prove the test-injected event selects exactly the reference used by the GPU workers.
            fixture=injected_event()
            event=fixture["event"]
            for role,r in res["workers"].items():
                normal=results["e3"]["workers"][role]
                if (r["order_hash"]!=normal["order_hash"] or r["order_hash"]==results["e2"]["workers"][role]["order_hash"]
                        or r["weights_from_epoch"]!=1 or normal["weights_from_epoch"]!=2 or
                        r["lr"]!=fixture["lr"] or r["score_hash"]==normal["score_hash"]):
                    raise ValueError("rollback did not run as paired")
        results[name]=dict(books=books,workers=res["workers"])
    with (out/"CURVE.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n");w.writeheader();w.writerows(rows)
    for key in ("train_pp","monitor_pp"):
        plt.plot([r["epoch"] for r in rows],[r[key] for r in rows],marker="o",label=key)
    plt.xticks([1,2,3]);plt.xlabel("Full epoch");plt.ylabel("Annualized net return (%)")
    plt.legend();plt.tight_layout();plt.savefig(out/"CURVE.png");plt.close()
    return dict(scope="NON_GOVERNING_CONTINUATION",epochs=results,
                real_curve=rows,review=review(rows,"interrupted"),forced_scheduler_event=event,
                B0_dispatched=False)


if __name__=="__main__":
    src,first,out=map(Path,sys.argv[1:])
    res=run(src,first,out)
    (out/"RESULT.json").write_text(json.dumps(res,indent=2,allow_nan=False))
