"""Full native accounts on corrected projections, paired only to the sealed E0/E1 controls."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys
import numpy as np
import torch
from tools.role636_epoch_log import native_books
from tools.role637_selector import observe
from tools.role634_barrier import CheckpointRef,Plateau
from tools.role631_books import assemble,PARENT,BUNDLE,HISTORY
from tools.role635_folds import publish,key,PINS
from tools.role620_h4_manifest import FIT,MON,ROOT,ROLES,checked,read,digest,file_sha
from tools.role622_restart import same,verify_binding


def check_receipt(r,arc,recipe,impact,e):
    parent=arc["contract"];expected=dict(parent,schema="strict-638-dst-v1",recipe=recipe["identity"],
        correction=key(impact),parent_contract=key(parent))
    if (r["role"],r["years"],r["seed"],r["epoch"])!=(parent["role"],parent["years"],7,e):
        raise ValueError("wrong role or epoch")
    if r["contract"]!=key(expected) or r["input_contract"]!=expected:raise ValueError("corrected contract")
    if not r["legacy_rejected_before_update"] or (r["steps"],r["visits"])!=(
            (arc["epoch_batches"],arc["train_rows"]) if e else (0,0)):raise ValueError("training coverage")
    if e and r["gradient_samples"]["initial"]!=arc["init"]:raise ValueError("unpaired initialization")
    return expected


def account(pair):
    y,e=pair;t=T[T>=FIT] if y==4 else T
    old=read(DOC/f"636_epoch_evidence/h{y}/epoch-{e}.json");roles={};values=[];means=[]
    for role in ROLES:
        d=OUT/"results"/role/str(y)/str(e);r=read(d/"role.json");a=ARCS[y,role]
        ident=check_receipt(r,a,RECIPE,IMPACT,e)
        checked(d/"reference.pt",r["checkpoint"]);st=torch.load(d/"reference.pt",weights_only=True,map_location="cpu")["state"]
        verify_binding(st,ident)
        if st["epoch"]!=e or st["cursor"]!=r["steps"]:raise ValueError("checkpoint epoch or cursor")
        if not e:
            p=CONTROL/f"{role}-{y}-0.pt";checked(p,old["roles"][role]["checkpoint"])
            if not same(torch.load(p,weights_only=True,map_location="cpu")["net"],st["net"]):
                raise ValueError("unequal starting weights")
        checked(d/"bank.npz",r["bank"])
        with np.load(d/"bank.npz") as z:
            np.testing.assert_array_equal(z["time"],t);s=z["scores"];m=z["means"]
        if digest(s[t<MON])!=r["fit_scores"] or not np.isfinite(s).all():raise ValueError("unbound FIT scores")
        legacy=CONTROL/f"{role}-{y}-{e}.npz";checked(legacy,old["roles"][role]["bank"])
        with np.load(legacy) as z:np.testing.assert_array_equal(z["means"],m)
        for split in ("fit","monitor"):
            prev=old["roles"][role]["stats"][split]
            if any(r["stats"][split][k]!=prev[k] for k in ("rows","unique_ticks","positives")):
                raise ValueError("different supervision")
        values.append(s);means.append(m);roles[role]=r
    books=native_books(t,values,means,old["splits"],REAL if y==4 else JOINED,REAL,RISK,False)
    keys=("return_pct","annual_pp","entries","weekly_sharpe","dd_pct","net_usd","gross_usd")
    comp={s:{k:[old["splits"][s].get(k),books[s].get(k)] for k in keys} for s in books}
    return y,e,dict(epoch=e,years=y,seed=7,roles=roles,splits=books,control=key(old),comparison=comp,
                    quartet=key({r:q["checkpoint"] for r,q in roles.items()}))


def main(out,base,control):
    global OUT,DOC,ARCS,RECIPE,IMPACT,T,JOINED,REAL,RISK,CONTROL
    torch.set_num_threads(1);OUT=out;DOC=ROOT/"docs/work_plan";CONTROL=control;data=base/"data"
    checked(out/"impact.json",file_sha(DOC/"637_restore_availability/IMPACT.json"));IMPACT=read(out/"impact.json")
    RECIPE=read(out/"recipe.json")
    if key(RECIPE)!=IMPACT["recipe"]:raise ValueError("recipe seal")
    arcs=read(DOC/"633_strict_contract/ACCEPT.json")["results"]
    ARCS={(a["contract"]["years"],a["contract"]["role"]):a for a in arcs}
    for f,h in PINS.items():checked(data/f,h)
    checked(data/"RISK.json",arcs[0]["contract"]["risk"]);RISK=read(data/"RISK.json")
    checked(HISTORY/"CLOSURES.json",PINS["prefix-closures.json"]);checked(PARENT/"data/closures.json",PINS["common-closures.json"])
    with np.load(data/"mask.npz") as m:T=m["time"][~m["affected"]]
    if digest(T)!=arcs[0]["contract"]["clock"]:raise ValueError("opportunity clock")
    JOINED,REAL=assemble(PARENT,BUNDLE,HISTORY);runs={4:{},8:{}}
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("fork")) as pool:
        for y,e,r in pool.map(account,[(y,e) for y in runs for e in (0,1)]):runs[y][e]=r
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,4),sharey=True)
    for ax,(y,rows) in zip(axes,runs.items()):
        gate=Plateau();history={}
        mods,opts=([CheckpointRef(rows[0]["roles"][r]) for r in ROLES] for _ in range(2))
        for e,row in sorted(rows.items()):
            for r,m,o in zip(ROLES,mods,opts):
                for ref in (m,o):ref.epoch=e;ref.checkpoint=row["roles"][r]["checkpoint"]
            mon=row["splits"]["monitor"]
            row["selector"]=observe(gate,mods,opts,e,mon["annual_pp"],mon["entries_week"],row["quartet"],history)
        for split,color in (("fit","tab:blue"),("monitor","tab:orange")):
            for i,version,style in ((0,"original",":"),(1,"corrected","-")):
                ax.plot([0,1],[rows[e]["comparison"][split]["return_pct"][i] for e in (0,1)],style,
                        color=color,marker="o",label=f"{split} {version}")
        ax.set(title=f"H{y}",xticks=[0,1],xlabel="Epoch");ax.grid(alpha=.2)
    axes[0].set_ylabel("Cumulative net return (%)");axes[-1].legend(fontsize=8);fig.tight_layout()
    fig.savefig(out/"comparison.png");plt.close(fig)
    publish(out/"RESULT.json",dict(scope="non-governing paired E0/E1; no B0 or weekly refit",
            stop="predeclared_single_full_epoch",seed=7,correction=IMPACT,runs=runs))

if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]) if len(sys.argv)>3 else Path("/var/tmp/role636.evidence-02"))
