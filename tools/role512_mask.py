"""Seal a pre-2020 family mask for historical USDJPY walk-forward runs."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from tools.role509_refit import sha


def run(src, data, jobs, out):
    sys.path.insert(0,str(src))
    import torch
    import train_option3_select as opt
    import train_phase2_step4 as step4
    step=step4.step3
    opt.INNER="inner train [2019-01-01, 2019-07-01)"
    cfg=json.loads((jobs/"usdjpy/run.json").read_text())
    path=data/"usdjpy.npz"
    assert sha(path)==cfg["npz"]
    plan=opt.load_plan(src/"OPTION3_SELECT_PLAN.md")
    x=opt.load_asset(path,plan)
    t=x["ts"]
    assert t.max()<opt.ns("2024-01-01")
    def part(lo,hi):
        return np.flatnonzero(x["valid"]&(t>=opt.ns(lo))&(t+6*3600*10**9<opt.ns(hi)))
    fit=part("2016-01-01","2019-01-01")
    es=part("2019-01-01","2019-07-01")
    score=part("2019-07-01","2020-01-01")
    assert len(fit)>=1575 and min(len(es),len(score))>=200
    recipe=opt.make_recipe("usdjpy",x["groups"],plan)
    model=step.fresh_model(recipe,cfg["effective"])
    head=step4.make_head("linear",model.actor_net.encoder.features_dim,[6],6.)
    opt.prep_fit(model,head,x["windows"],x["y"],fit,es,plan,out/"prep","512_pre2019",step)
    pt=out/"prep/champion.pt"
    ck=torch.load(pt,map_location="cpu",weights_only=False)
    head=opt.load_head(model,ck["head"])
    mask=opt.select_families(model,head,x,score,ck,plan,step)
    cols=opt.whole_families(x["names"],x["groups"],mask["selected"])
    selected=opt.subset_recipe(recipe,cols)
    (out/"recipe.json").write_text(json.dumps(selected))
    spans={key:dict(n=len(ix),first_ns=int(t[ix[0]]),last_ns=int(t[ix[-1]])) for key,ix in
           (("fit",fit),("early_stop",es),("family_selection",score))}
    (out/"mask.json").write_text(json.dumps(dict(spans=spans,columns=cols,checkpoint=sha(pt),
        recipe=sha(out/"recipe.json"),dataset=sha(path),epochs=ck["record"]["epoch"],
        champion=ck["record"]["best_epoch"],families=sorted({c.split(".")[0] for c in cols}),
        sources={p.name:sha(p) for p in src.glob("train*.py")}),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("src","data","jobs","out"):
        p.add_argument(k,type=lambda value: Path(value).resolve())
    a=p.parse_args()
    run(a.src,a.data,a.jobs,a.out)
