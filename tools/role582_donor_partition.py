"""Account exactly for real H6 origins omitted by the triplet requirement."""
import json
from pathlib import Path
import sys

import numpy as np

from tools.role578_sequence import attach, fit_blocks, market_windows, prepare


def classify(ids,starts):
    w=ids[starts[:,None]+np.arange(7)]
    full=(w>=0).all(axis=1)
    return np.select([full&(w==w[:,:1]).all(axis=1),full,(w>=0).any(axis=1)],
                     ["inside","crossing","partial"],default="uncovered")


def main():
    train,_,th,fit,_,_,_=prepare()
    origins=market_windows(train,range(2018,2021))
    panel=attach(origins.loc[origins.past],((train.BidOpen+train.AskOpen)/2).to_numpy())
    ids,n=fit_blocks(train,th)
    assert n==len(fit)
    panel=panel.assign(kind=classify(ids,panel.row.to_numpy()))
    stats={k:dict(n=len(g),mean_bp=float(g.move.mean()),mean_abs_bp=float(g.move.abs().mean()))
           for k,g in panel.groupby("kind")}
    for col,truth in (("mean_bp",panel.move.mean()),("mean_abs_bp",panel.move.abs().mean())):
        np.testing.assert_allclose(sum(s["n"]*s[col] for s in stats.values())/len(panel),truth)
    return dict(decision="diagnostic_only",n=len(panel),classes=stats)


if __name__=="__main__":
    (Path(sys.argv[1])/"result.json").write_text(json.dumps(main(),indent=2,allow_nan=False)+"\n")
