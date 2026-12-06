"""Independent CPU inference and component drift after the six GPU fits."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from role568_worker import ARMS, Net


def audit(root,bundle):
    torch.set_num_threads(1)
    spec=json.loads((bundle/"spec.json").read_text())
    initial=torch.load(bundle/"init.pt",weights_only=True,map_location="cpu")
    with np.load(bundle/"data.npz") as d:
        x=torch.from_numpy(d["x"][7701:])
        times=d["t"][7701:]
        truth=d["y"][7701:]
    rows=[]
    for seed in (7,31):
        for arm in ARMS:
            dest=root/f"{seed}-{arm}"
            pack=torch.load(dest/"champion.pt",weights_only=True,map_location="cpu")
            net=Net(spec).eval()
            net.load_state_dict(pack["net"])
            mu,sd=np.array(pack["mu"]),np.array(pack["sd"])
            with torch.inference_mode():
                pred=torch.cat([net(b) for b in x.split(256)]).numpy().astype(float)*sd+mu
            ref=pd.read_csv(dest/"pred.csv",float_precision="round_trip")
            np.testing.assert_array_equal(times,ref.t)
            max_diff=float(abs(pred-ref[["buy","sell"]].to_numpy()).max())
            assert max_diff<0.001, "CPU reload differs by >= 0.001 basis points"
            row=dict(seed=seed,arm=arm,max_abs_bp=max_diff,
                     monitor=float((abs(pred-truth)/sd).mean()),champ=pack["champ"])
            for group in ["enc.branches."+str(i) for i in range(4)]+["enc.core","enc.fusion","enc.post_fusion","head"]:
                terms=[(v.detach().double()-initial[k].double()).square().sum()
                    for k,v in net.named_parameters() if k.startswith(group+".")]
                assert terms and sum(terms)>0
                row[group]=sum(terms).sqrt().item()
            rows.append(row)
    pd.DataFrame(rows).to_csv(root/"cpu_reload.csv",index=False)


if __name__=="__main__":
    audit(*(Path(arg) for arg in sys.argv[1:]))
