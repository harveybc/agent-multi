"""Verify exported champions and measure their unrotated activation ranges."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from tools.role548_relative_refit import ARMS,BASE,OUT,configure,network


def replay(path):
    a = configure(SimpleNamespace(runtime=Path("/var/tmp/sac399-series/runtime"),
        jobs=BASE/"experiments/509-refit-v2",models=BASE/"experiments/512-usdjpy",
        data=BASE/"datasets/option3-clock-v2-508/usdjpy.npz",out=OUT,device="cpu"))
    rows = []
    with np.load(path) as d, torch.inference_mode():
        for arm in ARMS:
            ck = torch.load(OUT/arm/"champion.pt",weights_only=True,map_location="cpu")
            model = network(a,66,7)
            model.head = torch.nn.Linear(208,2)
            model.load_state_dict(ck["net"])
            model.eval()
            zs,ps = [],[]
            for v in torch.from_numpy(d[arm]).split(256):
                z = model.enc({"features":v})/ck["scale"]
                zs.append(z.numpy())
                ps.append(model.head(z))
            pred = torch.cat(ps).double()*ck["sd"]+ck["mu"]
            p = pd.read_csv(OUT/arm/"pred.csv.gz",float_precision="round_trip")
            np.testing.assert_array_equal(p.t,d["t"])
            np.testing.assert_array_equal(p[["buy","sell"]].to_numpy(),pred.numpy())
            z = np.concatenate(zs)
            outside = (z[5600:]<z[:5600].min(0))|(z[5600:]>z[:5600].max(0))
            rows.append(dict(arm=arm,reproduced=pred.numel(),monitor=len(outside),dimensions=z.shape[1],
                             outside=int(outside.any(1).sum()),coordinate_fraction=outside.mean()))
    return pd.DataFrame(rows)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path",type=Path)
    replay(p.parse_args().path).to_csv(OUT/"embedding.csv",index=False)
