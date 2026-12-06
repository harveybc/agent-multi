"""Prepare verified, portable inputs. Run on the host with the 567 archive."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from tools.role548_relative_refit import BASE, ROOT, configure, digest, network, sha


def prepare(arrays, dest):
    dest.mkdir(parents=True,exist_ok=True)
    packet=BASE/"datasets/option3-clock-v2-508/usdjpy.npz"
    pre=ROOT/"567_real_prefix"
    r=json.loads((pre/"receipt.json").read_text())
    old=json.loads((ROOT/"548_relative_refit/original/receipt.json").read_text())
    assert sha(packet)==r["packet"] and sha(pre/"real_prefix.csv.gz")==r["prefix_ledger"]
    pref=pd.read_csv(pre/"real_prefix.csv.gz",float_precision="round_trip")
    lab=pd.read_csv(ROOT/"539_target_pair/labelled.csv.gz",float_precision="round_trip")
    with np.load(packet) as p:
        ids=[p["names"].tolist().index(k) for k in r["columns"]]
        xp=p["windows"][pref.ix][:,:,ids]
        np.testing.assert_array_equal(p["ts"][pref.ix],pref.t.to_numpy()*10**9)
    assert hashlib.sha256(xp.tobytes()).hexdigest()==r["prefix_tensor_sha256"]
    with np.load(arrays) as a:
        x=a["original"]
        assert hashlib.sha256(x.tobytes()).hexdigest()==old["tensor"]
        np.testing.assert_array_equal(a["t"],lab.t)
        np.testing.assert_array_equal(a["y"],lab[["buy","sell"]])
    f=pd.concat([pref,lab],ignore_index=True)
    assert len(pref)==2101 and f.t.is_unique and f.t.is_monotonic_increasing
    assert (f.year<2022).sum()==7701 and (f.year==2022).sum()==1404
    assert f.exit[f.year<2022].max()<f.t[f.year==2022].min()
    np.savez(dest/"data.npz",x=np.concatenate([xp,x]), y=f[["buy","sell"]].to_numpy(),t=f.t.to_numpy())
    args=configure(SimpleNamespace(runtime=Path("/var/tmp/sac399-series/runtime"),
        jobs=BASE/"experiments/509-refit-v2",models=BASE/"experiments/512-usdjpy",
        data=packet,out=dest,device="cpu"))
    net=network(args,66,7)
    ck=ROOT/"532_paired_e2e/7_66/champion.pt"
    assert sha(ck)==old["seed_encoder"]
    net.load_state_dict(torch.load(ck,weights_only=True,map_location="cpu")["net"])
    net.head=torch.nn.Linear(208,2)
    torch.nn.init.zeros_(net.head.weight)
    torch.nn.init.zeros_(net.head.bias)
    assert digest(net.parameters())==old["init"]
    torch.save(net.state_dict(),dest/"init.pt")
    (dest/"spec.json").write_text(json.dumps(dict(cfg=args.cfg,recipe=args.recipe,scale=net.scale,
        init=old["init"],files={k:sha(dest/k) for k in ("data.npz","init.pt")})))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arrays",type=Path)
    p.add_argument("dest",type=Path)
    a=p.parse_args()
    prepare(a.arrays,a.dest)
