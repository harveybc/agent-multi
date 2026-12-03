"""Cold CPU replay of 532 GPU champions. Never called before the paired decision exists."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tools.role532_paired_e2e import ARMS, SEEDS, configure, network, predict, sha


def replay(a):
    if not (a.out/"decision.json").is_file():
        raise ValueError("paired decision required before replay")
    a.device="cpu"
    configure(a)
    frame=pd.read_csv(a.out/"predictions.csv.gz",float_precision="round_trip")
    with np.load(a.data) as d:
        ts=d["ts"]
        pos=np.searchsorted(ts,frame.t_ns)
        begin,stop=[pd.Timestamp(s,tz="UTC").value for s in ("2021-01","2021-07")]
        scope=(ts>=begin)&(ts<stop)
        available=scope & d["input_ok"]
        expected=available & d["valid"] & np.isfinite(d["y"].ravel()) & (ts+pd.Timedelta(hours=6).value<stop)
        np.testing.assert_array_equal(ts[expected],frame.t_ns)
        np.testing.assert_array_equal(d["y"].ravel()[pos],frame.actual)
        idx=[d["names"].tolist().index(s) for s in a.recipe["list"]["columns"]]
        x=torch.from_numpy(np.ascontiguousarray(d["windows"][pos][:,:,idx]))
    report=dict(session_rows=int(scope.sum()),input_ok=int(available.sum()),scored=len(pos),pairs={},
                fit=len(a.fit[1]),monitor=len(a.monitor[1]),torch=str(torch.__version__),
                initial_offset_sha256=a.meta["encoder_sha256"],
                inputs_sha256=sha(a.data),runtime_sha256={f:sha(a.runtime/f) for f in (
                    "agent_plugins/three_signal_sac.py","agent_plugins/double_tcn_probe.py",
                    "agent_plugins/causal_patch_attention.py","agent_plugins/temporal_features.py",
                    "agent_plugins/temporal_stage_config.py")})
    for s in SEEDS:
        nets={arm:network(a,arm,s).eval() for arm in ARMS}
        for k,small in nets[65].named_parameters():
            full=dict(nets[66].named_parameters())[k]
            expected=full[:,1:,:] if k=="enc.branches.0.0.conv.weight" else full
            torch.testing.assert_close(small,expected,rtol=0,atol=0)
        for arm,net in nets.items():
            initial={k:v.detach().clone() for k,v in net.named_parameters()}
            folder=a.out/f"{s}_{arm}"; file=folder/"champion.pt"
            assert sha(file)==json.loads((folder/"done.json").read_text())["sha256"]
            ck=torch.load(file,weights_only=True,map_location="cpu")
            net.load_state_dict(ck["net"])
            changes={k:float((v.detach()-initial[k]).abs().max()) for k,v in net.named_parameters()}
            forecasts=predict(net,x[:,:,66-arm:].contiguous(),a).numpy()
            diff=abs(forecasts-frame[f"p{arm}_{s}"]).max()
            np.testing.assert_allclose(forecasts,frame[f"p{arm}_{s}"],atol=2e-6,rtol=0)
            report["pairs"][f"{s}_{arm}"]=dict(max_cpu_gpu=float(diff),n_parameters=sum(
                p.numel() for p in net.parameters()),tensors_changed=sum(v>0 for v in changes.values()),
                trainable_tensors=len(changes))
    (a.out/"cold_replay.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("runtime","data","jobs","models","out"):
        p.add_argument(k,type=Path)
    replay(p.parse_args())
