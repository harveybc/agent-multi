"""Frozen return/log-return 2x2 sensitivity study on 2019 data only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tools.role526_frozen_forward import HEADS, H6, load_frozen
from tools.role527_paired_ablation import CHANNEL, masked

LOG_CHANNEL = "technical.log_return_1"


def contrasts(b, r, l, rl):
    return {"R-B": r-b, "L-B": l-b, "RL-B": rl-b,
            "RL-R": rl-r, "RL-L": rl-l, "interaction": (rl-r)-(l-b)}


def run(a):
    model, enc, state, heads, meta, mask, _, hashes = load_frozen(a)
    old = json.loads((a.control/"audit.json").read_text())
    assert hashes == old["heads_sha256"] and meta["encoder_sha256"] == old["encoder_sha256"]
    names = mask["columns"]
    j, k = names.index(CHANNEL), names.index(LOG_CHANNEL)
    arms = {"B": (), "R": (j,), "L": (k,), "RL": (j,k)}
    rows, summaries, weeks, audit = [], [], [], {}
    a.out.mkdir(parents=True,exist_ok=True)
    with np.load(a.data) as d, model.loss.actor_network_params.to_module(model.actor), torch.inference_mode():
        enc.load_state_dict(state,strict=True)
        windows, ts = d["windows"], d["ts"]
        ix = [d["names"].tolist().index(n) for n in names]
        assert len(ix)==len(set(ix))==66 and (j,k)==(0,1)
        for split in ("early_stop","family_selection"):
            ref = pd.read_csv(a.control/f"paired_{split}.csv.gz",float_precision="round_trip")
            pos = np.searchsorted(ts,ref.t_ns)
            np.testing.assert_array_equal(ts[pos],ref.t_ns)
            span = mask["spans"][split]
            assert (len(pos)==span["n"] and np.all(np.diff(pos)>0) and ts[pos[0]]==span["first_ns"]
                    and ts[pos[-1]]==span["last_ns"] and (ts[pos]+H6<pd.Timestamp("2020",tz="UTC").value).all())
            y = d["y"][pos].reshape(-1).astype(float)
            np.testing.assert_array_equal(y,ref.actual)
            log = ref[["t_ns","actual","week"]].copy()
            chunks = {arm: [] for arm in arms}
            last = []
            for p in np.array_split(pos,np.arange(256,len(pos),256)):
                x = torch.from_numpy(windows[p][:,:,ix])
                assert x.shape[1:]==(13,66)
                last.append(x[:,-1,[j,k]].numpy())
                for arm, cols in arms.items():
                    v = masked(x,cols)
                    kept = [i for i in range(66) if i not in cols]
                    assert torch.equal(v[:,:,kept],x[:,:,kept])
                    if cols:
                        assert not v[:,:,list(cols)].any()
                    chunks[arm].append(enc({"features":v}))
            predictions,loss = {},{}
            for arm, group in chunks.items():
                z = torch.cat(group)/meta["embedding_scale"]
                pred = np.column_stack([heads[h](z).numpy().ravel().astype(float)
                                        *meta["target_std"]+meta["target_mean"] for h in HEADS])
                assert np.isfinite(pred).all()
                predictions[arm] = pred
                loss[arm] = abs(pred-y[:,None])
                for i,h in enumerate(HEADS):
                    log[f"{arm}_{h}"] = pred[:,i]
                    if arm in ("B","R"):
                        np.testing.assert_array_equal(pred[:,i],ref[("base_" if arm=="B" else "drop_")+h])
            log.to_csv(a.out/f"paired_{split}.csv.gz",index=False)
            nweek = log.groupby("week").size()
            draws = np.random.default_rng(528).integers(len(nweek),size=(10000,len(nweek)))
            changes = contrasts(*(loss[arm] for arm in arms))
            for label, delta in changes.items():
                means = delta.mean(axis=0)
                for h,v in zip(HEADS,means,strict=True):
                    rows.append(dict(split=split,contrast=label,head=h,delta=v))
                sums = pd.Series(delta.mean(axis=1)).groupby(log.week).sum().reindex(nweek.index)
                weeks.append(pd.DataFrame(dict(split=split,contrast=label,n=nweek,mean=sums/nweek)).reset_index())
                dist = sums.to_numpy()[draws].sum(axis=1)/nweek.to_numpy()[draws].sum(axis=1)
                lo,hi = np.quantile(dist,[.025,.975])
                summaries.append(dict(split=split,contrast=label,mean=means.mean(),lo=lo,hi=hi,
                    heads_plus=int((means>0).sum()),heads_minus=int((means<0).sum()),
                    weeks_plus=int((sums>0).sum()),weeks_minus=int((sums<0).sum())))
            v = np.concatenate(last)
            interaction = contrasts(*(predictions[arm] for arm in arms))["interaction"]
            audit[split] = dict(n=len(pos),weeks=len(nweek),parity_527_exact=True,
                last_lag_corr=float(np.corrcoef(v.T)[0,1]),prediction_interaction_mean_abs=float(abs(interaction).mean()),
                arm_mae={arm:float(err.mean()) for arm,err in loss.items()})
    pd.DataFrame(summaries).to_csv(a.out/"summary.csv",index=False)
    pd.DataFrame(rows).to_csv(a.out/"by_head.csv",index=False)
    pd.concat(weeks).to_csv(a.out/"weekly.csv",index=False)
    (a.out/"audit.json").write_text(json.dumps(dict(splits=audit,heads_sha256=hashes,
        encoder_sha256=meta["encoder_sha256"],dataset_sha256=meta["dataset_sha256"]),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("src","data","jobs","models","export","prior","control","out"):
        p.add_argument(k,type=lambda s:Path(s).resolve())
    run(p.parse_args())
