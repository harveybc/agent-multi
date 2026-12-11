"""Freeze scalar reconstruction codebooks and role-balanced sensitivity on FIT only."""
from pathlib import Path
import os
import sys

import numpy as np
import torch
from gymnasium import spaces
from tools.role644_analysis import CLOCK, DATA, FIT, MON, ROOT, ROLES, corrected, read, checked, logits, ClassHead, DoubleTCNExtractor
from tools.role620_h4_manifest import digest, file_sha
from tools.role633_strict import key
from tools.role642_epoch_journal import publish

PROTECTED = ("cal.", "ev.", "rg.gmm.", "hb.r1.phase", "px.hours_since_session")


def fit_book(f, levels):
    if not np.isfinite(f).all() or not len(f):
        raise ValueError("invalid calibration support")
    unique = np.unique(f)
    if len(unique) <= levels:
        return dict(cuts=((unique[:-1].astype(float)+unique[1:])/2).tolist(), centers=unique.tolist())
    cuts = np.quantile(f, np.arange(1, levels)/levels)
    bins = np.searchsorted(cuts, f, side="right")
    counts = np.bincount(bins, minlength=levels)
    used = np.flatnonzero(counts)
    centers = np.bincount(bins, weights=f, minlength=levels)[used]/counts[used]
    return dict(cuts=cuts.tolist(), centers=np.interp(np.arange(levels), used, centers).tolist())


def encode(x, book):
    return np.asarray(book["centers"], x.dtype)[np.searchsorted(book["cuts"], x, side="right")]


@torch.inference_mode()
def ranking(rec, fit, times, books, archive):
    years = times.astype("datetime64[ns]").astype("datetime64[Y]")
    if list(np.unique(years).astype(str)) != ["2020","2021","2022","2023"]:
        raise ValueError("precision ranking must only inspect four FIT years")
    ix = np.concatenate([np.flatnonzero(years==y)[np.linspace(0,(years==y).sum()-1,128,dtype=int)]
                         for y in np.unique(years)])
    probe = torch.from_numpy(fit[ix]); scratch = probe.clone()
    arch = read(DATA/"MODEL_CONFIG.json")["architecture"].copy(); arch.pop("head_width")
    cols=rec["list"]["columns"]; names=list(books)
    ranks=[]; scores={}; parents={}
    for role in ROLES:
        ck=CLOCK/"results"/role/"4/1/reference.pt"
        checked(ck,archive[role]["checkpoint"]);parents[role]=file_sha(ck)
        enc=DoubleTCNExtractor(spaces.Dict({"features":spaces.Box(-np.inf,np.inf,(13,61),np.float32)}),rec,**arch)
        net=torch.nn.ModuleList([enc,ClassHead(enc.features_dim,role.startswith("CLOSE"))]).eval()
        net.load_state_dict(torch.load(ck, map_location="cpu",weights_only=True)["state"]["net"])
        ref=logits(net,probe); delta=[]
        for name in names:
            i=cols.index(name)
            scratch[:,:,i]=torch.from_numpy(encode(probe[:,:,i].numpy(),books[name]["4"]))
            delta.append(float((logits(net,scratch)-ref).abs().mean()))
            scratch[:,:,i]=probe[:,:,i]
        scores[role]=dict(zip(names,delta))
        # Equal influence per role. Ties receive the same average rank.
        from scipy.stats import rankdata
        ranks.append(rankdata(-np.array(delta)))
    order=np.argsort(np.mean(ranks,axis=0),kind="stable")
    return [names[i] for i in order[:(len(names)+3)//4]],scores,parents


def prepare(dest):
    os.umask(0o077); dest.mkdir(parents=True,exist_ok=True); torch.set_num_threads(2)
    rec,t,x=corrected(CLOCK,DATA); t,x=t[t>=FIT],x[t>=FIT]
    n=np.searchsorted(t,MON); names=rec["list"]["columns"]
    active=[s for s in names if not s.startswith(PROTECTED)]
    if (len(active),len(names),n,len(t)-n)!=(47,61,22004,5881):raise ValueError("panel drift")
    archive=read(ROOT/"docs/work_plan/638_corrected_clock_pair/RESULT.json")
    books={s:{str(b):fit_book(x[:n,:,names.index(s)].ravel(),2**b) for b in (4,8)} for s in active}
    high,score,parents=ranking(rec,x[:n],t[:n],books,archive["runs"]["4"]["1"]["roles"])
    config=dict(columns=names,books=books,high=high,sensitivity=score,ranking_weights=parents,fit_clock=digest(t[:n]))
    np.save(dest/"time.npy",t)
    manifest=dict(config=config,clock=file_sha(dest/"time.npy"),arms={})
    for arm in "ABC":
        p=dest/(arm+".npy"); a=np.lib.format.open_memmap(p,"w+",dtype=x.dtype,shape=x.shape);a[:]=x
        for s in active if arm!="A" else []:
            i=names.index(s); b="8" if arm=="B" or s in high else "4"
            a[:,:,i]=encode(x[:,:,i],books[s][b])
            if np.unique(a[:,:,i]).size>2**int(b):raise ValueError("invalid levels")
        for i,s in enumerate(names):
            if s not in active:np.testing.assert_array_equal(a[:,:,i],x[:,:,i])
        a.flush()
        manifest["arms"][arm]=dict(file=file_sha(p),fit=digest(a[:n]),monitor=digest(a[n:]))
    if len({v["file"] for v in manifest["arms"].values()})!=3:raise ValueError("inert treatment")
    publish(dest/"manifest.json",manifest)


if __name__=="__main__":prepare(Path(sys.argv[1]))
