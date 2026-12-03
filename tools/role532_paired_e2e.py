"""Paired full-network USDJPY seasonal refits. All scores are in target price units."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1] / "docs/work_plan"
SEEDS = (7, 31, 71, 123, 251)
ARMS = (66, 65)
GROUPS = ["enc.branches."+str(i) for i in range(4)] + [
    "enc.fusion", "enc.post_fusion", "enc.core", "head"]


def read(p):
    return json.loads(p.read_text())


def save(p, obj):
    tmp = p.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(p)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Net(nn.Module):
    def __init__(self, enc, scale):
        super().__init__()
        self.enc = enc
        self.head = nn.Linear(208, 1)
        nn.init.normal_(self.head.weight, std=.05)
        nn.init.zeros_(self.head.bias)
        self.scale = scale

    def forward(self, x):
        return self.head(self.enc({"features": x}) / self.scale).flatten()


def project(full, small):
    src = full.state_dict()
    dst = small.state_dict()
    assert set(src) == set(dst)
    for k in dst:
        if k.startswith("enc.indices_"):
            continue
        v = src[k][:, 1:, :] if k == "enc.branches.0.0.conv.weight" else src[k]
        assert dst[k].shape == v.shape
        dst[k] = v
    small.load_state_dict(dst, strict=True)


def network(a, arm, seed):
    from agent_plugins.three_signal_sac import ThreeLogits
    cfg = a.cfg
    torch.manual_seed(seed)
    def create(recipe):
        return Net(ThreeLogits(recipe, cfg).encoder, a.meta["embedding_scale"])
    full = create(a.recipe)
    full.enc.fixed_fusion_offset.copy_(a.offset)
    if arm == 66:
        return full
    small = create(a.small)
    project(full, small)
    x = a.fit[0][:8].cpu().clone()
    x[:, :, 0] = 0
    with torch.no_grad():
        torch.testing.assert_close(full.eval()(x), small.eval()(x[:,:,1:]), atol=2e-6, rtol=0)
    return small


def configure(a):
    sys.path.insert(0, str(a.runtime))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    a.out.mkdir(parents=True, exist_ok=True)
    old = ROOT / "529_paired_refit"
    a.meta = read(ROOT/"525_batch_order/audit.json")
    receipt = read(old/"audit.json")
    a.recipe = read(a.models/"recipe.json")
    assert sha(a.models/"recipe.json") == read(ROOT/"523_encoder_export/result.json")["recipe_sha256"]
    assert sha(old/"65/recipe.json") == receipt["recipe65"]
    a.small = read(old/"65/recipe.json")
    cols = a.recipe["list"]["columns"]
    assert len(cols)==66 and cols[:2]==["technical.return_1","technical.log_return_1"]
    assert a.small["list"]["columns"] == cols[1:]
    encoder = ROOT/"523_encoder_export/encoder66.pt"
    assert sha(encoder) == a.meta["encoder_sha256"]
    a.offset = torch.load(encoder, weights_only=True, map_location="cpu")["fixed_fusion_offset"]
    cfg = read(a.jobs/"usdjpy/run.json")
    assert cfg["npz"] == a.meta["dataset_sha256"] == sha(a.data)
    a.cfg = cfg["effective"]["architecture"]
    with np.load(a.data) as d:
        names = d["names"].tolist()
        indices = [names.index(s) for s in cols]
        t, win, y = d["ts"], d["windows"], d["y"].reshape(-1)
        assert (np.diff(t)>0).all()
        for k, attr in [("fit","fit"), ("early_stop","monitor")]:
            ref = pd.read_csv(old/f"paired_{k}.csv.gz", float_precision="round_trip")
            ix = np.searchsorted(t, ref.t_ns)
            np.testing.assert_array_equal(t[ix], ref.t_ns)
            np.testing.assert_array_equal(y[ix], ref.actual)
            assert d["valid"][ix].all() and len(ix)==a.meta["splits"][k]["n"]
            x = np.ascontiguousarray(win[ix][:,:,indices])
            assert np.isfinite(x).all() and x.shape[1:]==(13,66)
            setattr(a, attr, (torch.from_numpy(x).to(a.device), torch.from_numpy(y[ix]).to(a.device)))
    return a


@torch.no_grad()
def predict(net, x, a):
    net.eval()
    return (torch.cat([net(b) for b in x.split(256)]).double()*a.meta["target_std"]
            + a.meta["target_mean"])


def run_one(a, arm, seed, *, fixed=False):
    dest = a.out/(f"{seed}_fixed" if fixed else f"{seed}_{arm}")
    dest.mkdir(exist_ok=True)
    if (dest/"done.json").exists():
        assert sha(dest/"champion.pt") == read(dest/"done.json")["sha256"]
        return
    net = network(a, arm, seed).to(a.device)
    if fixed:
        net.enc.requires_grad_(False)
    offset = 66-arm
    x, y = a.fit
    x = x[:,:,offset:].contiguous()
    v, vy = a.monitor
    v = v[:,:,offset:].contiguous()
    target = ((y.double()-a.meta["target_mean"])/a.meta["target_std"]).float()
    cache = None
    if fixed:
        from tools.role534_fixed_cache import fixed_cache
        cache = fixed_cache(net,x,v,a,seed)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=.004)
    best, champ, wait, lrwait, lr, epoch = np.inf, 0, 0, 0, 3e-4, 0
    history = []
    resume = dest/"resume.pt"
    best_path = dest/"champion.pt"
    if resume.exists():
        r = torch.load(resume, weights_only=False, map_location=a.device)
        net.load_state_dict(r["net"]); opt.load_state_dict(r["opt"])
        best, champ, wait, lrwait, lr, epoch, history = r["progress"]
        save(best_path, r["best_state"])
    while epoch < 2000 and wait < 80:
        epoch += 1
        tic = time.monotonic()
        order = np.random.default_rng([seed,epoch]).permutation(len(x))
        torch.manual_seed(10000*seed+epoch)
        net.train()
        for i, idx in enumerate(torch.as_tensor(order,device=a.device).split(256)):
            opt.zero_grad(set_to_none=True)
            estimate = net(x[idx]) if cache is None else net.head(cache[0][len(idx)][idx]).flatten()
            loss = (estimate-target[idx]).abs().mean()
            loss.backward()
            if i == 0 and epoch == 1:
                params = {k:p for k,p in net.named_parameters() if p.requires_grad}
                groups = ["head"] if fixed else GROUPS
                if fixed:
                    assert all(p.grad is None for p in net.enc.parameters())
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values())
                norms = {k:sum(float(p.grad.norm()) for n,p in params.items() if n.startswith(k+".")) for k in groups}
                assert min(norms.values()) > 0
                initial = {n:p.detach().clone() for n,p in params.items()}
            opt.step()
            if i == 0 and epoch == 1:
                changes = {k:max(float((initial[n]-p.detach()).abs().max()) for n,p in params.items()
                                 if n.startswith(k+".")) for k in groups}
                assert min(changes.values())>0
                (dest/"gradient.json").write_text(json.dumps(dict(norm=norms, update=changes,
                    order_sha256=hashlib.sha256(order.tobytes()).hexdigest()),indent=2)+"\n")
        if cache is None:
            tr = float((predict(net,x,a)-y).abs().mean())
            val = float((predict(net,v,a)-vy).abs().mean())
        else:
            from tools.role534_fixed_cache import readout
            tr = float((readout(net,cache[1],a)-y).abs().mean())
            val = float((readout(net,cache[2],a)-vy).abs().mean())
        assert np.isfinite([tr,val]).all()
        used = lr
        if val < best-1e-8:
            best, champ, wait, lrwait = val, epoch, 0, 0
            save(best_path,dict(net=net.state_dict(), opt=opt.state_dict(), epoch=epoch, val=best))
        else:
            wait += int(epoch>=100); lrwait += int(epoch>=20)
            if lrwait>=20 and lr/5 >= 4.8e-7-1e-15:
                c = torch.load(best_path, weights_only=True,map_location=a.device)
                net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"])
                lr = max(4.8e-7, lr/5); opt.param_groups[0]["lr"]=lr; lrwait=0
        history.append(dict(epoch=epoch, train=tr, monitor=val, best=best, champion=champ,
                            wait=wait, lrwait=lrwait, lr=used, next_lr=lr, seconds=time.monotonic()-tic))
        pd.DataFrame(history).to_csv(dest/"epochs.csv.tmp",index=False)
        (dest/"epochs.csv.tmp").replace(dest/"epochs.csv")
        if epoch%5==0 or wait>=80:
            save(resume,dict(net=net.state_dict(),opt=opt.state_dict(),best_state=torch.load(
                best_path, weights_only=True,map_location="cpu"),progress=(best,champ,wait,lrwait,lr,epoch,history)))
    c = torch.load(best_path, weights_only=True,map_location=a.device)
    net.load_state_dict(c["net"])
    assert abs(float((predict(net,v,a)-vy).abs().mean())-best)<1e-9
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frame=pd.DataFrame(history)
    ax=frame.plot(x="epoch",y=["train","monitor"],ylabel="H6 MAE")
    ax.axvline(champ,color="gray",ls=":"); ax.figure.savefig(dest/"epochs.png"); plt.close(ax.figure)
    (dest/"done.json.tmp").write_text(json.dumps(dict(seed=seed,arm=arm,epoch=epoch,champ=champ,best=best,
                stop="patience" if wait>=80 else "cap",sha256=sha(best_path)),indent=2)+"\n")
    (dest/"done.json.tmp").replace(dest/"done.json")


def finish(a):
    from tools.role531_sign_size import losses
    with np.load(a.data) as d:
        t, y = d["ts"], d["y"].reshape(-1)
        begin,end = (pd.Timestamp(z,tz="UTC").value for z in ["2021-01-01","2021-07-01"])
        ix = np.flatnonzero((t>=begin)&(t+pd.Timedelta(hours=6).value<end)&d["valid"]&d["input_ok"]&np.isfinite(y))
        ts, actual = t[ix], y[ix].astype(float)
        cols = [d["names"].tolist().index(n) for n in a.recipe["list"]["columns"]]
        xx = torch.from_numpy(np.ascontiguousarray(d["windows"][ix][:,:,cols])).to(a.device)
    log = pd.DataFrame(dict(t_ns=ts,actual=actual))
    errors = {}; runs = []
    for arm in ARMS:
        forecasts=[]
        for seed in SEEDS:
            dest = a.out/f"{seed}_{arm}"
            r = read(dest/"done.json")
            net = network(a,arm,seed).to(a.device)
            assert sha(dest/"champion.pt")==r["sha256"]
            net.load_state_dict(torch.load(dest/"champion.pt",weights_only=True,map_location=a.device)["net"])
            p=predict(net,xx[:,:,66-arm:].contiguous(),a).cpu().numpy()
            log[f"p{arm}_{seed}"]=p; forecasts.append(p)
            runs.append(dict(**r, mae=np.abs(p-actual).mean()))
        errors[arm]=losses(actual[:,None],np.column_stack(forecasts),0,0)
    dt=pd.to_datetime(ts,utc=True)
    week=dt.normalize()-pd.to_timedelta(dt.weekday,unit="D")
    verdict={}
    for k in ("mae","sign_penalty"):
        diff=(errors[65][k]-errors[66][k]).mean(axis=1)
        g=pd.Series(diff).groupby(week).agg(["sum","count"])
        idx=np.random.default_rng(532).integers(len(g),size=(10000,len(g)))
        ci=np.quantile(g["sum"].to_numpy()[idx].sum(1)/g["count"].to_numpy()[idx].sum(1),[.025,.975])
        verdict[k]=dict(delta=diff.mean(),ci=ci.tolist())
    verdict["naive"]=abs(actual).mean()
    verdict["eligible65"]=bool(all(r["mae"]<verdict["naive"] for r in runs) and
                              all(verdict[k]["ci"][1]<.0001 for k in ("mae","sign_penalty")))
    log.to_csv(a.out/"predictions.csv.gz",index=False); pd.DataFrame(runs).to_csv(a.out/"runs.csv",index=False)
    (a.out/"decision.json").write_text(json.dumps(verdict,indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("runtime","data","jobs","models","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--device",default="cuda")
    a = configure(p.parse_args())
    for seed in SEEDS:
        for arm in ARMS:
            run_one(a,arm,seed)
    finish(a)
