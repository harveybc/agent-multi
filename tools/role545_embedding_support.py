"""Read-only support diagnostics for the frozen economic head of 544."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]/"docs/work_plan/545_embedding_support"
SOURCE = OUT.parent/"544_deterministic_lad"


def support(train, monitor):
    low, high = train.min(0), train.max(0)
    outside = (monitor < low) | (monitor > high)
    return low, high, outside, np.clip(monitor, low, high)


def compare(a, b, flag, inv_week, draws):
    # Subtract two row-weighted means; draw the same weeks for both.
    def totals(x, mask):
        return tuple(np.bincount(inv_week, weights=v, minlength=draws.shape[1])
                     for v in (np.where(mask,x,0), mask))
    s1,n1 = totals(a,flag)
    s0,n0 = totals(b,~flag)
    out = {"weeks_high": int((n1>0).sum()), "weeks_other": int((n0>0).sum()),
           "delta_high_minus_other": None, "ci95": None, "valid_draws": 0}
    if n1.sum() and n0.sum():
        out["delta_high_minus_other"] = s1.sum()/n1.sum() - s0.sum()/n0.sum()
    if min(out["weeks_high"],out["weeks_other"]) >= 5:
        h,l = n1[draws].sum(1),n0[draws].sum(1)
        ok = (h>0)&(l>0)
        boot = s1[draws].sum(1)[ok]/h[ok]-s0[draws].sum(1)[ok]/l[ok]
        out.update(ci95=np.quantile(boot,[.025,.975]).tolist(),valid_draws=int(ok.sum()))
    return out


def main():
    from tools.role541_shared_encoder import data
    f,x = data()
    n = int((f.year<2022).sum())
    assert (n,len(f)-n)==(5600,1404)
    p = pd.read_csv(SOURCE/"predictions.csv.gz",float_precision="round_trip")
    np.testing.assert_array_equal(p.t,f.t)
    target = f[["buy","sell"]].to_numpy()
    with np.load(SOURCE/"weights_and_duals.npz") as a:
        z = (x.astype(float)-a["center"]) @ a["transform"]
        w,mu,sd = a["real_w"],a["real_mu"],a["real_sd"]
    train,val = z[:n],z[n:]
    low,high,outside,clipped = support(train,val)
    raw_out = support(x[:n],x[n:])[2]
    pred = z @ w[1:]+w[0]
    np.testing.assert_allclose(mu+sd*pred,p[["real_buy_fit","real_sell_fit"]],atol=1e-10)
    actual = (target[n:]-mu)/sd
    head = abs(pred[n:]-actual)
    const = abs(target[n:]-np.median(target[:n],axis=0))/sd
    clip = abs(clipped@w[1:]+w[0]-actual)
    excess = head-const
    prev = json.loads((SOURCE/"result.json").read_text())
    np.testing.assert_allclose(excess.mean(),prev["vs_constant_median"]["delta"], atol=1e-12)
    radius = np.sqrt(np.square(val).mean(1))
    p95 = np.quantile(np.sqrt(np.square(train).mean(1)),.95)
    p75 = np.quantile(radius,.75)
    t = f.t.iloc[n:].to_numpy()
    dates = pd.to_datetime(t,unit="s",utc=True).tz_localize(None)
    _,inv = np.unique(dates.to_period("W-SUN"),return_inverse=True)
    weeks = max(inv)+1
    draws = np.random.default_rng(545).integers(weeks,size=(10000,weeks))
    masks = {"outside":outside.any(1),"upper_quarter":radius>p75}
    rows = pd.DataFrame(dict(t=t, outside_axes=outside.sum(1),raw_outside_axes=raw_out.sum(1),
                             radius=radius,above_train_p95=radius>p95,**masks))
    axes = pd.DataFrame(dict(pc=np.arange(1,len(low)+1),train_min=low,train_max=high,
                             monitor_min=val.min(0),monitor_max=val.max(0),
                             outside_count=outside.sum(0)))
    disp = abs(val-clipped).mean(0)
    for i,side in enumerate(["buy","sell"]):
        axes["mean_abs_shift_"+side] = disp*abs(w[1:,i])
        for name,loss in [("lad",head),("median",const),("clip",clip)]:
            rows[name+"_"+side] = loss[:,i]
    groups = []
    contrasts = {}
    for name,mask in masks.items():
        for label,m in [("high",mask),("other",~mask)]:
            if not m.any():
                continue
            groups.append(dict(split=name,group=label,n=int(m.sum()),lad=head[m].mean(),
                median=const[m].mean(),excess=excess[m].mean(),buy_excess=excess[m,0].mean(),
                sell_excess=excess[m,1].mean(),net_excess_share=excess[m].sum()/excess.sum()))
        v = excess.mean(1)
        contrasts[name] = compare(v,v,mask,inv,draws)
    g = np.bincount(inv,weights=(clip-head).mean(1))
    sizes = np.bincount(inv)
    clip_ci = np.quantile(g[draws].sum(1)/sizes[draws].sum(1),[.025,.975])
    result = dict(n_train=n,n_monitor=len(t),weeks=int(weeks),train_radius_p95=p95,
        monitor_radius_p75=p75,above_train_p95=int((radius>p95).sum()),
        raw_outside=int(raw_out.any(1).sum()),pc_outside=int(outside.any(1).sum()),
        pc_touched=int(outside.any(0).sum()),comparisons=contrasts,groups=groups,
        mae_lad=head.mean(),mae_median=const.mean(),mae_clipped=clip.mean(),
        clip_minus_lad=(clip-head).mean(),clip_delta_ci95=clip_ci.tolist())
    for df,filename in [(axes,"axes.csv"),(rows,"windows.csv.gz")]:
        df.to_csv(OUT/filename,index=False,compression={"method":"gzip","mtime":0}
                  if filename.endswith(".gz") else None)
    (OUT/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
