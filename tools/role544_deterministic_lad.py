"""Conditional linear LAD diagnostic. CPU only; no monitor-based fitting."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

OUT = Path(__file__).resolve().parents[1] / "docs/work_plan/544_deterministic_lad"


def basis(x, n):
    center = x[:n].mean(0)
    _, s, vt = np.linalg.svd(x[:n] - center, full_matrices=False)
    keep = s > s[0] * max(x[:n].shape) * np.finfo(float).eps
    transform = vt[keep].T * (np.sqrt(n) / s[keep])
    return np.column_stack((np.ones(len(x)), (x - center) @ transform)), center, transform


def lad(d, y):
    # If a linear solution already has zero residual, u=0 certifies optimality.
    w = np.linalg.lstsq(d, y, rcond=None)[0]
    u = np.zeros(len(y))
    if np.max(abs(y - d @ w)) > 1e-10:
        opt = linprog(-y, A_eq=d.T, b_eq=np.zeros(d.shape[1]), bounds=(-1, 1),
                      method="highs-ipm")
        if not opt.success:
            raise RuntimeError(opt.message)
        w, u = -opt.eqlin.marginals, opt.x
    primal = abs(y - d @ w).mean()
    dual = y @ u / len(y)
    residual = abs(d.T @ u).max() / len(y)
    assert abs(primal - dual) <= 1e-6 and residual <= 1e-7 and abs(u).max() <= 1+1e-10
    return w, u, dict(primal=primal, dual=dual, gap=abs(primal-dual), feasibility=residual)


def main():
    from tools.role541_shared_encoder import data
    f, x = data()
    x = x.astype(float)
    n = int((f.year < 2022).sum())
    d, center, transform = basis(x, n)
    j = np.arange(1, x.shape[1]+1)
    plant = x @ np.column_stack((np.cos(.41*j), np.sin(.73*j))) / np.sqrt(len(j)) + [.37, -.21]
    real = f[["buy", "sell"]].to_numpy()
    log = dict(n_train=n, n_monitor=len(f)-n, rank=d.shape[1]-1)
    weights = dict(center=center, transform=transform)
    table = f[["t", "year"]].copy()
    for name, target in [("plant", plant), ("real", real)]:
        mu, sd = target[:n].mean(0), target[:n].std(0)
        norm = (target-mu)/sd
        ws = []
        for k, side in enumerate(["buy", "sell"]):
            w, u, cert = lad(d[:n], norm[:n,k])
            ws.append(w)
            weights[name+"_"+side+"_u"] = u
            p = d @ w
            err = abs(p - norm[:, k])
            cert.update(train=err[:n].mean(), monitor=err[n:].mean())
            log[name+"_"+side] = cert
            print(name, side, cert, flush=True)
            if name == "plant":
                assert max(cert["train"], cert["monitor"]) <= 1e-5
            table[name+"_"+side] = target[:,k]
            table[name+"_"+side+"_fit"] = mu[k]+sd[k]*p
        weights.update({name+"_w": np.column_stack(ws), name+"_mu": mu, name+"_sd": sd})
    fitted = table[["real_buy_fit","real_sell_fit"]].to_numpy()
    losses = (abs(fitted-real)/sd).mean(1)
    prev = pd.read_csv(OUT.parent/"543_neutral_start/loss.csv.gz")
    np.testing.assert_array_equal(prev.t, table.t.iloc[n:])
    for ref, v in [("constant_mean", mu), ("constant_median", np.median(real[:n],axis=0))]:
        np.testing.assert_allclose(prev[ref], (abs(real[n:]-v)/sd).mean(1), atol=1e-12)
    weeks = pd.to_datetime(prev.t,unit="s",utc=True).dt.tz_localize(None).dt.to_period("W-SUN")
    for ref in ["constant_median","constant_mean","neutral"]:
        diff = losses[n:]-prev[ref].to_numpy()
        g = pd.Series(diff).groupby(weeks).agg(["sum","size"])
        ix = np.random.default_rng(544).integers(len(g),size=(10000,len(g)))
        boot = g["sum"].to_numpy()[ix].sum(1)/g["size"].to_numpy()[ix].sum(1)
        log["vs_"+ref] = dict(reference=prev[ref].mean(), delta=diff.mean(),
                              weeks=len(g), ci=np.quantile(boot,[.025,.975]).tolist())
    log["train_mae"], log["monitor_mae"] = losses[:n].mean(), losses[n:].mean()
    np.savez_compressed(OUT/"weights_and_duals.npz", **weights)
    table.to_csv(OUT/"predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (OUT/"result.json").write_text(json.dumps(log, indent=2)+"\n")


if __name__ == "__main__":
    main()
