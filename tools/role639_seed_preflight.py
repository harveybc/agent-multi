"""Non-governing H4 preflight: actual seed consumption and prospective curve comparison."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tools.role618_curve_review import review

SEEDS = (7, 19, 43)


def compare(curves):
    """Compare complete trajectories, never job eligibility or profitability."""
    if sorted(seed for seed, _, _ in curves) != list(SEEDS):
        return {"state": "not_evaluable", "reason": "missing_duplicate_or_unknown_seed"}
    summaries = {}
    for seed, rows, stop in curves:
        last = len(rows) - 1
        if (stop == "cap" and last != 2000) or (stop == "patience" and not 180 <= last <= 2000):
            return {"state": "not_evaluable", "seed": seed, "reason": "invalid_terminal_epoch"}
        result = review(rows, stop)
        if stop == "patience" and result.get("representative_epoch") is None:
            result = dict(result, shape="not_evaluable", reason="patience_without_active_plateau")
        summaries[seed] = result
        i = result.get("representative_epoch")
        if i is not None:
            result["representative_monitor_pp"] = float(rows[i]["monitor_pp"])
    if any(r["shape"] == "not_evaluable" for r in summaries.values()):
        return {"state": "not_evaluable", "seeds": summaries}
    if any(r.get("representative_epoch") is None for r in summaries.values()):
        return {"state": "no_active_common_plateau", "seeds": summaries}
    def span(values):
        return max(values) - min(values)
    median_range = span([r["splits"]["monitor"]["medians_pp"][1] for r in summaries.values()])
    rep_range = span([r["representative_monitor_pp"] for r in summaries.values()])
    return dict(state="repeatable_curve" if max(median_range, rep_range) <= 2 else "discordant",
                median_range_pp=median_range, representative_range_pp=rep_range, seeds=summaries)


def probe(args):
    import numpy as np
    import torch
    from gymnasium import spaces
    from tools.role622_restart import DoubleTCNExtractor, ClassHead
    from tools.role633_strict import contract, key
    from tools.role630_trainer import Witness
    from tools.role620_h4_manifest import ROOT, FIT, MON, ROLES, digest, read
    from tools.role638_worker import corrected

    seed, data, candidate = args
    torch.set_num_threads(1)
    archive = read(ROOT / "docs/work_plan/638_corrected_clock_pair/RESULT.json")
    impact = read(candidate / "impact.json")
    if impact != archive["correction"]:
        raise ValueError("unrecognized corrected recipe")
    rec, t, x = corrected(candidate, data)
    shapes = [list(x[mask].shape) for mask in ((t >= FIT) & (t < MON), t >= MON)]
    del x
    results = {}
    for role in ROLES:
        parent, (_, arch, raw, ix, h, g, v, means) = contract(data, 4, role, seed)
        del raw
        ident = dict(parent, schema="strict-638-dst-v1", recipe=rec["identity"],
                     correction=key(impact), parent_contract=key(parent))
        torch.manual_seed(parent["initial_seed"])
        enc = DoubleTCNExtractor(spaces.Dict({"features": spaces.Box(-np.inf, np.inf,
                                 (13, 61), np.float32)}), rec, **arch)
        net = torch.nn.ModuleList([enc, ClassHead(enc.features_dim, role.startswith("CLOSE"))])
        observer = Witness()
        observer.initialize(net, (len(ix) + 511) // 512)
        order = torch.randperm(len(ix), generator=torch.Generator().manual_seed(parent["shuffle_seed"]))
        results[role] = dict(contract=key(ident), init=observer.initial, order=digest(order.numpy()),
                             rows=len(ix), targets=key([digest(a) for a in (ix, h, g, v, means)]))
        if seed == 7:
            r = archive["runs"]["4"]["1"]["roles"][role]
            if (observer.initial, results[role]["order"], key(ident), len(ix)) != (
                    r["gradient_samples"]["initial"], r["order"], r["contract"], r["visits"]):
                raise ValueError("seed-7 reference mismatch: " + role)
    return dict(seed=seed, shapes=shapes, roles=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "candidate", "output"):
        p.add_argument(field, type=Path)
    a = p.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = list(pool.map(probe, [(s, a.data, a.candidate) for s in SEEDS]))
    for run in runs:
        if run["shapes"] != [[22004, 13, 61], [5881, 13, 61]]:
            raise ValueError("unexpected H4 support")
    for role in runs[0]["roles"]:
        for field, count in (("init", 3), ("order", 3), ("contract", 3), ("targets", 1), ("rows", 1)):
            if len({r["roles"][role][field] for r in runs}) != count:
                raise ValueError(f"{role}: {field}")
    with a.output.open("x") as f:
        json.dump(dict(scope="NON_GOVERNING", years=4, completed_training_epochs=0, runs=runs),
                  f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
