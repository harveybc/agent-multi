"""CPU diagnostic only. Inspect the last two observed slots at each H4 FIT origin."""
import argparse
import csv
from pathlib import Path

import numpy as np

from tools.role620_h4_manifest import FIT, MON, read
from tools.role638_worker import corrected


def audit(candidate, data):
    ref = Path(__file__).resolve().parents[1] / "docs/work_plan/638_corrected_clock_pair/RESULT.json"
    if read(candidate / "impact.json") != read(ref)["correction"]:
        raise ValueError("unknown recipe correction")
    recipe, t, x = corrected(candidate, data)
    x = x[(t >= FIT) & (t < MON)]
    if x.shape != (22004, 13, 61) or not np.isfinite(x).all():
        raise ValueError("unexpected FIT support")
    groups = recipe["representation"]["resolved"]
    by_index = {j: (name, kind) for name, kind, indices in
                zip(groups["names"], groups["kinds"], groups["indices"], strict=True) for j in indices}
    if sorted(by_index) != list(range(61)) or sum(map(len, groups["indices"])) != 61:
        raise ValueError("invalid group map")
    popcount = np.array([i.bit_count() for i in range(16)])
    for j, spec in enumerate(recipe["tensor"]["columns"]):
        if spec["tensor_name"] != recipe["list"]["columns"][j]:
            raise ValueError("misaligned column")
        z = x[:, -2:, j]
        edges = np.quantile(z[:, 1], np.arange(1, 16) / 16, method="linear")
        a, b = np.searchsorted(edges, z, side="right").T
        delta = abs(a-b)
        flips = popcount[(a ^ (a >> 1)) ^ (b ^ (b >> 1))]
        group, kind = by_index[j]
        yield dict(column=spec["tensor_name"], upstream=spec["upstream"]["decision"],
                   scaler=recipe["scaler"]["policy"], group=group, branch=kind, fit_origins=len(z),
                   unique_edges=len(np.unique(edges)), occupied_levels=len(np.unique(b)),
                   pct_same=round(100*np.mean(delta == 0), 3), pct_adjacent=round(100*np.mean(delta == 1), 3),
                   pct_skip_levels=round(100*np.mean(delta > 1), 3),
                   pct_multibit_gray=round(100*np.mean(flips > 1), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "data", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rows = list(audit(args.candidate, args.data))
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
