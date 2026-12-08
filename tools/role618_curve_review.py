"""NON_GOVERNING: inspect one calibration trajectory, never authorize a job.

CSV: epoch (0..N), train_pp, monitor_pp (annualized net percent, not
fractions), train_entries_week, monitor_entries_week. One pre-export
evaluation per epoch. Use a separate output directory for each fit.
"""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median, quantiles


def review(rows, stop_reason):
    result = {"scope": "NON_GOVERNING", "stop_reason": stop_reason,
              "shape": "not_evaluable", "reason": None}
    if stop_reason not in {"patience", "cap"}:
        return dict(result, reason="incomplete_or_unknown_stop")
    if len(rows) < 101:
        return dict(result, reason="requires_epoch_zero_and_100_full_epochs")
    curves = {}
    try:
        if [int(r["epoch"]) for r in rows] != list(range(len(rows))):
            return dict(result, reason="noncontiguous_epochs")
        for field in ("train_pp", "monitor_pp", "train_entries_week", "monitor_entries_week"):
            curves[field] = [float(r[field]) for r in rows]
            if not all(math.isfinite(x) for x in curves[field]):
                return dict(result, reason="nonfinite_" + field)
            if field.endswith("_week") and min(curves[field]) < 0:
                return dict(result, reason="negative_frequency")
            if field.endswith("_pp") and min(curves[field]) <= -100:
                return dict(result, reason="nonviable_account")
    except (KeyError, TypeError, ValueError, OverflowError):
        return dict(result, reason="invalid_epoch_or_metric")

    def blocks(values):
        return values[-40:-20], values[-20:]

    def spread(values):
        q = quantiles(values, n=10, method="inclusive")
        return q[8] - q[0]

    stable = True
    active = True
    splits = {}
    for split in ("train", "monitor"):
        values = curves[split + "_pp"]
        a, b = blocks(values)
        med = [median(a), median(b)]
        widths = [spread(a), spread(b)]
        activity = list(map(median, blocks(curves[split + "_entries_week"])))
        peak = max(values)
        splits[split] = dict(medians_pp=med, widths_pp=widths, entries_week=activity,
                             peak_pp=peak, peak_epoch=values.index(peak), endpoint_pp=values[-1],
                             peak_minus_tail_pp=peak - med[1], change_from_init_pp=med[1] - values[0])
        stable &= abs(med[1] - med[0]) <= 2 and max(widths) <= 4
        active &= min(activity) > 2
    gaps = list(map(median, blocks([x - y for x, y in zip(curves["train_pp"], curves["monitor_pp"])])))
    stable &= gaps[1] - gaps[0] <= 2
    representative = None
    if stable and active:
        for i in range(len(rows) - 1, len(rows) - 21, -1):
            if all(abs(curves[s + "_pp"][i] - splits[s]["medians_pp"][1]) <= 2
                   and curves[s + "_entries_week"][i] > 2 for s in splits):
                representative = i
                break
    return dict(result, shape="plateau" if stable else "unstable", active=active,
                representative_epoch=representative, splits=splits, gap_medians_pp=gaps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stop", required=True, choices=["patience", "cap", "interrupted", "failed"])
    args = parser.parse_args()
    with args.csv_file.open(newline="") as f:
        rows = list(csv.DictReader(f))
    result = review(rows, args.stop)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "curve_review.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if rows:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        for split in ("train", "monitor"):
            points = []
            for row in rows:
                try:
                    points.append((int(row["epoch"]), float(row[split + "_pp"])))
                except (KeyError, ValueError, TypeError):
                    continue
            if not points:
                continue
            line, = ax.plot(*zip(*points), label=split)
            if "splits" in result:
                stats = result["splits"][split]
                ax.plot(stats["peak_epoch"], stats["peak_pp"], marker="x", color=line.get_color())
        n = len(rows)
        if "splits" in result:
            ax.axvspan(n - 40, n - 21, alpha=.10, color="gray")
            ax.axvspan(n - 20, n - 1, alpha=.20, color="gray")
        if result.get("representative_epoch") is not None:
            ax.axvline(result["representative_epoch"], ls=":", label="representative")
        ax.set(xlabel="Epoch", ylabel="Annualized net return (%)", title=result["shape"])
        if ax.lines:
            ax.legend()
        fig.tight_layout()
        fig.savefig(args.out / "curves.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
