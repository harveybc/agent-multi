"""Independent account/clock audit; run from repo root: python -B -m tools.audit498_pause."""
import argparse
import io
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

# Only the opportunity-panel producer is shared. No 496 replay output or
# replay function (transitively imported by 497) drives the reconstruction.
from tools.role497_forward import panel

REPO = Path(__file__).resolve().parents[1]
COMMIT = "f75904d869cfb86d9f1c83b46cecff48bd3d08a1"
H = 3_600_000_000_000
OUTPUT = REPO / "docs/work_plan/498_forward_audit/pause.json"


def utc(t):
    return pd.Timestamp(int(t), unit="ns", tz="UTC").isoformat()


def band(t):
    return int(t // (6 * H) % 4)


def account(z, wait):
    """Visit only flat origins. Neither acceptance nor a wait reads rejected P&L/exits."""
    t = z["ts"]
    trades, denied, pauses = [], [], []
    i = 0
    while i < len(t):
        if z["accepted"][i]:
            trades.append(i)
            until = z["end"][i]
        else:
            denied.append(i)
            duration = wait(i)
            if duration is None:
                i += 1
                continue
            until = min(t[i] + duration, z["cut"][i])
            pauses.append((i, int(duration), int(until)))
        if not t[i] <= until <= z["cut"][i]:
            raise ValueError("occupation outside decision block")
        i = int(t.searchsorted(until, side="right"))
    return np.array(trades, dtype=int), denied, pauses


def reference(z):
    return account(z, lambda i: z["span"][i] if z["buy"][i] else None)


def weeks(z, ref):
    _, denied, pauses = ref
    cut = z["cut"]
    if not (np.all(np.diff(z["ts"]) > 0) and np.all(np.diff(cut) >= 0)
            and np.all(z["ts"] < cut)):
        raise ValueError("unordered or expired panel origin")
    rows = {int(w): ([0] * 4, [[], [], [], []]) for w in np.unique(cut)}
    for i in denied:
        rows[cut[i]][0][band(z["ts"][i])] += 1
    for i, nominal, _ in pauses:
        rows[cut[i]][1][band(z["ts"][i])].append(nominal)
    return rows


def calibration(warm, current, z):
    """Slice 13 earlier distinct observed deadlines; current week never in window."""
    prior = list(warm.items())[-13:]
    design, records = {}, []
    for w, obs in current.items():
        history = prior[-13:]
        if len(history) != 13 or history[-1][0] >= z["ts"][z["cut"] == w][0]:
            raise ValueError("incomplete or immature reference window")
        counts = [sum(row[0][b] for _, row in history) for b in range(4)]
        banks = [[d for _, row in history for d in row[1][b]] for b in range(4)]
        p = [len(bank) / n if n else 0.0 for n, bank in zip(counts, banks)]
        for b in range(4):
            design[w, b] = (counts[b], banks[b], p[b])
        records.append(dict(cut=utc(w), oldest=utc(history[0][0]), newest=utc(history[-1][0]),
                            denied=obs[0], starts=[len(v) for v in obs[1]],
                            prior_denied=counts, prior_starts=[len(v) for v in banks], p=p))
        prior.append((w, obs))
    return design, records


def metrics(z, result, baseline):
    trades, _, pauses = result
    values = np.r_[10000., 10000. * np.cumprod(1. + z["net"][trades] / 10000.)]
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("invalid realized equity")
    buys = int(z["buy"][trades].sum())
    stats = dict(ret=100 * (values[-1] / 10000 - 1),
                 dd=100 * (1 - values / np.maximum.accumulate(values)).max(),
                 buys=buys, sells=len(trades) - buys, pauses=len(pauses),
                 exposure_h=float(sum(z["end"][trades] - z["ts"][trades]) / H),
                 idle_weeks=len(np.unique(z["cut"])) - len(np.unique(z["cut"][trades])),
                 displaced=len(baseline.difference(trades)))
    return stats, values[1:]


def random_path(z, design, path):
    # Same predeclared stream layout: every origin gets two draws regardless
    # of whether the account visits it. Duration banks contain uncapped spans.
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([496, path, 2025])))
    u, v = rng.random((2, len(z["ts"])))

    def wait(i):
        _, bank, p = design[z["cut"][i], band(z["ts"][i])]
        return bank[int(v[i] * len(bank))] if u[i] < p else None

    return account(z, wait)


def published(name):
    return subprocess.check_output(
        ["git", "show", f"{COMMIT}:docs/work_plan/497_forward_pause/{name}"], cwd=REPO)


def run(a):
    warm, z = (panel(a.root, y, a) for y in (2024, 2025))
    warm_ref, signal = reference(warm), reference(z)
    warm_counts, counts = weeks(warm, warm_ref), weeks(z, signal)
    design, rows = calibration(warm_counts, counts, z)
    available = account(z, lambda _: None)
    baseline = set(available[0])
    av, av_bal = metrics(z, available, baseline)
    sig, sig_bal = metrics(z, signal, baseline)
    stats = [av, sig]
    identical = 0
    for path in range(1024):
        rand = random_path(z, design, path)
        identical += int(np.array_equal(rand[0], available[0]) and not rand[2])
        stats.append(metrics(z, rand, baseline)[0])

    def event(panel_data, i, duration, until):
        t, cut = panel_data["ts"][i], panel_data["cut"][i]
        return dict(start=utc(t), side="BUY" if panel_data["buy"][i] else "SELL",
                    band=band(t), nominal_h=duration / H, until=utc(until),
                    actual_h=(until - t) / H, cut=utc(cut))

    denials = []
    for i in available[1]:
        t, cut = z["ts"][i], z["cut"][i]
        n, bank, p = design[cut, band(t)]
        denials.append(dict(origin=utc(t), cut=utc(cut), band=band(t),
                            side="BUY" if z["buy"][i] else "SELL",
                            prior_denied=n, prior_starts=len(bank), p=p))
    random = pd.DataFrame(stats[2:])
    p95, dd50 = random.ret.quantile(.95), random.dd.median()
    passes = sig["ret"] > max(av["ret"], p95) and sig["dd"] <= min(av["dd"], dd50)

    # Published data are comparison targets only, read from the named commit.
    books = pd.read_csv(io.BytesIO(published("books.csv")))
    for name, (trades, _, _), balances in [
            ("available", available, av_bal), ("signal", signal, sig_bal)]:
        book = books[books.arm == name]
        np.testing.assert_array_equal(book.entry_ns, z["ts"][trades])
        np.testing.assert_array_equal(book.exit_ns, z["end"][trades])
        np.testing.assert_allclose(book.balance, balances, atol=1e-8, rtol=0)
    pauses = pd.read_csv(io.BytesIO(published("pauses.csv")))
    np.testing.assert_array_equal(pauses[["start_ns", "until_ns"]],
                                  [(z["ts"][i], end) for i, _, end in signal[2]])
    paths = pd.read_csv(io.BytesIO(published("paths.csv.gz")), compression="gzip")
    expected = pd.DataFrame(stats).assign(path=range(-2, 1024), year=2025)
    pd.testing.assert_frame_equal(expected[paths.columns], paths, check_exact=False,
                                  atol=1e-9, rtol=0)
    reported = json.loads(published("result.json"))
    np.testing.assert_array_equal(list(reported["warm_weeks"]),
                                  [str(pd.Timestamp(w, tz="UTC")) for w in list(warm_counts)[-13:]])
    np.testing.assert_equal(bool(passes), reported["qualifies_for_audit"])
    # A stronger degeneracy check than observing 1024 unsuccessful draws:
    # a first divergence must happen at a flat denial on the available path.
    if any(row["p"] > 0 for row in denials) or identical != len(random):
        raise ValueError("the published seed-independent degeneracy does not reproduce")

    warm13 = dict(list(warm_counts.items())[-13:])
    return dict(
        reviewer="Codex independent pause audit", published_commit=COMMIT,
        dependency="role497_forward.panel only: archived short/long forecasts, selected side, "
                   "net gate, nominal duration, deadline, selected exit and unit P&L. "
                   "No 496 replay called. No training or parameter search.",
        reproduce="OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' "
                  "python -B -m tools.audit498_pause",
        inputs={k: str(v.resolve()) for k, v in vars(a).items()},
        semantics="Band indices 0..3 = six-hour UTC intervals starting at 00/06/12/18. "
                  "Distinct observed force-flat deadlines, not ISO weeks; inclusive occupation "
                  "through trade exit or pause end. Reference denominator = all signal-flat "
                  "no-order origins of either side. Numerator = signal pause starts. "
                  "Empty history in band gives p=0. Annual accounts restart at USD 10000.",
        warm_origins=len(warm["ts"]), origins=len(z["ts"]),
        warm13=[dict(cut=utc(w), denied=n, nominal_hours=[[t/H for t in v] for v in spans])
                for w, (n, spans) in warm13.items()],
        warm13_pauses=[event(warm, i, d, end) for i, d, end in warm_ref[2]
                       if warm["cut"][i] in warm13],
        weeks_2025=rows, positive_week_bands=sum(p > 0 for _, _, p in design.values()),
        available_flat_denials=denials, signal_pauses=[event(z, *pause) for pause in signal[2]],
        available=dict(**av, final_usd=av_bal[-1]), signal=dict(**sig, final_usd=sig_bal[-1]),
        available_only_entries=[utc(z["ts"][i]) for i in sorted(baseline - set(signal[0]))],
        signal_only_entries=[utc(z["ts"][i]) for i in sorted(set(signal[0]) - baseline)],
        signal_minus_available_usd=sig_bal[-1] - av_bal[-1],
        random=dict(paths=len(random), same_entries_as_available_and_no_pause=identical,
                    total_pauses=int(random.pauses.sum()), return_p95_pct=p95,
                    dd_median_pct=dd50, paths_ge_signal=int((random.ret >= sig["ret"]).sum())),
        verdict=dict(panel_execution="MATCH: both deterministic books, both pause endpoints "
                     "and all 1026 path summaries match the published commit.",
                     protocol_496_mechanical_pass=bool(passes),
                     economic="No timing validation: p=0 at every possible first intervention "
                     "on the available path, so every random path must stay identical by "
                     "induction, irrespective of seed. Both deterministic accounts lost money."),
        limits=["Conditional on the common panel; not an independent bar/fill, hash, "
                "model-inventory or calendar audit.", "Only two pause events in one historical "
                "year. Paths share prices and decisions; they are not independent market samples.",
                "Realized drawdown is not intratrade drawdown. No live or demo conclusion; "
                "do not retune on the evaluation year."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg, env, default in [
        ("root", "ROOT", "/var/tmp/role497"),
        ("history", "HISTORY397", "/var/tmp/sac399-series/history397-61-r2"),
        ("market", "MARKET", "/var/tmp/sac70-warm-v3-20261108/data"),
        ("bundle", "BUNDLE", "/var/tmp/sac399-series/model/61/bundle"),
    ]:
        parser.add_argument("--" + arg, type=Path, default=os.getenv(env, default))
    result = run(parser.parse_args())
    OUTPUT.parent.mkdir(exist_ok=True, parents=True)
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["verdict"]))
