import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parents[1] / "docs/work_plan"
OUT = BASE / "529_paired_refit"
ORDERS = (7, 31, 71, 123, 251)


def test_export_and_pairing():
    audit = json.loads((OUT / "audit.json").read_text())
    for key, name in (("recipe65", "recipe.json"), ("encoder65", "encoder65.pt")):
        assert hashlib.sha256((OUT / "65" / name).read_bytes()).hexdigest() == audit[key]
    cols = json.loads((OUT / "65/recipe.json").read_text())["list"]["columns"]
    assert len(set(cols)) == len(cols) == 65
    assert "technical.return_1" not in cols and "technical.log_return_1" in cols
    assert max(x["embedding_max"] for x in audit["parity"].values()) == 0
    runs = pd.read_csv(OUT / "runs.csv")
    assert runs.initial_sha256.nunique() == 1
    for order in ORDERS:
        pair = runs[runs.shuffle == order]
        assert sorted(pair.arm) == [65, 66] and pair.first_order_sha256.nunique() == 1
        assert pair.stop.eq("patience").all() and pair.wait.eq(80).all()
        with np.load(OUT / f"66/head_{order}.npz") as new, np.load(
            BASE / f"525_batch_order/head_{order}.npz"
        ) as old:
            for key in ("weight", "bias"):
                np.testing.assert_array_equal(new[key], old[key])


def test_primary_from_predictions():
    audit = json.loads((OUT / "audit.json").read_text())
    log = pd.read_csv(OUT / "paired_family_selection.csv.gz", float_precision="round_trip")
    control = pd.read_csv(BASE / "525_batch_order/pred_family_selection.csv.gz", float_precision="round_trip")
    dates = pd.to_datetime(log.t_ns, utc=True)
    assert len(log) == 1080 and dates.is_monotonic_increasing and dates.is_unique
    assert (dates.dt.year.eq(2019) & dates.dt.month.ge(7)).all()
    np.testing.assert_array_equal(log.t_ns, control.t_ns)
    differences = []
    for order in ORDERS:
        base = log[f"full_{order}"]
        np.testing.assert_array_equal(base, control[str(order)])
        differences.append((log[f"small_{order}"] - log.actual).abs() - (base - log.actual).abs())
    matrix = pd.concat(differences, axis=1)
    primary = audit["checks"]["family_selection"]
    assert matrix.mean().le(0).sum() == primary["no_worse"] == 2
    np.testing.assert_allclose(matrix.to_numpy().mean(), primary["delta"], atol=1e-15)
    weeks = dates.dt.strftime("%G-%V")
    groups = matrix.mean(axis=1).groupby(weeks).agg(["sum", "count"])
    picks = np.random.default_rng(529).integers(len(groups), size=(10000, len(groups)))
    draws = groups["sum"].to_numpy()[picks].sum(1) / groups["count"].to_numpy()[picks].sum(1)
    np.testing.assert_allclose(np.quantile(draws, [.025, .975]), primary["ci"], atol=1e-15)
