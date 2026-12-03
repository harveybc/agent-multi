from pathlib import Path

import numpy as np
import pandas as pd

from tools.role531_sign_size import constants, losses


BASE = Path(__file__).resolve().parents[1] / "docs/work_plan"
OUT = BASE / "531_sign_size"


def test_decomposition_opposite_zero_and_magnitude():
    y = np.array([[3.], [-2.], [0.]])
    p = np.array([[2., -2.], [0., -4.], [-3., 0.]])
    parts = losses(y, p, 1., np.array([0., 2.]))
    np.testing.assert_array_equal(parts["sign_penalty"], [[0, 4], [0, 0], [0, 0]])
    np.testing.assert_array_equal(parts["excess"], [[0, 0], [0, 2], [3, 0]])
    np.testing.assert_array_equal(parts["deficit"], [[1, 1], [2, 0], [0, 0]])
    np.testing.assert_array_equal(parts["mae"], abs(y-p))


def test_optimal_constant_excludes_abstentions_and_clips_negative():
    y = np.array([[1.], [3.], [-7.], [-100.]])
    p = np.array([[1., -1., 0.], [1., -1., 0.], [-1., 1., 0.], [0., 0., 0.]])
    typical, opt = constants(y,p)
    assert typical == 5
    np.testing.assert_array_equal(opt, [3, 0, 0])


def test_receipts_from_archived_predictions():
    semester = pd.read_csv(OUT/"semesters.csv").set_index(["period","inputs"])
    months = pd.read_csv(OUT/"months.csv")
    contrasts = pd.read_csv(OUT/"contrasts.csv").set_index(["period","contrast"])
    sizes = pd.read_csv(OUT/"sizes.csv").set_index(["inputs","head"])
    train = pd.read_csv(BASE/"529_paired_refit/paired_fit.csv.gz",float_precision="round_trip")
    for (period, arm), row in semester.iterrows():
        forward = period.startswith("2020")
        first = period.endswith("S1")
        path = ((BASE/("526_frozen_forward" if first else "530_forward_h2")/"evaluated.csv.gz")
                if forward else BASE/"529_paired_refit"/("paired_early_stop.csv.gz" if first else "paired_family_selection.csv.gz"))
        data = pd.read_csv(path,float_precision="round_trip")
        assert len(data) == row.origins
        prefix = "full_" if arm == 66 else "small_"
        errs = []
        for h in [7,31,71,123,251]:
            signs = np.sign(train[prefix+str(h)])
            opt = max(0., (train.actual*signs)[signs != 0].median())
            typical = train.actual.abs().median()
            np.testing.assert_allclose(sizes.loc[arm,h], [typical,opt])
            p = data[("" if forward else prefix)+str(h)]
            errs.append([(p-data.actual).abs().mean(),
                         (np.sign(p)*opt-data.actual).abs().mean(),
                         (np.sign(p)*typical-data.actual).abs().mean()])
        np.testing.assert_allclose(np.mean(errs,axis=0), row[["mae","optimal","typical"]].astype(float))
        m = months[(months.period==period)&(months.inputs==arm)]
        assert m.month.nunique() == len(m) == 6
        assert m.sign_hits.sum() == row.sign_hits and m.sign_pairs.sum() == row.sign_pairs
        np.testing.assert_allclose(np.average(m.magnitude+m.sign_penalty, weights=m.origins),row.mae)
        np.testing.assert_allclose(contrasts.loc[period,f"{arm}_optimal_minus_continuous"].delta,
                                   row.optimal-row.mae)
