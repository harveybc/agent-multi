import numpy as np
import pytest

from tools.role620_h4_manifest import align, eligible


def test_clock_requires_exact_slots_and_validity():
    ts = np.array([7, 10, 15])
    np.testing.assert_array_equal(align(ts, [15, 7], [True, False, True]), [2, 0])
    for times in ([8], [10], [16]):
        with pytest.raises(ValueError):
            align(ts, times, [True, False, True])


def test_close_origin_and_decision_are_distinct_and_maturity_is_strict():
    got = eligible(np.array([1, 2, 3]), np.array([4, 3, 3]), np.array([6, 9, 7]), 2, 9)
    assert got.tolist() == [False, False, True]
    with pytest.raises(ValueError):
        eligible(np.array([4]), np.array([3]), np.array([7]), 2, 9)
