import numpy as np
import pytest

from tools.role562_entry_cost_rank import auc, budget


def test_round_trip_and_adverse_only_financing():
    profile = dict(lot_units=100000, commission_per_lot_side=3.5, slippage_market=.00002,
                   swap_long_per_lot=-7., swap_short_per_lot=2.5)
    assert budget(.00003, profile, 1, 3) == pytest.approx((.00014,.00035))
    assert budget(.00003, profile,-1, 3) == pytest.approx((.00014,.00014))


def test_tied_scores_and_zero_net_is_not_a_win():
    y = np.array([0., -1., 2., 3.])
    assert auc(np.ones(4), y) == .5
    assert auc(np.arange(4), y) == 1
    assert np.isnan(auc(y, np.ones(4)))
