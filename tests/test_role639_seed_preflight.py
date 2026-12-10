import pytest

from tools.role639_seed_preflight import SEEDS, compare


def curve(level=-5., n=180, activity=4):
    return [dict(epoch=i, train_pp=level+1, monitor_pp=level if i != 7 else 18.,
                 train_entries_week=activity, monitor_entries_week=activity) for i in range(n+1)]


def samples():
    return [(seed, curve(), "patience") for seed in SEEDS]


def test_active_negative_plateau_not_early_peak():
    r = compare(samples())
    assert r["state"] == "repeatable_curve"
    assert r["seeds"][7]["representative_monitor_pp"] == -5


@pytest.mark.parametrize("seeds", [(7, 7, 43), (7, 19), (7, 19, 43, 51)])
def test_exact_seed_set(seeds):
    assert compare([(s, curve(), "patience") for s in seeds])["state"] == "not_evaluable"


@pytest.mark.parametrize("n,stop,activity", [(179, "patience", 4), (180, "cap", 4),
                                             (180, "interrupted", 4), (180, "patience", 2)])
def test_invalid_terminal(n, stop, activity):
    assert compare(samples()[:2]+[(43, curve(n=n, activity=activity), stop)])["state"] == "not_evaluable"


def test_seed_dispersion_separately_at_median_and_representative():
    a, b, c = samples()
    assert compare([a, b, (43, curve(-2.99), "patience")])["state"] == "discordant"
    a[1][-1]["monitor_pp"] -= 1.01
    c[1][-1]["monitor_pp"] += 1
    r = compare([a, b, c])
    assert r["median_range_pp"] == 0 and r["state"] == "discordant"


def test_no_activity_at_cap_is_not_stability():
    r = compare([(s, curve(n=2000, activity=0), "cap") for s in SEEDS])
    assert r["state"] == "no_active_common_plateau"
