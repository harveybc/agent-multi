from tools.role618_curve_review import review


def trajectory():
    return [dict(epoch=i, train_pp=-4, monitor_pp=-3,
                 train_entries_week=4, monitor_entries_week=3) for i in range(181)]


def test_negative_plateau_and_early_peak_are_distinct():
    rows = trajectory()
    rows[7]["monitor_pp"] = 18
    out = review(rows, "patience")
    assert out["shape"] == "plateau" and out["active"]
    assert out["representative_epoch"] == 180
    assert out["splits"]["monitor"]["peak_minus_tail_pp"] == 21


def test_inactivity_is_not_instability_or_a_reference():
    rows = trajectory()
    for row in rows:
        row.update(train_entries_week=0, monitor_entries_week=0, train_pp=0, monitor_pp=0)
    out = review(rows, "cap")
    assert out["shape"] == "plateau" and not out["active"]
    assert out["representative_epoch"] is None


def test_large_oscillations_with_unchanged_mean_and_patience_do_not_pass():
    rows = trajectory()
    for row in rows:
        row["monitor_pp"] = (-1) ** row["epoch"] * 10
    assert review(rows, "patience")["shape"] == "unstable"


def test_widening_gap_fails_even_when_individual_shifts_are_small():
    rows = trajectory()
    for row in rows[-20:]:
        row["train_pp"] += 2
        row["monitor_pp"] -= 2
    assert review(rows, "cap")["shape"] == "unstable"


def test_missing_or_interrupted_is_not_zero_return():
    rows = trajectory()
    assert review(rows, "interrupted")["shape"] == "not_evaluable"
    assert review(rows[1:], "cap")["reason"] == "noncontiguous_epochs"
    rows[-1]["monitor_pp"] = float("nan")
    assert review(rows, "cap")["reason"] == "nonfinite_monitor_pp"


def test_ruin_is_not_an_admissible_negative_baseline():
    rows = trajectory()
    rows[-1]["monitor_pp"] = -100
    assert review(rows, "cap")["reason"] == "nonviable_account"
