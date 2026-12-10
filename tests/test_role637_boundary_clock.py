import pandas as pd
import pytest
from tools.role637_availability import wall
from tools.role637_selector import observe
from tools.role621_plateau import Plateau
from tools.role624_fixture import Ref


@pytest.mark.parametrize("bar,col,hours",[
    ("2024-03-30 16:00","ev.london_fix.hours_to",22),
    # Bar closes Sat 17 UTC; Sunday 16:00 London is 16 UTC after fall-back.
    ("2024-10-26 16:00","ev.london_fix.hours_to",23),
    ("2024-03-09 15:00","ev.ny_cut.hours_to",22),
    # Bar closes Sat 16 UTC; Sunday 10:00 New York is 15 UTC after fall-back.
    ("2024-11-02 15:00","ev.ny_cut.hours_to",23),
    ("2024-01-08 15:00","ev.london_fix.hours_to",24)])
def test_next_fix_is_local_wall_time(bar,col,hours):
    assert wall(pd.DatetimeIndex([bar],tz="UTC"))[col].iloc[0]==hours


def test_two_reductions_and_duplicate_rejected():
    models,opts=([Ref() for _ in range(4)] for _ in range(2))
    g=Plateau();history={}
    for e in range(61):
        for m in models:m.epoch=e
        row=observe(g,models,opts,e,0 if e==1 else -1,3,str(e),history)
        if e in (40,60):
            assert row["evaluated_quartet"]==str(e) and row["next_weights_quartet"]=="1"
            assert row["lr"]==row["evaluated_lr"]/5 and row["restored"] and g.epoch==e
            assert all(m.epoch==1 for m in models)
    with pytest.raises(ValueError,match="noncontiguous"):
        observe(g,models,opts,60,1,3,"other",history)
    assert len(history)==61 and history[60]=="60"
