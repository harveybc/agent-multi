import numpy as np
import pytest

from tools.role567_real_prefix import continuous, disjoint


def test_stride_checks_every_physical_slot():
    t = np.arange(60)*3600
    assert continuous(t,np.array([24,48])).all()
    t[12] += 3600
    assert continuous(t,np.array([24,48])).tolist()==[False,True]
    with pytest.raises(ValueError):
        continuous(t,np.array([23]))


def test_entry_after_previous_exit_is_strict():
    assert disjoint([0,100,240,241],[300,400,600,601])==2
    assert disjoint([0,240],[300,600])==1
