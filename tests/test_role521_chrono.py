import numpy as np
import pandas as pd

from tools.role521_chrono import fills, trigger


def test_strict_comparison_and_restart_per_head_and_hour():
    g = pd.DataFrame({"block":["A"]*7+["B"]*4,"hour":[9,10,9,9,9,9,9]+[9]*4,
                      "score":[1,100,3,2,3,4,0,10,11,12,13]})
    warm, go = trigger(g)
    assert np.flatnonzero(warm).tolist()==[4,5,6,10]
    assert np.flatnonzero(go).tolist()==[5,10]
    for n in range(1,len(g)):
        changed=g.copy()
        changed.loc[n:,"score"]=-999
        np.testing.assert_array_equal(trigger(changed)[1][:n],go[:n])


def test_single_slot_until_actual_exit_not_nominal_exit():
    t=np.array([0,5,6,7,8,9])
    ex=np.array([7,15,16,17,20,21])
    assert fills(t,ex,np.ones(len(t),bool)).tolist()==[0,4]
    ex[1:4]+=100  # Unfilled proposals cannot occupy the slot.
    assert fills(t,ex,np.ones(len(t),bool)).tolist()==[0,4]
