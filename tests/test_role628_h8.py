from types import SimpleNamespace

import numpy as np
import pytest

from tools.role628_h8 import FIT, MON, common, compare, digest, slot_mask


def test_slots_need_real_observation_at_every_requested_close():
    grid=np.array([10,20,40,50])
    good=np.array([True,True,False,True])
    slots=np.array([[10,20],[20,30],[20,40],[20,50],[50,60]])
    assert slot_mask(grid,good,slots).tolist()==[True,False,False,True,False]


def test_changed_origin_is_not_the_same_close_and_shared_target_can_flip():
    a=np.array([[2,1,3],[2,2,5]])
    b=np.array([[2,0,3],[2,2,5]])
    v=np.array([[0,1,0],[0,2,0]])
    w=-v
    r=compare(a,v,b,w)
    assert (r["added"],r["removed"],r["target_changed"],r["sign_changed"])==(1,1,1,1)
    with pytest.raises(ValueError,match="duplicate"):
        compare(a,v,b[[0,0]],w)


def test_common_rejects_changed_value_or_archive():
    t=np.array([FIT,MON])
    x=SimpleNamespace(row_ts_ns=t,slot_ts_ns=t[:,None],valid=np.ones(2,bool),
                      windows=np.ones((2,1,1),dtype="float32"))
    h={"time":t,"slots":x.slot_ts_ns,"windows":x.windows.copy()}
    m={"support":{name:{k:digest(h[key][i:i+1]) for key,k in
        (("time","times_sha256"),("slots","slots_sha256"),("windows","tensor_sha256"))}
        for i,name in enumerate(("fit","monitor"))}}
    assert common(x,h,m).tolist()==[0,1]
    h["windows"][1,0,0]+=1
    with pytest.raises(ValueError,match="differs"):
        common(x,h,m)
    x.windows[1,0,0]+=1
    with pytest.raises(ValueError,match="unsealed"):
        common(x,h,m)
