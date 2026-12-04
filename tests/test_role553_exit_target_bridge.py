from types import SimpleNamespace

import numpy as np
import pytest

from tools.role553_exit_target_bridge import endpoint, first_touch


@pytest.mark.parametrize("side",[1,-1])
def test_endpoint_priority(side):
    for move,result in [([2,-3],0),([0,-2],2),([0,0],0)]:
        assert endpoint(side,10,10-side,10+side,side*np.array(move))==result


def test_executable_short_side_and_clock():
    x=np.array([10.,10.,10.])
    t=np.arange(3)
    data=[t,x,x+[0,.6,0],x,None,None,None,None,None,np.array([2,2,2])]
    r=SimpleNamespace(side=-1,entry_index=0,sl=11.,tp=8.)
    assert first_touch(data,np.array([0,.5,0]),r,1,2,0)==("sl",1)
    assert first_touch(data,x*0,r,1,1,0)==("none",-1)
    assert first_touch(data,x*0,r,1,2,0)==("calendar",2)
