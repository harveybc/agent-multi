import numpy as np

from tools.role572_minute_model import encode, score


def test_entry_controls_do_not_depend_on_minute_target():
    t=np.array([0,3600]);b=np.array([100.,105.]);a=b+.02
    x,y=encode(t,b,a,b,a)
    v,z=encode(t,b,a,b+1,a+1)
    np.testing.assert_array_equal(x,v)
    assert np.all(z[:,0]>y[:,0]) and np.all(y[:,1]>=0)


def test_conditional_energy_for_deterministic_fixture():
    x=np.repeat([[0.,0.],[1.,1.]],64,axis=0)
    b,c=score(x,x,x,x)
    assert (b>0).all() and (c==0).all()
