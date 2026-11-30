import numpy as np
import pytest
from tools.role511_paired import fit
from tools.role514_fit_rank import verify_fit


def test_gradient_certifies_saved_fit_and_detects_mismatched_labels():
    rng=np.random.default_rng(514)
    x=rng.normal(size=(50,4))
    x[:,0]=1
    y=np.column_stack([x[:,1],-x[:,1]])
    reference,state=fit(x,y,x)
    pred,err=verify_fit(x,y,state)
    np.testing.assert_allclose(reference,pred)
    assert err<1e-10
    with pytest.raises(ValueError):
        verify_fit(x,np.roll(y,1,axis=0),state)
