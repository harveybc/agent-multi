import numpy as np
from tools.role647_encoder_probe import fidelity


def test_quantization_ties_remove_turns_but_do_not_create_them():
    raw=np.array([[0.,1.,0.],[3.,2.,4.],[2.,3.,4.],[2.,2.,2.]])
    assert fidelity(raw,raw)==dict(moves=3,turns=2,moves_retained=3,turns_retained=2)
    encoded=np.floor(raw/2)
    assert fidelity(raw,encoded)==dict(moves=3,turns=2,moves_retained=2,turns_retained=0)
