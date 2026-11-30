import numpy as np
import pandas as pd
import pytest

from tools.role510_attribution import attribute,summarize


def test_reconciliation_and_exact_band_boundaries():
    d=pd.DataFrame(dict(pred=[1,-1,1,-1],seasonal=[1,-1,-1,0],gross_buy=[0,5,15,-30],
                        buy=[-1,4,14,-31],sell=[-1,-6,-16,29],fee=[4]*4))
    x=attribute(d)
    assert x.band.tolist()==["0-5","5-15","15-30","30+"]
    assert x.price.tolist()==["flat","wrong","correct","correct"]
    assert x.target.tolist()==["correct","correct","wrong","flat"]
    np.testing.assert_allclose(x.net,x.gain-x.loss-x.spread_fx-x.fee)
    r=summarize(x,["target","price"])
    assert sum(i["net_per_all"] for i in r)==pytest.approx(5)
    with pytest.raises(ValueError):attribute(d.assign(pred=0))
    missing=d.copy()
    missing.loc[1,"seasonal"]=np.nan
    with pytest.raises(ValueError):attribute(missing)
    observed=attribute(missing,allow_missing_target=True)
    assert observed.loc[1,"target"]=="unknown"
    np.testing.assert_array_equal(observed.net,x.net)
