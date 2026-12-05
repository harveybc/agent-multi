import numpy as np
import pandas as pd
import pytest

from tools.role564_entry_net import BASE, SEASON, NS, actual_outcomes, score, contrasts


def fixture():
    x=np.arange(8.)
    return pd.DataFrame(dict(year=2021,entry=x,opened=x,settled=x+1,cohort="common",net=x-2,
                             **{k:x for k in BASE+SEASON}))


def test_predictions_do_not_consume_eval_outcome_or_cohort():
    fit=fixture()
    ev=fit.assign(year=2022,opened=20+fit.opened)
    a,_=score(fit,ev)
    b,_=score(fit,ev.assign(net=-200.,cohort="extra"))
    np.testing.assert_array_equal(a[["state","season","prior"]],b[["state","season","prior"]])
    assert a.prior.eq(fit.net.mean()).all()
    with pytest.raises(AssertionError):
        score(fit,fit)


def test_uses_actual_exit_for_availability_and_scales_once():
    d=fixture().iloc[:1].assign(opened=0,settled=20*NS,net=-2.)
    b=pd.DataFrame([dict(year=2021,entry_index=0,entry_time="1970-01-01T00:00Z",
                         exit_time="1970-01-01T01:00Z",units=10000.,pnl=-2.)])
    actual=actual_outcomes(d,b).iloc[0]
    assert actual.net==-2 and actual.settled==2*NS


def test_paired_mse_difference_sign_and_resampling():
    g=fixture().assign(prior=0.,state=1.,season=1.,net=0.,week="W01")
    diff=contrasts(g)
    assert diff==dict(primary=1.,primary_lo=1.,primary_hi=1.,
                      increment=0.,increment_lo=0.,increment_hi=0.)
