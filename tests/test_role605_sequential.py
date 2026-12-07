import pytest

from tools.role605_sequential import requested,BASE
from tools.role605_report import report


@pytest.mark.parametrize('side',[1,2])
@pytest.mark.parametrize('native',[0,1,2])
def test_override_only_flat_proposal(native,side):
    assert requested(native,side,0,'original')==side
    assert requested(native,side,0,'inverse')==3-side
    assert requested(native,side,0,'native')==native
    for arm in ('original','inverse','native'):
        for pos in (-1,1):
            assert requested(native,side,pos,arm)==native
        assert requested(native,0,0,arm)==native


def test_all_ledgers_reconcile():
    result=report(BASE/'605_sequential_open')['comparisons']
    assert len(result)==5 and all(len(rows)==6 for rows in result.values())
