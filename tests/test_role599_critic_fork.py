import pytest

from tools.role599_report import summarize


def example(seed):
    steps = {}
    for i in (0,1,16,64,128):
        steps[str(i)] = dict(
            native=dict(VALIDATION=dict(ret=1.0)),
            fixed=dict(q_and_target_l2=0., q_probe_mae=0.,
                       VALIDATION=dict(ret=3. if i==16 else -2.)),
            different_actions=dict(TRAIN=0,VALIDATION=int(i>1)))
    return dict(seed=seed,steps=steps)


def test_uses_fixed_endpoint_not_best_earlier_return():
    assert summarize([example(7),example(19)])['rows'][0]['fixed_minus_native_pp']==-3.


@pytest.mark.parametrize('bad',['drift','pair','missing','repeat'])
def test_fail_closed(bad):
    a,b=example(7),example(19)
    if bad=='drift':
        a['steps']['64']['fixed']['q_probe_mae']=.001
    elif bad=='pair':
        a['steps']['1']['different_actions']['TRAIN']=1
    elif bad=='missing':
        del a['steps']['128']
    else:
        b['seed']=7
    with pytest.raises(ValueError):
        summarize([a,b])
