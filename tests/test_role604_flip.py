import pytest
from tools.role604_flip import FLIP, ORIGINAL, ROOT, pairs
from tools.role604_report import compare, read_book, report


def test_flip_changes_only_direction_wait_is_invariant():
    assert FLIP == {'BUY':'SELL','SELL':'BUY'}
    src = ROOT/'604_flipped_side'
    r = report(src)
    assert all(v['n']==85 and set(v['fills'].values())=={85} for v in r['overall'].values())
    for v in r['overall'].values():
        assert v['contrast'] == pytest.approx(v['case_direction']-v['control_direction'])
        assert v['contrast'] == pytest.approx(v['original_gap']-v['inverse_gap'])
    year = 2023
    plan = pairs(year)
    old, inv = (read_book(p/f'cases-{year}.csv') for p in (ORIGINAL,src))
    row = plan[0]
    inv.loc[(row['case'],FLIP[row['side']],7),'wait_balance'] += .1
    with pytest.raises(AssertionError):
        compare(year,plan,old,inv)
