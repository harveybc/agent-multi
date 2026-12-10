import pytest
from tools.role635_folds import ARMS,SCOPE,cut,no_champion


DATES=("2024-12-30","2025-01-06")
def package(i,tag=""):
    return dict(scope=SCOPE,cutoff=DATES[i],champion=1,tag=tag)


def test_no_champion_no_builder_and_persistent_cuts(tmp_path):
    yes=dict.fromkeys(ARMS,1);none=dict.fromkeys(ARMS,no_champion())
    def forbidden(_): pytest.fail("builder called")
    c=cut(tmp_path,DATES,0,lambda _:package(0),yes,True)
    assert len(set(c["active"].values()))==1
    second=cut(tmp_path,DATES,1,forbidden,none,True)
    assert second["active"]==c["active"] and second["events"]==dict(F="fixed",W="retain",C="retain")
    assert cut(tmp_path,DATES,1,forbidden,none,True)==second
    with pytest.raises(ValueError,match="conflicting cut"):
        cut(tmp_path,DATES,1,lambda a:package(1,a),yes,True)
    assert cut(tmp_path,DATES,1,forbidden,none,True)==second


def test_no_qualified_start_and_mixed_roles(tmp_path):
    yes=dict.fromkeys(ARMS,1)
    with pytest.raises(ValueError,match="unequal common"):
        cut(tmp_path,DATES,0,lambda a:package(0,a),yes,True)
    assert not (tmp_path/"cut-1.json").exists()
    cold=cut(tmp_path,DATES,0,lambda _:pytest.fail("unqualified fit"),yes,False)
    assert cold["active"]==dict.fromkeys(ARMS)
    again=cut(tmp_path,DATES,1,lambda _:pytest.fail("unqualified refit"),yes,False)
    assert again["events"]==dict.fromkeys(ARMS,"unavailable")
    with pytest.raises(ValueError,match="invalid predecessor"):
        cut(tmp_path,("2024-12-23",DATES[1]),1,lambda _:package(1),yes,True)


def test_independent_weekly_arms_with_partial_failure(tmp_path):
    yes=dict.fromkeys(ARMS,1)
    first=cut(tmp_path,DATES,0,lambda _:package(0),yes,True)
    second=cut(tmp_path,DATES,1,lambda a:package(1,a),dict(F=None,W=1,C=None),True)
    assert second["active"]["W"]!=first["active"]["W"]
    assert all(second["active"][a]==first["active"][a] for a in ("F","C"))
