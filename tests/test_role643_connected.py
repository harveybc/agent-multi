import pytest

from tools.role643_campaign import DOC, ROLES, Timeline, key, read, restore


def fixture():
    pre=read(DOC/"639_multiseed_preflight/PREFLIGHT.json")
    archive=read(DOC/"638_corrected_clock_pair/RESULT.json")["runs"]["4"]
    t=Timeline(7,pre,archive["0"]["splits"])
    entries=[]; last=None
    for e in range(2):
        b=archive[str(e)];books=b["splits"];curve={"epoch":e}
        for s,n in (("fit","train"),("monitor","monitor")):
            curve[n+"_pp"]=books[s]["annual_pp"];curve[n+"_entries_week"]=books[s]["entries_week"]
        record=dict(previous=last,seed=7,account=key(books),contracts={r:t.roles[r]["contract"] for r in ROLES},
                    curve=curve,selector=b["selector"],status="continue")
        last=key(record)
        entries.append(dict(record=record,books=books,roles=b["roles"],role_seal=key(b["roles"])))
    return t,entries


def test_restore_actual_accounts():
    t,entries=fixture()
    restore(t,entries)
    assert t.last==key(entries[-1]["record"])
    assert len(t.rows)==2 and t.status=="continue"


@pytest.mark.parametrize("fault",["clock","curve","champion","contract","seed","gap","roles"])
def test_reject_corrupt_commits(fault):
    t,entries=fixture();b=entries[-1]
    if fault=="clock": b["books"]["monitor"]["consulted_clock"]="other"
    if fault=="curve": b["record"]["curve"]["monitor_pp"]+=1
    if fault=="champion": b["record"]["selector"]["next_weights_epoch"]=999
    if fault=="contract": b["record"]["contracts"][ROLES[0]]="other"
    if fault=="seed": b["record"]["seed"]=43
    if fault=="gap": entries.pop(0)
    if fault=="roles": b["roles"].pop(ROLES[-1])
    with pytest.raises(ValueError):restore(t,entries)
