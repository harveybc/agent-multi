from types import SimpleNamespace

import numpy as np
import pytest

from tools.role552_exit_clock import NS, trace


@pytest.mark.parametrize("end,reason,op,path,expected,h,projected", [
    (0,"sl",10,None,"no_slot",-1,0),
    (1,"sl_gap",8,None,"no_slot",-1,0),
    (1,"sl",10,None,"no_report",-1,0),
    (1,"sl",10,[2,-2],"report_no_fire",-1,1),
    (1,"sl",10,[0,0],"report_no_fire",-1,0),
    (1,"early_sl",10,[0,-2],"fired",2,1),
])
def test_fresh_decision_precedes_intrabar_not_gap(end,reason,op,path,expected,h,projected):
    t=np.arange(2)*NS
    px=np.full(2,10.)
    data=[t,np.array([10,op]),None,None,px,np.ones(2),None,None,None,np.full(2,3*NS)]
    paths=np.full((2,8),np.nan)
    if path is not None:
        paths[0]=0.
        paths[0,:2]=path
    row=SimpleNamespace(entry_index=0,exit_index=end,reason=reason,side=1,sl=9.,tp=11.)
    rec=trace(row,data,np.zeros(2),paths,dict(early_margin_atr=0.,reversal_atr=.25,wait_atr=.05))
    assert (rec["bucket"],rec["signal_h"],rec["reports_reaching_sl"])==(expected,h,projected)
