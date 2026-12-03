import json

import numpy as np
import pandas as pd

from tools.role537_consensus_open import OUT, ROOT, agree


def test_consensus():
    p = np.array([[1]*5,[-2]*5,[1,1,1,1,0],[1,1,-1,1,1]])
    assert agree(p).tolist()==[1,-1,0,0]


def test_archive_and_independent_settlement():
    s = pd.read_csv(OUT/"signals.csv")
    v = pd.read_csv(OUT/"slots.csv")
    q = pd.read_csv(ROOT/"522_decision_archive/quote_observations.csv.gz").set_index("t")
    assert len(s)==156 and len(v)==103 and len(v)==s.input_ok.sum()
    np.testing.assert_array_equal(q.loc[v.t,"entry"],v.t+60)
    np.testing.assert_array_equal(q.loc[v.t,"exit"],v.exit)
    assert (v.seconds==359*60).all()
    assert (v.t.values[1:]>v.exit.values[:-1]).all()
    delta = np.where(v.side==1,v.b1-v.a0,v.b0-v.a1)
    pnl = np.where(v.side==0,0,10000*delta/np.where(delta>=0,v.a1,v.b1)-.8)
    np.testing.assert_allclose(v.net,pnl,rtol=0,atol=1e-9)
    r = json.loads((OUT/"result.json").read_text())
    assert abs(r["total"]["net"]-pnl.sum())<1e-8
    assert len(v[v.side!=0])==58 and not r["passes"]
    curve = np.r_[10000,10000+np.cumsum(pnl)]
    assert abs(r["total"]["dd_usd"]-max(np.maximum.accumulate(curve)-curve))<1e-8
    clocks = pd.read_csv(OUT/"clocks.csv").net
    assert len(clocks)==4096 and (clocks>=pnl.sum()).sum()==r["clocks_ge"]
