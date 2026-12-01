import numpy as np
import pandas as pd

from tools.role522_archive import H6, execution, intents


def origins():
    t=np.array([0,604800,1209600,1814400,1814400+H6,1814400+H6+3600])
    return pd.DataFrame(dict(t=t,score=np.arange(len(t)),block="A",arm="pca",allowed=True,hour=[5]*4+[11,12]))


def test_quotes_after_decision_cannot_rewrite_prefix():
    g=origins()
    request=g.t[3]
    ticks=g.t.to_numpy()+60
    for n,t in enumerate(g.t):
        full=intents(g,ticks).iloc[:n+1]
        truncated=intents(g.iloc[:n+1],ticks[ticks<t])
        pd.testing.assert_frame_equal(full,truncated)
    for q,status in [(ticks[ticks<request+60],"no_entry_quote"),
                     (ticks[ticks<request+H6],"exit_unobserved"),
                     (ticks,"late_exit")]:
        assert intents(g.iloc[:4],q).iloc[-1].intent=="SELL"
        assert execution(request,q)[0]==status
    assert intents(g,ticks).reason.iloc[4]=="occupied"
    assert intents(g,ticks).reason.iloc[5]=="warmup"


def test_missing_entry_does_not_occupy_slot():
    g=origins()
    ticks=g.t.to_numpy()+60
    ticks=ticks[ticks!=g.t[3]+60]
    decisions=intents(g,ticks)
    assert decisions.intent.iloc[3]=="SELL" and decisions.reason.iloc[4]=="warmup"
