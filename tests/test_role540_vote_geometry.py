from itertools import combinations

import numpy as np
import pandas as pd

from tools.role540_vote_geometry import OUT, geometry


def test_boundaries_and_positive_tie():
    p=np.array([[[4.,2.],[-2.,3.],[-3.,-1.],[2.,2.],[0.,-1.]],
                [[4.,-1.],[-1.,-3.],[-1.,-2.],[1.,-2.],[-3.,-4.]]])
    f,v,r=geometry(p)
    np.testing.assert_array_equal(v,[[1,-1,0,0,0],[1,0,0,1,0]])
    np.testing.assert_allclose(r[0],[1,2.5,1,0,0])
    assert f.category.tolist()==["opposed","active_nop"] and f.common_pref.tolist()==[False,True]
    assert f.opposed_radius[0]==1


def test_rebuild_from_flat_votes():
    votes=pd.read_csv(OUT/"votes.csv.gz",float_precision="round_trip")
    sums=pd.read_csv(OUT/"summary.csv").set_index(["arm","sample"])
    pairs=pd.read_csv(OUT/"pairs.csv").set_index(["arm","sample","i","j"])
    receipt=pd.read_csv(OUT/"parity.csv")
    assert len(receipt)==10 and receipt.delta.abs().max()<2e-6
    assert not votes.duplicated(["t","arm","seed"]).any()
    for arm,g in votes.groupby("arm"):
        assert len(g)==1404*5
        dt=pd.to_datetime(g.t,unit="s",utc=True)
        assert (dt.dt.year==2022).all()
        for sample,u in [("monitor",g),("clock09",g[dt.dt.weekday.isin([1,2,3])&(dt.dt.hour==9)])]:
            buy=u.pivot(index="t",columns="seed",values="buy")
            sell=u.pivot(index="t",columns="seed",values="sell")
            want=(buy>sell)&(buy>0)
            short=(sell>buy)&(sell>0)
            actions=want.astype(int)-short.astype(int)
            np.testing.assert_array_equal(actions,u.pivot(index="t",columns="seed",values="action"))
            mixed=want.any(axis=1)&short.any(axis=1)
            row=sums.loc[(arm,sample)]
            assert row.n==len(actions) and row.opposed==mixed.sum()
            assert row.all_nop==actions.eq(0).all(axis=1).sum()
            assert row.all_active+row.all_nop+row.opposed+row.active_nop==len(actions)
            for a,b in combinations(actions.columns,2):
                q=pairs.loc[(arm,sample,a,b)]
                assert q.equal==(actions[a]==actions[b]).sum() and q.equal+q.active_nop+q.opposed==q.n
            if arm=="economic":
                # To retain BUY under any +/-fee perturbation, BUY must remain both positive
                # and larger than SELL even if the scores move in opposite directions.
                long_ok=(buy>.8)&(buy-sell>1.6)
                short_ok=(sell>.8)&(sell-buy>1.6)
                assert row.opposed_gt_fee==(long_ok.any(axis=1)&short_ok.any(axis=1)).sum()
