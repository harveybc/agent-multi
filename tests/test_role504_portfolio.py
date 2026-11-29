import pandas as pd
import pytest
from tools.role504_portfolio import USD, compare, prepare, replay


def fixture():
    p=[]; m=[]
    for i,asset in enumerate(USD):
        side=USD[asset]  # all four initially want positive USD
        for t in (0,1,2):
            p.append(dict(t=t,known=t,asset=asset,weight=.25,q=1.,leverage=50.,
                buy=(1+i if side==1 else 0) if t!=2 else 0,
                sell=(1+i if side==-1 else 0) if t!=2 else 0))
        for t in (0,1,2):
            for s in [-1,1]:
                m.append(dict(origin=0,t=t,asset=asset,side=s,net=[-.001,-.01,.015][t],final=int(t==2)))
                if t>=1:m.append(dict(origin=1,t=t,asset=asset,side=s,net=-.001,final=int(t==2)))
    return pd.DataFrame(p),pd.DataFrame(m)


def test_sizing_occupancy_and_order_independence():
    p,m=fixture()
    a,curve,_=replay(*prepare(p,m))
    assert a['orders']==4 and curve.positions.tolist()==[4,4,0]
    assert curve.equity.tolist()==pytest.approx([9999.,9990.,10015.])
    _,curve,picks=replay(*prepare(p,m),cap=2.5)
    assert set(picks.query('t==0 and admitted').asset)=={'USDCHF','USDJPY'}
    _,_,perm=replay(*prepare(p.iloc[::-1],m.iloc[::-1]),cap=2.5)
    pd.testing.assert_frame_equal(perm,picks)


def test_offset_future_and_invalid_data():
    p,m=fixture()
    sel=(p.asset=='USDJPY')&(p.t==0)
    p.loc[sel,['buy','sell']]=[0.,4.]
    _,curve,o=replay(*prepare(p,m),cap=2.5)
    assert curve.positions.iloc[0]==4
    m.loc[m.t==2,'net']=-.03
    _,_,v=replay(*prepare(p,m),cap=2.5)
    pd.testing.assert_frame_equal(o[o.t==0],v[v.t==0])
    with pytest.raises(KeyError):replay(*prepare(p,m[m.t!=1]))
    p.loc[sel,'known']=1
    with pytest.raises(ValueError):prepare(p,m)


def test_exposure_control_and_veto_audit(tmp_path):
    p,m=fixture()
    compare(p,m,tmp_path)
    res=pd.read_csv(tmp_path/'comparison.csv').set_index('arm')
    assert abs(res.at['C','exposure_minus_B'])<1e-6
    b=pd.read_csv(tmp_path/'B_decisions.csv')
    assert len(b.query('t==0 and not admitted'))==2
    assert b.query('t==0 and not admitted').standalone_net_usd.sum()==pytest.approx(7.5)
