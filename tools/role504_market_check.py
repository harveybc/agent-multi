"""Historical clock and portfolio wiring check; deliberately NOT a policy backtest."""
import argparse
import json
from pathlib import Path

import pandas as pd
from tools.role504_portfolio import USD, prepare, replay


def check(root):
    prices={}
    for asset in USD:
        d=pd.read_parquet(root/asset.lower()/'1h.parquet',columns=['datetime','open'])
        d.index=pd.to_datetime(d.datetime,utc=True)
        s=d.loc[d.index.year==2024,'open'].sort_index()
        assert s.index.is_unique and s.gt(0).all()
        prices[asset]=s
    common=pd.concat(prices,axis=1,join='inner').sort_index()
    # Predetermined mechanical requests in one liquid weekly slot, independent of prices.
    # Leave both ends observable; no synthetic quotes or interpolation of missing bars.
    starts=[t for t in common.index if t.dayofweek==1 and t.hour==14 and
            t+pd.Timedelta(hours=1) in common.index]
    p=[];m=[]
    for start in starts:
        end=start+pd.Timedelta(hours=1)
        for a in USD:
            side=USD[a]; strength=1+sorted(USD).index(a)
            t0=int(start.timestamp());t1=int(end.timestamp())
            for t in [t0,t1]:
                p.append(dict(t=t,asset=a,known=t,weight=.25,q=1.,leverage=50.,
                              buy=strength if side==1 and t==t0 else 0.,
                              sell=strength if side==-1 and t==t0 else 0.))
            # Illustrative gross mark in USD per USD of margin (no spreads/fees).
            o=common.loc[start,a]; e=common.loc[end,a]
            net=50*side*(e-o)/(e if a.startswith('USD') else o)
            for t,v in [(t0,0.),(t1,net)]:
                m.append(dict(origin=t0,t=t,asset=a,side=side,net=v,final=int(t==t1)))
    clock,marks=prepare(pd.DataFrame(p),pd.DataFrame(m))
    a=replay(clock,marks);b=replay(clock,marks,cap=2.5)
    assert a[0]['orders']==4*len(starts) and b[0]['orders']==2*len(starts)
    return dict(evidence='CLOCK_AND_SIZING_ONLY_NOT_MODEL_RETURNS',bars={s:len(v) for s,v in prices.items()},
                common_hours=len(common),complete_tuesday_pairs=len(starts),
                size_only_admissions=a[0]['orders'],veto_admissions=b[0]['orders'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(check(a.root),indent=2)+'\n')
