"""Single fixed-year replay of protocol 496; no search and no online trading."""
import argparse
from collections import deque
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tools.role477_accounts import opportunity_panel
from tools.role478_direction import load
from tools.role479_gross_cost import estimate_cost, fill_components, known_friction, ridge
from tools.role471_net_selector import outcomes
from tools.role482_net_gate import side_horizon
from tools.role485_cash_wait import durations
from tools.role496_replay import HOUR, replay


def digest(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def calendar_gate(hist,market):
    """Test actual decision masks/deadlines, not just number of matching rows."""
    closures=json.loads((hist/'CLOSURES.json').read_text())
    grid=pd.date_range('2024-07-01','2026-01-01',freq='h',inclusive='left',tz='UTC')
    times=grid.as_unit('ns').asi8
    def mask(cs):
        dd=np.zeros(len(times),dtype='int64')
        for (_,op),(cl,_) in zip(cs,cs[1:]):
            flat=pd.Timestamp(cl).value-12*HOUR
            dd[(times>=pd.Timestamp(op).value+36*HOUR)&(times<flat)]=flat
        return dd
    verified=[
        ('2024-12-24T20','2024-12-24T19','2024-12-26T06','2024-12-19'),
        ('2024-12-31T21','2024-12-31T20','2025-01-02T06','2024-12-19'),
        ('2025-12-24T19','2025-12-24T19','2025-12-26T07','2025-12-18'),
        ('2025-12-31T19','2025-12-31T19','2026-01-02T07','2025-12-18')]
    official=[list(pair) for pair in closures]
    orig=mask(closures)
    ny=grid.tz_convert('America/New_York')
    regular=(ny.weekday<4)|((ny.weekday==4)&(ny.hour<17))|((ny.weekday==6)&(ny.hour>=17))
    for saved,cl,op,notice in verified:
        clock=lambda v:pd.Timestamp(v,tz='UTC')
        pair=[p for p in official if pd.Timestamp(p[0])==clock(saved)]
        assert len(pair)==1 and pd.Timestamp(pair[0][1])==clock(op)
        pair[0][0]=clock(cl).isoformat()
        regular &= ~((grid>=clock(cl))&(grid<clock(op)))
        dependent=times[orig==clock(saved).value-12*HOUR]
        if len(dependent):
            assert min(dependent)>(clock(notice)+pd.Timedelta(days=1)).value
    np.testing.assert_array_equal(mask(official),orig)
    reconstructed=np.ones(len(grid),bool)
    for left,right in official:
        reconstructed &= ~((grid>=pd.Timestamp(left))&(grid<pd.Timestamp(right)))
    np.testing.assert_array_equal(reconstructed,regular)
    assert digest(market/'bars.parquet')=='c80847bb149c7af1ad50e42301b5cd70608e6c37702ce8cc6a7b9eb70f36d2ca'
    return dict(grid_hours=len(grid),different_admitted_hours=0,different_deadlines=0,
                published_vs_archived_close_differences=2,regional_calendar=True)


def panel(root,y,a):
    ts,pred,_=load(root,y)
    idx,fit,b,sig,data,costs,fees,_=opportunity_panel(ts,pred,y,a.history,a.market,a.bundle)
    t,op,hi,lo,c,atr,_,_,_,cut=data
    _,spread,roll=costs
    tr,ev=np.flatnonzero(fit),np.flatnonzero(~fit)
    pnl,end=outcomes(idx,t,op,hi,lo,atr,cut,spread,roll,fees,1.,1.)
    med=durations(t[idx[tr]],t[end[tr,:3]],pd.Timestamp(str(y),tz='UTC').value)
    assert t[end[tr]].max()<pd.Timestamp(str(y),tz='UTC').value
    gross,friction=fill_components(tr,idx,data,costs,end,pnl)
    known=known_friction(spread[idx],fees[0],fees[3])
    factor=np.where(np.arange(6)<3,op[idx[tr],None]+spread[idx[tr],None]+fees[0],
                    op[idx[tr],None]-fees[0])/5e4
    cost=estimate_cost(friction*factor-known[tr],known[ev],c[idx[ev]-1])
    x=np.c_[b[:,:7],sig,abs(sig)]
    reduced=np.delete(x,[5,6],axis=1)
    net=ridge(x[tr],gross,x[ev])-cost
    direction=ridge(reduced[tr],gross,reduced[ev])
    r,k=side_horizon(direction,net)
    e=ev[r]
    return dict(ts=t[idx[e]],cut=cut[idx[e]],accepted=net[r,k]>0,buy=k<3,span=med[k%3],
                end=t[end[e,k]],net=pnl[e,k])


def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    calendar=calendar_gate(a.history,a.market)
    z=panel(a.archive,2023,a)
    with np.load(a.reference/'2023.npz') as ref:
        for k in z:np.testing.assert_array_equal(z[k],ref[k])
    receipt=dict(calendar=calendar,parity_2023=len(z['ts']),folds={})
    for y in (2024,2025):
        root=a.root/str(y)
        audit=json.loads((root/'audit.json').read_text())
        assert pd.Timestamp(audit['last_fit_close'])<pd.Timestamp(audit['monitor'])
        if y==2025:assert audit['inference_only_after_eval_start']
        with np.load(root/'batch.npz') as batch:
            for task,h in [('short',6),('long',48)]:
                pred=root/task
                done=json.loads((pred/'done.json').read_text())
                assert done['checkpoint']==digest(pred/'champ.pt') and done['predictions']==digest(pred/'pred.npz')
                assert done['key'][0]==dict(audit=digest(root/'audit.json'),batch=digest(root/'batch.npz'))
                if y==2025:assert done['mae'] is None and done['holdout_rows']==0
                t=batch['ts'];ok=batch['ok_'+task]
                cut=pd.Timestamp(audit['eval_start']).value;m=pd.Timestamp(audit['monitor']).value
                maturity=t+h*HOUR
                receipt['folds'][f'{y}_{task}']=dict(pred=done['predictions'],champ=done['checkpoint'],
                    epoch=done['epoch'],best_epoch=done['best_epoch'],stop=done['stop'],
                    last_train_label=str(pd.Timestamp(maturity[ok&(maturity<m)].max(),tz='UTC')),
                    last_monitor_label=str(pd.Timestamp(maturity[ok&(t>=m)&(maturity<cut)].max(),tz='UTC')))
    receipt['cost_recipe']=digest(a.bundle/'RECIPE.json')
    receipt['protocol']=digest(Path(__file__).resolve().parents[1]/'docs/work_plan/496_prospective_pause/PROTOCOL.md')
    receipt['replay_code']=digest(Path(__file__).with_name('role496_replay.py'))
    receipt['forward_code']=digest(Path(__file__))
    freeze=a.out/'freeze.json'
    record=json.dumps(receipt,indent=2)+'\n'
    if freeze.exists() and freeze.read_text()!=record:raise ValueError('frozen inputs changed')
    freeze.write_text(record)
    hist=deque(maxlen=13)
    warm=panel(a.root,2024,a)
    replay(warm,2024,hist,paths=1)
    assert len(hist)==13 and warm['cut'].max()<pd.Timestamp('2025',tz='UTC').value
    weeks=np.unique(warm['cut'])[-13:]
    z=panel(a.root,2025,a)
    df,books,waits,_=replay(z,2025,hist)
    for i,book in enumerate(books):
        rows=np.asarray(book)
        if len(rows):
            assert (rows[1:,0]>rows[:-1,1]).all()
            ix=np.searchsorted(z['ts'],rows[:,0])
            assert (z['accepted'][ix]).all()
            np.testing.assert_allclose(rows[:,2],1e4*np.cumprod(1+z['net'][ix]/1e4),rtol=1e-11)
    av,signal=df.iloc[:2].to_dict('records')
    rnd=df.iloc[2:]
    ret95=rnd.ret.quantile(.95);dd50=rnd.dd.median()
    result=dict(available=av,signal=signal,random_return_p05=rnd.ret.quantile(.05),
        random_return_median=rnd.ret.median(),random_return_p95=ret95,random_dd_median=dd50,
        random_ge_signal=int((rnd.ret>=signal['ret']).sum()),random_paths=len(rnd),
        origins=len(z['ts']),warm_weeks=[str(pd.Timestamp(v,tz='UTC')) for v in weeks])
    result['qualifies_for_audit']=bool(signal['ret']>max(av['ret'],ret95)
        and signal['dd']<=min(av['dd'],dd50))
    df.to_csv(a.out/'paths.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.concat([pd.DataFrame(b,columns=['entry_ns','exit_ns','balance']).assign(arm=s)
        for s,b in zip(('available','signal'),books)]).to_csv(a.out/'books.csv',index=False)
    pd.DataFrame(waits,columns=['start_ns','until_ns']).to_csv(a.out/'pauses.csv',index=False)
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','history','market','bundle','archive','reference','out'):
        p.add_argument(k,type=Path)
    run(p.parse_args())
