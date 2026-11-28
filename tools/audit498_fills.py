"""Independent CPU-only calculation from published rules, raw bars and predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

H = 3600 * 10**9


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(p):
    return json.loads(p.read_text())


def time(s):
    return pd.Timestamp(s,tz='UTC').value


def certify(a, src):
    f=read(src/'freeze.json')
    repo=src.parents[2]
    for key,p in [('forward_code',repo/'tools/role497_forward.py'),('replay_code',repo/'tools/role496_replay.py'),
                  ('protocol',src.parent/'496_prospective_pause/PROTOCOL.md'),('cost_recipe',a.bundle/'RECIPE.json')]:
        assert f[key]==sha(p)
    cal=read(a.bundle/'RECIPE.json')['business']['calendar']
    assert cal['admitted_sha256']==sha(a.market/'bars.parquet')
    assert cal['closures_sha256']==sha(a.market/'closures.json')
    for y in (2024,2025):
        root=a.models/str(y)
        with np.load(root/'batch.npz') as ar:
            t=ar['ts']
            assert ar['x'].shape==(len(t),13,61) and np.isfinite(ar['x']).all()
            for term,h in [('short',6),('long',48)]:
                k=root/term; d=read(k/'done.json'); r=f['folds'][f'{y}_{term}']
                assert r['champ']==sha(k/'champ.pt') and r['pred']==sha(k/'pred.npz')
                assert d['key']==[{'audit':sha(root/'audit.json'),'batch':sha(root/'batch.npz')},
                                  sha(repo/'tools/role477_train.py'),sha(a.bundle/'RECIPE.json'),sha(a.bundle/'MODEL_CONFIG.json')]
                ok=ar['ok_'+term]; ma=t+h*H; m=time(f'{y-1}-07-01'); c=time(str(y))
                for name,mask in [('train',(t>=time(str(y-4)))&(ma<m)),('monitor',(t>=m)&(ma<c))]:
                    assert pd.Timestamp(r[f'last_{name}_label']).value==ma[mask&ok].max()
                if y==2025:
                    assert not ok[t>=c].any() and np.isnan(ar['y_'+term][t>=c]).all()
                with np.load(k/'pred.npz') as preds:
                    np.testing.assert_array_equal(preds['ts'],t[t>=m])
    return f


def calendar(market):
    # Reconstruct from regional notices and the ordinary NY week independently
    # of the stored intervals. Compare observable decision times and deadlines.
    grid=pd.date_range('2024-06-23','2026-01-05',freq='h',inclusive='left',tz='UTC')
    ny=grid.tz_convert('America/New_York')
    official=(ny.weekday<4)|((ny.weekday==4)&(ny.hour<17))|((ny.weekday==6)&(ny.hour>=17))
    notices=[('2024-12-24T19','2024-12-26T06','2024-12-19'),('2024-12-31T20','2025-01-02T06','2024-12-19'),
             ('2025-12-24T19','2025-12-26T07','2025-12-18'),('2025-12-31T19','2026-01-02T07','2025-12-18')]
    g=grid.as_unit('ns').asi8
    for lo,hi,posted in notices:
        # Even the first opening of the affected weekly session was after publication.
        assert time(posted)+24*H < grid[(ny.weekday==6)&(ny.hour==17)&(g<time(lo))][-1].value
        official&=~((g>=time(lo))&(g<time(hi)))
    def deadlines(opened):
        out=np.zeros(len(g),dtype=np.int64)
        for run in np.split(np.flatnonzero(opened),np.where(np.diff(np.flatnonzero(opened))!=1)[0]+1):
            eligible=run[36:-12]
            out[eligible]=g[run[-1]]-11*H
        return out
    observed=np.ones(len(g),bool)
    for lo,hi in read(market/'closures.json'):
        observed &= ~((g>=pd.Timestamp(lo).value)&(g<pd.Timestamp(hi).value))
    scope=(g>=time('2024-07-01'))&(g<time('2026'))
    np.testing.assert_array_equal(deadlines(observed)[scope],deadlines(official)[scope])
    return dict(hours=int(scope.sum()),different_deadlines=0,
                raw_hour_differences=grid[scope&(observed!=official)].astype(str).tolist())


def regression(x,y,train):
    m=x[train].mean(0);sd=x[train].std(0);sd[sd<1e-10]=1
    z=(x-m)/sd; ym=y.mean(0)
    # Solve penalized least squares as an augmented system rather than normal equations.
    q=z.shape[1]
    coef=np.linalg.lstsq(np.vstack([z[train],np.eye(q)*np.sqrt(10)]),
                         np.vstack([y-ym,np.zeros((q,6))]),rcond=None)[0]
    return z[~train]@coef+ym


def rebuild(a,year,root=None):
    root=(root or (a.archive if year==2023 else a.models))/str(year)
    s=np.load(root/'short/pred.npz');l=np.load(root/'long/pred.npz')
    np.testing.assert_array_equal(s['ts'],l['ts'])
    b=pd.read_parquet(a.market/'bars.parquet').set_index('timestamp')
    t=b.index.as_unit('ns').asi8
    o,hi,lo,c=b[['BidOpen','BidHigh','BidLow','BidClose']].to_numpy().T
    prev=np.r_[c[0],c[:-1]]
    atr=pd.Series(np.maximum(hi,prev)-np.minimum(lo,prev)).rolling(24).mean().to_numpy()
    intervals=np.array([[pd.Timestamp(v).value for v in pair] for pair in read(a.market/'closures.json')])
    j=np.searchsorted(intervals[:,1],t,side='right')-1
    age=(t-intervals[j,1])//H; deadline=intervals[j+1,0]-12*H
    p=read(a.bundle/'RECIPE.json')['business']['evaluation_and_policy']['profile']
    spread=np.select([(age%24>=low)&(age%24<high) for low,high,_ in p['spread_schedule']],
                     [price for _,_,price in p['spread_schedule']],default=np.nan)
    spread[age==0]=p['weekly_open_spread']
    day=age//24; carry=day+2*(day>=p['triple_swap_rollover_index'])
    ii=np.searchsorted(t,s['ts']);np.testing.assert_array_equal(t[ii],s['ts'])
    good=(age[ii]>=12)&(t[ii]<deadline[ii])&(t[ii]-t[ii-1]==H)&(atr[ii-1]>0)
    good&=deadline[ii]<np.where(t[ii]<time(str(year)),time(str(year)),time(str(year+1)))
    ix=ii[good]; ts=t[ix]; fit=ts<time(str(year)); dates=pd.to_datetime(ts,utc=True)
    sig=np.c_[s['pred'],l['pred']][good]/atr[ix-1,None]
    h=dates.hour.to_numpy()*np.pi/12;d=dates.dayofweek.to_numpy()*2*np.pi/7
    v=np.log(atr[ix-1]/c[ix-1])
    x=np.c_[np.sin(h),np.cos(h),np.sin(d),np.cos(d),(deadline[ix]-ts)/H,v,v*v,sig,abs(sig)]
    raw,net,fees=np.zeros((3,len(ix),6))
    ends=np.zeros((len(ix),6),dtype=np.int64)
    slip=p['slippage_market'];com=2*p['commission_per_lot_side']/p['lot_units']
    for row,i in enumerate(ix):
        final=np.searchsorted(t,deadline[i]); assert t[final]==deadline[i]
        for k in range(6):
            buy=k<3; side=1 if buy else -1
            en=o[i]+(spread[i] if buy else 0)+side*slip
            w=atr[i-1]*np.sqrt((6,24,48)[k%3])
            sl=en-side*w;tp=en+side*w
            for j in range(i,final+1):
                adj=0 if buy else spread[j]
                op=o[j]+adj
                bad=(lo[j] if buy else hi[j])+adj
                best=(hi[j] if buy else lo[j])+adj
                if j==final: px,ss=op,slip
                elif side*(op-sl)<=0: px,ss=op,p['slippage_stop']
                elif side*(op-tp)>=0: px,ss=op,0.
                elif side*(bad-sl)<=0: px,ss=sl,p['slippage_stop']
                elif side*(best-tp)>=p['limit_through']: px,ss=tp,0.
                else:continue
                break
            units=50000/en
            swap=(carry[j]-carry[i])*p['swap_long_per_lot' if buy else 'swap_short_per_lot']/p['lot_units']
            fr=ss+slip+(spread[i] if buy else spread[j])+com-swap
            realized=side*(px-en)-ss-com+swap
            fees[row,k]=fr
            raw[row,k]=(realized+fr)*units; net[row,k]=realized*units; ends[row,k]=t[j]
    assert ends[fit].max()<time(str(year))
    known=spread[ix,None]*np.array([1,1,1,0,0,0])+slip+com
    estimated=(known[~fit]+(fees[fit]-known[fit]).mean(0))*50000/c[ix[~fit]-1,None]
    value=regression(x,raw[fit],fit)-estimated
    direction=regression(np.delete(x,[5,6],axis=1),raw[fit],fit)
    bmax,smax=direction[:,:3].max(1),direction[:,3:].max(1)
    good=np.flatnonzero(bmax!=smax); side=(smax>bmax).astype(int)[good]*3
    k=side+value[good[:,None],side[:,None]+np.arange(3)].argmax(1)
    r=np.flatnonzero(~fit)[good]
    median=np.median(ends[fit,:3]-ts[fit,None],axis=0).astype('int64')
    panel=dict(ts=ts[r],accepted=value[good,k]>0,buy=k<3,span=median[k%3],
               end=ends[r,k],net=net[r,k],cut=deadline[ix[r]])
    return panel,k


def run(a):
    src=a.src;certify(a,src)
    ref=np.load(a.reference/'2023.npz')
    old,_=rebuild(a,2023)
    for k,v in old.items():
        if k=='net':np.testing.assert_allclose(v,ref[k],rtol=0,atol=1e-8)
        else:np.testing.assert_array_equal(v,ref[k])
    z,decisions=rebuild(a,2025)
    portability={}
    if a.cpu_root:
        for y in (2024,2025):
            stored,act=(z,decisions) if y==2025 else rebuild(a,y)
            cpu,cact=rebuild(a,y,a.cpu_root)
            np.testing.assert_array_equal(stored['ts'],cpu['ts'])
            portability[y]=dict(origins=len(act),different_side_or_horizon=int((act!=cact).sum()),
                                different_admission=int((stored['accepted']!=cpu['accepted']).sum()))
    book=pd.read_csv(src/'books.csv')
    books={}; ledger={};maxerr=0.
    for arm in ['available','signal']:
        bal=10000.; free=-1; gains={};rows=[]
        for i,now in enumerate(z['ts']):
            if now<=free:continue
            if z['accepted'][i]:
                free=z['end'][i]; prev=bal;bal+=bal*z['net'][i]/10000
                rows.append((now,free,bal));gains[int(now)]=bal-prev
            elif arm=='signal' and z['buy'][i]:
                free=min(now+z['span'][i],z['cut'][i])
        frame=book.loc[book.arm==arm]
        np.testing.assert_array_equal(np.array(rows)[:,:2].astype('int64'),frame[['entry_ns','exit_ns']])
        err=float(abs(np.array(rows)[:,2]-frame.balance).max())
        assert err<1e-7;maxerr=max(maxerr,err)
        books[arm]=gains;ledger[arm]=dict(orders=len(rows),ending_usd=bal)
    av,si=books['available'],books['signal']
    exclusive={k:{str(pd.Timestamp(t,tz='UTC')):g[t] for t in sorted(g.keys()-other.keys())}
               for k,g,other in [('available',av,si),('signal',si,av)]}
    shared=si.keys()&av.keys()
    shared_delta=sum(si[t]-av[t] for t in sorted(shared))
    delta=sum(exclusive['signal'].values())-sum(exclusive['available'].values())+shared_delta
    np.testing.assert_allclose(delta,ledger['signal']['ending_usd']-ledger['available']['ending_usd'],atol=1e-7)
    evidence=dict(calendar=calendar(a.market),parity_2023=len(old['ts']),origins_2025=len(z['ts']),
                  fills=ledger,max_balance_error_usd=maxerr,exclusive_trade_pnl_usd=exclusive,
                  common_orders=len(shared),common_size_delta_usd=shared_delta,difference_usd=delta,
                  cpu_inference_contrast=portability)
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/'fills.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps(evidence))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('models','archive','reference','market','bundle','src','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--cpu-root',type=Path)
    run(p.parse_args())
