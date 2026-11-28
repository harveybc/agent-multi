"""Archive replay of the prospective pause control. No model fitting."""
import argparse
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

HOUR = 3600000000000


def replay(z, year, history, paths=1024, zero=False):
    # Two random numbers per path and origin, even when occupied.
    t = z['ts']
    draws = np.stack([np.random.default_rng(np.random.SeedSequence([496, i, year]))
                      .random((2, len(t))) for i in range(paths)])
    n = paths + 2
    free = np.full(n, -1, dtype='int64')
    balance = np.full(n, 10000.)
    peak, dd = balance.copy(), np.zeros(n)
    buys, sells, pauses, idle, displaced = np.zeros((5, n), dtype=int)
    exposure = np.zeros(n)
    books, waits, design = [[], []], [], []
    assert np.all(np.diff(t)>0) and np.all(np.diff(z['cut'])>=0)
    for week in np.unique(z['cut']):
        counts = np.zeros(4, dtype=int)
        samples = [[] for _ in range(4)]
        bank = [np.array([x for _, ss in history for x in ss[b]], dtype='int64')
                for b in range(4)]
        p = [len(bank[b])/max(1,sum(cc[b] for cc,_ in history)) for b in range(4)]
        design.extend((int(week),b,p[b],tuple(bank[b])) for b in range(4))
        traded = np.zeros(n, dtype=bool)
        for j in np.flatnonzero(z['cut']==week):
            now, long = t[j], z['buy'][j]
            flat = free < now
            if z['accepted'][j]:
                end = z['end'][j]
                assert end>=now and np.isfinite(z['net'][j])
                free[flat] = end
                balance[flat] += balance[flat]*z['net'][j]/10000
                assert np.all(balance>0)
                np.maximum(peak,balance,out=peak)
                np.maximum(dd,1-balance/peak,out=dd)
                exposure[flat] += (end-now)/HOUR
                (buys if long else sells)[flat] += 1
                traded |= flat
                displaced += flat[0] & ~flat
                for a in (0,1):
                    if flat[a]:
                        books[a].append((now,end,balance[a]))
            else:
                b = int(now//HOUR%24//6)
                if flat[1]:
                    counts[b] += 1
                    if long and not zero:
                        samples[b].append(z['span'][j])
                        free[1] = min(week,now+z['span'][j])
                        pauses[1] += 1
                        waits.append((now,free[1]))
                if p[b] and not zero:
                    idx = np.flatnonzero(flat[2:] & (draws[:,0,j]<p[b]))
                    durations = bank[b][(draws[idx,1,j]*len(bank[b])).astype(int)]
                    free[idx+2] = np.minimum(week,now+durations)
                    pauses[idx+2] += 1
        idle += ~traded
        history.append((counts,samples))
    return pd.DataFrame(dict(year=year,path=np.arange(n)-2,ret=100*(balance/10000-1),
                        dd=100*dd,buys=buys,sells=sells,pauses=pauses,exposure_h=exposure,
                        idle_weeks=idle,displaced=displaced)), books, waits, design


def run(a):
    def reference(name):
        return pd.read_csv(a.reference/name).query("arm=='seasonal' and variant=='no_vol_side'")
    trades, pauses, accounts = map(reference,['books.csv.gz','pauses.csv.gz','accounts.csv'])
    hist = deque(maxlen=13)
    frames = []
    for year in range(2020,2024):
        with np.load(a.inputs/f'{year}.npz') as f:
            z = dict(f)
        h0 = hist.copy()
        df, books, waits, design = replay(z,year,hist)
        for i,mode in enumerate(('both_filtered','cash_wait')):
            ref = trades.query('year==@year and mode==@mode')
            np.testing.assert_array_equal(np.array(books[i])[:,:2].astype('int64'),ref[['entry_ns','exit_bar_open_ns']])
            np.testing.assert_allclose(np.array(books[i])[:,2],ref.balance,rtol=1e-11)
            ref = accounts.query('year==@year and mode==@mode').iloc[0]
            np.testing.assert_allclose(df.loc[i,['ret','dd','buys','sells','pauses']],
                                       ref[['ret','dd_realized','buys','sells','pauses']].astype(float))
        np.testing.assert_array_equal(waits,pauses.query('year==@year')[['start_ns','until_ns']])
        zero, _, _, _ = replay(z,year,h0.copy(),4,True)
        for col in zero.columns.difference(['path']):
            np.testing.assert_array_equal(zero[col],np.repeat(zero[col][0],len(zero)))
        # No policy gets the realized price/exit of a denied order.
        zz = {k:v.copy() for k,v in z.items()}
        zz['net'][~zz['accepted']] = np.nan
        zz['end'][~zz['accepted']] = -1
        sub, _, _, d = replay(zz,year,h0.copy(),4)
        pd.testing.assert_frame_equal(sub,df.iloc[:6])
        assert d==design
        # Change decisions/outcomes throughout the last week. Its own calibration
        # and every earlier fill must remain identical.
        last = zz['cut'].max()
        mask = zz['cut']==last
        zz['accepted'][mask] = False
        zz['buy'][mask] = ~zz['buy'][mask]
        _, alt, _, d = replay(zz,year,h0.copy(),4)
        assert d==design
        boundary = zz['ts'][mask][0]
        for i in range(2):
            assert [r for r in books[i] if r[0]<boundary]==[r for r in alt[i] if r[0]<boundary]
        frames.append(df)
    out=pd.concat(frames)
    a.out.mkdir(exist_ok=True,parents=True)
    out.to_csv(a.out/'paths.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    table=[]
    for y,g in out.groupby('year'):
        r=g.query('path>=0').ret
        table.append(dict(year=y,available=g.iloc[0].ret,signal=g.iloc[1].ret,
                          p05=r.quantile(.05),median=r.median(),p95=r.quantile(.95),
                          random_ge_signal=(r>=g.iloc[1].ret).sum()))
    comp=100*((1+out.pivot(index='path',columns='year',values='ret')/100).prod(axis=1)-1)
    r=comp.loc[0:]
    table.append(dict(year='compound',available=comp[-2],signal=comp[-1],p05=r.quantile(.05),
                      median=r.median(),p95=r.quantile(.95),random_ge_signal=(r>=comp[-1]).sum()))
    summary=pd.DataFrame(table)
    summary.to_csv(a.out/'returns.csv',index=False)
    print(summary.to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('inputs','reference','out'):
        p.add_argument(k,type=Path)
    run(p.parse_args())
