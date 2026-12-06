"""Read-only attribution of the lower H6 return tail in the sealed 21-hour tapes."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from tools.role590_block_campaign import ARMS, attach, digest, market_windows, read, save, tape, valid


def moments(x, q):
    return dict(n=int(x.size),hits=int((x<q).sum()),below=float((x<q).mean()),
                downside_bp=float(np.maximum(q-x,0).mean()))


def run(dest):
    folds=[]
    for year in (2020,2021):
        src=dest.parent/'595-block-duration'/str(year)
        spec=read(src/'result.json')
        train=pd.concat([tape(y,False) for y in range(2018,year)])
        train=train[valid(train)]
        fit=attach(market_windows(train,range(2018,year)),((train.BidOpen+train.AskOpen)/2).to_numpy())
        q=float(np.quantile(fit.move,.1))
        assert digest(src/'moves.npz')==spec['move_sha']
        with np.load(src/'moves.npz') as packet:
            x,y,t=(packet[k] for k in ('x','y','t'))
        rows=[]
        for i,seed in enumerate(spec['seeds']):
            path=src/f'tape_{seed}.npz'
            assert digest(path)==spec['tape_sha'][str(seed)]
            with np.load(path) as f:
                ix=np.searchsorted(f['clock'],t)
                np.testing.assert_array_equal(f['clock'][ix],t)
                w=f['sources'][1,ix[:,None]+np.arange(7)]
            donor=(w>=0).all(1)&(np.diff(w,axis=1)==1).all(1)
            synthetic=(w<0).all(1)
            groups={'donor':donor,'synthetic':synthetic,'mixed':~(donor|synthetic)}
            r={k:moments(x[i,j],q) for j,k in enumerate(ARMS)}
            detail={k:moments(x[i,1,mask],q) for k,mask in groups.items() if mask.any()}
            assert sum(v['n'] for v in detail.values())==len(t)
            np.testing.assert_allclose(sum(v['downside_bp']*v['n'] for v in detail.values())/len(t),r['continuous']['downside_bp'])
            rows.append(dict(seed=seed,arms=r,parts=detail))
        folds.append(dict(year=year,fit_n=len(fit),q10_bp=q,real=moments(y,q),runs=rows))
    save(dest/'result.json',dict(decision='diagnostic_only_no_training',folds=folds))


if __name__=='__main__':
    run(Path(sys.argv[1]))
