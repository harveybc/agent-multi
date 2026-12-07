"""Offline evaluation only, with prefix parity against the unchanged 605 runtime."""
import copy
import csv
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from role599_critic_fork import ROOT,PARENT,p,market_for
from role601_open_wait import PINS
from role605_sequential import simulate,ARMS
from app.frozen_signal_masks import prepared_signals
from app.frozen_recipe_inputs import FrozenRecipeInputs
from app.rl_subset import seal_recipe,project_inputs


def run(dest):
    base=ROOT/'model/61/bundle'
    spec=p.read(PARENT/'SPEC.json')
    p.verify_files(PARENT,{k:v for k,v in spec['files'].items() if k.startswith(('data/','engine/')) or k=='SUPPORT_RECIPE.json'})
    recipe=p.read(base/'RECIPE.json')
    m=market_for(PARENT,spec,recipe)
    from app.short_horizon.zigzag import causal_sigma,causal_range_sigma
    # Extend only the frame-reader's time boundary; the policy, scaler, input
    # projection, session calendar, economics and archived recipe are immutable.
    adapter=copy.deepcopy(p.read(PARENT/'SUPPORT_RECIPE.json'))
    adapter['split']['test_closed_from']='2026-01-01'
    interval=['2025-01-01','2026-01-01']
    adapter['split']['periods']['FORWARD']=interval
    seal_recipe(adapter)
    d=PARENT/'data'
    old=pd.read_parquet(d/'store.parquet',columns=['timestamp',*adapter['list']['columns']])
    assert p.file_sha(dest/'parent.parquet')==p.read(dest/'inputs.json')['inputs']
    new=pd.read_parquet(dest/'parent.parquet').rename_axis('timestamp').reset_index()
    combined=pd.concat([old,new],ignore_index=True)
    full=project_inputs(FrozenRecipeInputs.from_frame(adapter,combined),recipe)
    n=len(m.inputs.valid)
    for k in ('valid','row_ts_ns','slot_ts_ns','windows'):
        np.testing.assert_array_equal(getattr(full,k)[:n],getattr(m.inputs,k))
    bars=pd.read_parquet(d/'bars.parquet').set_index('timestamp').loc[:'2025']
    assert (bars.available_at==bars.index+pd.Timedelta(hours=1)).all()
    bars=bars[['BidOpen','BidHigh','BidLow','BidClose']].set_axis(['OPEN','HIGH','LOW','CLOSE'],axis=1)
    assert bars.iloc[:len(m.bars)].equals(m.bars) and (m.calendar.assign(bars.index)>=0).all()
    assert np.isfinite(bars).all().all() and (bars.LOW>0).all() and (bars.LOW==bars.min(axis=1)).all() and (bars.HIGH==bars.max(axis=1)).all()
    m.inputs=full;m.bars=bars;m.sigma=causal_sigma(bars);m.sigma_rule=causal_range_sigma(bars)
    p.configure(7)
    import torch
    torch.backends.cudnn.allow_tf32=False
    env=p.environment(m,p.read(PARENT/'RISK.json'),6,interval,.99)
    env.reset()
    ids=env.rows[env.bar:env.engine.last][env.valid[env.bar:env.engine.last]]
    stamps=full.row_ts_ns[ids]
    assert (ids>=n).all() and (full.period[ids]=='FORWARD').all() and np.all(np.diff(stamps)>0)
    accounts=[]; events=[]; signals={}
    for seed in (7,19):
        receipt=p.read(dest/f'actors-{seed}.json')
        refpath=Path.home()/f'.local/state/agent-multi/attribution600/actions-{seed}.npz'
        assert p.file_sha(refpath)==PINS[seed]==receipt['reference_actions']
        for kind in (('native','fixed') if seed==7 else ('native',)):
            path=dest/f'{seed}-{kind}.pt'
            assert p.file_sha(path)==receipt['models'][kind]
            model,_=p.load_bundle(base,'cuda');model.load(path)
            logits,_=p.emit(model,full)
            stream,_,_,ok=prepared_signals(logits)
            with np.load(refpath) as ref:
                np.testing.assert_array_equal(stream[:n],ref[kind])
            assert ok[ids].all()
            signals[seed,kind]=stream[ids]
    a,b=signals[7,'native'],signals[7,'fixed']
    props=np.where((a!=b)&((a==0)|(b==0)),np.maximum(a,b),0)
    for seed in (7,19):
        for arm in ARMS:
            stats,ev=simulate(env,ids,stamps,signals[seed,'native'],props,arm)
            accounts.append(dict(seed=seed,**stats))
            events.extend(dict(seed=seed,arm=arm,**v) for v in ev)
    if events:
        with (dest/'events-2025.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(events[0]),lineterminator='\n')
            writer.writeheader();writer.writerows(events)
    result=dict(decision='forward_offline_no_promotion',first_utc=str(pd.Timestamp(stamps[0],tz='UTC')),
                last_utc=str(pd.Timestamp(stamps[-1],tz='UTC')),prefix_rows=n,accounts=accounts)
    (dest/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]))
