"""Automated frozen-encoder, paired-budget flat-vs-dense selector contrast."""
import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch
from torch import nn

DOC=Path(__file__).resolve().parents[1]/'docs/work_plan'
SEEDS=(7,19,43)
STEPS=(3750,7500,11250,15000)


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def action(pred):
    if not np.isfinite(pred).all() or pred.shape[1]!=2:
        raise ValueError('invalid advantages')
    return np.where((pred.max(1)>0)&(pred[:,0]!=pred[:,1]),1+pred.argmax(1),0)


def head():
    return nn.Sequential(nn.Linear(208,8),nn.SiLU(),nn.Linear(8,2))


def batches(ids,seed):
    rng=np.random.default_rng(seed)
    left=np.empty(0,dtype=np.int64)
    while True:
        if len(left)<128:
            left=np.concatenate((left,rng.permutation(ids)))
        yield left[:128]
        left=left[128:]


def train(job):
    path,dest,seed,arm=job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    with np.load(path) as f:
        x=torch.from_numpy(f['x'])
        y=torch.from_numpy(f['y'])
        ids=np.flatnonzero(f[arm])
        scale=float(f['scale'])
    h=head()
    initial=hashlib.sha256(b''.join(v.numpy().tobytes() for v in h.state_dict().values())).hexdigest()
    opt=torch.optim.AdamW(h.parameters(),lr=.0003,weight_decay=.01)
    sampler=batches(ids,seed)
    history=[]
    seen=np.zeros(len(x),bool)
    for step in range(1,STEPS[-1]+1):
        ix=next(sampler)
        seen[ix]=True
        opt.zero_grad(set_to_none=True)
        loss=(h(x[ix])-y[ix]/scale).square().mean()
        loss.backward()
        opt.step()
        if step in STEPS:
            with torch.no_grad():
                rmse=float(((h(x[ids])*scale-y[ids]).square().mean()).sqrt())
            file=dest/f'{arm}-{seed}-{step}.npz'
            np.savez(file,**{k:t.numpy() for k,t in h.state_dict().items()})
            history.append(dict(step=step,train_rmse_usd=rmse,
                                sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
    assert seen.sum()==len(ids)
    return dict(seed=seed,arm=arm,unique_train=int(seen.sum()),updates=step,initial=initial,history=history)


def run(dest,jobs):
    from role599_critic_fork import PARENT,ROOT,PERIODS,p,market_for
    from role601_open_wait import PINS
    from role605_sequential import simulate
    from app.frozen_actor_compaction import effective_actor
    from app.frozen_signal_masks import prepared_signals
    dest.mkdir(parents=True,exist_ok=True)
    p.configure(7)
    torch.backends.cudnn.allow_tf32=False
    base=ROOT/'model/61/bundle'
    spec=p.read(PARENT/'SPEC.json')
    p.verify_files(PARENT,{k:v for k,v in spec['files'].items()
                           if k.startswith(('data/','engine/')) or k=='SUPPORT_RECIPE.json'})
    m=market_for(PARENT,spec,p.read(base/'RECIPE.json'))
    streams={}
    for s in (7,19):
        path=Path.home()/f'.local/state/agent-multi/attribution600/actions-{s}.npz'
        assert p.file_sha(path)==PINS[s]
        with np.load(path) as f:
            streams[s]=f['native']
    model,_=p.load_bundle(base,'cuda')
    ck=Path.home()/'.local/state/agent-multi/forward606/7-native.pt'
    assert p.file_sha(ck)==p.read(DOC/'606_forward_sac/actors-7.json')['models']['native']
    model.load(ck)
    actor=effective_actor(model)
    envs={};ids={}; reps={}
    for tag,interval in PERIODS.items():
        e=p.environment(m,p.read(PARENT/'RISK.json'),6,interval,.99)
        e.reset()
        sl=slice(e.bar,e.engine.last)
        ix=e.rows[sl][e.valid[sl]]
        ids[tag]=ix
        envs[tag]=e
        chunks=[]
        with torch.inference_mode():
            for start in range(0,len(ix),256):
                rows=ix[start:start+256]
                x=torch.tensor(m.inputs.windows[rows],device='cuda')
                assert x.shape[1:]==(13,61)
                z=actor.encoder({'features':x})
                assert z.shape[1]==208
                logits=actor.head(z).cpu().numpy()
                np.testing.assert_array_equal(prepared_signals(logits)[0],streams[7][rows])
                chunks.append(z.cpu().numpy())
        reps[tag]=np.concatenate(chunks)
        assert np.isfinite(reps[tag]).all()
    src=DOC/'610_dense_openings/labels.csv.gz'
    assert p.file_sha(src)==p.read(src.parent/'RESULT.json')['file_sha256']
    df=pd.read_csv(src)
    np.testing.assert_array_equal(df.input_row,ids['TRAIN'])
    np.testing.assert_array_equal(df.utc_ns,m.inputs.row_ts_ns[ids['TRAIN']])
    assert df.stop_utc_ns.max()<m.inputs.row_ts_ns[ids['VALIDATION']].min()
    y=df[['adv_buy','adv_sell']].to_numpy(np.float32)
    allrows=np.isfinite(y).all(1)
    flat=allrows&~df.baseline_occupied.to_numpy()
    assert flat.sum()==14708 and allrows.sum()==19197
    scale=float(np.sqrt(np.mean(y[flat].astype(float)**2)))
    print('Authenticated representations and labels; training six heads',flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        cache=Path(tmp)/'training.npz'
        np.savez(cache,x=reps['TRAIN'],y=y,flat=flat,all=allrows,scale=scale)
        tasks=[(cache,dest,s,arm) for s in SEEDS for arm in ('flat','all')]
        with concurrent.futures.ProcessPoolExecutor(max_workers=jobs,mp_context=mp.get_context('spawn')) as pool:
            runs=list(pool.map(train,tasks))
    assert all(r['initial']==v['initial'] for r,v in zip(runs[::2],runs[1::2]))
    def book(tag,signals,manager=7):
        e,ix=envs[tag],ids[tag]
        stats,_=simulate(e,ix,m.inputs.row_ts_ns[ix],signals,np.zeros_like(signals),'native',
                         position_actions=streams[manager][ix])
        trace=pd.DataFrame(e.equity_trace,columns=['utc','equity'])
        # A bar settling exactly at midnight closes the preceding interval.
        utc=pd.to_datetime(trace.utc-1,utc=True).dt.tz_localize(None)
        result={k:stats[k] for k in ('net','ret','trades','dd','gross','costs')}
        result['buy_trades']=sum(t['direction']==1 for t in e.engine.trades)
        for freq,key in [('Q','quarter'),('W-SAT','week')]:
            last=trace.equity.groupby(utc.dt.to_period(freq).astype(str)).last()
            result[key]=dict(zip(last.index,np.diff(np.r_[e.engine.cfg.capital,last])))
            np.testing.assert_allclose(sum(result[key].values()),stats['net'],atol=1e-7)
        return result
    refs={f'{s}/{manager}':{tag:book(tag,streams[s][ix],manager) for tag,ix in ids.items()}
          for s,manager in ((7,7),(19,7),(19,19))}
    old=p.read(DOC/'608_flat_disagreements/RESULT.json')['accounts']
    for s in (7,19):
        np.testing.assert_allclose(refs[f'{s}/7']['TRAIN']['net'],old[str(s)]['net'],atol=1e-7,rtol=0)
    for r in runs:
        h=head().eval()
        for c in r['history']:
            file=dest/f"{r['arm']}-{r['seed']}-{c['step']}.npz"
            assert p.file_sha(file)==c['sha256']
            with np.load(file) as f:
                h.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
            for tag in (('VALIDATION','TRAIN') if c['step']==STEPS[-1] else ('VALIDATION',)):
                with torch.no_grad():
                    pred=h(torch.from_numpy(reps[tag])).numpy()*scale
                c[tag]=book(tag,action(pred))
    pairs=[]
    for f,d in zip(runs[::2],runs[1::2]):
        a,b=(r['history'][-1]['VALIDATION'] for r in (f,d))
        q={k:b['quarter'][k]-v for k,v in a['quarter'].items()}
        w={k:b['week'][k]-v for k,v in a['week'].items()}
        delta=b['net']-a['net']
        pairs.append(dict(seed=f['seed'],delta=delta,quarter=q,without_best_week=delta-max(w.values()),
                          dd_points=b['dd']-a['dd']))
    write(dest/'RESULT.json',dict(decision='paired_selector_development_only',scale=scale,labels=p.file_sha(src),
          encoder=p.file_sha(ck),input_dims=[13,61],counts={k:len(v) for k,v in ids.items()},
          runs=runs,references=refs,pairs=pairs))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dest',type=Path)
    parser.add_argument('--jobs',type=int,choices=range(1,7),default=3)
    args=parser.parse_args()
    run(args.dest,args.jobs)
    from role611_report import report
    report(args.dest)
