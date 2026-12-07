"""Paired offline SAC intervention. Run as a script against the sealed 399 runtime."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

ROOT = Path('/var/tmp/sac399-series')
sys.path.insert(0, str(ROOT/'runtime'))
from tools import pilot391 as p
from app.selected_input_market import market_for
from app.three_signal_learning import evaluate
from app.frozen_signal_masks import prepared_signals

DOC = Path(__file__).resolve().parents[1]/'docs/work_plan/597_weights'
PARENT = Path('/var/tmp/sac70-warm-v3-20261108')
STEPS = (0, 1, 16, 64, 128)
PERIODS = {'TRAIN':['2020-01-01','2024-01-01'], 'VALIDATION':['2024-01-01','2025-01-01']}


def replay(env, logits, rng):
    obs = env.reset()
    features, actions, rewards, durations, done_flags = [], [], [], [], []
    while not env.finished:
        assert obs['mask'].all()
        features.append(obs['features'].copy())
        z = logits[env.rows[env.bar]].astype(float)
        pr = np.exp(z-z.max())
        a = int(rng.choice(3, p=pr/pr.sum()))
        obs, r, done, dt = env.step(a)
        actions.append(a)
        rewards.append(r)
        durations.append(dt)
        done_flags.append(done)
    features.append(obs['features'].copy())
    assert sum(done_flags)==1 and done_flags[-1] and obs['mask'].all()
    return tuple(torch.as_tensor(np.asarray(x)) for x in
                 (features,actions,rewards,durations,done_flags))


def batch(data, ix):
    x,a,r,dt,d = data
    mask = torch.ones((len(ix),3),dtype=torch.bool)
    td = TensorDict(dict(features=x[ix], mask=mask, action=a[ix],
                         steps_to_next_obs=dt[ix,None]),[len(ix)])
    td['next'] = TensorDict(dict(features=x[ix+1],mask=mask,reward=r[ix,None].float(),
              done=d[ix,None],terminated=d[ix,None]),[len(ix)])
    return td.to('cuda')


def run(seed, dest, export_final=False):
    base = ROOT/'model/61/bundle'
    src = (ROOT/'runs' if seed==19 else Path.home()/'.local/state/agent-multi/weight597')/f'4y-s{seed}'
    proof = p.read(DOC/f'actor-{seed}.json')
    best = p.read(src/'BEST.json')['best']
    path = src/best['relative_path']/'model.pt'
    assert p.file_sha(path)==best['model_sha256']==proof['hashes'][1]
    contract = p.read(src/'CONTRACT.json')
    assert contract['train']==PERIODS['TRAIN'] and contract['validation']==PERIODS['VALIDATION']
    spec = p.read(PARENT/'SPEC.json')
    p.verify_files(PARENT,{k:v for k,v in spec['files'].items() if k.startswith(('data/','engine/')) or k=='SUPPORT_RECIPE.json'})
    p.configure(seed)
    torch.backends.cudnn.allow_tf32=False
    def clone():
        model,_ = p.load_bundle(base,'cuda')
        model.load(path)
        return model
    arms = {k:clone() for k in ('native','fixed')}
    model = arms['native']
    market = market_for(PARENT,spec,model.recipe)
    risk = p.read(PARENT/'RISK.json')
    def env(tag):
        return p.environment(market,risk,contract['design']['horizon'],PERIODS[tag],model.effective['gamma'])
    start,_ = p.emit(model,market.inputs)
    init_actions=prepared_signals(start)[0]
    obs={}
    for k in PERIODS:
        e=env(k)
        e.reset()
        obs[k]=e.rows[e.bar:e.engine.last][e.valid[e.bar:e.engine.last]]
    data = replay(env('TRAIN'), start, np.random.default_rng(59900+seed))
    x,a,r,dt,d = data
    # Terminal next-observation comes from the truncated TRAIN environment.
    assert len(a)==len(obs['TRAIN']) and len(x)==len(a)+1
    for ix in np.array_split(np.arange(len(a)),32):
        np.testing.assert_array_equal(x[ix].numpy(),market.inputs.windows[obs['TRAIN'][ix]])
    ix_all = np.stack([np.random.default_rng([599,seed,i]).choice(len(a),128,replace=False)
                       for i in range(1,STEPS[-1]+1)])
    fixed=arms['fixed'].loss.state_dict()
    q0={k:v.clone() for k,v in fixed.items() if k.startswith(('qvalue_network_params.','target_qvalue_network_params.'))}
    assert q0 and not model.loss.log_alpha.requires_grad
    probe=x[np.linspace(0,len(a)-1,512,dtype=int)].cuda()
    def drift(s):
        return sum((s[k].double()-v.double()).square().sum().item()
                   for k,v in q0.items() if s[k].is_floating_point())**.5
    report=dict(seed=seed,champion_sha=proof['hashes'][1],champion_epoch=proof['epochs'][1],
                replay_size=len(a),unique_sampled=int(np.unique(ix_all).size),
                batch_indices_sha=hashlib.sha256(ix_all.tobytes()).hexdigest(),
                replay_actions=a.bincount(minlength=3).tolist(),nonzero_rewards=int(r.count_nonzero()),
                lr=[g['lr'] for g in model.optimizer.param_groups],batch=128,steps={})
    for step in range(STEPS[-1]+1):
        if step:
            td=batch(data,ix_all[step-1])
            losses=[]
            for key,m in arms.items():
                torch.manual_seed(599000+seed*1000+step)
                losses.append(m.update(td.clone()))
                if key=='fixed':
                    # Keep the native Q gradients, dropout draws and joint gradient clipping.
                    # Only prevent the online and target Q updates from persisting.
                    with torch.no_grad():
                        for k,v in q0.items():
                            fixed[k].copy_(v)
            if step==1:
                assert losses[0]==losses[1]
        if step not in STEPS:
            continue
        results={}
        pair={}
        for key,m in arms.items():
            logits,_=p.emit(m,market.inputs)
            if step==0:
                np.testing.assert_array_equal(logits,start)
            prepared=prepared_signals(logits)
            with torch.inference_mode():
                q=m.q_surfaces(probe).min(0).values.detach().cpu().numpy()
            if key=='native' and step==0:
                qbase=q.copy()
            motion=drift(m.loss.state_dict())
            if key=='fixed':
                np.testing.assert_array_equal(q,qbase)
                assert motion==0
            elif step:
                assert motion>0
            results[key]=dict(q_and_target_l2=motion,q_probe_mae=float(abs(q-qbase).mean()))
            pair[key]=prepared[0].copy()
            for tag,ids in obs.items():
                rr=evaluate(env(tag),logits,prepared=prepared)
                bestrows=proof['rows'][tag]['000']
                if step==0:
                    assert rr['trades']==bestrows['trades']
                    np.testing.assert_allclose(rr['return_pct'],bestrows['ret'],atol=1e-6,rtol=0)
                # Margin of the champion's chosen action against its strongest alternative.
                old=init_actions[ids].astype(int)
                z=logits[ids].copy()
                own=z[np.arange(len(z)),old].copy()
                z[np.arange(len(z)),old]=-np.inf
                results[key][tag]=dict(ret=rr['return_pct'],trades=rr['trades'],
                    flips=int(np.sum(prepared[0][ids]!=old)),n=len(ids),
                    median_champion_margin=float(np.median(own-z.max(1))))
        results['different_actions']={tag:int(np.sum(pair['native'][ids]!=pair['fixed'][ids])) for tag,ids in obs.items()}
        if step<=1:
            assert all(v==0 for v in results['different_actions'].values())
        report['steps'][step]=results
        print(seed,step,[(k,results[k]['VALIDATION']['ret']) for k in arms],flush=True)
    dest.mkdir(parents=True,exist_ok=True)
    p.write(dest/f'seed-{seed}.json',report)
    if export_final:
        for name,trained in arms.items():
            trained.save(dest/f'{seed}-{name}.pt')
    return pair, obs['VALIDATION']


if __name__=='__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]))
