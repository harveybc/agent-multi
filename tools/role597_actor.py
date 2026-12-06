"""Read-only factorial replay of actual four-year SAC snapshots through epoch 40."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

root = Path('/var/tmp/sac399-series')
sys.path.insert(0, str(root/'runtime'))
from tools import pilot391 as p
from tools.account395 import take
from app.selected_input_market import market_for
from app.frozen_signal_masks import prepared_signals
from app.three_signal_learning import evaluate


def run(seed, out):
    parent = Path('/var/tmp/sac70-warm-v3-20261108')
    base = root/'model/61/bundle'
    folder = (root/'runs' if seed == 19 else out)/f'4y-s{seed}'
    contract = p.read(folder/'CONTRACT.json')
    assert contract['train'] == ['2020-01-01','2024-01-01']
    assert contract['validation'] == ['2024-01-01','2025-01-01']
    spec = p.read(parent/'SPEC.json')
    p.verify_files(parent, {k:v for k,v in spec['files'].items() if k.startswith(('data/','engine/')) or k=='SUPPORT_RECIPE.json'})
    p.configure(seed)
    torch.backends.cudnn.allow_tf32 = False
    model, _ = p.load_bundle(base,'cuda')
    m = market_for(parent,spec,model.recipe)
    train = copy.copy(m)
    hi = pd.Timestamp('2024', tz='UTC')
    mask = m.bars.index + pd.Timedelta(hours=1) < hi
    train.bars, train.sigma, train.sigma_rule = m.bars[mask], m.sigma[mask], m.sigma_rule[mask]
    train.inputs = take(m.inputs, m.inputs.row_ts_ns < hi.value)
    risk = p.read(parent/'RISK.json')
    ref = pd.read_csv(folder/'diagnostics/EPOCHS.csv').set_index('epoch')
    best = p.read(folder/'BEST.json')['best']
    paths = [folder/'bundles/epoch_0000',folder/best['relative_path'],folder/'recovery/epoch_0040']
    hashes = [p.file_sha(path/'model.pt') for path in paths]
    assert hashes[1] == best['model_sha256']
    assert hashes[2] == p.read(paths[2]/'MANIFEST.json')['files']['model.pt']
    states = [torch.load(path/'model.pt',map_location='cpu',weights_only=False)['loss'] for path in paths]
    _, early, late = states
    groups = ('head','core','post_fusion')
    diff = {k:next((g for g in groups if f'.{g}.' in k),None) for k in early
            if k.startswith('actor_network_params.') and not torch.equal(early[k], late[k])}
    assert diff and all(diff.values())
    norms = {g:sum((early[k].double()-late[k].double()).square().sum().item() for k in diff if diff[k]==g)**.5 for g in groups}
    report = dict(seed=seed,epochs=[int(path.name[-4:]) for path in paths],hashes=hashes,
                  changed_l2=norms,order=groups,rows={})
    for tag,market,period in [('TRAIN',train,contract['train']),('VALIDATION',m,contract['validation'])]:
        def env():
            return p.environment(market,risk,contract['design']['horizon'],period,model.effective['gamma'])
        e = env()
        e.reset()
        ix = e.rows[e.bar:e.engine.last][e.valid[e.bar:e.engine.last]]
        rows = {}
        # Save the champion's fixed-observation actions before evaluating any swap.
        for bits in ['000','init','001','010','011','100','101','110','111']:
            use = set(g for g,b in zip(groups,bits) if b=='1')
            s = states[0] if bits=='init' else {k:late[k] if diff.get(k) in use else v for k,v in early.items()}
            model.loss.load_state_dict(s)
            logits,_ = p.emit(model,market.inputs)
            prepared = prepared_signals(logits)
            actions = prepared[0][ix]
            if bits=='000':
                champ = actions.copy()
            r = evaluate(env(),logits,prepared=prepared)
            if bits in ('init','000','111'):
                epoch = report['epochs'][('init','000','111').index(bits)]
                assert int(ref.at[epoch,tag+'.trades']) == r['trades'], (seed,tag,bits,r)
                np.testing.assert_allclose(r['return_pct'],ref.at[epoch,tag+'.return_pct'],rtol=0,atol=1e-6)
                for a in range(3):
                    assert int(r['signals'].get(str(a),r['signals'].get(a,0))) == int(np.nan_to_num(ref.at[epoch,tag+'.signals.'+str(a)]))
            rows[bits] = dict(ret=r['return_pct'],trades=r['trades'],net=r['net_profit_usd'],
                              decisions=len(ix),flips=int(np.count_nonzero(actions!=champ)),signals=r['signals'])
        report['rows'][tag] = rows
    p.write(out/f'actor-{seed}.json',report)


if __name__=='__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]))
