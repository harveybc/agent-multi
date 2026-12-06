"""Functional swaps for the 568 normalized BUY/SELL margin regression, never SAC."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tools.role568_worker import Net, h, atomic


@torch.inference_mode()
def run(root, state):
    torch.set_num_threads(2)
    spec = json.loads((root/'spec.json').read_text())
    assert all(h(root/k)==v for k,v in spec['files'].items())
    data = np.load(root/'data.npz')
    x, y, t = torch.from_numpy(data['x']), data['y'], data['t']
    assert x.shape==(9105,13,66)
    mu,sd = y[2101:7701].mean(0), y[2101:7701].std(0)
    net = Net(spec).eval()
    init = torch.load(root/'init.pt',weights_only=True,map_location='cpu')
    result = []
    for arm in ('original','extended'):
        for seed in (7,31):
            name = f'{seed}-{arm}'
            src = state/'568-history'/name
            last = state/'weight597/remote'/name/'resume.pt'
            done = json.loads((src/'done.json').read_text())
            assert all(h(src/k)==v for k,v in done['files'].items())
            c = torch.load(src/'champion.pt',map_location='cpu',weights_only=False)
            r = torch.load(last,map_location='cpu',weights_only=False)
            row = r['history'][-1]
            assert row['epoch']==done['epochs'] and r['champ']==c['champ']==done['champ'] and row['restored']==0
            early,late = c['net'],r['net']
            assert all(torch.equal(v,r['bw'][k]) for k,v in early.items())
            groups = {k:('head' if k.startswith('head.') else k.split('.')[1]) for k in early}
            group_set = sorted(set(groups.values()))
            moves = {g:sum((early[k].double()-late[k].double()).square().sum().item() for k in early if groups[k]==g)**.5 for g in group_set}
            rec = dict(arm=arm,seed=seed,champ=c['champ'],end=row['epoch'],end_sha=h(last),
                       champion_sha=done['files']['champion.pt'],l2=moves,splits={})
            pred = pd.read_csv(src/'pred.csv')
            np.testing.assert_array_equal(pred.t,t[7701:])
            for split,lo,hi in [('monitor',7701,len(x)),('train',2101 if arm=='original' else 0,7701)]:
                rows = {}
                for label,use in [('champ',[]),('end',group_set),('init',[])]+[(g,[g]) for g in group_set]+[('encoder',[g for g in group_set if g!='head'])]:
                    w = init if label=='init' else {k:late[k] if groups[k] in use else v for k,v in early.items()}
                    net.load_state_dict(w)
                    raw = torch.cat([net(v) for v in x[lo:hi].split(256)]).numpy().astype(float)*sd+mu
                    mae = np.abs((raw-y[lo:hi])/sd).mean()
                    # Merely a diagnostic argmax over margins and a zero outside option.
                    act = np.c_[np.zeros(hi-lo),raw].argmax(1)
                    if label=='champ':
                        champ_act = act
                        if split=='monitor':
                            np.testing.assert_allclose(raw,pred[['buy','sell']],rtol=0,atol=1e-4)
                    if label in ('champ','end'):
                        target = r['history'][c['champ']-1] if label=='champ' else row
                        np.testing.assert_allclose(mae,target[split],atol=2e-6,rtol=0)
                    rows[label] = dict(mae=float(mae),buy_sell_mae_bp=np.abs(raw-y[lo:hi]).mean(0).tolist(),
                                       flips=int((act!=champ_act).sum()),n=hi-lo)
                rec['splits'][split]=rows
            result.append(rec)
    atomic(state/'weight597/margin.json',result)


if __name__=='__main__':
    run(Path('/var/tmp/role568-queue'), Path.home()/'.local/state/agent-multi')
