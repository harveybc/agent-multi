"""Read-only CPU inference on archived Retsu H6 champions; stdout is CSV."""
import contextlib
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path('/var/tmp')
O2=ROOT/'retsu-phase1-option2'
O3=ROOT/'retsu-phase1-option3'
PH=ROOT/'retsu-phase1-causal-p2'
HASH={'EURUSD':'edc2749b49249906f3863b4c282e6e970a7bb8b01d7f08d7bfbb02e19a72a063',
      'NZDUSD':'fb0869beb5bd9977f07377c3f487843d3295f11ee3d5389fe5eb65179114a61f',
      'USDCHF':'74941d6b128bf8be7dd957e519fccf3698e2e50f9f33823974ca9ac67040ac81',
      'USDJPY':'3b43c55cc10d3aa7b4cc24924462af4a84c6566c971743c4dce9c93ff3ed3ee3'}


def read(p):return json.loads(p.read_text())


def infer(asset):
    sys.path.insert(0,str(O2))
    import train_option2 as opt
    sys.path.insert(0,str(O3))
    import train_option3_select as tri
    step=opt.step3
    if asset=='EURUSD':
        recipe=read(PH/'RECIPE.json')
        eff=opt.effective_for(read(step.MODEL_CONFIG),recipe,read(O2/'search/WINNER.json')['decoded'])
        with np.load(PH/'windows.npz') as z:
            x=z['windows'];ts=z['ts']
        with np.load(PH/'dataset.npz') as z:
            np.testing.assert_array_equal(ts,z['ts'])
            lab=z['y_short'][:,5]; official=z['monitor'] & z['ok_short']
        folder=O2/'refit/h6'
        past=np.ones(len(ts),bool)
    else:
        folder=O3/asset.lower()/'refit'
        recipe=read(folder.parent/'recipe_selected.json')
        eff=tri.effective_config()
        with np.load(O3/(asset.lower()+'.npz')) as z:
            ts=z['ts'];lab=z['y'].reshape(-1); official=z['valid']
            x=tri.slice_windows(z['windows'],z['names'].tolist(),recipe['list']['columns'])
        past=np.zeros(len(ts),bool);past[24:]=(ts[24:]-ts[:-24])==24*3600*10**9
    pt=folder/'champion.pt'
    assert hashlib.sha256(pt.read_bytes()).hexdigest()==HASH[asset]
    state=torch.load(pt,map_location='cpu',weights_only=False);record=state['record']
    model=step.build_model(recipe,eff,seed=7,device='cpu')
    opt.step4.restore_encoder(model,state['encoder'])
    head=torch.nn.Linear(model.actor_net.encoder.features_dim,1);head.load_state_dict(state['head']);head.eval()
    # Predictions use no target, destination price or target-admission mask.
    inside=(ts>=pd.Timestamp('2023-07-01',tz='UTC').value)&(ts<pd.Timestamp('2024',tz='UTC').value)
    ix=np.flatnonzero(inside & past & np.isfinite(x).all((1,2)) & (x!=0).any((1,2)))
    with torch.inference_mode():
        preds=np.concatenate([head(step.embed(model,model.loss.actor_network_params,
            torch.from_numpy(x[take]))/record['embedding_scale']).cpu().numpy().ravel()
            for take in np.array_split(ix,(len(ix)+255)//256)])
    pred=preds.astype(float)*record['target_std'][0]+record['target_mean'][0]
    ok=official[ix]
    assert len(set(ts[ix]))==len(ix) and np.isfinite(pred).all()
    # Outcome mask used only here, after inference, to check parity on the official subset.
    assert ok.sum()==record['validation_rows']
    mae=np.mean(abs(pred[ok]-lab[ix[ok]]))
    np.testing.assert_allclose(mae,record['champion_val_mae'],rtol=1e-5,atol=1e-8)
    print(asset,len(ix),int(ok.sum()),mae,record['champion_val_mae'],file=sys.stderr)
    return pd.DataFrame(dict(asset=asset,t=ts[ix]//10**9,pred=pred))


if __name__=='__main__':
    torch.set_num_threads(2)
    with contextlib.redirect_stdout(sys.stderr):
        df=pd.concat([infer(asset) for asset in HASH])
    df.to_csv(sys.stdout,index=False)
