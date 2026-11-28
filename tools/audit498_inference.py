"""Reload the four hash-verified champions on CPU without retraining or sampling."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from agent_plugins.three_signal_sac import ThreeLogits


def run(models, bundle, cpu_root, out):
    read=lambda p:json.loads(p.read_text())
    recipe=read(bundle/'RECIPE.json')
    arch=read(bundle/'MODEL_CONFIG.json')['architecture']
    rows={}
    for year in (2024,2025):
        root=models/str(year)
        with np.load(root/'batch.npz') as f:
            ts=f['ts'];x=torch.from_numpy(f['x'])
        for task,width in [('short',6),('long',2)]:
            k=root/task
            state=torch.load(k/'champ.pt',weights_only=True,map_location='cpu')
            with np.load(k/'pred.npz') as f:
                ix=np.searchsorted(ts,f['ts'])
                np.testing.assert_array_equal(ts[ix],f['ts'])
                original=f['pred']
            encoder=ThreeLogits(recipe,arch).encoder
            head=torch.nn.Linear(encoder.features_dim,width)
            model=torch.nn.ModuleList([encoder,head])
            model.load_state_dict(state['weights'],strict=True)
            model.eval()
            with torch.inference_mode():
                y=torch.cat([head(encoder({'features':x[j]})/state['scale'])
                             for j in np.array_split(ix,(len(ix)+255)//256)]).numpy()
            actual=y*np.array(state['std'])+np.array(state['mean'])
            error=np.abs(actual-original)
            folder=cpu_root/str(year)/task
            folder.mkdir(parents=True,exist_ok=True)
            np.savez(folder/'pred.npz',ts=ts[ix],pred=actual)
            rows[f'{year}_{task}']=dict(origins=len(ix),values=error.size,
                                        outside_original_tolerance=int((~np.isclose(actual,original,atol=1e-7,rtol=1e-5)).sum()),
                                        max_abs=float(error.max()),mean_abs=float(error.mean()))
    out.write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('models','bundle','cpu_root','out'):parser.add_argument(k,type=Path)
    args=parser.parse_args();run(**vars(args))
