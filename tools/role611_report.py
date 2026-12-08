"""Write validation curves and comparable account summaries, without refitting."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def report(dest):
    result=json.loads((dest/'RESULT.json').read_text())
    rows=[]
    fig,axes=plt.subplots(2,3,figsize=(10,5.5),sharex=True,sharey='row',layout='constrained')
    for r in result['runs']:
        seed,arm=r['seed'],r['arm']
        h=r['history']
        x=[c['step'] for c in h]
        color='#197457' if arm=='flat' else '#ad502b'
        col=[7,19,43].index(seed)
        for ax,y in [(axes[0,col],[c['train_rmse_usd'] for c in h]),
                     (axes[1,col],[c['VALIDATION']['ret'] for c in h])]:
            ax.plot(x,y,color=color,marker='o',label=arm)
            ax.grid(alpha=.2)
        axes[0,col].set_title(f'Semilla {seed}')
        axes[1,col].set_xlabel('Actualizaciones')
        for c in h:
            d=c['VALIDATION']
            cost=sum(d['costs'].values())
            np.testing.assert_allclose(d['net'],d['gross']-cost,atol=1e-6,rtol=0)
            rows.append(dict(seed=seed,arm=arm,updates=c['step'],train_rmse=c['train_rmse_usd'],
                train_ret=c['TRAIN']['ret'] if 'TRAIN' in c else None,val_net=d['net'],val_ret=d['ret'],
                val_dd=d['dd'],trades=d['trades'],buy=d['buy_trades'],sell=d['trades']-d['buy_trades'],
                val_gross=d['gross'],val_cost=cost))
    axes[0,0].set_ylabel('RMSE TRAIN (USD)')
    axes[1,0].set_ylabel('Retorno VALIDATION (%)')
    axes[0,0].legend()
    fig.savefig(dest/'curves.png',dpi=135)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(dest/'accounts.csv',index=False)


if __name__=='__main__':
    report(Path(sys.argv[1]))
