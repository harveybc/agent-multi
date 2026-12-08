import json
from pathlib import Path

import numpy as np
import pandas as pd


DOC=Path(__file__).resolve().parents[1]/'docs/work_plan'
OUT=DOC/'612_single_open'


def test_counterfactual_ledger_and_support():
    z=pd.read_csv(OUT/'branches.csv.gz')
    assert not z.duplicated(['t','panel']).any() and not z.wait_fill.any()
    assert (z.buy_fill==z.sell_fill).all()
    assert (pd.to_datetime(z.t,utc=True).dt.year==2024).all()
    np.testing.assert_array_equal((z.t//86400000000000-3)//7,(z.stop//86400000000000-3)//7)
    assert (z.t<=z.stop).all()
    assert (z[z.panel=='standard'].balance==10000).all()
    for k in ('wait','buy','sell'):
        np.testing.assert_allclose(z[k+'_first']+z[k+'_later'],z[k+'_net'],atol=1e-7,rtol=0)


def test_persisted_decisions_reconcile_with_zero_and_native_controls():
    res=json.loads((OUT/'RESULT.json').read_text())
    old=json.loads((DOC/'611_dense_selector/RESULT.json').read_text())
    z=pd.read_csv(OUT/'branches.csv.gz')
    p=pd.read_csv(OUT/'predictions.csv.gz')
    assert len(p)==6207 and p.t.is_unique and len(res['results'])==6
    for r in old['runs']:
        key=f"{r['arm']}-{r['seed']}"
        summary=res['results'][key]
        assert summary['chained_net']==r['history'][-1]['VALIDATION']['net']
        for panel,g in z[z.buy_fill==1].groupby('panel'):
            g=g.merge(p,on=['t','base'],validate='one_to_one')
            net=g[['wait_net','buy_net','sell_net']].to_numpy()
            pred=np.column_stack((np.zeros(len(g)),g[key+'_buy'],g[key+'_sell']))
            choice=pred.argmax(1)
            choice[(pred==pred.max(1)[:,None]).sum(1)>1]=0
            i=np.arange(len(g))
            diff=net[i,choice]-net[i,g.base]
            mask=choice!=g.base
            assert int(mask.sum())==summary[panel]['changed']['n']
            np.testing.assert_allclose([diff.mean(),diff[mask].mean()],
                   [summary[panel]['eligible']['net'],summary[panel]['changed']['net']],atol=1e-7)
            for j,s in enumerate(('buy','sell'),1):
                y=net[:,j]-net[:,0]
                np.testing.assert_allclose([np.mean(y**2)**.5,np.mean((pred[:,j]-y)**2)**.5],
                           [summary[panel][s]['zero_rmse'],summary[panel][s]['rmse']],atol=1e-5)
