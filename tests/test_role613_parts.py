from pathlib import Path
import json

import numpy as np
import pandas as pd


DOC=Path(__file__).resolve().parents[1]/'docs/work_plan'
OUT=DOC/'613_target_parts'


def test_quarters_and_accounting():
    a=pd.read_csv(OUT/'association.csv')
    b=pd.read_csv(OUT/'added_opens.csv')
    assert not a.duplicated(['period','support','head','block','side']).any()
    assert not b.duplicated(['period','support','head','block']).any()
    np.testing.assert_allclose(a.total,a['first']+a.later,rtol=0,atol=1e-7)
    np.testing.assert_allclose(b.net,b['first']+b.later,rtol=0,atol=1e-7)
    for table,dims in [(a,['side']),(b,[])]:
        for (period,*_),v in table.groupby(['period','support','head',*dims]):
            q=v[v.block!='period']
            assert len(q)==(16 if period=='TRAIN' else 4)
            whole=v[v.block=='period'].iloc[0]
            assert q.n.sum()==whole.n
            if table is b:
                np.testing.assert_allclose(np.average(q.net,weights=q.n),whole.net,atol=1e-7)


def test_against_original_training_scores_and_validation_diagnostics():
    a=pd.read_csv(OUT/'association.csv').query('block=="period"')
    r=json.loads((DOC/'611_dense_selector/RESULT.json').read_text())
    old=json.loads((DOC/'612_single_open/RESULT.json').read_text())['results']
    z=pd.read_csv(DOC/'610_dense_openings/labels.csv.gz').query('buy_fill==1')
    pred=pd.read_csv(OUT/'train_scores.csv.gz').set_index('t')
    for run in r['runs']:
        key=f"{run['arm']}-{run['seed']}"
        g=z if run['arm']=='all' else z[~z.baseline_occupied]
        for side in ('buy','sell'):
            x=pred.loc[g.utc_ns,key+'_'+side].to_numpy()
            obs=g['adv_'+side].to_numpy()
            direct=(g[side+'_first']-g.wait_first).to_numpy()
            q=a[(a['head']==key)&(a.side==side)]
            row=q[(q.period=='TRAIN')&(q.support==run['arm'])].iloc[0]
            np.testing.assert_allclose([row['first'],row['total']],np.cov([x,direct,obs],ddof=0)[0,1:]/x.std(),atol=1e-6)
            row=q[(q.period=='VALIDATION')&(q.support=='all')].iloc[0]
            np.testing.assert_allclose(row['corr'],old[key]['standard'][side]['correlation'],atol=1e-7)
