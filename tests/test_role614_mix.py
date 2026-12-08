import json
from pathlib import Path

import numpy as np
import pandas as pd


DOC=Path(__file__).resolve().parents[1]/'docs/work_plan'
OUT=DOC/'614_opportunity_mix'


def test_cells_reconcile_and_ranges_are_train_only():
    edges=pd.read_csv(OUT/'train_edges.csv')
    for (bins,_,_,_),g in edges.groupby(['bins','head','side','variable']):
        assert np.array_equal(g.edge,np.arange(bins+1))
        assert (np.diff(g.value)>0).all()
    cells=pd.read_csv(OUT/'cells.csv')
    heads=pd.read_csv(OUT/'heads.csv')
    keys=['bins','head','side','score_bin','vol_bin']
    assert not cells.duplicated(keys).any() and len(heads)==18
    for row in heads.itertuples():
        c=cells[(cells.bins==row.bins)&(cells['head']==row.head)]
        ok=(c.n_t>=10)&(c.n_v>=10)&(c.weeks_t>=5)&(c.weeks_v>=5)
        assert np.array_equal(ok,c.used)
        c=c[ok]
        p=c.n_t/c.n_t.sum()
        q=c.n_v/c.n_v.sum()
        assert c.n_t.sum()==row.kept_t and c.n_v.sum()==row.kept_v
        np.testing.assert_allclose([p@c.mean_t,q@c.mean_v,q@c.mean_t,p@c.mean_v],
                 [row.train,row.validation,row.train_at_val_mix,row.val_at_train_mix])
        mix=((row.train_at_val_mix-row.train)+(row.validation-row.val_at_train_mix))/2
        np.testing.assert_allclose([mix+row.within,row.mix],[row.delta,mix])
        for suffix,term in [('t',row.train),('v',row.validation)]:
            cov=getattr(row,'coverage_'+suffix)
            excl=getattr(row,'excluded_'+suffix)
            full=getattr(row,'full_'+suffix)
            np.testing.assert_allclose(full,term if cov==1 else cov*term+(1-cov)*excl)


def test_train_score_cutpoints_and_613_population():
    old=pd.read_csv(DOC/'613_target_parts/added_opens.csv').query('support=="all" and block=="period"')
    scores=pd.read_csv(DOC/'613_target_parts/train_scores.csv.gz').query('base==0')
    labels=pd.read_csv(DOC/'610_dense_openings/labels.csv.gz').query('buy_fill==1 and sell_fill==1')
    scores=scores[scores.t.isin(labels.utc_ns)]
    edges=pd.read_csv(OUT/'train_edges.csv').query('variable=="score"')
    for (bins,head,side),g in edges.groupby(['bins','head','side']):
        own,other=(('buy','sell') if side==1 else ('sell','buy'))
        x=scores[head+'_'+own]
        vals=x[(x>0)&(x>scores[head+'_'+other])]
        np.testing.assert_allclose(g.value,np.quantile(vals,np.linspace(0,1,bins+1)),rtol=1e-7)
    rows=pd.read_csv(OUT/'heads.csv').query('bins==4')
    for r in rows.itertuples():
        a=old[old['head']==r.head].set_index('period')
        for tag,suffix in [('TRAIN','t'),('VALIDATION','v')]:
            assert getattr(r,'n_'+suffix)==a.at[tag,'n']
            np.testing.assert_allclose(getattr(r,'full_'+suffix),a.at[tag,'first'])
    summary=json.loads((OUT/'RESULT.json').read_text())['summary']['4']
    for k in summary:
        np.testing.assert_allclose(rows[k].mean(),summary[k])
