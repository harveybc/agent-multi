import json
from pathlib import Path

import numpy as np
import pandas as pd

DOC=Path(__file__).resolve().parents[1]/'docs/work_plan'
OUT=DOC/'616_native_entry_side'


def test_every_native_trade_and_no_extra_clock():
    r=json.loads((OUT/'RESULT.json').read_text())
    books=pd.read_csv(OUT/'orders.csv.gz')
    assert not books.duplicated(['period','head','t']).any()
    for row in r['accounts']:
        g=books[(books.period==row['period'])&(books['head']==row['head'])]
        ids=books[(books.period==row['period'])&(books['head']=='native')].t
        np.testing.assert_array_equal(g.t,ids)
        assert len(ids)==({'TRAIN':1114,'VALIDATION':186}[row['period']])
        assert row['trades']+row['missed']==len(ids)
        np.testing.assert_allclose(g.weekly,g.delta+g.later,atol=1e-7)
        if row['head']=='native':
            assert row['missed']==0 and not g.delta.any()
            np.testing.assert_allclose(g.native_first.sum(),row['net'],atol=1e-7)


def test_validation_paired_selection_against_frozen_sources():
    b=pd.read_csv(DOC/'612_single_open/branches.csv.gz').query('panel=="native_flat" and base!=0 and buy_fill==1')
    p=pd.read_csv(DOC/'612_single_open/predictions.csv.gz')
    z=b.merge(p,on=['t','base'],validate='one_to_one')
    ledger=pd.read_csv(OUT/'orders.csv.gz').query('period=="VALIDATION"')
    for name,g in ledger.groupby('head'):
        np.testing.assert_array_equal(g.t,z.t)
        if name in ('native','mirror'):
            cmd=z.base if name=='native' else 3-z.base
        else:
            diff=z[name+'_buy']-z[name+'_sell']
            cmd=np.select([diff>0,diff<0],[1,2],default=z.base)
        np.testing.assert_array_equal(g.cmd,cmd)
        np.testing.assert_allclose(g.chosen_first,np.where(cmd==1,z.buy_first,z.sell_first),atol=1e-7)
