import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


DOC=Path(__file__).resolve().parents[1]/'docs/work_plan'
OUT=DOC/'610_dense_openings'


def test_labels_cover_all_hours_and_mask_rejections():
    result=json.loads((OUT/'RESULT.json').read_text())
    file=OUT/'labels.csv.gz'
    assert result['file_sha256']==hashlib.sha256(file.read_bytes()).hexdigest()
    z=pd.read_csv(file)
    assert len(z)==z.utc_ns.nunique()==z.input_row.nunique()==24025
    assert z.utc_ns.is_monotonic_increasing and not z.wait_fill.any()
    assert (z.stop_utc_ns>=z.utc_ns).all()
    np.testing.assert_array_equal((z.utc_ns//86400000000000-3)//7,(z.stop_utc_ns//86400000000000-3)//7)
    for side in ('wait','buy','sell'):
        np.testing.assert_allclose(z[side+'_first']+z[side+'_later'],z[side+'_net'],atol=1e-7)
        if side=='wait':
            continue
        ok=z[side+'_fill']==1
        assert np.array_equal(ok,z['adv_'+side].notna())
        np.testing.assert_allclose(z.loc[ok,'adv_'+side],z.loc[ok,side+'_net']-z.loc[ok,'wait_net'],atol=1e-7)
    ok=(z.buy_fill*z.sell_fill)==1
    assert np.array_equal(ok,z.winner.notna())
    assert result['executable_while_occupied']==int((ok&z.baseline_occupied).sum())
    for interval in ('year','week'):
        data=pd.read_csv(OUT/(interval+'.csv'))
        assert data.hours.sum()==len(z) and data.executable.sum()==ok.sum()


def test_hindsight_action_is_a_label_not_an_input():
    z=pd.read_csv(OUT/'labels.csv.gz').dropna(subset=['winner'])
    net=z[['wait_net','buy_net','sell_net']].to_numpy()
    gap=np.diff(np.sort(net,axis=1)[:,-2:]).ravel()
    labels=np.where(gap<.005,'tie',np.array(['wait','buy','sell'])[net.argmax(axis=1)])
    np.testing.assert_array_equal(labels,z.winner)
    np.testing.assert_allclose(gap,z.best_second_gap,atol=1e-7)
