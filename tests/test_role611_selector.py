import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tools.role611_selector import action,batches

DOC=Path(__file__).resolve().parents[1]/'docs/work_plan/611_dense_selector'


def test_advantage_policy_and_sampling():
    assert action(np.array([[-1,-3],[0,-2],[3,1],[1,3],[2,2]])).tolist()==[0,0,1,2,0]
    with pytest.raises(ValueError):
        action(np.array([[np.nan,0]]))
    ids=np.arange(271)
    s=batches(ids,7)
    path=np.concatenate([next(s) for _ in range(5)])
    for i in range(2):
        np.testing.assert_array_equal(np.sort(path[i*271:(i+1)*271]),ids)


def test_contract_and_paired_results():
    r=json.loads((DOC/'RESULT.json').read_text())
    assert r['counts']=={'TRAIN':24025,'VALIDATION':6207}
    assert len(r['pairs'])==3 and len(r['runs'])==6
    for flat,allrows,pair in zip(r['runs'][::2],r['runs'][1::2],r['pairs']):
        assert flat['seed']==allrows['seed']==pair['seed']
        assert flat['initial']==allrows['initial'] and flat['updates']==allrows['updates']==15000
        assert (flat['unique_train'],allrows['unique_train'])==(14708,19197)
        for arm in [flat,allrows]:
            for c in arm['history']:
                file=DOC/f"{arm['arm']}-{arm['seed']}-{c['step']}.npz"
                assert hashlib.sha256(file.read_bytes()).hexdigest()==c['sha256']
                with np.load(file) as f:
                    assert f['0.weight'].shape==(8,208) and f['2.weight'].shape==(2,8)
                v=c['VALIDATION']
                np.testing.assert_allclose(v['gross']-sum(v['costs'].values()),v['net'],atol=1e-6)
        d=allrows['history'][-1]['VALIDATION']['net']-flat['history'][-1]['VALIDATION']['net']
        np.testing.assert_allclose([pair['delta'],sum(pair['quarter'].values())],d,atol=1e-6)
